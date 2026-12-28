"""INKER++ Improvement 3: Hybrid Retrieval (BM25 + Dense + RRF + Optional Cross-Encoder Reranker).

Strictly separate from original BM25 retrievers (src/inker/retrieval/bm25.py is untouched).
Supports controlled comparisons:
- BM25 only
- Dense vector retrieval only
- Hybrid BM25 + Dense with Reciprocal Rank Fusion (RRF)
- Hybrid + optional cross-encoder reranking
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from inker.env import is_running_in_colab
from inker.retrieval.base import BaseRetriever, RetrievedDocument


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedDocument]],
    rrf_k: int = 60,
    top_k: int = 3,
) -> list[RetrievedDocument]:
    """Fuse multiple ranked document lists via Reciprocal Rank Fusion: sum(1 / (rrf_k + rank))."""
    scores: dict[str, float] = {}
    best_doc: dict[str, RetrievedDocument] = {}

    for docs in ranked_lists:
        for rank, doc in enumerate(docs, start=1):
            scores[doc.doc_id] = scores.get(doc.doc_id, 0.0) + (1.0 / (rrf_k + rank))
            if doc.doc_id not in best_doc:
                best_doc[doc.doc_id] = doc

    ordered_ids = sorted(scores.keys(), key=lambda doc_id: scores[doc_id], reverse=True)
    fused: list[RetrievedDocument] = []
    for doc_id in ordered_ids[:top_k]:
        orig = best_doc[doc_id]
        meta = dict(orig.metadata)
        meta["fusion"] = "rrf"
        meta["rrf_k"] = rrf_k
        fused.append(
            RetrievedDocument(
                doc_id=orig.doc_id,
                title=orig.title,
                text=orig.text,
                score=float(scores[doc_id]),
                metadata=meta,
            )
        )
    return fused


class SentenceTransformerEmbedder:
    """Colab-guarded SentenceTransformer dense embedder (e.g., BAAI/bge-small-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
        allow_local_load: bool = False,
    ) -> None:
        if not allow_local_load and not is_running_in_colab():
            raise RuntimeError(
                "Refusing to download/load dense embedding model outside Google Colab."
            )
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)


class DenseVectorRetriever(BaseRetriever):
    """Cosine-similarity dense vector retriever using a pluggable embedding function."""

    def __init__(
        self,
        documents: Sequence[dict[str, Any]],
        embed_fn: Callable[[Sequence[str]], np.ndarray],
    ) -> None:
        self.embed_fn = embed_fn
        self._docs: list[tuple[str, str, str]] = []
        corpus_texts: list[str] = []

        for idx, doc in enumerate(documents):
            doc_id = str(doc.get("id", f"doc_{idx}"))
            title = str(doc.get("title", ""))
            text = str(doc.get("text", ""))
            self._docs.append((doc_id, title, text))
            corpus_texts.append(f"{title}. {text}".strip())

        if corpus_texts:
            raw_emb = np.asarray(self.embed_fn(corpus_texts), dtype=np.float32)
            norms = np.linalg.norm(raw_emb, axis=1, keepdims=True)
            self._embeddings = raw_emb / np.maximum(norms, 1e-12)
        else:
            self._embeddings = np.zeros((0, 1), dtype=np.float32)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        if not query.strip() or not self._docs:
            return []

        q_emb = np.asarray(self.embed_fn([query]), dtype=np.float32)[0]
        q_emb = q_emb / max(float(np.linalg.norm(q_emb)), 1e-12)
        sims = self._embeddings @ q_emb

        top_indices = np.argsort(-sims)[:top_k]
        results: list[RetrievedDocument] = []
        for idx in top_indices:
            doc_id, title, text = self._docs[int(idx)]
            results.append(
                RetrievedDocument(
                    doc_id=doc_id,
                    title=title,
                    text=text,
                    score=float(sims[int(idx)]),
                    metadata={"backend": "dense_vector"},
                )
            )
        return results


class CrossEncoderReranker:
    """Optional cross-encoder reranker (Colab-guarded or pluggable score_fn for unit tests)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        score_fn: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
        allow_local_load: bool = False,
    ) -> None:
        self.model_name = model_name
        self._score_fn = score_fn
        self._model = None

        if score_fn is None:
            if not allow_local_load and not is_running_in_colab():
                raise RuntimeError(
                    "Refusing to download/load cross-encoder reranker outside Google Colab."
                )
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(model_name)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return cross-encoder relevance scores for (query, passage) pairs."""
        if not passages:
            return []
        if self._score_fn is not None:
            return [float(s) for s in self._score_fn(query, passages)]
        assert self._model is not None
        pairs = [(query, p) for p in passages]
        return [float(s) for s in self._model.predict(pairs)]

    def rerank(
        self,
        query: str,
        documents: Sequence[RetrievedDocument],
        top_k: int = 3,
    ) -> list[RetrievedDocument]:
        if not documents:
            return []

        passages = [doc.to_prompt_string() for doc in documents]
        scores = self.score(query, passages)

        ranked = sorted(zip(scores, documents), key=lambda item: item[0], reverse=True)
        reranked: list[RetrievedDocument] = []
        for score, doc in ranked[:top_k]:
            meta = dict(doc.metadata)
            meta["reranked"] = True
            meta["reranker"] = self.model_name
            reranked.append(
                RetrievedDocument(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=doc.text,
                    score=float(score),
                    metadata=meta,
                )
            )
        return reranked


class HybridRetriever(BaseRetriever):
    """Modular Hybrid Retriever (BM25 + Dense + RRF + Optional Cross-Encoder Reranking)."""

    def __init__(
        self,
        bm25_retriever: BaseRetriever | None = None,
        dense_retriever: BaseRetriever | None = None,
        rrf_k: int = 60,
        candidate_multiplier: int = 3,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        if bm25_retriever is None and dense_retriever is None:
            raise ValueError("HybridRetriever requires at least one of bm25_retriever or dense_retriever.")
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k
        self.candidate_multiplier = max(1, candidate_multiplier)
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        rerank_query: str | None = None,
    ) -> list[RetrievedDocument]:
        fetch_k = top_k * self.candidate_multiplier if self.reranker is not None else top_k * 2

        ranked_lists: list[list[RetrievedDocument]] = []
        if self.bm25_retriever is not None:
            ranked_lists.append(self.bm25_retriever.retrieve(query, top_k=fetch_k))
        if self.dense_retriever is not None:
            ranked_lists.append(self.dense_retriever.retrieve(query, top_k=fetch_k))

        if len(ranked_lists) == 1:
            candidates = ranked_lists[0][:fetch_k]
        else:
            candidates = reciprocal_rank_fusion(ranked_lists, rrf_k=self.rrf_k, top_k=fetch_k)

        if self.reranker is not None:
            return self.reranker.rerank(
                query=rerank_query or query,
                documents=candidates,
                top_k=top_k,
            )
        return candidates[:top_k]
