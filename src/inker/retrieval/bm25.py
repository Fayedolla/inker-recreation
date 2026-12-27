"""BM25 retrievers: faithful Elasticsearch BM25 (Sec. 4.1) and lightweight in-memory BM25."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Sequence

from inker.retrieval.base import BaseRetriever, RetrievedDocument


def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class ElasticsearchBM25Retriever(BaseRetriever):
    """Faithful Elasticsearch BM25 retriever over English Wikipedia (top-k = 3).

    Matches INKER Section 4.1 (p. 8) & Table A.1 (p. 13).
    """

    def __init__(
        self,
        elasticsearch_url: str = "http://localhost:9200",
        index_name: str = "wiki_en_bm25",
        text_field: str = "text",
        title_field: str = "title",
        api_key: str | None = None,
        timeout: int = 30,
    ) -> None:
        from elasticsearch import Elasticsearch  # Lazy import

        self.elasticsearch_url = elasticsearch_url
        self.index_name = index_name
        self.text_field = text_field
        self.title_field = title_field
        kwargs: dict[str, Any] = {"request_timeout": timeout}
        if api_key:
            kwargs["api_key"] = api_key
        self.client = Elasticsearch(elasticsearch_url, **kwargs)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        if not query.strip():
            return []
        response = self.client.search(
            index=self.index_name,
            size=top_k,
            query={
                "multi_match": {
                    "query": query,
                    "fields": [self.title_field, self.text_field],
                }
            },
        )
        hits = response.get("hits", {}).get("hits", [])
        docs: list[RetrievedDocument] = []
        for hit in hits:
            source = hit.get("_source", {})
            docs.append(
                RetrievedDocument(
                    doc_id=str(hit.get("_id", "")),
                    title=str(source.get(self.title_field, "")),
                    text=str(source.get(self.text_field, "")),
                    score=float(hit.get("_score", 0.0) or 0.0),
                    metadata={"backend": "elasticsearch_bm25", "index": self.index_name},
                )
            )
        return docs


class InMemoryBM25Retriever(BaseRetriever):
    """Pure-Python Okapi BM25 retriever for unit tests and Colab smoke-test subsets.

    Explicitly tagged as `in_memory_bm25` in metadata so it is never confused with
    a full English Wikipedia Elasticsearch index.
    """

    def __init__(
        self,
        documents: Sequence[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[tuple[str, str, str]] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()

        for idx, doc in enumerate(documents):
            doc_id = str(doc.get("id", f"doc_{idx}"))
            title = str(doc.get("title", ""))
            text = str(doc.get("text", ""))
            tokens = _tokenize_bm25(f"{title} {text}")
            tf = Counter(tokens)
            self._docs.append((doc_id, title, text))
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf.keys():
                self._df[term] += 1

        self._n_docs = len(self._docs)
        self._avgdl = (sum(self._doc_lens) / self._n_docs) if self._n_docs > 0 else 0.0

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        if not query.strip() or self._n_docs == 0:
            return []

        q_tokens = _tokenize_bm25(query)
        scored: list[tuple[float, int]] = []
        for idx in range(self._n_docs):
            tf = self._doc_freqs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._df[term]
                idf = math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9)))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        results: list[RetrievedDocument] = []
        for score, idx in scored[:top_k]:
            doc_id, title, text = self._docs[idx]
            results.append(
                RetrievedDocument(
                    doc_id=doc_id,
                    title=title,
                    text=text,
                    score=float(score),
                    metadata={"backend": "in_memory_bm25"},
                )
            )
        return results
