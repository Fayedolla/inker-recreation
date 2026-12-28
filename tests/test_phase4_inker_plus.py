"""CPU-only, zero-download unit tests for Phase 4 — INKER++ Research Improvements."""

from __future__ import annotations

import math
from typing import Iterator, Sequence

import numpy as np
import pytest

from inker.controller import (
    AdaptiveThresholdController,
    HeuristicComplexityEvaluator,
    INKERPlusTrigger,
    MultiSignalConfidenceEstimator,
    PCAConfidenceDetector,
)
from inker.evaluation import compare_experiments
from inker.formulation import (
    ExternalKnowledgeExtractor,
    IEKQFQueryFormulator,
    InternalPhraseExtractor,
)
from inker.models import BaseLLMBackend, TokenStep
from inker.pipeline import INKERPlusPipeline, INKERPlusPipelineOptions
from inker.reasoning import EvidenceVerifier, ReasoningStateTracker
from inker.retrieval import (
    CrossEncoderReranker,
    DenseVectorRetriever,
    HybridRetriever,
    InMemoryBM25Retriever,
    RetrievedDocument,
    SentenceTransformerEmbedder,
    reciprocal_rank_fusion,
)


def _make_detector() -> PCAConfidenceDetector:
    rng = np.random.default_rng(7)
    pos = {10: np.column_stack([rng.normal(5.0, 0.2, 20), rng.normal(0.0, 0.1, (20, 3))])}
    neg = {10: np.column_stack([rng.normal(-5.0, 0.2, 20), rng.normal(0.0, 0.1, (20, 3))])}
    return PCAConfidenceDetector(layer_start=10, layer_end=10).fit(pos, neg)


def test_improvement1_multi_signal_confidence() -> None:
    detector = _make_detector()
    est = MultiSignalConfidenceEstimator(
        pca_detector=detector,
        alpha_hidden=0.5,
        beta_prob=0.35,
        gamma_consistency=0.15,
        use_self_consistency=True,
    )
    high_vec = {10: np.array([5.0, 0.0, 0.0, 0.0], dtype=np.float32)}
    low_vec = {10: np.array([-5.0, 0.0, 0.0, 0.0], dtype=np.float32)}

    hist: list[float] = []
    lp_hist: list[float] = []
    c_high = est.estimate(high_vec, hist, token_log_prob=math.log(0.95), consistency_score=0.9, log_prob_history=lp_hist)
    c_low = est.estimate(low_vec, hist, token_log_prob=math.log(0.60), consistency_score=0.2, log_prob_history=lp_hist)

    assert 0.0 <= c_low.combined < c_high.combined <= 1.0
    assert c_high.c_prob == pytest.approx(0.95, abs=1e-4)
    # Sequence calibration maps the lower log_prob token cleanly to 0.0 instead of overconfident 0.60
    assert c_low.c_prob == pytest.approx(0.0, abs=1e-4)
    assert c_high.c_consistency == pytest.approx(0.9, abs=1e-4)


def test_real_wiki_context_corpus_builder() -> None:
    from inker.data import QAExample, build_corpus_from_examples

    ex1 = QAExample(
        id="1",
        dataset="hotpotqa",
        question="Q1?",
        answers=["A1"],
        metadata={"context_docs": [{"id": "c1", "title": "Paris", "text": "Paris is in France."}]},
    )
    ex2 = QAExample(
        id="2",
        dataset="hotpotqa",
        question="Q2?",
        answers=["A2"],
        metadata={
            "context_docs": [
                {"id": "c2", "title": "Paris", "text": "Paris is in France."},  # duplicate
                {"id": "c3", "title": "Lyon", "text": "Lyon is a city in France."},
            ]
        },
    )
    corpus = build_corpus_from_examples([ex1, ex2])
    assert len(corpus) == 2
    assert {d["title"] for d in corpus} == {"Paris", "Lyon"}


def test_improvement2_adaptive_threshold() -> None:
    fixed = AdaptiveThresholdController(mode="fixed_original", base_threshold=0.5)
    assert fixed.compute_threshold(0.9, [0.1], retrievals_so_far=2).effective_threshold == 0.5

    adaptive = AdaptiveThresholdController(
        mode="adaptive",
        base_threshold=0.5,
        complexity_weight=0.2,
        uncertainty_weight=0.2,
        retrieval_cost_penalty=0.1,
    )
    # Complex & uncertain query on round 0 => lower threshold than base 0.5
    s_complex = adaptive.compute_threshold(complexity_score=0.9, recent_confidences=[0.2, 0.2], retrievals_so_far=0)
    assert s_complex.effective_threshold < 0.5

    # Simple & confident query after 2 retrievals => higher threshold than base 0.5
    s_simple = adaptive.compute_threshold(complexity_score=0.2, recent_confidences=[0.9, 0.9], retrievals_so_far=2)
    assert s_simple.effective_threshold > 0.5


def test_improvement3_hybrid_retrieval_rrf_and_reranker() -> None:
    corpus = [
        {"id": "d1", "title": "End of Days", "text": "Guns N Roses recorded Oh My God for End of Days starring Arnold Schwarzenegger in 1999."},
        {"id": "d2", "title": "Terminator 2", "text": "Arnold Schwarzenegger starred in Terminator 2 Judgment Day in 1991."},
        {"id": "d3", "title": "Cooking", "text": "Pasta recipes with basil and tomato sauce."},
    ]
    bm25 = InMemoryBM25Retriever(corpus)

    # Deterministic toy bag-of-keywords embedder (zero downloads)
    vocab = ["guns", "roses", "1999", "end", "days", "schwarzenegger", "terminator", "pasta"]

    def toy_embed(texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for i, t in enumerate(texts):
            low = t.lower()
            for j, w in enumerate(vocab):
                if w in low:
                    mat[i, j] = 1.0
        return mat

    dense = DenseVectorRetriever(corpus, embed_fn=toy_embed)
    reranker = CrossEncoderReranker(
        score_fn=lambda q, passages: [1.0 if "1999" in p else 0.1 for p in passages]
    )

    hybrid = HybridRetriever(bm25_retriever=bm25, dense_retriever=dense, rrf_k=60, reranker=reranker)
    hits = hybrid.retrieve("Guns N Roses movie starring Arnold Schwarzenegger", top_k=2)
    assert len(hits) == 2
    assert hits[0].doc_id == "d1"
    assert hits[0].metadata.get("reranked") is True

    # Direct RRF check
    d_a = RetrievedDocument(doc_id="a", title="A", text="t", score=1.0)
    d_b = RetrievedDocument(doc_id="b", title="B", text="t", score=0.5)
    fused = reciprocal_rank_fusion([[d_a, d_b], [d_b, d_a]], rrf_k=60, top_k=2)
    assert len(fused) == 2

    # Colab guard check
    with pytest.raises(RuntimeError, match="outside Google Colab"):
        SentenceTransformerEmbedder()


def test_improvement4_reasoning_state_tracker() -> None:
    tracker = ReasoningStateTracker(preserve_original_question=True)
    state = tracker.initialize(
        "What year did Guns N Roses perform a promo for a movie starring Arnold Schwarzenegger as a detective?"
    )
    assert len(state.unresolved_subquestions) >= 1

    tracker.update_from_generation(
        state,
        partial_answer="Arnold Schwarzenegger starred in Terminator 2.",
        external_info="Need the exact movie and promo year.",
    )
    assert "Arnold Schwarzenegger starred in Terminator 2." in state.established_facts
    assert len(state.missing_information) >= 1

    enriched = tracker.augment_query(state, "Terminator 2")
    assert "Terminator 2" in enriched
    assert "promo" in enriched.lower() or "detective" in enriched.lower()


def test_improvement5_evidence_verifier_detects_conflict() -> None:
    verifier = EvidenceVerifier(min_relevance_overlap=0.1, check_conflicts=True)
    d1 = RetrievedDocument(
        doc_id="doc1",
        title="Promo A",
        text="Guns N Roses released the End of Days promo song in 1999.",
        score=2.0,
    )
    d2 = RetrievedDocument(
        doc_id="doc2",
        title="Promo B",
        text="Guns N Roses released the End of Days promo song in 1991.",
        score=1.8,
    )
    ver = verifier.verify(
        query="Guns N Roses End of Days promo year",
        partial_claim="Guns N Roses released the promo",
        documents=[d1, d2],
    )
    assert ver.is_relevant is True
    assert ver.has_conflict is True
    assert ("doc1", "doc2") in ver.conflict_pairs
    assert ver.needs_followup_retrieval is True


def test_improvement5_cross_encoder_evidence_verifier() -> None:
    reranker = CrossEncoderReranker(
        score_fn=lambda q, passages: [2.5 if "1999" in p else -1.5 for p in passages]
    )
    verifier = EvidenceVerifier(
        cross_encoder_score_fn=reranker.score,
        min_cross_encoder_score=0.0,
        trigger_followup_on_conflict=False,
    )
    d_good = RetrievedDocument(doc_id="good", title="End of Days", text="Released in 1999.", score=1.0)
    d_bad = RetrievedDocument(doc_id="bad", title="Cooking", text="Pasta sauce recipe.", score=0.5)

    ver_ok = verifier.verify("End of Days release year", "", [d_good, d_bad])
    assert ver_ok.is_relevant is True
    assert [d.doc_id for d in ver_ok.accepted_docs] == ["good"]
    assert ver_ok.needs_followup_retrieval is False

    ver_low = verifier.verify("End of Days release year", "", [d_bad])
    assert ver_low.is_relevant is False
    assert ver_low.needs_followup_retrieval is True


class _MockINKERPlusLLM(BaseLLMBackend):
    def __init__(self) -> None:
        self._high = {10: np.array([5.0, 0.0, 0.0, 0.0], dtype=np.float32)}
        self._low = {10: np.array([-5.0, 0.0, 0.0, 0.0], dtype=np.float32)}

    @property
    def model_id(self) -> str:
        return "mock-inker-plus"

    @property
    def monitored_layers(self) -> list[int]:
        return [10]

    def generate_text(self, prompt: str, max_new_tokens: int = 128, stop_strings: Sequence[str] = ("\nQuestion:",)) -> str:
        return "Need the release year of End of Days starring Arnold Schwarzenegger."

    def generate_stepwise(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        stop_strings: Sequence[str] = ("\nQuestion:",),
    ) -> Iterator[TokenStep]:
        if "1999" not in prompt:
            seq = [
                ("Guns", self._high, -0.05, []),
                (" N", self._high, -0.05, [0.9]),
                (" Roses", self._high, -0.05, [0.8, 0.8]),
                (" 1991", self._low, math.log(0.1), [0.9, 0.7, 0.9]),
            ]
            for idx, (tok, h, lp, attn) in enumerate(seq):
                yield TokenStep(idx, tok, h, attn, lp)
        else:
            for idx, tok in enumerate([" performed", " it", " in", " 1999.", " So", " the", " answer", " is", " 1999."]):
                yield TokenStep(100 + idx, tok, self._high, [0.5] * idx, -0.02)


def test_e6_inker_plus_pipeline_and_comparison() -> None:
    llm = _MockINKERPlusLLM()
    detector = _make_detector()
    trigger = INKERPlusTrigger(
        complexity_evaluator=HeuristicComplexityEvaluator(base_score=0.8),
        confidence_estimator=MultiSignalConfidenceEstimator(detector),
        threshold_controller=AdaptiveThresholdController(mode="adaptive", base_threshold=0.45),
    )
    formulator = IEKQFQueryFormulator(
        internal_extractor=InternalPhraseExtractor(),
        external_extractor=ExternalKnowledgeExtractor(generate_fn=llm.generate_text),
    )
    retriever = InMemoryBM25Retriever(
        [
            {"id": "1", "title": "End of Days", "text": "Guns N Roses performed Oh My God for End of Days starring Arnold Schwarzenegger in 1999."},
        ]
    )

    pipeline = INKERPlusPipeline(
        llm=llm,
        trigger=trigger,
        formulator=formulator,
        retriever=retriever,
        options=INKERPlusPipelineOptions(
            top_k=3,
            max_generation_tokens=64,
            max_retrieval_calls=3,
            use_reasoning_state=True,
            use_evidence_verification=True,
        ),
    )
    res = pipeline.run(
        question="What year did Guns N Roses perform a promo for a movie starring Arnold Schwarzenegger?",
        dataset_name="hotpotqa",
    )
    assert res.prediction == "1999"
    assert "1991" not in res.raw_generation
    assert res.retrieval_count >= 1
    assert res.trigger_events[0]["verification"] is not None
    assert res.trigger_events[0]["reasoning_state"] is not None

    # Verify comparison table helper
    rows = compare_experiments(
        {
            "E1": [
                {"example_id": "1", "exact_match": 0.0, "f1": 0.2, "accuracy": 0.0, "retrieval_count": 2, "latency_seconds": 1.2, "tokens_generated": 50},
                {"example_id": "2", "exact_match": 1.0, "f1": 1.0, "accuracy": 1.0, "retrieval_count": 2, "latency_seconds": 1.0, "tokens_generated": 40},
            ],
            "E6": [
                {"example_id": "1", "exact_match": 1.0, "f1": 1.0, "accuracy": 1.0, "retrieval_count": 1, "latency_seconds": 0.9, "tokens_generated": 35},
                {"example_id": "2", "exact_match": 1.0, "f1": 1.0, "accuracy": 1.0, "retrieval_count": 1, "latency_seconds": 0.8, "tokens_generated": 30},
            ],
        },
        baseline_key="E1",
    )
    assert len(rows) == 2
    e6_row = next(r for r in rows if r["experiment"] == "E6")
    assert e6_row["retrieval_reduction_pct_vs_base"] == 50.0
