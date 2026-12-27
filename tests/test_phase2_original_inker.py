"""CPU-only, zero-download unit tests for Phase 2 — Faithful Original INKER."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pytest

from inker.controller import (
    HeuristicComplexityEvaluator,
    IEKRTTrigger,
    PCAConfidenceDetector,
    T5EvaComplexityEvaluator,
    resolve_layer_indices,
    semantic_contribution_indicator,
)
from inker.formulation import (
    ExternalKnowledgeExtractor,
    IEKQFQueryFormulator,
    InternalPhraseExtractor,
)
from inker.models import BaseLLMBackend, HuggingFaceCausalLM, TokenStep
from inker.pipeline import OriginalINKERPipeline, StandardRAGPipeline
from inker.retrieval import InMemoryBM25Retriever


def _make_fitted_pca_detector() -> PCAConfidenceDetector:
    """Fit a deterministic PCA detector where positive x[0] = confident, negative x[0] = unconfident."""
    rng = np.random.default_rng(42)
    pos = {10: np.column_stack([rng.normal(5.0, 0.3, 30), rng.normal(0.0, 0.2, (30, 7))])}
    neg = {10: np.column_stack([rng.normal(-5.0, 0.3, 30), rng.normal(0.0, 0.2, (30, 7))])}
    return PCAConfidenceDetector(layer_start=10, layer_end=10).fit(pos, neg)


def test_resolve_layer_indices_and_pca_roundtrip(tmp_path: Path) -> None:
    assert resolve_layer_indices(32, 10, 25) == list(range(10, 26))
    adapted = resolve_layer_indices(12, 10, 25)
    assert all(0 <= l < 12 for l in adapted)
    assert len(adapted) >= 1

    detector = _make_fitted_pca_detector()
    high_vec = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    low_vec = np.array([-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    raw_high = detector.raw_token_score({10: high_vec})
    raw_low = detector.raw_token_score({10: low_vec})
    assert raw_high > raw_low
    assert detector.scale_score([raw_high]) > 0.8
    assert detector.scale_score([raw_low]) < 0.2

    save_dir = detector.save(tmp_path / "pca")
    loaded = PCAConfidenceDetector.load(save_dir)
    assert loaded.raw_token_score({10: high_vec}) == pytest.approx(raw_high, rel=1e-5)


def test_ie_krt_trigger_stopword_and_threshold() -> None:
    detector = _make_fitted_pca_detector()
    eva = HeuristicComplexityEvaluator()
    trigger = IEKRTTrigger(complexity_evaluator=eva, confidence_detector=detector, threshold=0.4)

    low_vec = np.array([-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    high_vec = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    assert semantic_contribution_indicator("the") == 0.0
    assert semantic_contribution_indicator("Kellerman") == 1.0

    # Stop word with low confidence must NOT trigger (s_i = 0 => K(t_i) = 0)
    history: list[float] = []
    d_stop = trigger.evaluate_token(" has", 0, 0.8, {10: low_vec}, history)
    assert d_stop.semantic_indicator == 0.0
    assert d_stop.activation_score == 0.0
    assert d_stop.triggered is False

    # Content token with low confidence MUST trigger (0.8 - ~0.0 > 0.4)
    d_low = trigger.evaluate_token(" Lampley", 1, 0.8, {10: low_vec}, history)
    assert d_low.triggered is True
    assert d_low.activation_score > 0.4

    # Content token with high confidence must NOT trigger (0.8 - ~1.0 < 0.4)
    d_high = trigger.evaluate_token(" ESPN", 2, 0.8, {10: high_vec}, history)
    assert d_high.triggered is False


def test_ie_kqf_query_formulator_preserves_p_and_i() -> None:
    internal = InternalPhraseExtractor(top_attention_ratio=0.3, min_candidates=2)
    external = ExternalKnowledgeExtractor(
        generate_fn=lambda _: "ESPN First Take is a sports talk show. Need HBO boxing commentator co-host."
    )
    formulator = IEKQFQueryFormulator(internal_extractor=internal, external_extractor=external)

    tokens = ["Stephen", " Smith", " hosts", " First", " Take", " on", " ESPN", "."]
    attns = [0.9, 0.8, 0.1, 0.85, 0.85, 0.05, 0.9, 0.01]

    fq = formulator.formulate(
        original_query="Stephen Smith appears on ESPN First Take alongside which HBO boxing commentator?",
        generated_tokens=tokens,
        attention_weights=attns,
    )
    assert len(fq.internal_phrases) >= 1
    assert "ESPN First Take" in fq.external_info
    assert fq.external_info in fq.query
    assert any(p in fq.query for p in fq.internal_phrases)


def test_in_memory_bm25_retriever() -> None:
    corpus = [
        {"id": "1", "title": "Max Kellerman", "text": "Max Kellerman joined ESPN First Take alongside Stephen A. Smith after working as an HBO boxing commentator."},
        {"id": "2", "title": "Paris", "text": "Paris is the capital of France."},
        {"id": "3", "title": "Python", "text": "Python is a programming language."},
    ]
    retriever = InMemoryBM25Retriever(corpus)
    hits = retriever.retrieve("ESPN First Take HBO boxing commentator Stephen Smith", top_k=2)
    assert len(hits) >= 1
    assert hits[0].title == "Max Kellerman"


class _MockINKERLLM(BaseLLMBackend):
    """Deterministic mock LLM simulating Table C.7 Case #2 truncation + self-correction."""

    def __init__(self) -> None:
        self._high = {10: np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)}
        self._low = {10: np.array([-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)}

    @property
    def model_id(self) -> str:
        return "mock-inker-llm"

    @property
    def monitored_layers(self) -> list[int]:
        return [10]

    def generate_text(self, prompt: str, max_new_tokens: int = 128, stop_strings: Sequence[str] = ("\nQuestion:",)) -> str:
        if "In step1" in prompt:
            return "ESPN First Take is a sports talk show. Need the HBO boxing commentator who co-hosted with Stephen Smith."
        return "Max Kellerman co-hosted First Take. So the answer is Max Kellerman."

    def generate_stepwise(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        stop_strings: Sequence[str] = ("\nQuestion:",),
    ) -> Iterator[TokenStep]:
        # Round 1 (before retrieval): confident on prefix, low confidence on wrong entity "Lampley"
        if "Max Kellerman" not in prompt:
            round1 = [
                ("Stephen", self._high, []),
                (" Smith", self._high, [0.9]),
                (" hosts", self._high, [0.5, 0.5]),
                (" First", self._high, [0.4, 0.4, 0.1]),
                (" Take", self._high, [0.3, 0.3, 0.1, 0.8]),
                (" Lampley", self._low, [0.8, 0.8, 0.1, 0.9, 0.9]),
            ]
            for idx, (tok, h, attn) in enumerate(round1):
                yield TokenStep(token_id=idx, token_text=tok, hidden_states_by_layer=h, attention_over_generated=attn)
        else:
            # Round 2 (after retrieval injected Max Kellerman doc): high confidence to final answer
            round2 = [" alongside", " Max", " Kellerman.", " So", " the", " answer", " is", " Max", " Kellerman."]
            for idx, tok in enumerate(round2):
                yield TokenStep(
                    token_id=100 + idx,
                    token_text=tok,
                    hidden_states_by_layer=self._high,
                    attention_over_generated=[0.5] * idx,
                )


def test_e0_and_e1_continual_generation_end_to_end() -> None:
    llm = _MockINKERLLM()
    detector = _make_fitted_pca_detector()
    eva = HeuristicComplexityEvaluator(base_score=0.75)
    trigger = IEKRTTrigger(complexity_evaluator=eva, confidence_detector=detector, threshold=0.4)
    formulator = IEKQFQueryFormulator(
        internal_extractor=InternalPhraseExtractor(),
        external_extractor=ExternalKnowledgeExtractor(generate_fn=llm.generate_text),
    )
    retriever = InMemoryBM25Retriever(
        [
            {"id": "1", "title": "Max Kellerman", "text": "Max Kellerman was an HBO boxing commentator who joined ESPN First Take alongside Stephen A. Smith."},
            {"id": "2", "title": "Unrelated", "text": "Bananas are yellow fruit."},
        ]
    )

    question = "Stephen Smith appears on ESPN First Take alongside which HBO boxing commentator?"

    e0 = StandardRAGPipeline(llm=llm, retriever=retriever, top_k=3)
    res0 = e0.run(question=question, dataset_name="hotpotqa")
    assert res0.retrieval_count == 1
    assert res0.prediction == "Max Kellerman"

    e1 = OriginalINKERPipeline(
        llm=llm,
        trigger=trigger,
        formulator=formulator,
        retriever=retriever,
        top_k=3,
        max_generation_tokens=64,
        max_retrieval_calls=3,
    )
    res1 = e1.run(question=question, dataset_name="hotpotqa")
    assert res1.retrieval_count == 1
    assert "Lampley" not in res1.raw_generation  # Truncated cleanly at triggering token!
    assert res1.prediction == "Max Kellerman"
    assert len(res1.retrieval_queries) == 1
    assert len(res1.internal_phrases[0]) >= 1
    assert "ESPN First Take" in res1.external_info[0]


def test_colab_guards_block_local_model_loading() -> None:
    with pytest.raises(RuntimeError, match="outside Google Colab"):
        T5EvaComplexityEvaluator()
    with pytest.raises(RuntimeError, match="outside Google Colab"):
        HuggingFaceCausalLM(model_name="mistralai/Mistral-7B-v0.1")
