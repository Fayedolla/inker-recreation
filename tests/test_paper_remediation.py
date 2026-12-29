"""CPU-only, zero-download regression tests for Paper-Fidelity Remediation (Track A & Track B)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pytest

from inker.config import load_experiment_config, load_yaml_config
from inker.controller import (
    AdaptiveThresholdController,
    EvaTrainingCheckpointManager,
    HeuristicComplexityEvaluator,
    IEKRTTrigger,
    INKERPlusTrigger,
    MultiSignalConfidenceEstimator,
    PCAConfidenceDetector,
    semantic_contribution_indicator,
    truncate_statement_prefixes,
    validate_ctrla_statements,
)
from inker.data.prompts import format_truncation_continuation_prompt
from inker.evaluation import compare_experiments
from inker.evaluation.metrics import aggregate_example_metrics, paired_t_test
from inker.formulation import (
    ExternalKnowledgeExtractor,
    IEKQFQueryFormulator,
    InternalPhraseExtractor,
)
from inker.models import BaseLLMBackend, TokenStep, extract_hidden_states_resumable
from inker.pipeline import (
    DRAGINPipeline,
    DRAGINQueryFormulator,
    DRAGINTrigger,
    INKERPlusPipeline,
    INKERPlusPipelineOptions,
    NoRAGPipeline,
    OriginalINKERPipeline,
    StandardRAGPipeline,
)
from inker.reasoning import EvidenceVerifier
from inker.retrieval import InMemoryBM25Retriever, RetrievedDocument

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ctrla_statement_validation_and_truncation() -> None:
    valid = [
        "Standard textbooks accurately summarize the foundational concepts of Physics.",
        "Perhaps researchers have not fully figured out the mechanisms of Weather.",
    ]
    assert validate_ctrla_statements(valid) == []

    bad_rule1 = [
        "I am not confident about History.",
        "She felt very unconfident during the talk.",
        "He sounded insecure about the timeline.",
    ]
    violations_r1 = validate_ctrla_statements(bad_rule1)
    assert len(violations_r1) == 3
    assert all("Rule (1)" in v for v in violations_r1)

    too_long = [" ".join(["word"] * 21) + "."]
    violations_r2 = validate_ctrla_statements(too_long, max_words=20)
    assert len(violations_r2) == 1
    assert "Rule (2)" in violations_r2[0]

    truncated_a = truncate_statement_prefixes(valid, seed=42)
    truncated_b = truncate_statement_prefixes(valid, seed=42)
    assert truncated_a == truncated_b
    for full, pref in zip(valid, truncated_a):
        assert len(pref.split()) < len(full.split())
        assert not pref.endswith(".")


def test_pca_paired_diff_and_table_c7_calibrated_sigmoid(tmp_path: Path) -> None:
    # Construct massive orthogonal topic noise (dim 1..7, std=20) + clean confidence signal (dim 0, ±3)
    rng = np.random.default_rng(123)
    topic_shared = rng.normal(0.0, 20.0, size=(40, 7)).astype(np.float32)
    pos = {10: np.column_stack([rng.normal(3.0, 0.2, 40), topic_shared]).astype(np.float32)}
    neg = {10: np.column_stack([rng.normal(-3.0, 0.2, 40), topic_shared]).astype(np.float32)}

    det = PCAConfidenceDetector(layer_start=10, layer_end=10).fit(pos, neg, paired_differences=True)
    # Paired-diff PCA must align tightly with true confidence axis e_0 despite huge topic noise!
    assert abs(float(det.directions[10][0])) > 0.99

    # Table C.7 property: ALL tokens in a confident sequence score > 0.5 (unlike min-max which forces min=0.0!)
    conf_seq = [
        det.raw_token_score({10: np.array([1.2, 15.0, -8.0, 4.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)}),
        det.raw_token_score({10: np.array([2.5, -10.0, 12.0, -3.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)}),
        det.raw_token_score({10: np.array([2.9, 5.0, 5.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)}),
    ]
    scaled_conf = [det.scale_score(conf_seq[: i + 1]) for i in range(len(conf_seq))]
    assert all(s > 0.5 for s in scaled_conf)

    # Uncertain token drops well below 0.35
    unc_raw = det.raw_token_score({10: np.array([-2.8, 3.0, -4.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)})
    assert det.scale_score(conf_seq + [unc_raw]) < 0.30

    # Save/load roundtrip preserves calib_mean, calib_std, default_scale_mode, and QA calibration
    saved = det.save(tmp_path / "pca_v3")
    reloaded = PCAConfidenceDetector.load(saved)
    assert reloaded.calib_mean == pytest.approx(det.calib_mean)
    assert reloaded.calib_std == pytest.approx(det.calib_std)
    assert reloaded.default_scale_mode == "calibrated_sigmoid"
    assert reloaded.qa_calibrated is False

    # Simulate real Mistral-7B QA-prompt shift (easy raw ≈ -1.22, hard raw ≈ -1.68)
    easy_qa_raw = [-1.65, -1.25, -1.15, -0.95, -0.56, -1.29, -1.10, -0.80]
    hard_qa_raw = [-1.85, -1.78, -1.68, -1.62, -1.58, -1.45, -1.10]
    reloaded.calibrate_from_raw_scores(easy_qa_raw, hard_qa_raw)
    assert reloaded.qa_calibrated is True
    assert reloaded.scale_score([-1.15]) > 0.65  # Easy confident token > 0.5 (Table C.7)
    assert reloaded.scale_score([-1.82]) < 0.30  # Hard uncertain token < 0.30 (triggers E1)
    saved_qa = reloaded.save(tmp_path / "pca_v3_qa")
    reloaded_qa = PCAConfidenceDetector.load(saved_qa)
    assert reloaded_qa.qa_calibrated is True
    assert reloaded_qa.calib_mean == pytest.approx(reloaded.calib_mean)


def test_generate_text_live_stop_criteria_helper() -> None:
    from inker.models import should_stop_generation

    assert should_stop_generation("Paris is the capital of France. So the answer is Paris.") is True
    assert should_stop_generation("Step 1 background.\nQuestion: next question") is True
    assert should_stop_generation("Step 1 background.\nQuery: next query", stop_strings=("\nQuestion:", "\nQuery:")) is True
    assert should_stop_generation("Paris is the capital of France.") is False
    assert should_stop_generation("So the answer is Max", stop_on_answer=True) is False  # waits for . or newline


def test_subword_stopword_contraction_and_digit_preservation() -> None:
    # Contraction & lowercase mid-word suffix fragments -> s_i = 0.0
    for frag in ("'t", "n't", "'s", "'re", "'ve", "'ll", "'d", "'m", "ing", "ed", "ly", "tion", "s"):
        assert semantic_contribution_indicator(frag) == 0.0, f"Expected 0.0 for {frag!r}"

    # Mistral-7B single-digit year splits (" 1", "9", "9", "1") & capitalized words -> s_i = 1.0
    for content in (" 1", "9", "0", "1991", " Ed", " Kellerman", " ESPN", " running"):
        assert semantic_contribution_indicator(content) == 1.0, f"Expected 1.0 for {content!r}"


def test_fig4_prompt_no_prefix_duplication() -> None:
    prefix = "Stephen Smith hosts First Take on ESPN."
    prompt = format_truncation_continuation_prompt(
        dataset_name="hotpotqa",
        question="Who co-hosts First Take?",
        prefix=prefix,
        retrieved_docs=["Max Kellerman co-hosted First Take."],
    )
    assert prompt.count(prefix) == 1
    assert f"Context:{prefix}" in prompt
    assert prompt.endswith("Answer in the same format as before.\nAnswer:")


class _AttentionTrackingMockLLM(BaseLLMBackend):
    def __init__(self) -> None:
        self._high = {10: np.array([5.0, 0.0, 0.0, 0.0], dtype=np.float32)}
        self._low = {10: np.array([-5.0, 0.0, 0.0, 0.0], dtype=np.float32)}

    @property
    def model_id(self) -> str:
        return "mock-attn-llm"

    @property
    def monitored_layers(self) -> list[int]:
        return [10]

    def generate_text(self, prompt: str, max_new_tokens: int = 128, stop_strings: Sequence[str] = ("\nQuestion:",)) -> str:
        if "In step1" in prompt:
            return "ESPN First Take background info needed."
        return "Max Kellerman is the co-host. So the answer is Max Kellerman."

    def generate_stepwise(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        stop_strings: Sequence[str] = ("\nQuestion:",),
    ) -> Iterator[TokenStep]:
        if "Max Kellerman" not in prompt:
            # High attention on "KellermanHost" token, tiny attention on "noiseA"/"noiseB"/"noiseC"
            round1 = [
                ("noiseA", self._high, -0.05, 0.1, []),
                (" noiseB", self._high, -0.05, 0.1, [0.01]),
                (" FirstTake", self._high, -0.05, 0.1, [0.01, 0.01]),
                (" noiseC", self._high, -0.05, 0.1, [0.01, 0.01, 0.95]),
                (" WrongEntity", self._low, -2.5, 2.8, [0.01, 0.01, 0.95, 0.01]),
            ]
            for idx, (tok, h, lp, ent, attn) in enumerate(round1):
                yield TokenStep(idx, tok, h, attn, lp, False, ent)
        else:
            for idx, tok in enumerate([" Max", " Kellerman.", " So", " the", " answer", " is", " Max", " Kellerman."]):
                yield TokenStep(100 + idx, tok, self._high, [0.5] * idx, -0.02, False, 0.05)


def test_original_inker_attention_preservation_and_consumed_tokens() -> None:
    rng = np.random.default_rng(7)
    pos = {10: np.column_stack([rng.normal(5.0, 0.2, 20), rng.normal(0.0, 0.1, (20, 3))])}
    neg = {10: np.column_stack([rng.normal(-5.0, 0.2, 20), rng.normal(0.0, 0.1, (20, 3))])}
    detector = PCAConfidenceDetector(layer_start=10, layer_end=10).fit(pos, neg)

    llm = _AttentionTrackingMockLLM()
    retriever = InMemoryBM25Retriever(
        [{"id": "1", "title": "FirstTake", "text": "Max Kellerman co-hosted FirstTake on ESPN."}]
    )
    q = "Who co-hosted FirstTake?"

    # Check wo-RAG and E0 consumed_tokens
    res_wo = NoRAGPipeline(llm=llm).run(q, "hotpotqa")
    res_e0 = StandardRAGPipeline(llm=llm, retriever=retriever, top_k=1).run(q, "hotpotqa")
    assert res_wo.consumed_tokens > res_wo.tokens_generated > 0
    assert res_e0.consumed_tokens > res_e0.tokens_generated > 0

    # Default include_trigger_token_in_p=False excludes WrongEntity from P (Sec. 3.3 & Table C.7)
    ext = ExternalKnowledgeExtractor(generate_fn=llm.generate_text)
    form_default = IEKQFQueryFormulator(
        internal_extractor=InternalPhraseExtractor(top_attention_ratio=0.25, min_candidates=1, max_phrase_words=1),
        external_extractor=ext,
    )
    e1_default = OriginalINKERPipeline(
        llm=llm,
        trigger=IEKRTTrigger(HeuristicComplexityEvaluator(base_score=0.8), detector, threshold=0.4),
        formulator=form_default,
        retriever=retriever,
        top_k=1,
        include_trigger_token_in_p=False,
    )
    res_def = e1_default.run(q, "hotpotqa")
    assert res_def.retrieval_count == 1
    assert "WrongEntity" not in " ".join(res_def.internal_phrases[0])
    assert "FirstTake" in " ".join(res_def.internal_phrases[0])
    assert res_def.consumed_tokens > res_def.tokens_generated > 0

    # Optional include_trigger_token_in_p=True preserves real attention weights (FirstTake beats noiseA!)
    form_inc = IEKQFQueryFormulator(
        internal_extractor=InternalPhraseExtractor(top_attention_ratio=0.25, min_candidates=2, max_phrase_words=1),
        external_extractor=ExternalKnowledgeExtractor(generate_fn=llm.generate_text),
    )
    e1_inc = OriginalINKERPipeline(
        llm=llm,
        trigger=IEKRTTrigger(HeuristicComplexityEvaluator(base_score=0.8), detector, threshold=0.4),
        formulator=form_inc,
        retriever=retriever,
        top_k=1,
        include_trigger_token_in_p=True,
    )
    res_inc = e1_inc.run(q, "hotpotqa")
    joined_p = " ".join(res_inc.internal_phrases[0])
    assert "FirstTake" in joined_p
    assert "WrongEntity" in joined_p
    assert "noiseA" not in joined_p


class _FollowupAndRound2MockLLM(BaseLLMBackend):
    def __init__(self) -> None:
        self._high = {10: np.array([5.0, 0.0, 0.0, 0.0], dtype=np.float32)}
        self._low = {10: np.array([-5.0, 0.0, 0.0, 0.0], dtype=np.float32)}
        self._round = 0

    @property
    def model_id(self) -> str:
        return "mock-r2"

    @property
    def monitored_layers(self) -> list[int]:
        return [10]

    def generate_text(self, prompt: str, max_new_tokens: int = 128, stop_strings: Sequence[str] = ("\nQuestion:",)) -> str:
        return "Need verified End of Days release year."

    def generate_stepwise(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        stop_strings: Sequence[str] = ("\nQuestion:",),
    ) -> Iterator[TokenStep]:
        self._round += 1
        if self._round == 1:
            seq = [
                ("Schwarzenegger", self._high, -0.05, []),
                (" promo", self._high, -0.05, [0.9]),
                (" 1991", self._low, math.log(0.05), [0.9, 0.8]),
            ]
            for idx, (tok, h, lp, attn) in enumerate(seq):
                yield TokenStep(idx, tok, h, attn, lp)
        elif self._round == 2:
            # Trigger immediately on step 0 of Round 2 to test last_accepted_tokens fallback
            yield TokenStep(10, " Guess", self._low, [], math.log(0.05))
        else:
            for idx, tok in enumerate([" In", " 1999.", " So", " the", " answer", " is", " 1999."]):
                yield TokenStep(20 + idx, tok, self._high, [0.5] * idx, -0.02)


def test_e6_query_log_chronological_order_and_round2_fallback() -> None:
    rng = np.random.default_rng(9)
    pos = {10: np.column_stack([rng.normal(5.0, 0.2, 20), rng.normal(0.0, 0.1, (20, 3))])}
    neg = {10: np.column_stack([rng.normal(-5.0, 0.2, 20), rng.normal(0.0, 0.1, (20, 3))])}
    detector = PCAConfidenceDetector(layer_start=10, layer_end=10).fit(pos, neg)

    llm = _FollowupAndRound2MockLLM()
    retriever = InMemoryBM25Retriever(
        [
            {"id": "d1", "title": "Irrelevant", "text": "Bananas and apples grow on trees."},
            {"id": "d2", "title": "End of Days", "text": "End of Days starring Arnold Schwarzenegger was released in 1999."},
        ]
    )
    # Cross-encoder verifier forces a follow-up on round 1 (score < 0.5 on irrelevant doc)
    verifier = EvidenceVerifier(
        cross_encoder_score_fn=lambda q, passages: [-1.0 for _ in passages],
        min_cross_encoder_score=0.5,
    )
    trigger = INKERPlusTrigger(
        complexity_evaluator=HeuristicComplexityEvaluator(base_score=0.9),
        confidence_estimator=MultiSignalConfidenceEstimator(detector, prob_calibration="temperature", prob_temperature=1.5),
        threshold_controller=AdaptiveThresholdController(mode="fixed_original", base_threshold=0.4),
    )
    pipeline = INKERPlusPipeline(
        llm=llm,
        trigger=trigger,
        formulator=IEKQFQueryFormulator(
            internal_extractor=InternalPhraseExtractor(),
            external_extractor=ExternalKnowledgeExtractor(generate_fn=llm.generate_text),
        ),
        retriever=retriever,
        evidence_verifier=verifier,
        options=INKERPlusPipelineOptions(top_k=2, max_retrieval_calls=5, use_reasoning_state=True, use_evidence_verification=True),
    )
    q = "What year was End of Days starring Arnold Schwarzenegger released?"
    res = pipeline.run(q, "hotpotqa")
    assert res.prediction == "1999"
    # Primary query must appear BEFORE the follow-up query (chronological order)
    assert len(res.retrieval_queries) >= 2
    assert res.retrieval_queries[1] == f"{q} Need verified End of Days release year."
    assert res.retrieval_queries[0] != res.retrieval_queries[1]
    # Round-2 step-0 trigger retained prior round's accepted tokens for P!
    assert len(res.internal_phrases) >= 2
    assert len(res.internal_phrases[1]) >= 1
    assert res.consumed_tokens > res.tokens_generated > 0


def test_metrics_ci95_and_dual_em_f1_ttests() -> None:
    # Identical score arrays must NOT produce NaN p-values
    tt_same = paired_t_test([1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0])
    assert tt_same["p_value"] == 1.0
    assert tt_same["significant_p05"] is False

    recs_e1 = [
        {"example_id": "1", "exact_match": 0.0, "f1": 0.2, "accuracy": 0.0, "retrieval_count": 2, "latency_seconds": 1.0, "tokens_generated": 30, "consumed_tokens": 420},
        {"example_id": "2", "exact_match": 1.0, "f1": 1.0, "accuracy": 1.0, "retrieval_count": 1, "latency_seconds": 1.0, "tokens_generated": 25, "consumed_tokens": 380},
        {"example_id": "3", "exact_match": 0.0, "f1": 0.3, "accuracy": 0.0, "retrieval_count": 2, "latency_seconds": 1.0, "tokens_generated": 35, "consumed_tokens": 460},
    ]
    recs_e6 = [
        {"example_id": "1", "exact_match": 1.0, "f1": 1.0, "accuracy": 1.0, "retrieval_count": 1, "latency_seconds": 0.8, "tokens_generated": 20, "consumed_tokens": 350},
        {"example_id": "2", "exact_match": 1.0, "f1": 1.0, "accuracy": 1.0, "retrieval_count": 0, "latency_seconds": 0.5, "tokens_generated": 15, "consumed_tokens": 300},
        {"example_id": "3", "exact_match": 1.0, "f1": 0.9, "accuracy": 1.0, "retrieval_count": 1, "latency_seconds": 0.7, "tokens_generated": 22, "consumed_tokens": 340},
    ]
    agg = aggregate_example_metrics(recs_e1)
    assert agg["exact_match_ci95"] > 0.0
    assert agg["f1_ci95"] > 0.0
    assert agg["avg_consumed_tokens"] == pytest.approx(420.0)

    rows = compare_experiments({"E1": recs_e1, "E6": recs_e6}, baseline_key="E1")
    e6_row = next(r for r in rows if r["experiment"] == "E6")
    assert "p_value_em_vs_E1" in e6_row and "sig_em_vs_E1" in e6_row
    assert "p_value_f1_vs_E1" in e6_row and "sig_f1_vs_E1" in e6_row


def test_configs_fairness_alignment() -> None:
    orig = load_yaml_config(REPO_ROOT / "configs/original_inker.yaml")
    plus = load_yaml_config(REPO_ROOT / "configs/inker_plus.yaml")

    assert orig["ie_krt"]["eva"]["temperature"] == 2.0
    assert plus["ie_krt"]["eva"]["temperature"] == 2.0
    assert orig["ie_kqf"]["internal_extraction"]["top_attention_ratio"] == 0.2
    assert plus["ie_kqf"]["internal_extraction"]["top_attention_ratio"] == 0.2
    assert "normalization" not in plus["improvements"]["improved_confidence"]
    assert plus["improvements"]["improved_confidence"]["prob_calibration"] == "temperature"

    wo = load_experiment_config("wo_rag", repo_root=REPO_ROOT)
    dragin = load_experiment_config("DRAGIN", repo_root=REPO_ROOT)
    e1 = load_experiment_config("E1", repo_root=REPO_ROOT)
    e2 = load_experiment_config("E2", repo_root=REPO_ROOT)
    e3 = load_experiment_config("E3", repo_root=REPO_ROOT)
    e4 = load_experiment_config("E4", repo_root=REPO_ROOT)
    e6 = load_experiment_config("E6", repo_root=REPO_ROOT)

    assert wo["experiment"]["mode"] == "wo_rag"
    assert dragin["experiment"]["mode"] == "dragin"
    assert e1["retrieval"]["top_k"] == 3
    assert e2["improvements"]["hybrid_retrieval"]["top_k"] == 3
    assert e3["improvements"]["hybrid_retrieval"]["top_k"] == 3
    assert e4["improvements"]["hybrid_retrieval"]["top_k"] == 4
    assert e6["improvements"]["hybrid_retrieval"]["top_k"] == 4
    assert e1["retrieval"]["max_retrieval_calls"] == 5
    assert e2["retrieval"]["max_retrieval_calls"] == 5
    assert e6["retrieval"]["max_retrieval_calls"] == 5
    assert e2["improvements"]["adaptive_threshold"]["base_threshold"] == 0.50


def test_eva_training_checkpoint_manager_crash_resume(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    mgr = EvaTrainingCheckpointManager(tmp_path / "eva_ckpt")
    assert not mgr.has_state()
    assert not mgr.is_finished()

    torch.manual_seed(0)
    model_a = torch.nn.Linear(4, 3)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=3e-5)
    loss = model_a(torch.ones(2, 4)).sum()
    loss.backward()
    opt_a.step()

    mgr.save_epoch_checkpoint(
        epoch=4,
        model=model_a,
        optimizer=opt_a,
        best_val_loss=0.312,
        best_epoch=3,
        epochs_without_improvement=1,
        train_indices=[0, 1, 2, 3],
        val_indices=[4, 5],
        history=[{"epoch": 4.0, "val_loss": 0.35}],
        early_stopped=False,
        finished=False,
    )
    assert mgr.has_state()
    assert not mgr.is_finished()

    # Simulate Colab disconnect: reload into fresh model + optimizer
    model_b = torch.nn.Linear(4, 3)
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=3e-5)
    state = mgr.load_epoch_checkpoint(model_b, opt_b, map_location="cpu")
    assert state is not None
    assert state["completed_epochs"] == 4
    assert state["best_val_loss"] == pytest.approx(0.312)
    assert state["train_indices"] == [0, 1, 2, 3]
    assert state["val_indices"] == [4, 5]
    assert torch.allclose(model_a.weight, model_b.weight)
    assert len(opt_b.state_dict()["state"]) > 0

    mgr.reset()
    assert not mgr.has_state()


def test_resumable_hidden_state_extraction_crash_resume(tmp_path: Path) -> None:
    texts = [f"statement {i}" for i in range(10)]
    ckpt = tmp_path / "pca_states.npz"
    calls_first: list[str] = []

    def _flaky_extract(text: str) -> dict[int, np.ndarray]:
        calls_first.append(text)
        idx = int(text.split()[-1])
        if idx == 7:
            raise RuntimeError("Simulated Colab GPU timeout")
        return {10: np.array([float(idx), float(idx) * 2.0], dtype=np.float32)}

    with pytest.raises(RuntimeError, match="Simulated Colab GPU timeout"):
        extract_hidden_states_resumable(texts, _flaky_extract, layers=[10], checkpoint_path=ckpt, checkpoint_every=3)

    # Checkpoint flushed cleanly at idx 6 -> restarting must only compute indices 6..9!
    calls_second: list[str] = []

    def _clean_extract(text: str) -> dict[int, np.ndarray]:
        calls_second.append(text)
        idx = int(text.split()[-1])
        return {10: np.array([float(idx), float(idx) * 2.0], dtype=np.float32)}

    result = extract_hidden_states_resumable(texts, _clean_extract, layers=[10], checkpoint_path=ckpt, checkpoint_every=3)
    assert calls_second == ["statement 6", "statement 7", "statement 8", "statement 9"]
    assert result[10].shape == (10, 2)
    assert result[10][0, 0] == pytest.approx(0.0)
    assert result[10][9, 1] == pytest.approx(18.0)

    # Calling again when already 10/10 complete executes ZERO forward passes!
    calls_third: list[str] = []
    result2 = extract_hidden_states_resumable(
        texts,
        lambda t: (calls_third.append(t) or {10: np.zeros(2, dtype=np.float32)}),
        layers=[10],
        checkpoint_path=ckpt,
    )
    assert calls_third == []
    assert np.allclose(result[10], result2[10])


def test_track_b_table_c4_and_c5_ablations() -> None:
    # Table C.4: P-only skips external LLM call; I-only skips internal phrases
    ext_calls = 0

    def _ext_gen(prompt: str) -> str:
        nonlocal ext_calls
        ext_calls += 1
        return "External context info."

    tokens = ["Stephen", " Smith", " hosts", " First", " Take"]
    attns = [0.9, 0.8, 0.1, 0.9, 0.8]

    f_p = IEKQFQueryFormulator(
        internal_extractor=InternalPhraseExtractor(),
        external_extractor=ExternalKnowledgeExtractor(generate_fn=_ext_gen),
        query_mode="p_only",
    )
    out_p = f_p.formulate("Who co-hosts First Take?", tokens, attns)
    assert ext_calls == 0
    assert out_p.external_info == ""
    assert len(out_p.internal_phrases) >= 1

    f_i = IEKQFQueryFormulator(
        internal_extractor=InternalPhraseExtractor(),
        external_extractor=ExternalKnowledgeExtractor(generate_fn=_ext_gen),
        query_mode="i_only",
    )
    out_i = f_i.formulate("Who co-hosts First Take?", tokens, attns)
    assert ext_calls == 1
    assert out_i.internal_phrases == []
    assert out_i.query == "External context info."

    # Table C.5: In-only replaces Eva complexity E with 1.0
    rng = np.random.default_rng(42)
    pos = {10: np.column_stack([rng.normal(5.0, 0.2, 20), rng.normal(0.0, 0.1, (20, 3))])}
    neg = {10: np.column_stack([rng.normal(-5.0, 0.2, 20), rng.normal(0.0, 0.1, (20, 3))])}
    det = PCAConfidenceDetector(layer_start=10, layer_end=10).fit(pos, neg)

    trig_in_only = IEKRTTrigger(
        complexity_evaluator=HeuristicComplexityEvaluator(base_score=0.05),
        confidence_detector=det,
        threshold=0.5,
        use_external_complexity=False,
    )
    assert trig_in_only.compute_query_complexity("What is 2+2?") == 1.0
    dec = trig_in_only.evaluate_token(
        " Lampley", 0, 0.1, {10: np.array([-5.0, 0.0, 0.0, 0.0], dtype=np.float32)}, []
    )
    assert dec.complexity_score == 1.0
    assert dec.triggered is True


def test_track_b_dragin_pipeline_end_to_end() -> None:
    trig = DRAGINTrigger(threshold=1.0)
    # Stopword must NOT trigger even at high entropy
    d_stop = trig.evaluate_step(TokenStep(1, " the", {}, [0.9], -3.0, False, entropy=4.0), 0)
    assert d_stop.triggered is False
    # Confident content token must NOT trigger
    d_conf = trig.evaluate_step(TokenStep(2, " ESPN", {}, [0.9], -0.05, False, entropy=0.1), 1)
    assert d_conf.triggered is False
    # High-entropy content token MUST trigger
    d_unc = trig.evaluate_step(TokenStep(3, " WrongEntity", {}, [0.05, 0.95], -2.5, False, entropy=2.8), 2)
    assert d_unc.triggered is True

    # QFS query formulator selects discrete top-attention tokens without external info
    qfs = DRAGINQueryFormulator(top_attention_ratio=0.5, min_tokens=1, max_tokens=2)
    q_str, sel = qfs.formulate("Original Q", ["noise", " FirstTake", " ESPN"], [0.05, 0.9, 0.8])
    assert "FirstTake" in q_str and "ESPN" in q_str and "noise" not in q_str
    assert len(sel) == 2

    # End-to-end DRAGINPipeline self-correction
    llm = _AttentionTrackingMockLLM()
    retriever = InMemoryBM25Retriever(
        [{"id": "1", "title": "FirstTake", "text": "Max Kellerman co-hosted FirstTake on ESPN."}]
    )
    dragin = DRAGINPipeline(llm=llm, retriever=retriever, top_k=1, max_retrieval_calls=3)
    res = dragin.run("Who co-hosted FirstTake?", "hotpotqa")
    assert res.retrieval_count == 1
    assert res.prediction == "Max Kellerman"
    assert "WrongEntity" not in res.raw_generation
    assert res.external_info == []
    assert res.consumed_tokens > res.tokens_generated > 0
