"""CPU-only, zero-download unit tests for Phase 1 Foundation modules."""

from __future__ import annotations

from pathlib import Path

import pytest

from inker.config import load_experiment_config, load_yaml_config, set_global_seed
from inker.data.datasets import (
    QAExample,
    load_benchmark_dataset,
    load_sample_manifest,
    sample_examples,
    save_sample_manifest,
)
from inker.data.prompts import (
    format_external_knowledge_prompt,
    format_initial_qa_prompt,
    format_truncation_continuation_prompt,
)
from inker.env import assert_colab_runtime, detect_runtime_environment
from inker.evaluation.logger import ExampleLogRecord, ResumableExperimentLogger
from inker.evaluation.metrics import (
    compute_retrieval_efficiency,
    exact_match_score,
    extract_final_answer,
    inclusion_accuracy_score,
    token_f1_score,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_yaml_and_experiment_configs() -> None:
    orig = load_yaml_config(REPO_ROOT / "configs/original_inker.yaml")
    assert orig["ie_krt"]["retrieval_threshold"] == 0.5
    assert orig["ie_krt"]["confidence_detector"]["layer_start"] == 10
    assert orig["ie_krt"]["confidence_detector"]["layer_end"] == 25

    e1 = load_experiment_config("E1", repo_root=REPO_ROOT)
    assert e1["experiment"]["mode"] == "original_inker"

    e4 = load_experiment_config("E4", repo_root=REPO_ROOT)
    assert e4["improvements"]["hybrid_retrieval"]["enabled"] is True
    assert e4["improvements"]["reasoning_state"]["enabled"] is False


def test_colab_guards_block_local_downloads_and_gpu() -> None:
    hw = detect_runtime_environment(str(REPO_ROOT))
    assert hw.is_colab is False

    with pytest.raises(RuntimeError, match="outside Google Colab"):
        assert_colab_runtime(require_gpu=False)

    with pytest.raises(RuntimeError, match="Dataset download blocked outside Google Colab"):
        load_benchmark_dataset("hotpotqa")


def test_deterministic_sampling_and_manifest_roundtrip(tmp_path: Path) -> None:
    set_global_seed(42)
    synthetic = [
        QAExample(id=f"ex_{i}", dataset="hotpotqa", question=f"Q{i}?", answers=[f"A{i}"])
        for i in range(50)
    ]
    sample_a = sample_examples(synthetic, num_examples=10, seed=42)
    sample_b = sample_examples(synthetic, num_examples=10, seed=42)
    assert [e.id for e in sample_a] == [e.id for e in sample_b]
    assert len(sample_a) == 10

    manifest_path = tmp_path / "hotpotqa_smoke.json"
    save_sample_manifest(sample_a, manifest_path, dataset_name="hotpotqa", seed=42)
    meta, loaded = load_sample_manifest(manifest_path)
    assert meta["num_examples"] == 10
    assert [e.id for e in loaded] == [e.id for e in sample_a]


def test_paper_prompt_templates() -> None:
    init_prompt = format_initial_qa_prompt("2wikimultihopqa", "Who directed Inception?")
    assert "Question: Who directed Inception?" in init_prompt
    assert "So the answer is" in init_prompt

    ext_prompt = format_external_knowledge_prompt("Where is the Danube?")
    assert "step1" in ext_prompt and "step2" in ext_prompt
    assert "Query:Where is the Danube?" in ext_prompt

    cont_prompt = format_truncation_continuation_prompt(
        dataset_name="hotpotqa",
        question="Test Q?",
        prefix="Partial reasoning.",
        retrieved_docs=["Doc A", "Doc B"],
    )
    assert "Context:Partial reasoning." in cont_prompt
    assert "[1] Doc A" in cont_prompt
    assert "Answer in the same format as before." in cont_prompt


def test_metrics_and_resumable_logger(tmp_path: Path) -> None:
    raw = "Reasoning step one. So the answer is Max Kellerman."
    ans = extract_final_answer(raw)
    assert ans == "Max Kellerman"
    assert exact_match_score(ans, ["max kellerman"]) == 1.0
    assert token_f1_score("Max Kellerman Jr", ["Max Kellerman"]) == pytest.approx(0.8)
    assert inclusion_accuracy_score("Yes, Max Kellerman is right", ["Max Kellerman"]) == 1.0

    eff = compute_retrieval_efficiency([0, 0, 1, 2])
    assert eff["avg_retrieval_calls"] == pytest.approx(0.75)
    assert eff["no_retrieval_ratio"] == pytest.approx(0.5)
    assert eff["single_step_ratio"] == pytest.approx(0.25)
    assert eff["multi_step_ratio"] == pytest.approx(0.25)

    logger = ResumableExperimentLogger(
        output_dir=tmp_path,
        experiment_name="e1_test",
        config={"seed": 42},
        model_id="test-model",
        dataset_name="hotpotqa",
    )
    rec1 = ExampleLogRecord.from_prediction(
        example_id="q1",
        dataset="hotpotqa",
        question="Who?",
        ground_truths=["Max Kellerman"],
        raw_generation=raw,
        retrieval_count=1,
        retrieval_queries=["Stephen Smith First Take"],
    )
    logger.log_example(rec1)
    assert logger.is_completed("q1")

    # Simulate Colab disconnect and reload from disk
    reloaded = ResumableExperimentLogger(
        output_dir=tmp_path,
        experiment_name="e1_test",
        config={"seed": 42},
        model_id="test-model",
        dataset_name="hotpotqa",
    )
    assert reloaded.is_completed("q1")
    summary = reloaded.finalize()
    assert summary["metrics"]["exact_match"] == 1.0
    assert reloaded.summary_path.exists()
