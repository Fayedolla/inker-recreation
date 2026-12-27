"""Evaluation metrics, multi-experiment comparison, and crash-resumable logging."""

from inker.evaluation.comparison import compare_experiments, load_jsonl_records
from inker.evaluation.logger import ExampleLogRecord, ResumableExperimentLogger
from inker.evaluation.metrics import (
    aggregate_example_metrics,
    compute_retrieval_efficiency,
    exact_match_score,
    extract_final_answer,
    inclusion_accuracy_score,
    normalize_answer,
    paired_t_test,
    token_f1_score,
)

__all__ = [
    "ExampleLogRecord",
    "ResumableExperimentLogger",
    "aggregate_example_metrics",
    "compare_experiments",
    "compute_retrieval_efficiency",
    "exact_match_score",
    "extract_final_answer",
    "inclusion_accuracy_score",
    "load_jsonl_records",
    "normalize_answer",
    "paired_t_test",
    "token_f1_score",
]
