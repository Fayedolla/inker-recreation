"""Evaluation metrics matching the INKER paper (EM, F1, Accuracy, retrieval efficiency, t-test)."""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Any, Sequence


def normalize_answer(text: str) -> str:
    """Standard SQuAD/HotpotQA answer normalization (lowercase, strip articles/punctuation/spaces)."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def extract_final_answer(generation: str) -> str:
    """Extract the concise final answer from paper-format outputs ('So the answer is ...')."""
    match = re.search(r"so the answer is\s*[:\-]?\s*(.+?)(?:\.|\n|$)", generation, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()
    lines = [line.strip() for line in generation.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def exact_match_score(prediction: str, ground_truths: Sequence[str]) -> float:
    """Return 1.0 if normalized prediction matches any normalized ground truth, else 0.0."""
    norm_pred = normalize_answer(prediction)
    return 1.0 if any(norm_pred == normalize_answer(gt) for gt in ground_truths) else 0.0


def token_f1_score(prediction: str, ground_truths: Sequence[str]) -> float:
    """Return the maximum token-level F1 score across all ground-truth answers."""
    pred_tokens = normalize_answer(prediction).split()
    if not ground_truths:
        return 0.0

    best_f1 = 0.0
    for gt in ground_truths:
        gt_tokens = normalize_answer(gt).split()
        if not pred_tokens and not gt_tokens:
            best_f1 = max(best_f1, 1.0)
            continue
        if not pred_tokens or not gt_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gt_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        best_f1 = max(best_f1, f1)
    return best_f1


def inclusion_accuracy_score(prediction: str, ground_truths: Sequence[str]) -> float:
    """Return 1.0 if normalized prediction includes any normalized ground truth (paper Sec. 4.1)."""
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0
    for gt in ground_truths:
        norm_gt = normalize_answer(gt)
        if norm_gt and norm_gt in norm_pred:
            return 1.0
    return 0.0


def compute_retrieval_efficiency(retrieval_counts: Sequence[int]) -> dict[str, float]:
    """Compute Table 3 retrieval efficiency statistics: average calls, No / Single / Multi ratios."""
    n = len(retrieval_counts)
    if n == 0:
        return {
            "avg_retrieval_calls": 0.0,
            "retrieval_frequency": 0.0,
            "no_retrieval_ratio": 0.0,
            "single_step_ratio": 0.0,
            "multi_step_ratio": 0.0,
        }

    no_count = sum(1 for c in retrieval_counts if c == 0)
    single_count = sum(1 for c in retrieval_counts if c == 1)
    multi_count = sum(1 for c in retrieval_counts if c >= 2)
    return {
        "avg_retrieval_calls": sum(retrieval_counts) / n,
        "retrieval_frequency": (n - no_count) / n,
        "no_retrieval_ratio": no_count / n,
        "single_step_ratio": single_count / n,
        "multi_step_ratio": multi_count / n,
    }


def _ci95_half_width(values: Sequence[float]) -> float:
    """Compute 95% confidence interval half-width (1.96 * sample_std / sqrt(n), Appendix A p. 13)."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return float(1.96 * math.sqrt(max(variance, 0.0)) / math.sqrt(n))


def paired_t_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> dict[str, float | bool | None]:
    """Run a two-sided paired t-test (p < 0.05) comparing two runs on identical examples."""
    if len(scores_a) != len(scores_b):
        raise ValueError(f"Length mismatch for paired t-test: {len(scores_a)} vs {len(scores_b)}")
    if len(scores_a) < 2:
        return {"t_statistic": None, "p_value": None, "significant_p05": False}

    # Guard identical paired arrays cleanly (scipy returns NaN when all diffs == 0)
    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    if all(abs(d) < 1e-12 for d in diffs):
        return {"t_statistic": 0.0, "p_value": 1.0, "significant_p05": False}

    try:
        from scipy import stats  # type: ignore[import-untyped]

        t_stat, p_val = stats.ttest_rel(scores_a, scores_b)
        if math.isnan(float(p_val)) or math.isnan(float(t_stat)):
            return {"t_statistic": 0.0, "p_value": 1.0, "significant_p05": False}
        return {
            "t_statistic": float(t_stat),
            "p_value": float(p_val),
            "significant_p05": bool(p_val < 0.05),
        }
    except ImportError:
        return {"t_statistic": None, "p_value": None, "significant_p05": False}


def aggregate_example_metrics(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Aggregate EM, F1, Accuracy (with 95% CIs), retrieval stats, latency, and tokens."""
    n = len(records)
    if n == 0:
        return {"num_examples": 0}

    em_vals = [float(r.get("exact_match", 0.0)) for r in records]
    f1_vals = [float(r.get("f1", 0.0)) for r in records]
    acc_vals = [float(r.get("accuracy", 0.0)) for r in records]
    ret_counts = [int(r.get("retrieval_count", 0)) for r in records]
    latencies = [float(r.get("latency_seconds", 0.0)) for r in records]
    tokens = [int(r.get("tokens_generated", 0)) for r in records]
    consumed = [int(r.get("consumed_tokens", 0)) for r in records]

    summary: dict[str, float] = {
        "num_examples": float(n),
        "exact_match": sum(em_vals) / n,
        "exact_match_ci95": _ci95_half_width(em_vals),
        "f1": sum(f1_vals) / n,
        "f1_ci95": _ci95_half_width(f1_vals),
        "accuracy": sum(acc_vals) / n,
        "accuracy_ci95": _ci95_half_width(acc_vals),
        "avg_latency_seconds": sum(latencies) / n,
        "avg_tokens_generated": sum(tokens) / n,
        "avg_consumed_tokens": sum(consumed) / n,
    }
    summary.update(compute_retrieval_efficiency(ret_counts))
    return summary
