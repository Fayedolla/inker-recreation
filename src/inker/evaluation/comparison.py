"""Multi-experiment comparison and statistical significance utilities (E0-E6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from inker.evaluation.metrics import aggregate_example_metrics, paired_t_test


def load_jsonl_records(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Load per-example logged records from a ResumableExperimentLogger JSONL file."""
    path = Path(jsonl_path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compare_experiments(
    experiment_records: Mapping[str, list[dict[str, Any]]],
    baseline_key: str = "E1",
    primary_metric: str = "exact_match",
) -> list[dict[str, Any]]:
    """Build a structured comparison table across experiments with paired t-tests vs. `baseline_key`."""
    baseline_by_id: dict[str, dict[str, Any]] = {}
    if baseline_key in experiment_records:
        baseline_by_id = {str(r["example_id"]): r for r in experiment_records[baseline_key]}

    rows: list[dict[str, Any]] = []
    for exp_id, records in experiment_records.items():
        agg = aggregate_example_metrics(records)
        row: dict[str, Any] = {"experiment": exp_id, **agg}

        if baseline_by_id and exp_id != baseline_key:
            shared_ids = [str(r["example_id"]) for r in records if str(r["example_id"]) in baseline_by_id]
            rec_by_id = {str(r["example_id"]): r for r in records}
            if len(shared_ids) >= 2:
                scores_exp = [float(rec_by_id[i].get(primary_metric, 0.0)) for i in shared_ids]
                scores_base = [float(baseline_by_id[i].get(primary_metric, 0.0)) for i in shared_ids]
                ttest = paired_t_test(scores_exp, scores_base)
                row[f"p_value_vs_{baseline_key}"] = ttest["p_value"]
                row[f"significant_vs_{baseline_key}"] = ttest["significant_p05"]

            base_agg = aggregate_example_metrics(list(baseline_by_id.values()))
            base_ret = base_agg.get("avg_retrieval_calls", 0.0)
            if base_ret > 0:
                row["retrieval_reduction_pct_vs_base"] = round(
                    100.0 * (base_ret - agg.get("avg_retrieval_calls", 0.0)) / base_ret, 2
                )

        rows.append(row)
    return rows
