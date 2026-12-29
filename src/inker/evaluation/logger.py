"""Structured, crash-resumable experiment logger for Google Colab runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from inker.evaluation.metrics import (
    aggregate_example_metrics,
    exact_match_score,
    extract_final_answer,
    inclusion_accuracy_score,
    token_f1_score,
)


@dataclass
class ExampleLogRecord:
    """Per-example output persisted to JSONL for crash-resumable evaluation."""

    example_id: str
    dataset: str
    question: str
    ground_truths: list[str]
    raw_generation: str
    prediction: str
    exact_match: float
    f1: float
    accuracy: float
    retrieval_count: int
    retrieval_queries: list[str] = field(default_factory=list)
    internal_phrases: list[list[str]] = field(default_factory=list)
    external_info: list[str] = field(default_factory=list)
    retrieved_docs: list[list[str]] = field(default_factory=list)
    latency_seconds: float = 0.0
    tokens_generated: int = 0
    consumed_tokens: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_prediction(
        cls,
        example_id: str,
        dataset: str,
        question: str,
        ground_truths: list[str],
        raw_generation: str,
        retrieval_count: int = 0,
        retrieval_queries: list[str] | None = None,
        internal_phrases: list[list[str]] | None = None,
        external_info: list[str] | None = None,
        retrieved_docs: list[list[str]] | None = None,
        latency_seconds: float = 0.0,
        tokens_generated: int = 0,
        consumed_tokens: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> ExampleLogRecord:
        prediction = extract_final_answer(raw_generation)
        return cls(
            example_id=example_id,
            dataset=dataset,
            question=question,
            ground_truths=list(ground_truths),
            raw_generation=raw_generation,
            prediction=prediction,
            exact_match=exact_match_score(prediction, ground_truths),
            f1=token_f1_score(prediction, ground_truths),
            accuracy=inclusion_accuracy_score(prediction, ground_truths),
            retrieval_count=retrieval_count,
            retrieval_queries=list(retrieval_queries or []),
            internal_phrases=list(internal_phrases or []),
            external_info=list(external_info or []),
            retrieved_docs=list(retrieved_docs or []),
            latency_seconds=latency_seconds,
            tokens_generated=tokens_generated,
            consumed_tokens=consumed_tokens,
            extra=dict(extra or {}),
        )


class ResumableExperimentLogger:
    """Append-only JSONL logger with automatic resume after Colab runtime disconnects."""

    def __init__(
        self,
        output_dir: str | Path,
        experiment_name: str,
        config: dict[str, Any],
        model_id: str,
        dataset_name: str,
        hardware_info: dict[str, Any] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.config = config
        self.model_id = model_id
        self.dataset_name = dataset_name
        self.hardware_info = hardware_info or {}

        self.records_path = self.output_dir / f"{experiment_name}_{dataset_name}_predictions.jsonl"
        self.summary_path = self.output_dir / f"{experiment_name}_{dataset_name}_summary.json"
        self._records: list[dict[str, Any]] = []
        self._completed_ids: set[str] = set()
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.records_path.exists():
            return
        with self.records_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                ex_id = str(record["example_id"])
                if ex_id not in self._completed_ids:
                    self._completed_ids.add(ex_id)
                    self._records.append(record)

    @property
    def completed_ids(self) -> set[str]:
        return set(self._completed_ids)

    def is_completed(self, example_id: str) -> bool:
        return str(example_id) in self._completed_ids

    def log_example(self, record: ExampleLogRecord) -> None:
        if self.is_completed(record.example_id):
            return
        payload = record.to_dict()
        with self.records_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()
        self._completed_ids.add(record.example_id)
        self._records.append(payload)

    def finalize(self) -> dict[str, Any]:
        metrics = aggregate_example_metrics(self._records)
        summary = {
            "experiment_name": self.experiment_name,
            "model_id": self.model_id,
            "dataset": self.dataset_name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "sample_ids": [str(r["example_id"]) for r in self._records],
            "metrics": metrics,
            "hardware": self.hardware_info,
            "config": self.config,
        }
        with self.summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        return summary
