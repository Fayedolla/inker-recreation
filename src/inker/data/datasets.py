"""Benchmark dataset loaders (Colab-only) and deterministic sampling utilities.

Datasets match the INKER paper (Table A.1, p. 13):
- 2WikiMultihopQA
- HotpotQA
- Natural Questions (NQ)
- StrategyQA
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from inker.env import is_running_in_colab


@dataclass(frozen=True)
class QAExample:
    """Normalized question-answering benchmark example."""

    id: str
    dataset: str
    question: str
    answers: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> QAExample:
        return cls(
            id=str(payload["id"]),
            dataset=str(payload["dataset"]),
            question=str(payload["question"]),
            answers=[str(a) for a in payload["answers"]],
            metadata=dict(payload.get("metadata", {})),
        )


def sample_examples(
    examples: Sequence[QAExample],
    num_examples: int,
    seed: int = 42,
) -> list[QAExample]:
    """Deterministically sample a fixed-size subset without mutating the input sequence."""
    if num_examples < 0:
        raise ValueError(f"num_examples must be non-negative, got {num_examples}")
    if num_examples >= len(examples):
        return list(examples)

    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(examples)), k=num_examples))
    return [examples[idx] for idx in indices]


def save_sample_manifest(
    examples: Sequence[QAExample],
    output_path: str | Path,
    dataset_name: str,
    seed: int,
) -> Path:
    """Persist a deterministic sample manifest (IDs + normalized examples) to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": dataset_name,
        "seed": seed,
        "num_examples": len(examples),
        "sample_ids": [ex.id for ex in examples],
        "examples": [ex.to_dict() for ex in examples],
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path


def load_sample_manifest(manifest_path: str | Path) -> tuple[dict[str, Any], list[QAExample]]:
    """Load a previously saved deterministic sample manifest."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    examples = [QAExample.from_dict(item) for item in payload.get("examples", [])]
    meta = {k: v for k, v in payload.items() if k != "examples"}
    return meta, examples


def _extract_wiki_context_docs(raw_context: Any, prefix: str) -> list[dict[str, str]]:
    """Extract real Wikipedia paragraphs from HotpotQA / 2WikiMultihopQA context fields.

    Handles both Hugging Face dict-of-lists (`{"title": [...], "sentences": [[...], ...]}`)
    and list-of-pairs (`[[title, [sent1, sent2, ...]], ...]`). Zero answer leakage.
    """
    docs: list[dict[str, str]] = []
    if isinstance(raw_context, dict):
        titles = raw_context.get("title", [])
        sentences_list = raw_context.get("sentences", [])
        for idx, (title, sents) in enumerate(zip(titles, sentences_list)):
            text = " ".join(str(s).strip() for s in sents if str(s).strip())
            if text:
                docs.append({"id": f"{prefix}_ctx_{idx}", "title": str(title).strip(), "text": text})
    elif isinstance(raw_context, list):
        for idx, item in enumerate(raw_context):
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                title = str(item[0]).strip()
                sents = item[1]
                text = (
                    " ".join(str(s).strip() for s in sents if str(s).strip())
                    if isinstance(sents, list)
                    else str(sents).strip()
                )
                if text:
                    docs.append({"id": f"{prefix}_ctx_{idx}", "title": title, "text": text})
    return docs


def build_corpus_from_examples(examples: Sequence[QAExample]) -> list[dict[str, str]]:
    """Build a deduplicated retrieval corpus of real Wikipedia paragraphs from QAExample metadata."""
    corpus: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ex in examples:
        for doc in ex.metadata.get("context_docs", []):
            title = str(doc.get("title", "")).strip()
            text = str(doc.get("text", "")).strip()
            key = (title.lower(), text[:120].lower())
            if text and key not in seen:
                seen.add(key)
                corpus.append({"id": f"wiki_{len(corpus)}", "title": title, "text": text})
    return corpus


def _normalize_hotpotqa(row: dict[str, Any], idx: int) -> QAExample:
    ex_id = str(row.get("id", f"hotpotqa_{idx}"))
    return QAExample(
        id=ex_id,
        dataset="hotpotqa",
        question=str(row["question"]).strip(),
        answers=[str(row["answer"]).strip()],
        metadata={
            "type": row.get("type"),
            "level": row.get("level"),
            "context_docs": _extract_wiki_context_docs(row.get("context"), prefix=ex_id),
        },
    )


def _normalize_2wikimultihopqa(row: dict[str, Any], idx: int) -> QAExample:
    ex_id = str(row.get("_id", row.get("id", f"2wiki_{idx}")))
    answer = row.get("answer") or row.get("answers")
    answers = [str(a).strip() for a in answer] if isinstance(answer, list) else [str(answer).strip()]
    return QAExample(
        id=ex_id,
        dataset="2wikimultihopqa",
        question=str(row["question"]).strip(),
        answers=answers,
        metadata={
            "type": row.get("type"),
            "context_docs": _extract_wiki_context_docs(row.get("context"), prefix=ex_id),
        },
    )


def _normalize_nq(row: dict[str, Any], idx: int) -> QAExample:
    raw_answers = row.get("answer") or row.get("answers") or []
    if isinstance(raw_answers, dict) and "text" in raw_answers:
        answers = [str(a).strip() for a in raw_answers["text"]]
    elif isinstance(raw_answers, list):
        answers = [str(a).strip() for a in raw_answers]
    else:
        answers = [str(raw_answers).strip()]
    return QAExample(
        id=str(row.get("id", f"nq_{idx}")),
        dataset="nq",
        question=str(row["question"]).strip(),
        answers=[a for a in answers if a],
        metadata={},
    )


def _normalize_strategyqa(row: dict[str, Any], idx: int) -> QAExample:
    raw_ans = row.get("answer")
    if isinstance(raw_ans, bool):
        ans_str = "yes" if raw_ans else "no"
    else:
        ans_str = str(raw_ans).strip().lower()
    return QAExample(
        id=str(row.get("qid", row.get("id", f"strategyqa_{idx}"))),
        dataset="strategyqa",
        question=str(row["question"]).strip(),
        answers=[ans_str],
        metadata={"facts": row.get("facts")},
    )


DATASET_HF_SPECS: dict[str, tuple[str, str | None, str]] = {
    # (hf_repo, config_name, default_split)
    "hotpotqa": ("hotpotqa/hotpot_qa", "distractor", "validation"),
    "2wikimultihopqa": ("framolfese/2WikiMultihopQA", None, "validation"),
    "nq": ("google-research-datasets/nq_open", None, "validation"),
    "strategyqa": ("ChilleD/StrategyQA", None, "test"),
}


def load_benchmark_dataset(
    dataset_name: str,
    split: str | None = None,
    cache_dir: str | Path | None = None,
    allow_local_download: bool = False,
) -> list[QAExample]:
    """Download and normalize a benchmark dataset via Hugging Face `datasets`.

    By default, refuses to download on a non-Colab local machine so datasets are
    fetched exclusively on Google Colab servers.
    """
    if not allow_local_download and not is_running_in_colab():
        raise RuntimeError(
            "Dataset download blocked outside Google Colab to protect local disk. "
            "Run notebooks/01_dataset_preparation.ipynb on the connected Colab runtime."
        )

    key = dataset_name.lower()
    if key not in DATASET_HF_SPECS:
        supported = ", ".join(sorted(DATASET_HF_SPECS.keys()))
        raise KeyError(f"Unsupported dataset '{dataset_name}'. Supported: {supported}")

    from datasets import load_dataset  # Imported lazily so local tests have zero HF dependency

    repo_id, config_name, default_split = DATASET_HF_SPECS[key]
    chosen_split = split or default_split

    ds = load_dataset(
        repo_id,
        config_name,
        split=chosen_split,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )

    normalizers = {
        "hotpotqa": _normalize_hotpotqa,
        "2wikimultihopqa": _normalize_2wikimultihopqa,
        "nq": _normalize_nq,
        "strategyqa": _normalize_strategyqa,
    }
    normalizer = normalizers[key]
    return [normalizer(dict(row), idx) for idx, row in enumerate(ds)]
