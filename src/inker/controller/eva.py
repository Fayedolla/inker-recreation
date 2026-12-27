"""Query Complexity Evaluator (Eva) for IE-KRT (Sec. 3.2 & Table B.3).

Paper-specified details:
- Uses a fine-tuned `t5-large` backbone (following Adaptive-RAG, Jeong et al., 2024).
- Hyperparameters (Table B.3): lr=3e-5, max_seq_length=384, doc_stride=128,
  train_batch_size=32, eval_batch_size=100, AdamW (weight_decay=0.01), 15 epochs.
- Produces a static complexity score E in [0, 1] before generation begins.

Missing artifact note:
- The paper's fine-tuned Eva weights and training set are not publicly released
  ("Data will be made available on request", p. 13).
- We provide both the modular `T5EvaComplexityEvaluator` (for loading/training a
  real T5-large classifier on Colab) and an explicitly labeled
  `HeuristicComplexityEvaluator` surrogate for CPU unit tests / smoke tests when
  no trained checkpoint is present.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from inker.env import is_running_in_colab


@dataclass(frozen=True)
class EvaTrainingConfig:
    """Paper-specified Eva training hyperparameters (Table B.3, p. 14)."""

    backbone: str = "google-t5/t5-large"
    learning_rate: float = 3e-5
    max_seq_length: int = 384
    doc_stride: int = 128
    train_batch_size: int = 32
    eval_batch_size: int = 100
    weight_decay: float = 0.01
    num_epochs: int = 15


class BaseComplexityEvaluator(ABC):
    """Abstract interface for estimating static query complexity E in [0, 1]."""

    @property
    @abstractmethod
    def is_trained_paper_eva(self) -> bool:
        """Whether this evaluator uses a trained T5-large Eva checkpoint."""

    @abstractmethod
    def estimate_complexity(self, query: str) -> float:
        """Return static complexity score E in [0.0, 1.0] for the input query."""


class T5EvaComplexityEvaluator(BaseComplexityEvaluator):
    """Modular T5-large Eva evaluator (Colab-guarded for model loading/inference).

    Maps 3-class Adaptive-RAG complexity probabilities (A: no retrieval,
    B: single-step, C: multi-step) to a continuous score E in [0, 1] via:
        E = 0.0 * P(A) + 0.5 * P(B) + 1.0 * P(C)
    (Implementation assumption documented in docs/implementation_notes.md.)
    """

    def __init__(
        self,
        model_name_or_path: str = "google-t5/t5-large",
        max_seq_length: int = 384,
        device: str | None = None,
        allow_local_load: bool = False,
    ) -> None:
        if not allow_local_load and not is_running_in_colab():
            raise RuntimeError(
                "Refusing to download/load T5-large Eva outside Google Colab. "
                "Run on Colab or use HeuristicComplexityEvaluator for local CPU tests."
            )
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name_or_path = model_name_or_path
        self.max_seq_length = max_seq_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()
        self._has_custom_checkpoint = model_name_or_path != "google-t5/t5-large"

    @property
    def is_trained_paper_eva(self) -> bool:
        return self._has_custom_checkpoint

    def estimate_complexity(self, query: str) -> float:
        import torch

        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_length,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().tolist()

        if len(probs) == 1:
            return float(max(0.0, min(1.0, probs[0])))
        weights = [i / (len(probs) - 1) for i in range(len(probs))]
        score = sum(p * w for p, w in zip(probs, weights))
        return float(max(0.0, min(1.0, score)))


class HeuristicComplexityEvaluator(BaseComplexityEvaluator):
    """Explicitly labeled surrogate complexity estimator for smoke tests / missing Eva weights.

    NEVER report results using this surrogate as a faithful reproduction of trained Eva.
    """

    _MULTIHOP_CUES = re.compile(
        r"\b(both|same|compare|first|earlier|later|alongside|where|which|who|whose|whose|subsidiary|originally|director of|born first)\b",
        flags=re.IGNORECASE,
    )

    def __init__(self, base_score: float = 0.45) -> None:
        self.base_score = base_score

    @property
    def is_trained_paper_eva(self) -> bool:
        return False

    def estimate_complexity(self, query: str) -> float:
        tokens = query.split()
        length_term = min(len(tokens) / 30.0, 1.0) * 0.35
        cue_matches = len(self._MULTIHOP_CUES.findall(query))
        cue_term = min(cue_matches * 0.12, 0.36)
        clause_term = 0.10 if ("," in query or " and " in query.lower()) else 0.0
        score = self.base_score * 0.5 + length_term + cue_term + clause_term
        return float(max(0.05, min(0.95, score)))
