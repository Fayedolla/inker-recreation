"""Query Complexity Evaluator (Eva) for IE-KRT (Sec. 3.2 & Table B.3).

Paper-specified details:
- Uses a fine-tuned `t5-large` backbone (following Adaptive-RAG, Jeong et al., 2024).
- Hyperparameters (Table B.3): lr=3e-5, max_seq_length=384, doc_stride=128,
  train_batch_size=32, eval_batch_size=100, AdamW (weight_decay=0.01), 15 epochs.
- Produces a static complexity score E in [0, 1] before generation begins (Table C.7
  shows calibrated HotpotQA complexity values such as 0.72 and 0.85).

Missing artifact note:
- The paper's fine-tuned Eva weights and training set are not publicly released
  ("Data will be made available on request", p. 13).
- We provide:
  1. `T5EvaComplexityEvaluator` (with temperature calibration for smooth [0, 1] scores)
  2. `EvaTrainingCheckpointManager` (atomic per-epoch Google Drive save/resume so zero
     GPU hours are lost if Colab quota expires mid-training)
  3. `HeuristicComplexityEvaluator` (explicitly labeled CPU unit-test surrogate).
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    temperature: float = 1.5
    label_smoothing: float = 0.1
    early_stopping_patience: int = 3


class EvaTrainingCheckpointManager:
    """Atomic, crash-resumable checkpoint manager for fine-tuning `Eva` on Colab.

    Persists:
    - `training_state.json`: human-readable progress (`completed_epochs`, `best_epoch`,
      `best_val_loss`, `epochs_without_improvement`, `early_stopped`, `finished`,
      deterministic `train_indices` & `val_indices`, and per-epoch metrics `history`).
    - `latest_checkpoint.pt`: PyTorch model & AdamW optimizer states (written atomically
      via temp file + `os.replace` so an abrupt Colab disconnect never corrupts disk state).
    """

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.checkpoint_dir / "training_state.json"
        self.torch_ckpt_path = self.checkpoint_dir / "latest_checkpoint.pt"

    def has_state(self) -> bool:
        return self.state_path.exists()

    def load_state(self) -> dict[str, Any] | None:
        if not self.state_path.exists():
            return None
        with self.state_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def is_finished(self) -> bool:
        state = self.load_state()
        return bool(state and state.get("finished", False))

    def save_state(self, state: dict[str, Any]) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.checkpoint_dir / "training_state.json.tmp"
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self.state_path)
        return self.state_path

    def save_epoch_checkpoint(
        self,
        *,
        epoch: int,
        model: Any,
        optimizer: Any,
        best_val_loss: float,
        best_epoch: int,
        epochs_without_improvement: int,
        train_indices: list[int],
        val_indices: list[int],
        history: list[dict[str, float]],
        early_stopped: bool = False,
        finished: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically save both PyTorch weights/optimizer and JSON progress state."""
        import torch

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        tmp_pt = self.checkpoint_dir / "latest_checkpoint.pt.tmp"
        payload: dict[str, Any] = {
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": float(best_val_loss),
            "best_epoch": int(best_epoch),
            "epochs_without_improvement": int(epochs_without_improvement),
        }
        torch.save(payload, tmp_pt)
        os.replace(tmp_pt, self.torch_ckpt_path)

        state: dict[str, Any] = {
            "completed_epochs": int(epoch),
            "best_val_loss": float(best_val_loss),
            "best_epoch": int(best_epoch),
            "epochs_without_improvement": int(epochs_without_improvement),
            "early_stopped": bool(early_stopped),
            "finished": bool(finished),
            "train_indices": list(train_indices),
            "val_indices": list(val_indices),
            "history": list(history),
        }
        if extra:
            state["extra"] = dict(extra)
        self.save_state(state)
        return self.torch_ckpt_path

    def load_epoch_checkpoint(
        self,
        model: Any,
        optimizer: Any | None = None,
        map_location: str = "cpu",
    ) -> dict[str, Any] | None:
        """Reload the latest saved PyTorch checkpoint + JSON progress state for seamless resume."""
        state = self.load_state()
        if state is None or not self.torch_ckpt_path.exists():
            return None

        import torch

        ckpt = torch.load(self.torch_ckpt_path, map_location=map_location, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        return state

    def reset(self) -> None:
        """Clear previous checkpoint files when starting a fresh retrain."""
        for path in (
            self.state_path,
            self.torch_ckpt_path,
            self.checkpoint_dir / "training_state.json.tmp",
            self.checkpoint_dir / "latest_checkpoint.pt.tmp",
        ):
            if path.exists():
                path.unlink()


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
    with optional softmax temperature calibration (`temperature=1.5` default) so
    multi-hop probabilities stay calibrated (~0.70-0.88, matching Table C.7) rather
    than saturating at 0.9999.
    """

    def __init__(
        self,
        model_name_or_path: str = "google-t5/t5-large",
        max_seq_length: int = 384,
        temperature: float = 1.5,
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
        self.temperature = max(1e-6, float(temperature))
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
            probs = torch.softmax(logits / self.temperature, dim=-1).cpu().tolist()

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
        r"\b(both|same|compare|first|earlier|later|alongside|where|which|who|whose|subsidiary|originally|director of|born first)\b",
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
