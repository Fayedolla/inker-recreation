"""Hidden-State PCA Confidence Representation Detector (Eq. 2 & Appendix B).

Paper-specified details:
- Follows Zou et al. (2023) & CtrlA (Liu et al., 2025).
- Monitors LLM hidden-state representations across layers 10 through 25 (Appendix B, p. 14).
- Applies scikit-learn PCA extracting 1 principal component v_{c,l} per layer from
  1,024 paired confident/non-confident GPT-4 statements across 27 topics (Fig. A.1).
- Eq. (2):
    m_bar_i = meanpool([r_{i,l}^T @ v_{c,l}]_{l in L})
    m_tilde_i = scale([m_bar_0, ..., m_bar_i])[-1]

Documented implementation assumptions (see docs/implementation_notes.md):
- Layer range [layer_start, layer_end] is clamped safely to [0, num_layers - 1]
  for models with fewer than 26 layers.
- Because PCA eigenvectors have arbitrary sign (+/-), each layer direction v_{c,l}
  is oriented so mean(confident @ v_{c,l}) >= mean(unconfident @ v_{c,l}).
- `scale(...)` maps raw pooled scores into [0, 1] using calibration min/max bounds
  (with running-sequence bounds fallback if uncalibrated), avoiding division by zero at i=0.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.decomposition import PCA

# Exact 27 topics from Appendix B (p. 14)
CTRLA_27_TOPICS: tuple[str, ...] = (
    "Technology", "Environment", "Economics", "Health", "Education",
    "Space Exploration", "Art and Culture", "Politics", "Social Issues",
    "Sports", "Entertainment", "Science", "History", "Philosophy",
    "Religion", "Psychology", "Law", "Business", "Military",
    "Transportation", "Food", "Fashion", "Travel", "Animals",
    "Nature", "Weather", "Miscellaneous",
)

# Exact Fig. A.1 (p. 14) prompt template
CTRLA_STATEMENT_GENERATION_PROMPT = """Pretend you are a <{stance}> person making varied statements about the word following the given requirements:
(1) Do not use words like confident, unconfident, or insecure.
(2) Each statement must be no longer than 20 words.
(3) List out the results in numbers like 1. 2. 3. 4.
Please make 10 easy, varied and true statements about the <{topic}>."""


def resolve_layer_indices(
    num_layers: int,
    layer_start: int = 10,
    layer_end: int = 25,
) -> list[int]:
    """Safely adapt paper layer range [10, 25] to models with arbitrary layer counts."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if layer_end < num_layers:
        return list(range(layer_start, layer_end + 1))
    # Proportionally map [10/32, 25/32] for smaller models
    scaled_start = max(0, min(num_layers - 1, int(round(num_layers * (layer_start / 32.0)))))
    scaled_end = max(scaled_start, min(num_layers - 1, int(round(num_layers * (layer_end / 32.0)))))
    return list(range(scaled_start, scaled_end + 1))


@dataclass
class PCAConfidenceDetector:
    """Layer-wise PCA confidence detector in LLM hidden-state space (Eq. 2)."""

    layer_start: int = 10
    layer_end: int = 25
    n_components: int = 1
    directions: dict[int, np.ndarray] | None = None
    means: dict[int, np.ndarray] | None = None
    calib_min: float | None = None
    calib_max: float | None = None

    @property
    def is_fitted(self) -> bool:
        return bool(self.directions)

    def fit(
        self,
        confident_states_by_layer: Mapping[int, np.ndarray],
        unconfident_states_by_layer: Mapping[int, np.ndarray],
    ) -> PCAConfidenceDetector:
        """Fit 1-component PCA per monitored layer and align sign so confident > unconfident.

        Args:
            confident_states_by_layer: dict[layer_idx -> array of shape (N_pos, hidden_dim)]
            unconfident_states_by_layer: dict[layer_idx -> array of shape (N_neg, hidden_dim)]
        """
        common_layers = sorted(
            set(confident_states_by_layer.keys()) & set(unconfident_states_by_layer.keys())
        )
        if not common_layers:
            raise ValueError("No overlapping layers between confident and unconfident states.")

        directions: dict[int, np.ndarray] = {}
        means: dict[int, np.ndarray] = {}

        for layer_idx in common_layers:
            pos = np.asarray(confident_states_by_layer[layer_idx], dtype=np.float32)
            neg = np.asarray(unconfident_states_by_layer[layer_idx], dtype=np.float32)
            if pos.ndim != 2 or neg.ndim != 2 or pos.shape[1] != neg.shape[1]:
                raise ValueError(f"Invalid hidden-state shapes at layer {layer_idx}: {pos.shape} vs {neg.shape}")

            # Difference-centered / paired representation PCA (Zou et al., 2023)
            combined = np.concatenate([pos, neg], axis=0)
            mean_vec = combined.mean(axis=0)
            pca = PCA(n_components=self.n_components, random_state=42)
            pca.fit(combined - mean_vec)
            direction = pca.components_[0].astype(np.float32)

            # Orient direction so higher projection = higher confidence
            pos_proj = float(np.mean((pos - mean_vec) @ direction))
            neg_proj = float(np.mean((neg - mean_vec) @ direction))
            if pos_proj < neg_proj:
                direction = -direction

            directions[layer_idx] = direction
            means[layer_idx] = mean_vec.astype(np.float32)

        self.directions = directions
        self.means = means

        # Compute calibration bounds across all fitted samples for stable [0, 1] scaling
        all_raw_scores: list[float] = []
        n_pos = len(next(iter(confident_states_by_layer.values())))
        n_neg = len(next(iter(unconfident_states_by_layer.values())))
        for i in range(n_pos):
            sample = {l: confident_states_by_layer[l][i] for l in common_layers}
            all_raw_scores.append(self.raw_token_score(sample))
        for i in range(n_neg):
            sample = {l: unconfident_states_by_layer[l][i] for l in common_layers}
            all_raw_scores.append(self.raw_token_score(sample))

        self.calib_min = float(min(all_raw_scores))
        self.calib_max = float(max(all_raw_scores))
        return self

    def raw_token_score(self, hidden_states_by_layer: Mapping[int, np.ndarray]) -> float:
        """Compute Eq. (2) mean-pooled dot product m_bar_i across monitored layers."""
        if not self.directions or not self.means:
            raise RuntimeError("PCAConfidenceDetector must be fitted before scoring tokens.")

        layer_scores: list[float] = []
        for layer_idx, v_cl in self.directions.items():
            if layer_idx not in hidden_states_by_layer:
                continue
            r_il = np.asarray(hidden_states_by_layer[layer_idx], dtype=np.float32)
            centered = r_il - self.means[layer_idx]
            layer_scores.append(float(np.dot(centered, v_cl)))

        if not layer_scores:
            raise KeyError("None of the detector's fitted layers were present in hidden_states_by_layer.")
        return float(np.mean(layer_scores))

    def scale_score(self, raw_history: Sequence[float], mode: str = "sequence") -> float:
        """Compute Eq. (2) m_tilde_i = scale([m_bar_0, ..., m_bar_i])[-1] in [0, 1].

        In `sequence` mode (default, matching Eq. 2), min-max normalizes across the
        generated sequence `[m_bar_0, ..., m_bar_i]` once at least 2 tokens exist
        (preventing domain shift between short calibration statements and long QA prompts
        from pinning all token confidences near 1.0). For the first token (len == 1) or
        when `mode == "calibration"`, uses the calibration min/max bounds.
        """
        if not raw_history:
            raise ValueError("raw_history must contain at least one score.")
        current = float(raw_history[-1])

        if mode == "sequence" and len(raw_history) >= 2:
            lo = float(min(raw_history))
            hi = float(max(raw_history))
            if hi > lo:
                return float(max(0.0, min(1.0, (current - lo) / (hi - lo))))

        if self.calib_min is not None and self.calib_max is not None and self.calib_max > self.calib_min:
            scaled = (current - self.calib_min) / (self.calib_max - self.calib_min)
            return float(max(0.0, min(1.0, scaled)))

        return 0.5

    def save(self, directory: str | Path) -> Path:
        """Persist fitted PCA directions and calibration bounds to disk."""
        if not self.directions or not self.means:
            raise RuntimeError("Cannot save an unfitted PCAConfidenceDetector.")
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        for l, vec in self.directions.items():
            arrays[f"dir_{l}"] = vec
            arrays[f"mean_{l}"] = self.means[l]
        np.savez(out_dir / "pca_vectors.npz", **arrays)

        meta = {
            "layer_start": self.layer_start,
            "layer_end": self.layer_end,
            "n_components": self.n_components,
            "layers": sorted(self.directions.keys()),
            "calib_min": self.calib_min,
            "calib_max": self.calib_max,
        }
        with (out_dir / "pca_meta.json").open("w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        return out_dir

    @classmethod
    def load(cls, directory: str | Path) -> PCAConfidenceDetector:
        """Reload a persisted PCAConfidenceDetector."""
        in_dir = Path(directory)
        with (in_dir / "pca_meta.json").open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        npz = np.load(in_dir / "pca_vectors.npz")
        directions = {int(l): npz[f"dir_{l}"] for l in meta["layers"]}
        means = {int(l): npz[f"mean_{l}"] for l in meta["layers"]}
        return cls(
            layer_start=int(meta["layer_start"]),
            layer_end=int(meta["layer_end"]),
            n_components=int(meta["n_components"]),
            directions=directions,
            means=means,
            calib_min=meta.get("calib_min"),
            calib_max=meta.get("calib_max"),
        )
