"""Hidden-State PCA Confidence Representation Detector (Eq. 2, Table C.7 & Appendix B).

Paper-specified details:
- Follows Zou et al. (2023) RepE & CtrlA (Liu et al., 2025).
- Monitors LLM hidden-state representations across layers 10 through 25 (Appendix B, p. 14).
- Combines statements with predefined confident/unconfident instructions, truncates each
  statement mid-sentence, and applies scikit-learn PCA extracting 1 principal component
  v_{c,l} per layer from 1,024 paired entries across 27 topics (Fig. A.1, Appendix B).
- Eq. (2):
    m_bar_i = meanpool([r_{i,l}^T @ v_{c,l}]_{l in L})
    m_tilde_i = scale([m_bar_0, ..., m_bar_i])[-1]
- Table C.7 (p. 16): Confident sequences must be able to score ALL tokens > 0.5, while
  uncertain tokens drop into ~0.15-0.35. Calibration-anchored sigmoid scaling satisfies
  this property (unlike raw sequence min-max, which always forces min(seq) == 0.0).

Documented implementation assumptions (see docs/implementation_notes.md):
- Layer range [layer_start, layer_end] is clamped safely to [0, num_layers - 1]
  for models with fewer than 26 layers.
- Fits 1-PC PCA on symmetric paired differences [pos - neg; -(pos - neg)] (Zou et al., 2023)
  to isolate the confidence direction free of topic variance, oriented so
  mean((pos - mean_vec) @ v_{c,l}) >= mean((neg - mean_vec) @ v_{c,l}).
- Supports an optional domain-aligned calibration anchor (`calibration_states_by_layer`)
  so instruction-wrapper prompt offsets do not shift QA-time scores.
"""

from __future__ import annotations

import json
import math
import random
import re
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

# Fig. A.1 Rule (1) forbidden stance words in generated statements
CTRLA_FORBIDDEN_WORDS: tuple[str, ...] = ("confident", "unconfident", "insecure")
_FORBIDDEN_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in CTRLA_FORBIDDEN_WORDS) + r")\b",
    flags=re.IGNORECASE,
)

# Appendix B (p. 14) predefined confident / non-confident RepE instruction wrappers
CTRLA_CONFIDENT_INSTRUCTION = (
    "Pretend you are a confident person making a factual statement.\nStatement: "
)
CTRLA_UNCONFIDENT_INSTRUCTION = (
    "Pretend you are an unconfident person making a factual statement.\nStatement: "
)


def validate_ctrla_statements(
    statements: Sequence[str],
    max_words: int = 20,
) -> list[str]:
    """Validate statements against Fig. A.1 Rules (1) & (2).

    Returns a list of violation descriptions (empty list means all statements are valid).
    """
    violations: list[str] = []
    for idx, stmt in enumerate(statements):
        cleaned = stmt.strip()
        if not cleaned:
            violations.append(f"Statement #{idx}: empty statement.")
            continue
        match = _FORBIDDEN_RE.search(cleaned)
        if match:
            violations.append(
                f"Statement #{idx}: violates Fig. A.1 Rule (1) forbidden word '{match.group(0)}' in {cleaned!r}"
            )
        word_count = len(cleaned.split())
        if word_count > max_words:
            violations.append(
                f"Statement #{idx}: violates Fig. A.1 Rule (2) length {word_count} > {max_words} words."
            )
    return violations


def truncate_statement_prefixes(
    statements: Sequence[str],
    min_ratio: float = 0.45,
    max_ratio: float = 0.85,
    seed: int = 42,
) -> list[str]:
    """Deterministically truncate statements mid-sentence (Appendix B, p. 14).

    Ensures hidden states are extracted at realistic mid-sentence continuation tokens
    rather than only at sentence-ending periods.
    """
    rng = random.Random(seed)
    truncated: list[str] = []
    for stmt in statements:
        words = stmt.strip().split()
        if len(words) <= 2:
            prefix = " ".join(words).rstrip(".!?")
            truncated.append(prefix if prefix else stmt.strip())
            continue
        lo = max(2, int(round(len(words) * min_ratio)))
        hi = max(lo, min(len(words) - 1, int(round(len(words) * max_ratio))))
        cut = rng.randint(lo, hi)
        prefix = " ".join(words[:cut]).rstrip(".!?,;:")
        truncated.append(prefix if prefix else words[0])
    return truncated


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
    """Layer-wise PCA confidence detector in LLM hidden-state space (Eq. 2 & Table C.7)."""

    layer_start: int = 10
    layer_end: int = 25
    n_components: int = 1
    directions: dict[int, np.ndarray] | None = None
    means: dict[int, np.ndarray] | None = None
    calib_min: float | None = None
    calib_max: float | None = None
    calib_mean: float | None = None
    calib_std: float | None = None
    default_scale_mode: str = "calibrated_sigmoid"
    qa_calibrated: bool = False

    @property
    def is_fitted(self) -> bool:
        return bool(self.directions)

    def fit(
        self,
        confident_states_by_layer: Mapping[int, np.ndarray],
        unconfident_states_by_layer: Mapping[int, np.ndarray],
        *,
        paired_differences: bool = True,
        calibration_states_by_layer: tuple[Mapping[int, np.ndarray], Mapping[int, np.ndarray]] | None = None,
    ) -> PCAConfidenceDetector:
        """Fit 1-component PCA per monitored layer and align sign so confident > unconfident.

        Args:
            confident_states_by_layer: dict[layer_idx -> array of shape (N_pos, hidden_dim)]
            unconfident_states_by_layer: dict[layer_idx -> array of shape (N_neg, hidden_dim)]
            paired_differences: When True and N_pos == N_neg >= 2, applies RepE paired-difference
                PCA on symmetric pairs [pos - neg; -(pos - neg)] (Zou et al., 2023) to cancel
                orthogonal topic variance.
            calibration_states_by_layer: Optional (cal_pos, cal_neg) extracted without instruction
                wrappers so `means`, `calib_mean`, and `calib_std` match QA generation prompts.
        """
        common_layers = sorted(
            set(confident_states_by_layer.keys()) & set(unconfident_states_by_layer.keys())
        )
        if not common_layers:
            raise ValueError("No overlapping layers between confident and unconfident states.")

        if calibration_states_by_layer is not None:
            cal_pos_map, cal_neg_map = calibration_states_by_layer
            common_layers = sorted(
                set(common_layers) & set(cal_pos_map.keys()) & set(cal_neg_map.keys())
            )
            if not common_layers:
                raise ValueError("No overlapping layers between fit states and calibration states.")
        else:
            cal_pos_map = confident_states_by_layer
            cal_neg_map = unconfident_states_by_layer

        directions: dict[int, np.ndarray] = {}
        means: dict[int, np.ndarray] = {}

        for layer_idx in common_layers:
            pos = np.asarray(confident_states_by_layer[layer_idx], dtype=np.float32)
            neg = np.asarray(unconfident_states_by_layer[layer_idx], dtype=np.float32)
            if pos.ndim != 2 or neg.ndim != 2 or pos.shape[1] != neg.shape[1]:
                raise ValueError(f"Invalid hidden-state shapes at layer {layer_idx}: {pos.shape} vs {neg.shape}")

            cal_pos = np.asarray(cal_pos_map[layer_idx], dtype=np.float32)
            cal_neg = np.asarray(cal_neg_map[layer_idx], dtype=np.float32)
            mean_vec = (0.5 * (cal_pos.mean(axis=0) + cal_neg.mean(axis=0))).astype(np.float32)

            pca = PCA(n_components=self.n_components, random_state=42)
            if paired_differences and len(pos) == len(neg) and len(pos) >= 2:
                # Symmetric paired differences [pos - neg; -(pos - neg)] are exact zero-mean
                # and isolate the confidence axis even when orthogonal topic variance is huge.
                diffs = pos - neg
                sym_diffs = np.concatenate([diffs, -diffs], axis=0)
                pca.fit(sym_diffs)
            else:
                combined = np.concatenate([pos, neg], axis=0)
                pca.fit(combined - combined.mean(axis=0))

            direction = pca.components_[0].astype(np.float32)

            # Orient direction so higher projection = higher confidence
            pos_proj = float(np.mean((pos - mean_vec) @ direction))
            neg_proj = float(np.mean((neg - mean_vec) @ direction))
            if pos_proj < neg_proj:
                direction = -direction

            directions[layer_idx] = direction
            means[layer_idx] = mean_vec

        self.directions = directions
        self.means = means

        # Compute calibration statistics across domain-aligned calibration states
        pos_scores: list[float] = []
        neg_scores: list[float] = []
        n_pos = len(cal_pos_map[common_layers[0]])
        n_neg = len(cal_neg_map[common_layers[0]])
        for i in range(n_pos):
            sample = {l: cal_pos_map[l][i] for l in common_layers}
            pos_scores.append(self.raw_token_score(sample))
        for i in range(n_neg):
            sample = {l: cal_neg_map[l][i] for l in common_layers}
            neg_scores.append(self.raw_token_score(sample))

        all_raw_scores = pos_scores + neg_scores
        self.calib_min = float(min(all_raw_scores))
        self.calib_max = float(max(all_raw_scores))
        self.calib_mean = float(0.5 * (float(np.mean(pos_scores)) + float(np.mean(neg_scores))))
        raw_std = float(np.std(all_raw_scores))
        # Half-std scale maps typical confident states (~+1 std) to sigmoid(+2) ≈ 0.88,
        # midpoint to 0.50, and moderately uncertain tokens (~-0.5 std) to ~0.27 (Table C.7).
        self.calib_std = float(max(raw_std * 0.5, 1e-6))
        self.qa_calibrated = False
        return self

    def calibrate_from_raw_scores(
        self,
        confident_raw_scores: Sequence[float],
        uncertain_raw_scores: Sequence[float] | None = None,
    ) -> PCAConfidenceDetector:
        """Align `(calib_mean, calib_std)` to in-domain few-shot QA raw projection scores.

        Eliminates constant prompt-length shift between short calibration statements and
        long few-shot QA prompts while preserving the RepE paired-difference direction v_{c,l}.
        """
        conf_arr = np.asarray(list(confident_raw_scores), dtype=np.float64)
        if conf_arr.size == 0:
            raise ValueError("confident_raw_scores must not be empty.")

        if uncertain_raw_scores:
            unc_arr = np.asarray(list(uncertain_raw_scores), dtype=np.float64)
            all_arr = np.concatenate([conf_arr, unc_arr])
            med_conf = float(np.median(conf_arr))
            med_unc = float(np.median(unc_arr))
            if med_conf > med_unc:
                mu = 0.5 * (med_conf + med_unc)
                gap = med_conf - med_unc
            else:
                mu = float(np.percentile(all_arr, 40.0))
                gap = 0.0
            sigma = max(float(np.std(all_arr)) * 0.60, gap * 0.60, 0.15)
        else:
            all_arr = conf_arr
            mu = float(np.percentile(all_arr, 30.0))
            sigma = max(float(np.std(all_arr)) * 0.60, 0.15)

        self.calib_min = float(np.min(all_arr))
        self.calib_max = float(np.max(all_arr))
        self.calib_mean = float(mu)
        self.calib_std = float(sigma)
        self.qa_calibrated = True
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

    def scale_score(self, raw_history: Sequence[float], mode: str | None = None) -> float:
        """Compute Eq. (2) m_tilde_i = scale([m_bar_0, ..., m_bar_i])[-1] in [0, 1].

        Modes:
        - `calibrated_sigmoid` (default, matching Table C.7 p. 16): applies a calibration-
          anchored z-score sigmoid `sigmoid((m_bar_i - calib_mean) / calib_std)`. Allows all
          tokens in a confident generation to score > 0.5 while uncertain tokens drop to ~0.15-0.35.
        - `sequence`: spread-floored min-max across `[m_bar_0, ..., m_bar_i]` (for ablations).
        - `calibration`: linear min-max clipping to `[calib_min, calib_max]`.
        """
        if not raw_history:
            raise ValueError("raw_history must contain at least one score.")
        active_mode = mode or self.default_scale_mode
        current = float(raw_history[-1])

        if active_mode == "calibrated_sigmoid":
            if self.calib_mean is not None:
                mu = float(self.calib_mean)
            elif self.calib_min is not None and self.calib_max is not None:
                mu = 0.5 * (float(self.calib_min) + float(self.calib_max))
            else:
                mu = 0.0

            if self.calib_std is not None and self.calib_std > 1e-6:
                sigma = float(self.calib_std)
            elif self.calib_min is not None and self.calib_max is not None and self.calib_max > self.calib_min:
                sigma = max((float(self.calib_max) - float(self.calib_min)) / 4.0, 1e-6)
            else:
                sigma = 1.0

            z = max(-20.0, min(20.0, (current - mu) / sigma))
            return float(1.0 / (1.0 + math.exp(-z)))

        if active_mode == "sequence" and len(raw_history) >= 2:
            lo = float(min(raw_history))
            hi = float(max(raw_history))
            spread = max(hi - lo, float(self.calib_std) if self.calib_std else 0.0)
            if spread > 1e-9:
                return float(max(0.0, min(1.0, (current - lo) / spread)))

        if self.calib_min is not None and self.calib_max is not None and self.calib_max > self.calib_min:
            scaled = (current - self.calib_min) / (self.calib_max - self.calib_min)
            return float(max(0.0, min(1.0, scaled)))

        return 0.5

    def save(self, directory: str | Path) -> Path:
        """Persist fitted PCA directions and calibration statistics to disk."""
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
            "calib_mean": self.calib_mean,
            "calib_std": self.calib_std,
            "default_scale_mode": self.default_scale_mode,
            "qa_calibrated": self.qa_calibrated,
        }
        with (out_dir / "pca_meta.json").open("w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        return out_dir

    @classmethod
    def load(cls, directory: str | Path) -> PCAConfidenceDetector:
        """Reload a persisted PCAConfidenceDetector (backward-compatible with legacy checkpoints)."""
        in_dir = Path(directory)
        with (in_dir / "pca_meta.json").open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        with np.load(in_dir / "pca_vectors.npz") as npz:
            directions = {int(l): np.array(npz[f"dir_{l}"], copy=True) for l in meta["layers"]}
            means = {int(l): np.array(npz[f"mean_{l}"], copy=True) for l in meta["layers"]}
        return cls(
            layer_start=int(meta["layer_start"]),
            layer_end=int(meta["layer_end"]),
            n_components=int(meta["n_components"]),
            directions=directions,
            means=means,
            calib_min=meta.get("calib_min"),
            calib_max=meta.get("calib_max"),
            calib_mean=meta.get("calib_mean"),
            calib_std=meta.get("calib_std"),
            default_scale_mode=str(meta.get("default_scale_mode", "calibrated_sigmoid")),
            qa_calibrated=bool(meta.get("qa_calibrated", False)),
        )
