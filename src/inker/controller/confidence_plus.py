"""INKER++ Improvement 1: Multi-Signal Calibrated Confidence Estimation (E2+).

Proposed research formulation (NOT part of the original INKER paper):
    C_i = alpha * C_hidden + beta * C_prob + gamma * C_consistency

All signals are normalized/calibrated to [0, 1] before weighted combination.
If optional self-consistency is disabled, weights (alpha, beta) are renormalized
so the effective weights always sum to 1.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from inker.controller.confidence import PCAConfidenceDetector


@dataclass(frozen=True)
class MultiSignalConfidence:
    """Breakdown of calibrated confidence signals for token i."""

    combined: float
    c_hidden: float
    c_prob: float
    c_consistency: float | None
    raw_hidden: float


class MultiSignalConfidenceEstimator:
    """Combines original hidden-state PCA confidence with token probability and optional consistency."""

    def __init__(
        self,
        pca_detector: PCAConfidenceDetector,
        alpha_hidden: float = 0.5,
        beta_prob: float = 0.35,
        gamma_consistency: float = 0.15,
        use_self_consistency: bool = False,
        prob_temperature: float = 1.0,
        prob_calibration: str = "sequence",
    ) -> None:
        if alpha_hidden < 0 or beta_prob < 0 or gamma_consistency < 0:
            raise ValueError("Confidence weights must be non-negative.")
        if (alpha_hidden + beta_prob + (gamma_consistency if use_self_consistency else 0.0)) <= 0:
            raise ValueError("At least one active confidence weight must be positive.")

        if prob_calibration not in {"sequence", "temperature"}:
            raise ValueError(f"Unsupported prob_calibration mode: {prob_calibration}")

        self.pca_detector = pca_detector
        self.alpha_hidden = float(alpha_hidden)
        self.beta_prob = float(beta_prob)
        self.gamma_consistency = float(gamma_consistency)
        self.use_self_consistency = use_self_consistency
        self.prob_temperature = max(1e-6, float(prob_temperature))
        self.prob_calibration = prob_calibration

    def _calibrate_prob(
        self,
        log_prob: float,
        log_prob_history: list[float] | None = None,
    ) -> float:
        """Convert token log-probability into calibrated [0, 1] confidence.

        Modes:
        - `temperature`: temperature-scaled probability `exp(log_prob / prob_temperature)`,
          preventing confident tokens (e.g., 95% prob) from collapsing to 0.0 when all
          preceding tokens were 99% probable.
        - `sequence`: min-max normalizes log_prob across the generated sequence.
        """
        lp = float(log_prob)
        if log_prob_history is not None:
            log_prob_history.append(lp)
            if self.prob_calibration == "sequence" and len(log_prob_history) >= 2:
                lo = min(log_prob_history)
                hi = max(log_prob_history)
                if hi > lo:
                    return float(max(0.0, min(1.0, (lp - lo) / (hi - lo))))

        scaled_lp = max(-50.0, min(0.0, lp / self.prob_temperature))
        return float(max(0.0, min(1.0, math.exp(scaled_lp))))

    def estimate(
        self,
        hidden_states_by_layer: Mapping[int, np.ndarray],
        raw_hidden_history: list[float],
        token_log_prob: float,
        consistency_score: float | None = None,
        log_prob_history: list[float] | None = None,
    ) -> MultiSignalConfidence:
        raw_hidden = self.pca_detector.raw_token_score(hidden_states_by_layer)
        raw_hidden_history.append(raw_hidden)
        c_hidden = self.pca_detector.scale_score(raw_hidden_history)
        c_prob = self._calibrate_prob(token_log_prob, log_prob_history=log_prob_history)

        if self.use_self_consistency and consistency_score is not None:
            c_cons = float(max(0.0, min(1.0, consistency_score)))
            w_sum = self.alpha_hidden + self.beta_prob + self.gamma_consistency
            combined = (
                self.alpha_hidden * c_hidden
                + self.beta_prob * c_prob
                + self.gamma_consistency * c_cons
            ) / w_sum
        else:
            c_cons = None
            w_sum = self.alpha_hidden + self.beta_prob
            combined = (self.alpha_hidden * c_hidden + self.beta_prob * c_prob) / w_sum

        return MultiSignalConfidence(
            combined=float(max(0.0, min(1.0, combined))),
            c_hidden=float(c_hidden),
            c_prob=float(c_prob),
            c_consistency=c_cons,
            raw_hidden=float(raw_hidden),
        )
