"""INKER++ Improvement 2: Adaptive Retrieval Threshold Controller (E3+).

Compares:
- `fixed_original`: Paper default fixed threshold (e.g., 0.5)
- `fixed_tuned`: Tuned fixed threshold
- `adaptive`: Dynamic threshold conditioned on query complexity E, recent
  uncertainty, and cumulative retrieval cost penalty.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from inker.controller.confidence_plus import MultiSignalConfidence, MultiSignalConfidenceEstimator
from inker.controller.eva import BaseComplexityEvaluator
from inker.controller.stopwords import semantic_contribution_indicator
from inker.controller.trigger import TriggerDecision


@dataclass(frozen=True)
class AdaptiveThresholdState:
    """Snapshot of adaptive threshold computation at token i."""

    mode: str
    effective_threshold: float
    base_threshold: float
    complexity_adjustment: float
    uncertainty_adjustment: float
    cost_adjustment: float


class AdaptiveThresholdController:
    """Computes fixed or dynamic retrieval activation threshold theta_i."""

    def __init__(
        self,
        mode: str = "adaptive",
        base_threshold: float = 0.5,
        complexity_weight: float = 0.15,
        uncertainty_weight: float = 0.15,
        retrieval_cost_penalty: float = 0.08,
        min_threshold: float = 0.15,
        max_threshold: float = 0.85,
    ) -> None:
        if mode not in {"fixed_original", "fixed_tuned", "adaptive"}:
            raise ValueError(f"Unsupported threshold mode: {mode}")
        self.mode = mode
        self.base_threshold = float(base_threshold)
        self.complexity_weight = float(complexity_weight)
        self.uncertainty_weight = float(uncertainty_weight)
        self.retrieval_cost_penalty = float(retrieval_cost_penalty)
        self.min_threshold = float(min_threshold)
        self.max_threshold = float(max_threshold)

    def compute_threshold(
        self,
        complexity_score: float,
        recent_confidences: Sequence[float],
        retrievals_so_far: int,
    ) -> AdaptiveThresholdState:
        if self.mode in {"fixed_original", "fixed_tuned"}:
            return AdaptiveThresholdState(
                mode=self.mode,
                effective_threshold=self.base_threshold,
                base_threshold=self.base_threshold,
                complexity_adjustment=0.0,
                uncertainty_adjustment=0.0,
                cost_adjustment=0.0,
            )

        # Higher complexity (> 0.5) lowers threshold to encourage timely evidence gathering;
        # simple queries (< 0.5) raise threshold to suppress unnecessary retrievals.
        complexity_adj = -self.complexity_weight * (complexity_score - 0.5)

        # Sustained low recent confidence lowers threshold; high confidence raises it.
        if recent_confidences:
            window = recent_confidences[-5:]
            mean_recent_uncertainty = 1.0 - (sum(window) / len(window))
            uncertainty_adj = -self.uncertainty_weight * (mean_recent_uncertainty - 0.5)
        else:
            uncertainty_adj = 0.0

        # Cumulative retrieval cost penalty discourages excessive multi-step calls.
        cost_adj = self.retrieval_cost_penalty * max(0, retrievals_so_far)

        raw_theta = self.base_threshold + complexity_adj + uncertainty_adj + cost_adj
        clamped = float(max(self.min_threshold, min(self.max_threshold, raw_theta)))
        return AdaptiveThresholdState(
            mode=self.mode,
            effective_threshold=clamped,
            base_threshold=self.base_threshold,
            complexity_adjustment=float(complexity_adj),
            uncertainty_adjustment=float(uncertainty_adj),
            cost_adjustment=float(cost_adj),
        )


class INKERPlusTrigger:
    """Modular INKER++ trigger supporting E2 (multi-signal confidence) and E3+ (adaptive threshold)."""

    def __init__(
        self,
        complexity_evaluator: BaseComplexityEvaluator,
        confidence_estimator: MultiSignalConfidenceEstimator,
        threshold_controller: AdaptiveThresholdController,
        use_stopword_filter: bool = True,
    ) -> None:
        self.complexity_evaluator = complexity_evaluator
        self.confidence_estimator = confidence_estimator
        self.threshold_controller = threshold_controller
        self.use_stopword_filter = use_stopword_filter

    def compute_query_complexity(self, query: str) -> float:
        return self.complexity_evaluator.estimate_complexity(query)

    def evaluate_token(
        self,
        token_text: str,
        token_index: int,
        complexity_score: float,
        hidden_states_by_layer: Mapping[int, np.ndarray],
        raw_hidden_history: list[float],
        confidence_history: list[float],
        token_log_prob: float,
        retrievals_so_far: int = 0,
        consistency_score: float | None = None,
        log_prob_history: list[float] | None = None,
    ) -> tuple[TriggerDecision, MultiSignalConfidence, AdaptiveThresholdState]:
        conf = self.confidence_estimator.estimate(
            hidden_states_by_layer=hidden_states_by_layer,
            raw_hidden_history=raw_hidden_history,
            token_log_prob=token_log_prob,
            consistency_score=consistency_score,
            log_prob_history=log_prob_history,
        )
        confidence_history.append(conf.combined)

        thresh_state = self.threshold_controller.compute_threshold(
            complexity_score=complexity_score,
            recent_confidences=confidence_history,
            retrievals_so_far=retrievals_so_far,
        )

        s_i = semantic_contribution_indicator(token_text) if self.use_stopword_filter else 1.0
        k_score = (complexity_score - conf.combined) * s_i
        triggered = bool(k_score > thresh_state.effective_threshold)

        decision = TriggerDecision(
            triggered=triggered,
            activation_score=float(k_score),
            complexity_score=float(complexity_score),
            confidence_score=float(conf.combined),
            raw_confidence_score=float(conf.raw_hidden),
            semantic_indicator=float(s_i),
            threshold=thresh_state.effective_threshold,
            token_text=token_text,
            token_index=token_index,
        )
        return decision, conf, thresh_state
