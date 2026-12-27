"""IE-KRT — Internal-External Knowledge based Retrieval Trigger (Eq. 1, p. 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from inker.controller.confidence import PCAConfidenceDetector
from inker.controller.eva import BaseComplexityEvaluator
from inker.controller.stopwords import semantic_contribution_indicator


@dataclass(frozen=True)
class TriggerDecision:
    """Detailed per-token IE-KRT decision record for logging and analysis."""

    triggered: bool
    activation_score: float
    complexity_score: float
    confidence_score: float
    raw_confidence_score: float
    semantic_indicator: float
    threshold: float
    token_text: str
    token_index: int


class IEKRTTrigger:
    """Faithful Original INKER Retrieval Trigger: K(t_i) = (E - m_tilde_i) * s_i > theta."""

    def __init__(
        self,
        complexity_evaluator: BaseComplexityEvaluator,
        confidence_detector: PCAConfidenceDetector,
        threshold: float = 0.5,
        use_stopword_filter: bool = True,
    ) -> None:
        self.complexity_evaluator = complexity_evaluator
        self.confidence_detector = confidence_detector
        self.threshold = float(threshold)
        self.use_stopword_filter = use_stopword_filter

    def compute_query_complexity(self, query: str) -> float:
        """Compute static query complexity E in [0, 1] before generation starts."""
        return self.complexity_evaluator.estimate_complexity(query)

    def evaluate_token(
        self,
        token_text: str,
        token_index: int,
        complexity_score: float,
        hidden_states_by_layer: Mapping[int, np.ndarray],
        raw_confidence_history: list[float],
    ) -> TriggerDecision:
        """Evaluate Eq. (1) for token t_i and append its raw confidence score to history."""
        raw_m = self.confidence_detector.raw_token_score(hidden_states_by_layer)
        raw_confidence_history.append(raw_m)
        m_tilde = self.confidence_detector.scale_score(raw_confidence_history)

        s_i = semantic_contribution_indicator(token_text) if self.use_stopword_filter else 1.0
        k_score = (complexity_score - m_tilde) * s_i
        triggered = bool(k_score > self.threshold)

        return TriggerDecision(
            triggered=triggered,
            activation_score=float(k_score),
            complexity_score=float(complexity_score),
            confidence_score=float(m_tilde),
            raw_confidence_score=float(raw_m),
            semantic_indicator=float(s_i),
            threshold=self.threshold,
            token_text=token_text,
            token_index=token_index,
        )
