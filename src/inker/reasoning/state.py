"""INKER++ Improvement 4: Multi-Hop Reasoning State Tracking (E5+).

Tracks across retrieval rounds:
- Original question
- Partial generated answer
- Facts already established
- Required but missing information
- Retrieved evidence
- Unresolved subquestions

Uses this structured state to enrich subsequent retrieval queries without losing
the original question context.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from inker.controller.stopwords import is_stopword_token


@dataclass
class MultiHopReasoningState:
    """Structured reasoning state maintained across dynamic retrieval steps."""

    original_question: str
    partial_answer: str = ""
    established_facts: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    retrieved_evidence: list[str] = field(default_factory=list)
    unresolved_subquestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_content_terms(text: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 2 and not is_stopword_token(t)}


class ReasoningStateTracker:
    """Maintains and updates `MultiHopReasoningState` and formulates state-aware queries."""

    def __init__(
        self,
        preserve_original_question: bool = True,
        max_facts: int = 8,
    ) -> None:
        self.preserve_original_question = preserve_original_question
        self.max_facts = max_facts

    def initialize(self, original_question: str) -> MultiHopReasoningState:
        subquestions = self._decompose_subquestions(original_question)
        return MultiHopReasoningState(
            original_question=original_question,
            unresolved_subquestions=subquestions,
        )

    def _decompose_subquestions(self, question: str) -> list[str]:
        """Lightweight heuristic decomposition for multi-hop/comparison questions."""
        q_clean = question.strip()
        parts = re.split(r"\b(?:and|alongside|while|before|after)\b", q_clean, flags=re.IGNORECASE)
        subqs = [p.strip(" ?.,") for p in parts if len(p.strip()) >= 10]
        return subqs if len(subqs) > 1 else [q_clean]

    def update_from_generation(
        self,
        state: MultiHopReasoningState,
        partial_answer: str,
        external_info: str = "",
    ) -> MultiHopReasoningState:
        """Update partial answer, established facts, and missing information."""
        state.partial_answer = partial_answer.strip()

        # Extract completed declarative sentences as established facts
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", state.partial_answer) if s.strip()]
        for sent in sentences:
            if sent not in state.established_facts and not sent.lower().startswith("so the answer"):
                state.established_facts.append(sent)
        state.established_facts = state.established_facts[-self.max_facts :]

        # Track missing information from IE-KQF external analysis or uncovered question terms
        if external_info:
            lines = [ln.strip() for ln in external_info.splitlines() if ln.strip()]
            need_line = lines[-1] if lines else external_info.strip()
            if need_line and need_line not in state.missing_information:
                state.missing_information.append(need_line)

        covered_terms = _extract_content_terms(
            " ".join(state.established_facts + state.retrieved_evidence)
        )
        question_terms = _extract_content_terms(state.original_question)
        uncovered = sorted(question_terms - covered_terms)
        if uncovered:
            gap_summary = "Missing terms: " + " ".join(uncovered[:6])
            state.missing_information = [
                m for m in state.missing_information if not m.startswith("Missing terms:")
            ]
            state.missing_information.append(gap_summary)

        # Resolve subquestions whose key content terms are already covered
        still_unresolved: list[str] = []
        for subq in state.unresolved_subquestions:
            subq_terms = _extract_content_terms(subq)
            if not subq_terms:
                continue
            overlap = len(subq_terms & covered_terms) / len(subq_terms)
            if overlap < 0.7:
                still_unresolved.append(subq)
        state.unresolved_subquestions = still_unresolved
        return state

    def update_from_evidence(
        self,
        state: MultiHopReasoningState,
        docs: Sequence[str],
    ) -> MultiHopReasoningState:
        """Record newly accepted retrieved evidence without duplicates."""
        for doc in docs:
            cleaned = doc.strip()
            if cleaned and cleaned not in state.retrieved_evidence:
                state.retrieved_evidence.append(cleaned)
        return state

    def augment_query(self, state: MultiHopReasoningState, base_query: str) -> str:
        """Enrich IE-KQF's base query with unresolved subquestions and original question context."""
        components: list[str] = [base_query.strip()]

        if state.unresolved_subquestions:
            focus = state.unresolved_subquestions[0]
            if focus.lower() not in base_query.lower():
                components.append(focus)

        if self.preserve_original_question:
            q_terms = _extract_content_terms(state.original_question)
            base_terms = _extract_content_terms(" ".join(components))
            missing_q_terms = sorted(q_terms - base_terms)
            if missing_q_terms:
                components.append(" ".join(missing_q_terms[:6]))

        return ". ".join(c for c in components if c)
