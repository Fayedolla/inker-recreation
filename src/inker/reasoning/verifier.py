"""INKER++ Improvement 5: Evidence Verification Module (E6).

Evaluates retrieved passages for:
1. Relevance to the query / reasoning state.
2. Support for current generated claims.
3. Inter-document conflicts (e.g., conflicting years or yes/no polarity).
4. Whether an additional retrieval step is justified.

All verification decisions are logged so empirical impact can be measured directly.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

from inker.controller.stopwords import is_stopword_token
from inker.retrieval.base import RetrievedDocument


@dataclass(frozen=True)
class EvidenceVerificationResult:
    """Structured verification report for a batch of retrieved documents."""

    is_relevant: bool
    supports_claim: bool
    has_conflict: bool
    needs_followup_retrieval: bool
    relevance_scores: list[float]
    accepted_docs: list[RetrievedDocument]
    conflict_pairs: list[tuple[str, str]] = field(default_factory=list)
    reason: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "is_relevant": self.is_relevant,
            "supports_claim": self.supports_claim,
            "has_conflict": self.has_conflict,
            "needs_followup_retrieval": self.needs_followup_retrieval,
            "relevance_scores": self.relevance_scores,
            "num_accepted_docs": len(self.accepted_docs),
            "conflict_pairs": self.conflict_pairs,
            "reason": self.reason,
        }


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 2 and not is_stopword_token(tok)
    }


def _extract_years(text: str) -> set[str]:
    return set(re.findall(r"\b(?:1[5-9]\d{2}|20[0-2]\d)\b", text))


class EvidenceVerifier:
    """Deterministic, auditable evidence verifier measuring relevance, support, and conflict.

    Supports both fast lexical overlap (default, zero-download) and neural cross-encoder
    scoring (via ``cross_encoder_score_fn``) for higher-precision relevance verification.
    """

    def __init__(
        self,
        min_relevance_overlap: float = 0.12,
        min_claim_support_overlap: float = 0.15,
        check_conflicts: bool = True,
        trigger_followup_on_conflict: bool = True,
        cross_encoder_score_fn: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
        min_cross_encoder_score: float = 0.0,
    ) -> None:
        self.min_relevance_overlap = min_relevance_overlap
        self.min_claim_support_overlap = min_claim_support_overlap
        self.check_conflicts = check_conflicts
        self.trigger_followup_on_conflict = trigger_followup_on_conflict
        self.cross_encoder_score_fn = cross_encoder_score_fn
        self.min_cross_encoder_score = float(min_cross_encoder_score)

    def verify(
        self,
        query: str,
        partial_claim: str,
        documents: Sequence[RetrievedDocument],
    ) -> EvidenceVerificationResult:
        if not documents:
            return EvidenceVerificationResult(
                is_relevant=False,
                supports_claim=False,
                has_conflict=False,
                needs_followup_retrieval=True,
                relevance_scores=[],
                accepted_docs=[],
                reason="no_documents_retrieved",
            )

        q_tokens = _content_tokens(query)
        claim_tokens = _content_tokens(partial_claim)

        relevance_scores: list[float] = []
        accepted: list[RetrievedDocument] = []
        support_scores: list[float] = []

        if self.cross_encoder_score_fn is not None:
            passages = [doc.to_prompt_string() for doc in documents]
            ce_scores = [float(s) for s in self.cross_encoder_score_fn(query, passages)]
            for doc, ce_score in zip(documents, ce_scores):
                relevance_scores.append(round(ce_score, 4))
                if ce_score >= self.min_cross_encoder_score:
                    accepted.append(doc)
                if claim_tokens:
                    doc_tokens = _content_tokens(f"{doc.title} {doc.text}")
                    sup = len(claim_tokens & doc_tokens) / max(len(claim_tokens), 1)
                    support_scores.append(float(sup))
        else:
            for doc in documents:
                doc_tokens = _content_tokens(f"{doc.title} {doc.text}")
                rel = (len(q_tokens & doc_tokens) / max(len(q_tokens), 1)) if q_tokens else 0.0
                relevance_scores.append(round(float(rel), 4))
                if rel >= self.min_relevance_overlap:
                    accepted.append(doc)

                if claim_tokens:
                    sup = len(claim_tokens & doc_tokens) / max(len(claim_tokens), 1)
                    support_scores.append(float(sup))

        is_relevant = len(accepted) > 0
        # Keep top retrieved doc as fallback if none crossed threshold, while still flagging low relevance
        kept_docs = accepted if accepted else [documents[0]]
        supports_claim = bool(
            not claim_tokens or (support_scores and max(support_scores) >= self.min_claim_support_overlap)
        )

        # Inter-document conflict detection: shared entity/subject terms with disjoint years or polarity
        conflict_pairs: list[tuple[str, str]] = []
        if self.check_conflicts and len(kept_docs) >= 2:
            for i in range(len(kept_docs)):
                for j in range(i + 1, len(kept_docs)):
                    d1, d2 = kept_docs[i], kept_docs[j]
                    t1, t2 = _content_tokens(d1.text), _content_tokens(d2.text)
                    shared_subject = len(t1 & t2) >= 2
                    if not shared_subject:
                        continue
                    years1, years2 = _extract_years(d1.text), _extract_years(d2.text)
                    if years1 and years2 and years1.isdisjoint(years2):
                        conflict_pairs.append((d1.doc_id, d2.doc_id))
                        continue
                    neg1 = bool(re.search(r"\b(not|never|no|false|did not|was not)\b", d1.text.lower()))
                    neg2 = bool(re.search(r"\b(not|never|no|false|did not|was not)\b", d2.text.lower()))
                    if neg1 != neg2 and len(t1 & t2) >= 4:
                        conflict_pairs.append((d1.doc_id, d2.doc_id))

        has_conflict = len(conflict_pairs) > 0
        needs_followup = (not is_relevant) or (has_conflict and self.trigger_followup_on_conflict)

        reasons: list[str] = []
        if not is_relevant:
            reasons.append("low_relevance")
        if not supports_claim:
            reasons.append("weak_claim_support")
        if has_conflict:
            reasons.append("inter_document_conflict")
        if not reasons:
            reasons.append("verified_ok")

        return EvidenceVerificationResult(
            is_relevant=is_relevant,
            supports_claim=supports_claim,
            has_conflict=has_conflict,
            needs_followup_retrieval=needs_followup,
            relevance_scores=relevance_scores,
            accepted_docs=kept_docs,
            conflict_pairs=conflict_pairs,
            reason=",".join(reasons),
        )
