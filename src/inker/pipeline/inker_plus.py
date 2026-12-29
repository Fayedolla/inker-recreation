"""INKER++ Pipeline (Experiments E2-E6 and Controlled Single-Component Ablations).

Strictly separated from Faithful Original INKER (src/inker/pipeline/original_inker.py).
Each of the 5 research improvements is independently configurable:
- E2: Improved multi-signal confidence (alpha*C_hidden + beta*C_prob + gamma*C_consistency)
- E3: + Adaptive retrieval threshold (complexity, uncertainty, retrieval cost)
- E4: + Hybrid retrieval (BM25 + Dense + RRF + optional reranker)
- E5: + Multi-hop reasoning state tracking
- E6: + Evidence verification (relevance, claim support, conflict detection, follow-up decision)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from inker.controller.adaptive_threshold import INKERPlusTrigger
from inker.data.prompts import (
    format_external_knowledge_prompt,
    format_initial_qa_prompt,
    format_inker_plus_grounded_prompt,
)
from inker.evaluation.metrics import extract_final_answer
from inker.formulation.ie_kqf import IEKQFQueryFormulator
from inker.models.llm import BaseLLMBackend
from inker.pipeline.standard_rag import PipelineResult
from inker.reasoning.state import ReasoningStateTracker
from inker.reasoning.verifier import EvidenceVerifier
from inker.retrieval.base import BaseRetriever

_ANSWER_COMPLETE_RE = re.compile(r"so the answer is\s+.+?(?:\.|\n)", flags=re.IGNORECASE)


@dataclass(frozen=True)
class INKERPlusPipelineOptions:
    """Feature toggles for controlled E2-E6 comparisons and ablations."""

    top_k: int = 3
    max_generation_tokens: int = 256
    max_retrieval_calls: int = 5
    use_reasoning_state: bool = True
    use_evidence_verification: bool = True
    include_trigger_token_in_p: bool = False


class INKERPlusPipeline:
    """Modular INKER++ dynamic continual generation pipeline."""

    def __init__(
        self,
        llm: BaseLLMBackend,
        trigger: INKERPlusTrigger,
        formulator: IEKQFQueryFormulator,
        retriever: BaseRetriever,
        options: INKERPlusPipelineOptions | None = None,
        state_tracker: ReasoningStateTracker | None = None,
        evidence_verifier: EvidenceVerifier | None = None,
    ) -> None:
        self.llm = llm
        self.trigger = trigger
        self.formulator = formulator
        self.retriever = retriever
        self.options = options or INKERPlusPipelineOptions()
        self.state_tracker = state_tracker or ReasoningStateTracker()
        self.evidence_verifier = evidence_verifier or EvidenceVerifier()

    def run(self, question: str, dataset_name: str) -> PipelineResult:
        t0 = time.perf_counter()
        complexity_e = self.trigger.compute_query_complexity(question)

        reasoning_state = (
            self.state_tracker.initialize(question)
            if self.options.use_reasoning_state
            else None
        )

        current_prompt = format_initial_qa_prompt(dataset_name, question)
        accumulated_text = ""
        accumulated_tokens: list[str] = []
        last_accepted_tokens: list[str] = []
        raw_hidden_history: list[float] = []
        log_prob_history: list[float] = []
        confidence_history: list[float] = []

        retrieval_count = 0
        retrieval_queries: list[str] = []
        internal_phrases_log: list[list[str]] = []
        external_info_log: list[str] = []
        retrieved_docs_log: list[list[str]] = []
        accumulated_evidence_docs: list[str] = []
        trigger_events: list[dict[str, object]] = []
        total_tokens_generated = 0
        total_consumed_tokens = 0

        while total_tokens_generated < self.options.max_generation_tokens:
            remaining_budget = self.options.max_generation_tokens - total_tokens_generated
            total_consumed_tokens += self.llm.count_tokens(current_prompt)
            segment_tokens: list[str] = []
            segment_text = ""
            triggered_this_round = False

            for step_idx, step in enumerate(
                self.llm.generate_stepwise(
                    prompt=current_prompt,
                    max_new_tokens=remaining_budget,
                    stop_strings=("\nQuestion:",),
                )
            ):
                if step.is_eos:
                    break

                total_tokens_generated += 1
                total_consumed_tokens += 1
                decision, conf_breakdown, thresh_state = self.trigger.evaluate_token(
                    token_text=step.token_text,
                    token_index=len(accumulated_tokens) + step_idx,
                    complexity_score=complexity_e,
                    hidden_states_by_layer=step.hidden_states_by_layer,
                    raw_hidden_history=raw_hidden_history,
                    confidence_history=confidence_history,
                    token_log_prob=step.log_prob,
                    retrievals_so_far=retrieval_count,
                    log_prob_history=log_prob_history,
                )

                if decision.triggered and retrieval_count < self.options.max_retrieval_calls:
                    triggered_this_round = True
                    retrieval_count += 1

                    prev_tokens = list(segment_tokens)
                    prev_attns = list(step.attention_over_generated)
                    if not prev_tokens and last_accepted_tokens:
                        # Round 2+ step 0 fallback: retain prior round's accepted tokens so P is not empty
                        prev_tokens = list(last_accepted_tokens)
                        prev_attns = [1.0] * len(prev_tokens)
                    elif len(prev_attns) != len(prev_tokens):
                        prev_attns = [1.0] * len(prev_tokens)

                    if self.options.include_trigger_token_in_p and step.token_text.strip():
                        prev_tokens.append(step.token_text)
                        prev_attns.append(max(prev_attns) if prev_attns else 1.0)

                    formulated = self.formulator.formulate(
                        original_query=question,
                        generated_tokens=prev_tokens,
                        attention_weights=prev_attns,
                    )
                    if formulated.external_info and not getattr(
                        self.formulator.external_extractor, "last_call_was_cached", False
                    ):
                        total_consumed_tokens += self.llm.count_tokens(
                            format_external_knowledge_prompt(question)
                        ) + self.llm.count_tokens(formulated.external_info)

                    # Improvement 4: Multi-hop reasoning state tracking & query enrichment
                    query_to_run = formulated.query
                    if reasoning_state is not None:
                        self.state_tracker.update_from_generation(
                            state=reasoning_state,
                            partial_answer=accumulated_text + segment_text,
                            external_info=formulated.external_info,
                        )
                        query_to_run = self.state_tracker.augment_query(reasoning_state, formulated.query)

                    # Log primary query chronologically BEFORE any verification follow-up query
                    retrieval_queries.append(query_to_run)

                    # Use question-anchored reranking when HybridRetriever is active
                    if hasattr(self.retriever, "reranker"):
                        docs = self.retriever.retrieve(
                            query_to_run,
                            top_k=self.options.top_k,
                            rerank_query=question,
                        )
                    else:
                        docs = self.retriever.retrieve(query_to_run, top_k=self.options.top_k)

                    # Improvement 5: Evidence verification (relevance, support, conflict, follow-up)
                    verification_summary: dict[str, object] | None = None
                    if self.options.use_evidence_verification:
                        ver = self.evidence_verifier.verify(
                            query=question,
                            partial_claim=accumulated_text + segment_text,
                            documents=docs,
                        )
                        verification_summary = ver.to_summary_dict()
                        docs = ver.accepted_docs

                        # If verification detects conflict/low relevance and budget permits, run 1 refined follow-up
                        if ver.needs_followup_retrieval and retrieval_count < self.options.max_retrieval_calls:
                            retrieval_count += 1
                            followup_query = f"{question} {formulated.external_info}".strip()
                            if hasattr(self.retriever, "reranker"):
                                followup_docs = self.retriever.retrieve(
                                    followup_query,
                                    top_k=self.options.top_k,
                                    rerank_query=question,
                                )
                            else:
                                followup_docs = self.retriever.retrieve(followup_query, top_k=self.options.top_k)
                            # When initial docs had low relevance, prioritize follow-up docs;
                            # otherwise merge and keep highest-scoring unique passages.
                            ordered_pool = (
                                list(followup_docs) + list(docs)
                                if not ver.is_relevant
                                else sorted(
                                    list(docs) + list(followup_docs),
                                    key=lambda d: d.score,
                                    reverse=True,
                                )
                            )
                            deduped = []
                            seen_ids: set[str] = set()
                            for d in ordered_pool:
                                if d.doc_id not in seen_ids:
                                    deduped.append(d)
                                    seen_ids.add(d.doc_id)
                            docs = deduped[: self.options.top_k]
                            retrieval_queries.append(followup_query)

                    doc_strings = [doc.to_prompt_string() for doc in docs]
                    # Accumulate unique evidence across multi-hop rounds (newest top docs first, capped at top_k + 2)
                    merged_evidence: list[str] = []
                    seen_evidence: set[str] = set()
                    for ds in doc_strings + accumulated_evidence_docs:
                        if ds not in seen_evidence:
                            merged_evidence.append(ds)
                            seen_evidence.add(ds)
                    accumulated_evidence_docs = merged_evidence[: self.options.top_k + 2]

                    if reasoning_state is not None:
                        self.state_tracker.update_from_evidence(reasoning_state, doc_strings)

                    internal_phrases_log.append(formulated.internal_phrases)
                    external_info_log.append(formulated.external_info)
                    retrieved_docs_log.append(doc_strings)
                    trigger_events.append(
                        {
                            "round": retrieval_count,
                            "token_index": decision.token_index,
                            "trigger_token": decision.token_text,
                            "activation_score": decision.activation_score,
                            "effective_threshold": thresh_state.effective_threshold,
                            "threshold_mode": thresh_state.mode,
                            "c_combined": conf_breakdown.combined,
                            "c_hidden": conf_breakdown.c_hidden,
                            "c_prob": conf_breakdown.c_prob,
                            "query": query_to_run,
                            "verification": verification_summary,
                            "reasoning_state": reasoning_state.to_dict() if reasoning_state else None,
                        }
                    )

                    # Preserve prior accepted tokens for Round 2+ step-0 fallback, then reset ungrounded prefix
                    if segment_tokens:
                        last_accepted_tokens = list(segment_tokens)
                    accumulated_text = ""
                    accumulated_tokens = []
                    current_prompt = format_inker_plus_grounded_prompt(
                        dataset_name=dataset_name,
                        question=question,
                        retrieved_docs=accumulated_evidence_docs,
                    )
                    break

                segment_tokens.append(step.token_text)
                segment_text += step.token_text

                if _ANSWER_COMPLETE_RE.search(accumulated_text + segment_text):
                    break

            if not triggered_this_round:
                accumulated_text += segment_text
                accumulated_tokens.extend(segment_tokens)
                break

        final_raw = accumulated_text.strip()
        latency = time.perf_counter() - t0
        return PipelineResult(
            raw_generation=final_raw,
            prediction=extract_final_answer(final_raw),
            retrieval_count=retrieval_count,
            retrieval_queries=retrieval_queries,
            internal_phrases=internal_phrases_log,
            external_info=external_info_log,
            retrieved_docs=retrieved_docs_log,
            complexity_score=complexity_e,
            trigger_events=trigger_events,
            latency_seconds=latency,
            tokens_generated=total_tokens_generated,
            consumed_tokens=total_consumed_tokens,
        )
