"""E1 — Faithful Original INKER Pipeline (Algorithm 1, Sec. 3.1-3.4, p. 4-7)."""

from __future__ import annotations

import re
import time

from inker.controller.trigger import IEKRTTrigger
from inker.data.prompts import (
    format_external_knowledge_prompt,
    format_initial_qa_prompt,
    format_truncation_continuation_prompt,
)
from inker.evaluation.metrics import extract_final_answer
from inker.formulation.ie_kqf import IEKQFQueryFormulator
from inker.models.llm import BaseLLMBackend
from inker.pipeline.standard_rag import PipelineResult
from inker.retrieval.base import BaseRetriever

_ANSWER_COMPLETE_RE = re.compile(r"so the answer is\s+.+?(?:\.|\n)", flags=re.IGNORECASE)


class OriginalINKERPipeline:
    """Faithful reproduction of INKER's dynamic continual generation loop (Algorithm 1).

    Workflow:
    1. Compute static query complexity E via Eva before generation.
    2. Generate tokens sequentially from the initial prompt.
    3. At each token t_i, evaluate IE-KRT: K(t_i) = (E - m_tilde_i) * s_i > theta.
    4. If triggered:
       a. Truncate the generated sequence at t_i (keeping prefix before t_i).
       b. Formulate retrieval query q+ = concat(P, I) via IE-KQF (Sec. 3.3 & Table C.7:
          previous tokens t_{i-1}..t_1 by default; optional `include_trigger_token_in_p=True`).
       c. Retrieve top-k = 3 documents via BM25.
       d. Re-prompt from the truncation point using Fig. 4 template + retrieved docs.
       e. Continue generating and monitoring until completion or max length / max calls.
    """

    def __init__(
        self,
        llm: BaseLLMBackend,
        trigger: IEKRTTrigger,
        formulator: IEKQFQueryFormulator,
        retriever: BaseRetriever,
        top_k: int = 3,
        max_generation_tokens: int = 256,
        max_retrieval_calls: int = 5,
        include_trigger_token_in_p: bool = False,
    ) -> None:
        self.llm = llm
        self.trigger = trigger
        self.formulator = formulator
        self.retriever = retriever
        self.top_k = top_k
        self.max_generation_tokens = max_generation_tokens
        self.max_retrieval_calls = max_retrieval_calls
        self.include_trigger_token_in_p = include_trigger_token_in_p

    def run(self, question: str, dataset_name: str) -> PipelineResult:
        t0 = time.perf_counter()
        complexity_e = self.trigger.compute_query_complexity(question)

        current_prompt = format_initial_qa_prompt(dataset_name, question)
        accumulated_text = ""
        accumulated_tokens: list[str] = []
        raw_conf_history: list[float] = []

        retrieval_count = 0
        retrieval_queries: list[str] = []
        internal_phrases_log: list[list[str]] = []
        external_info_log: list[str] = []
        retrieved_docs_log: list[list[str]] = []
        trigger_events: list[dict[str, object]] = []
        total_tokens_generated = 0
        total_consumed_tokens = 0

        while total_tokens_generated < self.max_generation_tokens:
            remaining_budget = self.max_generation_tokens - total_tokens_generated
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
                decision = self.trigger.evaluate_token(
                    token_text=step.token_text,
                    token_index=len(accumulated_tokens) + step_idx,
                    complexity_score=complexity_e,
                    hidden_states_by_layer=step.hidden_states_by_layer,
                    raw_confidence_history=raw_conf_history,
                )

                if decision.triggered and retrieval_count < self.max_retrieval_calls:
                    # Truncate at triggering token t_i (do NOT append t_i to accepted prefix)
                    triggered_this_round = True
                    retrieval_count += 1

                    # IE-KQF: formulate q+ = concat(P, I) using attention over previous tokens
                    prev_tokens = list(segment_tokens)
                    prev_attns = list(step.attention_over_generated)
                    if not prev_tokens and accumulated_tokens:
                        # On Round 2+ step 0, carry over prior accepted tokens so P is not empty
                        prev_tokens = list(accumulated_tokens)
                        prev_attns = [1.0] * len(prev_tokens)
                    elif len(prev_attns) != len(prev_tokens):
                        # Safe fallback if backend did not provide per-token attention for step 0
                        prev_attns = [1.0] * len(prev_tokens)

                    if self.include_trigger_token_in_p and step.token_text.strip():
                        # Safely append triggering token with max attention weight without discarding real weights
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

                    docs = self.retriever.retrieve(formulated.query, top_k=self.top_k)
                    doc_strings = [doc.to_prompt_string() for doc in docs]

                    retrieval_queries.append(formulated.query)
                    internal_phrases_log.append(formulated.internal_phrases)
                    external_info_log.append(formulated.external_info)
                    retrieved_docs_log.append(doc_strings)
                    trigger_events.append(
                        {
                            "round": retrieval_count,
                            "token_index": decision.token_index,
                            "trigger_token": decision.token_text,
                            "activation_score": decision.activation_score,
                            "confidence_score": decision.confidence_score,
                            "complexity_score": decision.complexity_score,
                            "query": formulated.query,
                        }
                    )

                    # Commit accepted prefix before truncation and rebuild Fig. 4 prompt
                    accumulated_text += segment_text
                    accumulated_tokens.extend(segment_tokens)
                    current_prompt = format_truncation_continuation_prompt(
                        dataset_name=dataset_name,
                        question=question,
                        prefix=accumulated_text.strip(),
                        retrieved_docs=doc_strings,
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
