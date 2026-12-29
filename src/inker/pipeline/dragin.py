"""DRAGIN Baseline Pipeline (Su et al., ACL 2024) — Paper Tables 2, 3, 4, 6 & Fig. 5.

Training-free dynamic RAG baseline compared directly against INKER throughout the paper:
- **When to retrieve (RIND, Tables 2 & 4)**: Triggers based on token generation entropy
  weighted by relative self-attention concentration and stop-word filtering s_i:
      RIND(t_i) = H(t_i) * attn_factor_i * s_i > theta_dragin
- **What to retrieve (QFS, Table 6)**: Formulates retrieval queries from the highest-
  attention non-stopword tokens in the previously generated sequence t_{i-1}..t_1
  (without lexical phrase expansion and without external query knowledge I).
- **Continual generation**: Uses identical few-shot prompts, BM25 top_k = 3, Fig. 4
  continuation template, and exact consumed_tokens accounting for fair comparison with E1.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Sequence

from inker.controller.stopwords import is_stopword_token, semantic_contribution_indicator
from inker.data.prompts import (
    format_initial_qa_prompt,
    format_truncation_continuation_prompt,
)
from inker.evaluation.metrics import extract_final_answer
from inker.formulation.ie_kqf import _merge_subwords_to_words
from inker.models.llm import BaseLLMBackend, TokenStep
from inker.pipeline.standard_rag import PipelineResult
from inker.retrieval.base import BaseRetriever

_ANSWER_COMPLETE_RE = re.compile(r"so the answer is\s+.+?(?:\.|\n)", flags=re.IGNORECASE)


@dataclass(frozen=True)
class DRAGINTriggerDecision:
    """Per-token RIND trigger evaluation record for DRAGIN."""

    triggered: bool
    rind_score: float
    entropy: float
    attention_factor: float
    semantic_indicator: float
    threshold: float
    token_text: str
    token_index: int


class DRAGINTrigger:
    """DRAGIN RIND trigger combining token entropy, attention prominence, and stop-word filter."""

    def __init__(
        self,
        threshold: float = 1.0,
        use_stopword_filter: bool = True,
    ) -> None:
        self.threshold = float(threshold)
        self.use_stopword_filter = use_stopword_filter

    def evaluate_step(self, step: TokenStep, token_index: int) -> DRAGINTriggerDecision:
        # Use exact Shannon entropy from logits when provided; fallback to surprisal (-log_prob)
        eff_entropy = float(step.entropy) if step.entropy > 0.0 else float(max(0.0, -step.log_prob))
        s_i = semantic_contribution_indicator(step.token_text) if self.use_stopword_filter else 1.0

        # Relative attention prominence over generated tokens (immune to few-shot prompt dilution)
        if step.attention_over_generated:
            total_attn = sum(max(0.0, float(a)) for a in step.attention_over_generated)
            max_rel = (max(max(0.0, float(a)) for a in step.attention_over_generated) / total_attn) if total_attn > 1e-12 else 0.5
            attn_factor = 0.5 + 0.5 * max_rel
        else:
            attn_factor = 1.0

        rind_score = eff_entropy * attn_factor * s_i
        return DRAGINTriggerDecision(
            triggered=bool(rind_score > self.threshold),
            rind_score=float(rind_score),
            entropy=eff_entropy,
            attention_factor=float(attn_factor),
            semantic_indicator=float(s_i),
            threshold=self.threshold,
            token_text=step.token_text,
            token_index=token_index,
        )


class DRAGINQueryFormulator:
    """DRAGIN QFS query formulator: top attention-weighted discrete tokens (no phrase rules, no I)."""

    def __init__(
        self,
        top_attention_ratio: float = 0.35,
        min_tokens: int = 3,
        max_tokens: int = 10,
    ) -> None:
        self.top_attention_ratio = float(top_attention_ratio)
        self.min_tokens = int(min_tokens)
        self.max_tokens = int(max_tokens)

    def formulate(
        self,
        original_query: str,
        generated_tokens: Sequence[str],
        attention_weights: Sequence[float],
    ) -> tuple[str, list[str]]:
        """Return (query_string, selected_high_attention_tokens)."""
        if not generated_tokens or not attention_weights:
            return (original_query, [])

        words = _merge_subwords_to_words(generated_tokens, attention_weights)
        content_indices = [idx for idx, (w, _) in enumerate(words) if not is_stopword_token(w)]
        if not content_indices:
            return (original_query, [])

        k = max(self.min_tokens, math.ceil(len(content_indices) * self.top_attention_ratio))
        k = min(k, self.max_tokens, len(content_indices))

        ranked = sorted(content_indices, key=lambda idx: words[idx][1], reverse=True)
        selected_indices = sorted(ranked[:k])
        selected_words = [
            words[idx][0].strip(".,!?;:\"'()[]")
            for idx in selected_indices
            if words[idx][0].strip(".,!?;:\"'()[]")
        ]
        query = " ".join(selected_words).strip() or original_query
        return (query, selected_words)


class DRAGINPipeline:
    """Training-free DRAGIN baseline pipeline (Su et al., ACL 2024; INKER Tables 2, 4, 6)."""

    def __init__(
        self,
        llm: BaseLLMBackend,
        retriever: BaseRetriever,
        trigger: DRAGINTrigger | None = None,
        formulator: DRAGINQueryFormulator | None = None,
        top_k: int = 3,
        max_generation_tokens: int = 256,
        max_retrieval_calls: int = 5,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.trigger = trigger or DRAGINTrigger()
        self.formulator = formulator or DRAGINQueryFormulator()
        self.top_k = top_k
        self.max_generation_tokens = max_generation_tokens
        self.max_retrieval_calls = max_retrieval_calls

    def run(self, question: str, dataset_name: str) -> PipelineResult:
        t0 = time.perf_counter()
        current_prompt = format_initial_qa_prompt(dataset_name, question)
        accumulated_text = ""
        accumulated_tokens: list[str] = []

        retrieval_count = 0
        retrieval_queries: list[str] = []
        internal_tokens_log: list[list[str]] = []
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
                decision = self.trigger.evaluate_step(
                    step=step,
                    token_index=len(accumulated_tokens) + step_idx,
                )

                if decision.triggered and retrieval_count < self.max_retrieval_calls:
                    triggered_this_round = True
                    retrieval_count += 1

                    prev_tokens = list(segment_tokens)
                    prev_attns = list(step.attention_over_generated)
                    if not prev_tokens and accumulated_tokens:
                        prev_tokens = list(accumulated_tokens)
                        prev_attns = [1.0] * len(prev_tokens)
                    elif len(prev_attns) != len(prev_tokens):
                        prev_attns = [1.0] * len(prev_tokens)

                    query, selected_tokens = self.formulator.formulate(
                        original_query=question,
                        generated_tokens=prev_tokens,
                        attention_weights=prev_attns,
                    )
                    docs = self.retriever.retrieve(query, top_k=self.top_k)
                    doc_strings = [doc.to_prompt_string() for doc in docs]

                    retrieval_queries.append(query)
                    internal_tokens_log.append(selected_tokens)
                    retrieved_docs_log.append(doc_strings)
                    trigger_events.append(
                        {
                            "round": retrieval_count,
                            "token_index": decision.token_index,
                            "trigger_token": decision.token_text,
                            "rind_score": decision.rind_score,
                            "entropy": decision.entropy,
                            "attention_factor": decision.attention_factor,
                            "query": query,
                        }
                    )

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
            internal_phrases=internal_tokens_log,
            external_info=[],
            retrieved_docs=retrieved_docs_log,
            complexity_score=None,
            trigger_events=trigger_events,
            latency_seconds=latency,
            tokens_generated=total_tokens_generated,
            consumed_tokens=total_consumed_tokens,
        )
