"""E0 — Standard RAG Baseline (SR-RAG): one-shot BM25 retrieval + generation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from inker.data.prompts import format_initial_qa_prompt, get_dataset_examples
from inker.evaluation.metrics import extract_final_answer
from inker.models.llm import BaseLLMBackend
from inker.retrieval.base import BaseRetriever


@dataclass
class PipelineResult:
    """Unified output container shared across E0 (Standard RAG), E1 (Original INKER), and INKER++."""

    raw_generation: str
    prediction: str
    retrieval_count: int
    retrieval_queries: list[str] = field(default_factory=list)
    internal_phrases: list[list[str]] = field(default_factory=list)
    external_info: list[str] = field(default_factory=list)
    retrieved_docs: list[list[str]] = field(default_factory=list)
    complexity_score: float | None = None
    trigger_events: list[dict[str, object]] = field(default_factory=list)
    latency_seconds: float = 0.0
    tokens_generated: int = 0
    consumed_tokens: int = 0


class StandardRAGPipeline:
    """Single-hop RAG baseline (SR-RAG, Experiment E0)."""

    def __init__(
        self,
        llm: BaseLLMBackend,
        retriever: BaseRetriever,
        top_k: int = 3,
        max_generation_tokens: int = 256,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.top_k = top_k
        self.max_generation_tokens = max_generation_tokens

    def run(self, question: str, dataset_name: str) -> PipelineResult:
        t0 = time.perf_counter()
        docs = self.retriever.retrieve(question, top_k=self.top_k)
        doc_strings = [doc.to_prompt_string() for doc in docs]

        examples = get_dataset_examples(dataset_name)
        docs_block = "\n".join(f"[{idx + 1}] {d}" for idx, d in enumerate(doc_strings))
        prompt = (
            f"{examples}\n"
            f"Question: {question}\n"
            f"Documents:\n{docs_block}\n"
            f"Answer:"
        )

        raw = self.llm.generate_text(prompt, max_new_tokens=self.max_generation_tokens)
        latency = time.perf_counter() - t0
        tokens_generated = self.llm.count_tokens(raw)
        consumed_tokens = self.llm.count_tokens(prompt) + tokens_generated
        return PipelineResult(
            raw_generation=raw,
            prediction=extract_final_answer(raw),
            retrieval_count=1,
            retrieval_queries=[question],
            retrieved_docs=[doc_strings],
            latency_seconds=latency,
            tokens_generated=tokens_generated,
            consumed_tokens=consumed_tokens,
        )


class NoRAGPipeline:
    """Direct generation without retrieval (wo-RAG baseline from Paper Table 2)."""

    def __init__(
        self,
        llm: BaseLLMBackend,
        max_generation_tokens: int = 256,
    ) -> None:
        self.llm = llm
        self.max_generation_tokens = max_generation_tokens

    def run(self, question: str, dataset_name: str) -> PipelineResult:
        t0 = time.perf_counter()
        prompt = format_initial_qa_prompt(dataset_name, question)
        raw = self.llm.generate_text(prompt, max_new_tokens=self.max_generation_tokens)
        latency = time.perf_counter() - t0
        tokens_generated = self.llm.count_tokens(raw)
        consumed_tokens = self.llm.count_tokens(prompt) + tokens_generated
        return PipelineResult(
            raw_generation=raw,
            prediction=extract_final_answer(raw),
            retrieval_count=0,
            retrieval_queries=[],
            retrieved_docs=[],
            latency_seconds=latency,
            tokens_generated=tokens_generated,
            consumed_tokens=consumed_tokens,
        )
