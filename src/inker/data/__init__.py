"""Dataset loading (Colab-only), reproducible sampling, and verified paper prompt templates."""

from inker.data.datasets import (
    QAExample,
    build_corpus_from_examples,
    load_benchmark_dataset,
    load_sample_manifest,
    sample_examples,
    save_sample_manifest,
)
from inker.data.prompts import (
    EXTERNAL_KNOWLEDGE_PROMPT_TEMPLATE,
    TRUNCATION_POINT_ANSWER_TEMPLATE,
    format_external_knowledge_prompt,
    format_initial_qa_prompt,
    format_truncation_continuation_prompt,
)

__all__ = [
    "QAExample",
    "build_corpus_from_examples",
    "load_benchmark_dataset",
    "load_sample_manifest",
    "sample_examples",
    "save_sample_manifest",
    "EXTERNAL_KNOWLEDGE_PROMPT_TEMPLATE",
    "TRUNCATION_POINT_ANSWER_TEMPLATE",
    "format_external_knowledge_prompt",
    "format_initial_qa_prompt",
    "format_truncation_continuation_prompt",
]
