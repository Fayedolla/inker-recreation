"""IE-KQF — Internal-External Knowledge based Query Formulator (Eq. 3 & Eq. 4, p. 6).

Paper-specified details:
- Eq. (3): q+ = concat(P, I)
- Internal phrases P = {p_1, ..., p_k}: identify high-attention tokens from previously
  generated sequence t_{i-1}..t_1 (following DRAGIN, Su et al., 2024), then apply
  lexical/contextual rules to build semantically coherent phrases around them.
- External knowledge I = LLM(R, Q) (Eq. 4): prompt the LLM using Fig. 3 + Fig. D.6
  to extract contextual background and required information from the original query Q.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

from inker.controller.stopwords import is_stopword_token
from inker.data.prompts import format_external_knowledge_prompt


@dataclass(frozen=True)
class FormulatedQuery:
    """Structured IE-KQF output preserving both P and I for logging and analysis."""

    query: str
    internal_phrases: list[str]
    external_info: str
    high_attention_tokens: list[str] = field(default_factory=list)


def _merge_subwords_to_words(
    tokens: Sequence[str],
    attentions: Sequence[float],
) -> list[tuple[str, float]]:
    """Merge BPE/SentencePiece subword tokens into whitespace-delimited word spans.

    Returns a list of (word_text, aggregated_attention_weight) pairs.
    """
    if len(tokens) != len(attentions):
        raise ValueError(f"Token/attention length mismatch: {len(tokens)} vs {len(attentions)}")

    words: list[tuple[str, float]] = []
    cur_text = ""
    cur_attn = 0.0

    for tok, attn in zip(tokens, attentions):
        starts_new_word = (
            not cur_text
            or tok.startswith((" ", "\u2581", "\u0120", "\n", "\t"))
            or re.match(r"^[.,!?;:()\[\]\"']$", tok.strip()) is not None
        )
        cleaned = tok.replace("\u2581", " ").replace("\u0120", " ")
        if starts_new_word:
            if cur_text.strip():
                words.append((cur_text.strip(), cur_attn))
            cur_text = cleaned.strip()
            cur_attn = float(attn)
        else:
            cur_text += cleaned
            cur_attn += float(attn)

    if cur_text.strip():
        words.append((cur_text.strip(), cur_attn))
    return words


class InternalPhraseExtractor:
    """Extract retrieval-relevant phrases P from high-attention generated tokens.

    Documented implementation assumption (see docs/implementation_notes.md):
    - Merges subwords into words, selects the top `top_attention_ratio` non-stopword
      candidates (at least `min_candidates`), and expands each candidate across
      contiguous non-stopword / capitalized entity neighbors (up to `max_phrase_words`)
      to form coherent retrieval phrases while preserving original token order.
    """

    def __init__(
        self,
        top_attention_ratio: float = 0.25,
        min_candidates: int = 3,
        max_phrase_words: int = 5,
    ) -> None:
        self.top_attention_ratio = top_attention_ratio
        self.min_candidates = min_candidates
        self.max_phrase_words = max_phrase_words

    def extract(
        self,
        generated_tokens: Sequence[str],
        attention_weights: Sequence[float],
    ) -> tuple[list[str], list[str]]:
        """Return (phrases_P, high_attention_candidate_words)."""
        if not generated_tokens or not attention_weights:
            return ([], [])

        words = _merge_subwords_to_words(generated_tokens, attention_weights)
        content_indices = [idx for idx, (w, _) in enumerate(words) if not is_stopword_token(w)]
        if not content_indices:
            return ([], [])

        k = max(self.min_candidates, math.ceil(len(content_indices) * self.top_attention_ratio))
        k = min(k, len(content_indices))

        ranked = sorted(content_indices, key=lambda idx: words[idx][1], reverse=True)
        selected_indices = set(ranked[:k])
        high_attn_words = [words[idx][0] for idx in sorted(selected_indices)]

        # Lexical/contextual expansion: expand around each high-attention index to capture
        # adjacent content words / named entities / years, then merge overlapping spans.
        spans: list[tuple[int, int]] = []
        n = len(words)
        for center in sorted(selected_indices):
            left = center
            right = center
            while left > 0 and (right - left + 1) < self.max_phrase_words:
                prev_word = words[left - 1][0]
                if is_stopword_token(prev_word) and prev_word.lower() not in {"of", "in", "on", "for"}:
                    break
                if re.search(r"[.!?;:\n]$", prev_word):
                    break
                left -= 1
            while right + 1 < n and (right - left + 1) < self.max_phrase_words:
                next_word = words[right + 1][0]
                if is_stopword_token(next_word) and next_word.lower() not in {"of", "in", "on", "for"}:
                    break
                if re.match(r"^[.,!?;:]", next_word):
                    break
                right += 1
            spans.append((left, right))

        # Merge overlapping or adjacent spans
        merged: list[tuple[int, int]] = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))

        phrases: list[str] = []
        seen: set[str] = set()
        for start, end in merged:
            phrase_words = [words[i][0].strip(".,!?;:\"'()[]") for i in range(start, end + 1)]
            phrase = " ".join(w for w in phrase_words if w).strip()
            key = phrase.lower()
            if phrase and key not in seen:
                seen.add(key)
                phrases.append(phrase)

        return (phrases, high_attn_words)


class ExternalKnowledgeExtractor:
    """Extract external query background & info needs I = LLM(R, Q) (Eq. 4, Fig. 3 & Fig. D.6)."""

    def __init__(
        self,
        generate_fn: Callable[[str], str],
        cache_by_query: bool = True,
    ) -> None:
        self.generate_fn = generate_fn
        self.cache_by_query = cache_by_query
        self._cache: dict[str, str] = {}
        self.last_call_was_cached: bool = False

    def extract(self, original_query: str) -> str:
        """Prompt the LLM using the exact Fig. 3 + Fig. D.6 template to obtain I."""
        if self.cache_by_query and original_query in self._cache:
            self.last_call_was_cached = True
            return self._cache[original_query]

        self.last_call_was_cached = False
        prompt = format_external_knowledge_prompt(original_query)
        raw_output = self.generate_fn(prompt).strip()
        # Keep only the generated Information block (stop if LLM starts another "Question:")
        cleaned = re.split(r"\n\s*Question\s*:", raw_output, maxsplit=1)[0].strip()
        if self.cache_by_query:
            self._cache[original_query] = cleaned
        return cleaned


class IEKQFQueryFormulator:
    """Faithful Original INKER Query Formulator: q+ = concat(P, I) (Eq. 3).

    Supports Paper Table C.4 ablations via `query_mode`:
    - `both`: full IE-KQF `concat(P, I)` (default)
    - `p_only`: internal phrases P only (skips external LLM call)
    - `i_only`: external query knowledge I only
    """

    def __init__(
        self,
        internal_extractor: InternalPhraseExtractor,
        external_extractor: ExternalKnowledgeExtractor,
        separator: str = ". ",
        query_mode: str = "both",
    ) -> None:
        if query_mode not in {"both", "p_only", "i_only"}:
            raise ValueError(f"Unsupported query_mode: {query_mode}. Expected 'both', 'p_only', or 'i_only'.")
        self.internal_extractor = internal_extractor
        self.external_extractor = external_extractor
        self.separator = separator
        self.query_mode = query_mode

    def formulate(
        self,
        original_query: str,
        generated_tokens: Sequence[str],
        attention_weights: Sequence[float],
    ) -> FormulatedQuery:
        if self.query_mode in {"both", "p_only"}:
            phrases, high_attn_tokens = self.internal_extractor.extract(
                generated_tokens=generated_tokens,
                attention_weights=attention_weights,
            )
        else:
            phrases, high_attn_tokens = ([], [])

        if self.query_mode in {"both", "i_only"}:
            external_info = self.external_extractor.extract(original_query)
        else:
            self.external_extractor.last_call_was_cached = True
            external_info = ""

        p_text = ", ".join(phrases)
        if p_text and external_info:
            query_plus = f"{p_text}{self.separator}{external_info}"
        elif p_text:
            query_plus = p_text
        elif external_info:
            query_plus = external_info
        else:
            query_plus = original_query

        return FormulatedQuery(
            query=query_plus,
            internal_phrases=phrases,
            external_info=external_info,
            high_attention_tokens=high_attn_tokens,
        )
