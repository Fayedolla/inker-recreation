"""Stop-word semantic contribution indicator s_i following DRAGIN (Su et al., 2024)."""

from __future__ import annotations

import string

# Standard English stop-word set used to compute s_i in Eq. (1):
# s_i = 0 if token is a stop word / punctuation / whitespace, else 1.
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
        "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
        "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
        "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
        "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
        "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
        "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
        "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
        "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't",
        "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
        "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
        "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
        "they've", "this", "those", "through", "to", "too", "under", "until", "up",
        "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
        "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
        "while", "who", "who's", "whom", "why", "why's", "will", "with", "won't",
        "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your",
        "yours", "yourself", "yourselves",
    }
)

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)

# Contraction fragments produced by SentencePiece / BPE tokenizers (e.g. "'t", "n't", "'s")
SUBWORD_CONTRACTION_FRAGMENTS: frozenset[str] = frozenset(
    {"nt", "re", "ve", "ll", "d", "m", "s", "t"}
)

# Common English inflectional/derivational suffix fragments when emitted mid-word
SUBWORD_SUFFIX_FRAGMENTS: frozenset[str] = frozenset(
    {
        "ing", "ed", "ly", "es", "er", "est", "tion", "sion", "ment",
        "ness", "ity", "al", "ic", "ous", "ive", "ful", "less",
    }
)


def is_stopword_token(token_text: str, stopwords: frozenset[str] = ENGLISH_STOPWORDS) -> bool:
    """Return True if a decoded token has no semantic content (whitespace, punctuation, stopword, or fragment).

    Note: Pure digits (e.g., Mistral-7B's single-digit tokens '1', '9' inside years like 1991)
    and capitalized standalone words (e.g., ' Ed') are preserved as content tokens (s_i = 1.0).
    """
    if not token_text:
        return True

    stripped = token_text.strip()
    cleaned = stripped.lower().translate(_PUNCT_TABLE)
    if not cleaned:
        return True

    # Never filter digits (SentencePiece splits years like "1991" into [" 1", "9", "9", "1"])
    if cleaned.isdigit():
        return False

    if cleaned in stopwords:
        return True

    starts_new_word = token_text[0] in (" ", "\u2581", "\u0120", "\n", "\t")
    has_apostrophe = "'" in stripped or "\u2019" in stripped
    is_capitalized_word = starts_new_word and stripped[:1].isupper()

    # Contraction fragments like "'t", "n't", "'s", "'re", "'ve", "'ll", "'d", "'m"
    if cleaned in SUBWORD_CONTRACTION_FRAGMENTS and (has_apostrophe or not is_capitalized_word):
        return True

    # Mid-word lowercase subword suffixes (e.g. "ing", "ed", "ly", "tion") or single lowercase letters
    if not starts_new_word and stripped.islower():
        if cleaned in SUBWORD_SUFFIX_FRAGMENTS or (len(cleaned) == 1 and cleaned.isalpha()):
            return True

    return False


def semantic_contribution_indicator(
    token_text: str,
    stopwords: frozenset[str] = ENGLISH_STOPWORDS,
) -> float:
    """Return s_i = 0.0 if t_i is in stop-word set S (or punctuation/space), else 1.0."""
    return 0.0 if is_stopword_token(token_text, stopwords=stopwords) else 1.0
