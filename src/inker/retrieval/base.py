"""Base retriever interfaces and document containers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievedDocument:
    """A single passage returned by a retriever."""

    doc_id: str
    title: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_prompt_string(self) -> str:
        if self.title:
            return f"{self.title}: {self.text}"
        return self.text

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseRetriever(ABC):
    """Modular retriever interface replaceable across BM25 and INKER++ hybrid backends."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        """Return the top-k most relevant documents for `query`."""
