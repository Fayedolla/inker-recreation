"""Retrieval backends: faithful Elasticsearch BM25, in-memory BM25, and INKER++ hybrid retrieval."""

from inker.retrieval.base import BaseRetriever, RetrievedDocument
from inker.retrieval.bm25 import ElasticsearchBM25Retriever, InMemoryBM25Retriever
from inker.retrieval.hybrid import (
    CrossEncoderReranker,
    DenseVectorRetriever,
    HybridRetriever,
    SentenceTransformerEmbedder,
    reciprocal_rank_fusion,
)

__all__ = [
    "BaseRetriever",
    "CrossEncoderReranker",
    "DenseVectorRetriever",
    "ElasticsearchBM25Retriever",
    "HybridRetriever",
    "InMemoryBM25Retriever",
    "RetrievedDocument",
    "SentenceTransformerEmbedder",
    "reciprocal_rank_fusion",
]
