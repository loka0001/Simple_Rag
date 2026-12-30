"""
Retrieval layer.

- Vector search over ChromaDB (multilingual embeddings).
- BM25 keyword search over the same chunks, computed in process.
- Reciprocal Rank Fusion of the two.
- Cross-encoder reranking with a multilingual model.
"""

import logging
import math
import re
from collections import Counter
from functools import lru_cache
from typing import List, Optional

from sentence_transformers import CrossEncoder, SentenceTransformer

from src.arabic_utils import normalize_arabic_text
from src.config import get_settings
from src.ingest import get_chroma_collection

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"\w+", re.UNICODE)


@lru_cache(maxsize=2)
def _embedder(name: str) -> SentenceTransformer:
    return SentenceTransformer(name)


@lru_cache(maxsize=1)
def _reranker(name: str) -> CrossEncoder:
    return CrossEncoder(name)


def prepare_query(query: str) -> str:
    """Apply the same Arabic normalisation as ingestion, so spellings match."""
    return normalize_arabic_text(query) if get_settings().normalize_arabic else query.strip()


def reformulate_query_with_llm(query: str, llm) -> str:
    """Ask the LLM for a more search-friendly wording; keep the original on failure."""
    try:
        prompt = (
            "Rewrite the following question to make it more specific and search-friendly. "
            "Keep its language. Return ONLY the rewritten question.\n\n"
            f"Original: {query}\nRewritten:"
        )
        return llm.invoke(prompt).content.strip() or query
    except Exception as exc:
        logger.warning("Query reformulation failed (%s); using original.", exc)
        return query


def vector_retrieve(query: str, top_k: int = 5, collection_name: Optional[str] = None) -> List[str]:
    """The top_k most semantically similar chunks."""
    collection = get_chroma_collection(collection_name)
    count = collection.count()
    if not count:
        return []
    embedding = _embedder(get_settings().embedding_model).encode(query).tolist()
    results = collection.query(query_embeddings=[embedding], n_results=min(top_k, count))
    return results.get("documents", [[]])[0]


def bm25_rank(query: str, documents: List[str], top_k: int = 5, k1: float = 1.5, b: float = 0.75) -> List[str]:
    """Okapi BM25 over the given documents. Documents sharing no term are left out."""
    terms = set(_TOKEN.findall(query.lower()))
    tokenised = [Counter(_TOKEN.findall(d.lower())) for d in documents]
    if not terms or not documents:
        return []
    average = sum(sum(t.values()) for t in tokenised) / len(documents) or 1.0
    frequency = {term: sum(term in t for t in tokenised) for term in terms}

    scored = []
    for index, counts in enumerate(tokenised):
        length = sum(counts.values())
        score = 0.0
        for term in terms:
            tf = counts.get(term, 0)
            if tf:
                idf = math.log(1 + (len(documents) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average))
        if score > 0:
            scored.append((score, index))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [documents[index] for _, index in scored[:top_k]]


def keyword_retrieve(query: str, top_k: int = 5, collection_name: Optional[str] = None) -> List[str]:
    documents = get_chroma_collection(collection_name).get(include=["documents"])["documents"]
    return bm25_rank(query, documents, top_k=top_k)


def reciprocal_rank_fusion(ranked_lists: List[List[str]], k: int = 60) -> List[str]:
    """Merge ranked lists; a document ranked well by several lists rises."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def rerank_documents(query: str, documents: List[str]) -> List[str]:
    """Order documents by cross-encoder relevance; keep the input order if it fails."""
    if not documents:
        return []
    try:
        scores = _reranker(get_settings().rerank_model).predict([(query, d) for d in documents])
        return [doc for _, doc in sorted(zip(scores, documents), key=lambda pair: -pair[0])]
    except Exception as exc:
        logger.warning("Reranking failed (%s); keeping fused order.", exc)
        return documents


def retrieve(query: str, top_k: int = 5, rerank: bool = True, strategy: str = "fusion") -> List[str]:
    """
    Retrieve chunks for a query.

    Args:
        strategy: "fusion" (default), "vector" or "keyword".
    """
    query = prepare_query(query)
    candidates = top_k * 2 if rerank else top_k
    if strategy == "vector":
        docs = vector_retrieve(query, top_k=candidates)
    elif strategy == "keyword":
        docs = keyword_retrieve(query, top_k=candidates)
    else:
        docs = reciprocal_rank_fusion(
            [vector_retrieve(query, top_k=candidates), keyword_retrieve(query, top_k=candidates)]
        )
    if rerank:
        docs = rerank_documents(query, docs)
    return docs[:top_k]
