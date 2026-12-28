import math
import re
from typing import Dict, List
from pydantic import BaseModel


class DocumentChunk(BaseModel):
    doc_id: str
    title: str
    content: str
    embedding: List[float]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-záàâãéêíóôõúç0-9]+", text.lower())


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1e-9
    norm_b = math.sqrt(sum(y * y for y in b)) or 1e-9
    return dot / (norm_a * norm_b)


def reciprocal_rank_fusion(
    query: str,
    query_embedding: List[float],
    corpus: List[DocumentChunk],
    top_k: int = 3,
    rrf_k: int = 60,
) -> List[DocumentChunk]:
    """Combines lexical overlap ranking and dense vector similarity via Reciprocal Rank Fusion."""
    q_tokens = set(_tokenize(query))

    lexical_scored = sorted(
        corpus,
        key=lambda d: len(q_tokens.intersection(_tokenize(f"{d.title} {d.content}"))),
        reverse=True,
    )
    dense_scored = sorted(
        corpus,
        key=lambda d: _cosine_similarity(query_embedding, d.embedding),
        reverse=True,
    )

    rrf_scores: Dict[str, float] = {}
    doc_map: Dict[str, DocumentChunk] = {d.doc_id: d for d in corpus}

    for rank, doc in enumerate(lexical_scored, start=1):
        rrf_scores[doc.doc_id] = rrf_scores.get(doc.doc_id, 0.0) + 1.0 / (rrf_k + rank)

    for rank, doc in enumerate(dense_scored, start=1):
        rrf_scores[doc.doc_id] = rrf_scores.get(doc.doc_id, 0.0) + 1.0 / (rrf_k + rank)

    ranked_ids = sorted(rrf_scores.keys(), key=lambda did: rrf_scores[did], reverse=True)
    return [doc_map[did] for did in ranked_ids[:top_k]]
