"""
Reciprocal Rank Fusion — no external dependencies, easy to unit-test.
"""
from typing import List, Dict, Any, Optional


def reciprocal_rank_fusion(
    rank_lists: List[List[Dict[str, Any]]],
    k: int = 60,
    weights: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    """
    RRF algorithm implementation.

    Formula: RRF(d) = Σ weight_i / (k + rank_i(d))

    Args:
        rank_lists: Multiple ranked result lists; each element contains 'content' and 'metadata'.
        k: RRF smoothing constant (typically 60).
        weights: Per-list weights; defaults to equal weights.

    Returns:
        Fused ranked result list (with rrf_score attached).
    """
    if weights is None:
        weights = [1.0] * len(rank_lists)
    assert len(weights) == len(rank_lists), "Number of weights must match number of rank lists"

    scores: Dict[str, float] = {}
    doc_map: Dict[str, Dict[str, Any]] = {}

    for rank_list, weight in zip(rank_lists, weights):
        for rank, doc in enumerate(rank_list, start=1):
            key = doc["content"][:200]
            rrf_score = weight / (k + rank)
            scores[key] = scores.get(key, 0.0) + rrf_score
            if key not in doc_map:
                doc_map[key] = doc

    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    results = []
    for key in sorted_keys:
        doc = doc_map[key].copy()
        doc["rrf_score"] = round(scores[key], 6)
        doc["score"] = doc["rrf_score"]
        results.append(doc)

    return results
