"""
Confidence scoring helper for the Turf Booking Knowledge Assistant.

WHERE THE SCORE COMES FROM:
    Chroma's `similarity_search_with_relevance_scores` returns a relevance
    score derived from cosine distance between the question embedding and
    each chunk embedding: relevance = 1 - cosine_distance (roughly, and
    normalized depending on the embedding function). It is NOT a calibrated
    probability of correctness - it's a geometric similarity measure.

WHY IT LOOKED LOW BEFORE:
    - Only k=1 was used, so a single mediocre match tanked the score with
      no other candidates to average against.
    - Thresholds (e.g. "< 0.10 = not found") were arbitrary and not based
      on this document's actual score distribution.

WHAT CHANGED:
    - We now average the top-k (k=3) scores, which smooths out noise from
      any single weak match and better reflects "how well did the whole
      neighborhood of retrieved content match the question".
    - Thresholds below are still a starting point - once you have real
      usage data, log (question, top_k_scores) pairs and adjust the
      LOW/MEDIUM/HIGH cutoffs to match observed score ranges for correct
      vs incorrect answers on your document.
"""

# Score bands (tune these using real query logs from your document)
HIGH_CONFIDENCE_THRESHOLD = 0.55
MEDIUM_CONFIDENCE_THRESHOLD = 0.35
MIN_RELEVANCE_THRESHOLD = 0.15  # below this, treat as "not found"


def compute_confidence(results) -> dict:
    """
    Compute an aggregate confidence score from top-k (doc, score) results.

    Args:
        results: list of (Document, score) tuples, as returned by
                 Chroma.similarity_search_with_relevance_scores

    Returns:
        dict with:
            - avg_score: float, average relevance score across retrieved chunks
            - top_score: float, best single relevance score
            - confidence_pct: float, avg_score expressed as a percentage
            - level: "high" | "medium" | "low" | "not_found"
    """
    if not results:
        return {
            "avg_score": 0.0,
            "top_score": 0.0,
            "confidence_pct": 0.0,
            "level": "not_found",
        }

    scores = [score for _, score in results]
    avg_score = sum(scores) / len(scores)
    top_score = max(scores)

    if top_score < MIN_RELEVANCE_THRESHOLD:
        level = "not_found"
    elif avg_score >= HIGH_CONFIDENCE_THRESHOLD:
        level = "high"
    elif avg_score >= MEDIUM_CONFIDENCE_THRESHOLD:
        level = "medium"
    else:
        level = "low"

    return {
        "avg_score": avg_score,
        "top_score": top_score,
        "confidence_pct": round(top_score * 100, 2),
        "level": level,
    }
