"""Select concepts by relevance before making any calls."""

from collections.abc import Sequence


def select(relevance: Sequence[float], threshold=0.0) -> frozenset[int]:
    """Select all positive relevances at or above the threshold."""
    if not 0 <= threshold <= 1 or any(not 0 <= v <= 1 for v in relevance):
        raise ValueError("Expected a threshold and relevances in [0,1]")
    return frozenset(i for i, v in enumerate(relevance) if v > 0 and v >= threshold)
