"""Select concepts by relevance before making any calls."""

from collections.abc import Sequence


def select(relevance: Sequence[float], threshold=0.0) -> frozenset[int]:
    """Select all relevances strictly above the threshold."""
    if not 0 <= threshold <= 1 or any(not 0 <= v <= 1 for v in relevance):
        raise ValueError("Expected a threshold and relevances in [0,1]")
    return frozenset(i for i, v in enumerate(relevance) if v > threshold)


def observation_threshold(relevance: Sequence[float]) -> float:
    """Budget visual calls for the three strongest positive scores and all ties."""
    if len(relevance) <= 3:
        return 0.0
    third = sorted(relevance, reverse=True)[2]
    return max((r for r in relevance if r < third), default=0.0)
