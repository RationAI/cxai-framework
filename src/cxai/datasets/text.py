"""Tokenized prefixes and vocabulary for the next-token example."""

from typing import TypeAlias

import torch


X: TypeAlias = tuple[str, ...]  # nonempty prefix of vocabulary tokens


VOCABULARY = (
    "she",
    "slowly",
    "poured",
    "tea",
    "water",
    "into",
    "from",
    "the",
    "cup",
    "pot",
    "waited",
)
TARGETS = ("cup", "pot")
CONCEPTS = ("Pouring", "Beverage")
DTYPE = torch.float64


def tokenize(sentence: str) -> X:
    return tuple(sentence.lower().split())


def dataset() -> dict[str, X]:
    return {
        key: tokenize(sentence)
        for key, sentence in (
            ("into", "She poured tea into the"),
            ("from", "She poured tea from the"),
            ("water", "She slowly poured water into the"),
            ("neutral", "She waited"),
        )
    }
