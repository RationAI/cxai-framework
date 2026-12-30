"""A deterministic causal model of one selected next-token logit."""

from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.components.channels import AffineHead
from cxai_demos.datasets.text import DTYPE, VOCABULARY, X
from cxai.framework import Decomposition

Z: TypeAlias = Annotated[Tensor, "one contextual state per prefix position, (T, 3)"]
Y: TypeAlias = Annotated[Tensor, "selected next-token logit, scalar ()"]


def token_states(x: X) -> Z:
    """A cue gives response 2 at its token and 1 while remembered. The preposition sets the auxiliary state."""
    if not x:
        raise ValueError("the next-token model requires a nonempty prefix")
    poured = beverage = False
    direction = 0
    states = []
    for token in x:
        if token not in VOCABULARY:
            raise ValueError(f"unknown token {token!r}")
        pour_cue, drink_cue = token == "poured", token in ("tea", "water")
        poured, beverage = poured or pour_cue, beverage or drink_cue
        if token == "into":
            direction = 1
        elif token == "from":
            direction = -1
        states.append(
            (int(poured) + int(pour_cue), int(beverage) + int(drink_cue), direction)
        )
    return torch.tensor(states, dtype=DTYPE)


def vocabulary_row(target: str) -> AffineHead:
    """Cup and pot have opposite preposition weights. Other vocabulary logits are zero."""
    if target not in VOCABULARY:
        raise ValueError(f"unknown target token {target!r}")
    weights = {"cup": (1, 2, 1), "pot": (1, 2, -1)}.get(target, (0, 0, 0))
    return AffineHead(torch.tensor(weights, dtype=DTYPE), 0.0)


def sequence_model(target: str) -> Decomposition[X, Z, Y]:
    head = vocabulary_row(target)
    return Decomposition(token_states, lambda z: head(z[-1]))
