"""Concept-logit bottleneck of Koh et al. (2020), https://proceedings.mlr.press/v119/koh20a.html."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.channels import AffineHead, coordinate, identity, sigmoid
from cxai.catalogue.model import Layer
from cxai.framework import Decomposition
from cxai.inventory import Derived

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "k named concept logits (k,)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one named concept logit, scalar ()"]
W: TypeAlias = Annotated[Tensor, "k named concept logits (k,)"]


class CBMLogits(Method[X, Z, Y, W]):
    """The classifier consumes all k named concept logits; sigmoid reports their presences."""

    def __init__(self, concept_logits: Callable[[X], Z], head: AffineHead):
        super().__init__(
            model=Decomposition(Layer(concept_logits), head),
            k=len(head.weight),
            pi=coordinate,
            sigma=sigmoid,
            split=lambda w: w.unbind(-1),
            collect=lambda values: torch.stack(values, dim=-1),
            **Derived(E=identity, D=identity),
        )
