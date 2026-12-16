"""Concept-logit bottleneck of Koh et al. (2020), https://proceedings.mlr.press/v119/koh20a.html."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead, sigmoid
from cxai.realization import Realization

from ._parts import bottleneck

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "k named concept logits (k,)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one named concept logit, scalar ()"]
W: TypeAlias = Annotated[Tensor, "k named concept logits (k,)"]


class CBMLogits(Realization[X, Z, Y, W]):
    """The classifier consumes all k named concept logits; sigmoid reports their presences."""

    def __init__(self, concept_logits: Callable[[X], Z], head: AffineHead):
        super().__init__(
            **bottleneck(concept_logits, head, len(head.weight), sigma=sigmoid)
        )
