"""Concept-logit bottleneck of Koh et al. (2020), https://proceedings.mlr.press/v119/koh20a.html."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead, identity, sigmoid
from cxai.catalogue.definitions import Parameter
from cxai.catalogue.model import Layer
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "k named concept logits (k,)"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "R", "one named concept logit, scalar ()"]
W: TypeAlias = Annotated[Tensor, V, "k named concept logits (k,)"]


class CBMLogits(Realization[X, Z, Y, W]):
    """CBM joint.

    Reference:
        https://proceedings.mlr.press/v119/koh20a.html

    Family:
        Supervised ante hoc

    Description:
        The affine classifier consumes concept logits. Applying a sigmoid to each logit
        gives its reported presence.
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma = sigmoid
