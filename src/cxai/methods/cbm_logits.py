"""Concept-logit bottleneck of Koh et al. (2020), https://proceedings.mlr.press/v119/koh20a.html."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import AffineHead, identity, sigmoid
from cxai.components.definitions import Parameter
from cxai.components.model import Layer
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Space.CONCEPTS, "k named concept logits (k,)"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.REAL, "one named concept logit, scalar ()"]
W: TypeAlias = Annotated[Tensor, V, "k named concept logits (k,)"]


class CBMLogits(Realization[X, Z, Y, W]):
    """CBM joint.

    The affine classifier consumes concept logits. Applying a sigmoid to each logit
    gives its reported presence.

    Family: Supervised ante hoc

    Citation: <https://proceedings.mlr.press/v119/koh20a.html>
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma = sigmoid
