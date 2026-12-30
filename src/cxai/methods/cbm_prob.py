"""CBMProbabilities at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Parameter
from cxai.components.detectors import Attributes
from cxai.components.positions import identity_readout
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Space.CONCEPTS, "predicted attribute probabilities"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.UNIT_INTERVAL, "one attribute probability"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one attribute probability)"
]


class CBMProbabilities(Realization[X, Z, Y, W]):
    """CBM independent.

    The classifier consumes the predicted attribute probabilities directly.

    Family: Supervised ante hoc

    Citation: <https://proceedings.mlr.press/v119/koh20a.html>
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Attributes(extractor)
    k = g.k
    E = D = identity
    sigma = identity_readout
