"""CBMProbabilities at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import AffineHead, identity
from cxai.catalogue.definitions import Parameter
from cxai.catalogue.detectors import Attributes
from cxai.catalogue.positions import identity_readout
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "predicted attribute probabilities"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "I", "one attribute probability"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one attribute probability)"
]


class CBMProbabilities(Realization[X, Z, Y, W]):
    """CBM independent.

    Reference:
        https://proceedings.mlr.press/v119/koh20a.html

    Family:
        Supervised ante hoc

    Description:
        The classifier consumes the predicted attribute probabilities directly.
    """

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Attributes(extractor)
    k = g.k
    E = D = identity
    sigma = identity_readout
