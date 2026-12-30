"""ProtoPNet at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.detectors import (
    MaxHead,
    occurrence,
    relative_display,
)
from cxai.components.localization import AlignedDisplay
from cxai.components.model import Layer, ReferenceSum
from cxai.framework import Realization
from cxai.spaces import Field, Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Space.CONCEPTS, "patch by concept response tensor"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected logit, scalar ()"]
V: TypeAlias = Annotated[
    Tensor, Field(Space.NONNEGATIVE), "scalar field over image patches"
]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (scalar field over image patches)"
]


class ProtoPNet(Realization[X, Z, Y, W]):
    """ProtoPNet.

    The head weights each prototype’s largest patch similarity. The displayed field
    retains the spatial variation of that similarity.

    Family: Unsupervised ante hoc

    Citation: <https://proceedings.neurips.cc/paper/2019/hash/adf7ee2dcf142b0e11888e72b43fcb75-Abstract.html>
    """

    extractor = Parameter(Callable)
    g = Parameter(MaxHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = occurrence
    ell = AlignedDisplay(relative_display)
    phi = g.terms
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)
