"""ProtoPNet at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import identity
from cxai.catalogue.definitions import Compose, OnInputs, Parameter
from cxai.catalogue.detectors import (
    MaxHead,
    occurrence,
    relative_display,
)
from cxai.catalogue.model import Layer, ReferenceSum
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "patch by concept response tensor"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "NG", "scalar field over image patches"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (scalar field over image patches)"
]


class ProtoPNet(Realization[X, Z, Y, W]):
    """ProtoPNet.

    Reference:
        https://proceedings.neurips.cc/paper/2019/hash/adf7ee2dcf142b0e11888e72b43fcb75-Abstract.html

    Family:
        Unsupervised ante hoc

    Description:
        The head weights each prototype’s largest patch similarity. The displayed field
        retains the spatial variation of that similarity.
    """

    extractor = Parameter(Callable)
    g = Parameter(MaxHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = occurrence
    ell = OnInputs(
        relative_display, lambda self, x, i: (self.latent(x)[..., i], x.shape[:2])
    )
    phi = g.terms
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)
