"""ProtoPool at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.detectors import (
    FocalHead,
    relative_display,
)
from cxai.components.localization import AlignedDisplay
from cxai.components.model import Layer, ReferenceSum
from cxai.components.rules import focal_score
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


class ProtoPool(Realization[X, Z, Y, W]):
    """ProtoPool.

    With fixed slot assignments, the effective class weights act on each
    prototype’s maximum similarity minus its spatial mean.

    Family: Unsupervised ante hoc

    Citation: <https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3240_ECCV_2022_paper.php>
    """

    extractor = Parameter(Callable)
    g = Parameter(FocalHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = focal_score
    ell = AlignedDisplay(relative_display)
    phi = g.terms
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)
