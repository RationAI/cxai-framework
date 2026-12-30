"""ProtoPool at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import identity
from cxai.catalogue.definitions import Compose, OnInputs, Parameter
from cxai.catalogue.detectors import (
    FocalHead,
    relative_display,
)
from cxai.catalogue.model import Layer, ReferenceSum
from cxai.catalogue.rules import focal_score
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "patch by concept response tensor"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "NG", "scalar field over image patches"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (scalar field over image patches)"
]


class ProtoPool(Realization[X, Z, Y, W]):
    """ProtoPool.

    Reference:
        https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3240_ECCV_2022_paper.php

    Family:
        Unsupervised ante hoc

    Description:
        With fixed slot assignments, the effective class weights act on each
        prototype’s maximum similarity minus its spatial mean.
    """

    extractor = Parameter(Callable)
    g = Parameter(FocalHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = focal_score
    ell = OnInputs(
        relative_display, lambda self, x, i: (self.latent(x)[..., i], x.shape[:2])
    )
    phi = g.terms
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)
