"""ProtoPool at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.detectors import (
    FocalHead,
    relative_display,
)
from cxai.components.localization import AlignedDisplay
from cxai.components.model import Layer, ReferenceSum
from cxai.components.rules import focal_score
from cxai.framework import Method
from cxai.spaces import Field, Space


class ProtoPool(Method):
    """ProtoPool.

    With fixed slot assignments, the effective class weights act on each
    prototype’s maximum similarity minus its spatial mean.

    Family: Unsupervised ante hoc

    Citation: <https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3240_ECCV_2022_paper.php>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.CONCEPTS
    Vi = Field(Space.NONNEGATIVE)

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

    def __init__(self, extractor: Callable, g: FocalHead):
        super().__init__(extractor=extractor, g=g)
