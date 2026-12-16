"""ProtoPool at the fitted inference decomposition."""

from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.detectors import relative_display
from cxai.catalogue.model import reference_sum
from cxai.catalogue.rules import focal_score
from cxai.catalogue.spatial import field_localizator
from cxai.methods._parts import bottleneck, term_importance
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "patch by concept response tensor"]
Y: TypeAlias = Annotated[Tensor, "selected logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "scalar field over image patches"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (scalar field over image patches)"
]


class ProtoPool(Realization[X, Z, Y, W]):
    def __init__(self, h, head):
        ell = field_localizator(h, relative_display)
        super().__init__(
            **bottleneck(
                h,
                head,
                len(head.weight),
                native_activation=focal_score,
                native_relevance=term_importance(h, head.terms),
                ell=ell,
                phi=head.terms,
                rho=partial(reference_sum, reference=head.bias),
            )
        )
