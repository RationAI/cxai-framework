"""DNCBM at the fitted inference decomposition."""

from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.model import reference_sum
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.tokens import class_terms
from cxai.methods._parts import bottleneck, term_importance
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "vector of rectified sparse coefficients"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "rectified sparse coefficient"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (rectified sparse coefficient)"
]


class DNCBM(Realization[X, Z, Y, W]):
    def __init__(self, h, head):
        """Supply the fitted concept layer and its affine class head."""
        phi = partial(class_terms, weights=head.weight)
        super().__init__(
            **bottleneck(
                h,
                head,
                len(head.weight),
                native_activation=identity_readout,
                native_relevance=term_importance(h, phi),
                phi=phi,
                rho=partial(reference_sum, reference=head.bias),
            )
        )
