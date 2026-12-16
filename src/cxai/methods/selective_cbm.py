"""SelectiveCBM at the fitted inference decomposition."""

from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.model import reference_sum
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.tokens import class_terms
from cxai.methods._parts import bottleneck
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "rectified similarity excesses"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one nonnegative excess"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one nonnegative excess)"
]


class SelectiveCBM(Realization[X, Z, Y, W]):
    def __init__(self, h, head):
        phi = partial(class_terms, weights=head.weight)
        strength = OnInputs(phi, lambda x: (h(x),))

        @realization(class_terms)
        def importance(x):
            return strength(x).abs()

        super().__init__(
            **bottleneck(
                h,
                head,
                len(head.weight),
                native_activation=identity_readout,
                native_relevance=importance,
                phi=phi,
                rho=partial(reference_sum, reference=head.bias),
            )
        )
