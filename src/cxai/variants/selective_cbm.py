"""SelectiveCBM at the fitted inference decomposition recorded in Appendix B."""

from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.model import reference_sum
from cxai.catalogue.tokens import class_terms
from cxai.inventory import Entry, Published
from cxai.variants._parts import bottleneck

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "rectified similarity excesses"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one nonnegative excess"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one nonnegative excess)"
]


class SelectiveCBM(Method[X, Z, Y, W]):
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
                r=Entry(importance, "published", True, "f"),
                **Published(
                    target="f", phi=phi, rho=partial(reference_sum, reference=head.bias)
                ),
            )
        )
