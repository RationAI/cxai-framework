"""LFCBM at the fitted inference decomposition recorded in Appendix B."""

from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.model import reference_sum
from cxai.catalogue.tokens import class_terms
from cxai.inventory import Published
from cxai.variants._parts import bottleneck

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "vector of standardized concept projections"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "standardized concept projection"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (standardized concept projection)"
]


class LFCBM(Method[X, Z, Y, W]):
    def __init__(self, h, head):
        """Supply the fitted concept layer and its affine class head."""
        phi = partial(class_terms, weights=head.weight)
        super().__init__(
            **bottleneck(
                h,
                head,
                len(head.weight),
                **Published(
                    target="f", phi=phi, rho=partial(reference_sum, reference=head.bias)
                ),
            )
        )
