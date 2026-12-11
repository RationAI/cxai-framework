"""SENN at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import block_terms, coefficient
from cxai.catalogue.vector import Suffix
from cxai.inventory import Entry, Published
from cxai.variants._parts import bottleneck

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "response and coefficient pairs (2,k)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one response and its local coefficient"]
W: TypeAlias = Annotated[
    Tensor,
    "product of k blocks on the final axis (one response and its local coefficient)",
]


class SENN(Method[X, Z, Y, W]):
    def __init__(self, h, k):
        head = Suffix(lambda w: block_terms(w).sum())
        super().__init__(
            **bottleneck(
                h,
                head,
                k,
                r=Entry(OnInputs.after(coefficient, h), "published", True, "f"),
                **Published(target="f", phi=coefficient),
            )
        )
