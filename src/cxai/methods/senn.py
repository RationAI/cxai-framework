"""SENN at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import coordinate
from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.detectors import coefficient, response_weight_pairs, sum_products
from cxai.catalogue.vector import Suffix
from cxai.methods._parts import bottleneck
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "response and coefficient pairs (2,k)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one response and its local coefficient"]
W: TypeAlias = Annotated[
    Tensor,
    "product of k blocks on the final axis (one response and its local coefficient)",
]


class SENN(Realization[X, Z, Y, W]):
    def __init__(self, h, k):
        head = Suffix(sum_products)
        super().__init__(
            **bottleneck(
                h,
                head,
                k,
                native_activation=realization(coordinate)(lambda v, i: v[0]),
                native_relevance=OnInputs.after(coefficient, h),
                phi=response_weight_pairs,
                rho=sum_products,
            )
        )
