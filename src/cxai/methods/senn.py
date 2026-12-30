"""SENN at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import coordinate, identity
from cxai.catalogue.definitions import Compose, Parameter, realization
from cxai.catalogue.detectors import coefficient, response_weight_pairs, sum_products
from cxai.catalogue.model import Layer
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "response and coefficient pairs (2,k)"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "R2", "one response and its local coefficient"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (one response and its local coefficient)",
]


class SENN(Realization[X, Z, Y, W]):
    """SENN.

    Reference:
        https://proceedings.neurips.cc/paper_files/paper/2018/file/3e9f0fc9b2f89e043bc6233994dfcf76-Paper.pdf

    Family:
        Unsupervised ante hoc

    Description:
        Each block contains a response and a coefficient. The native readouts expose
        them separately. Recovery multiplies each pair and sums the products.
    """

    extractor = Parameter(Callable)
    k = Parameter(int)
    h = Layer(extractor)
    g = Suffix(sum_products)
    E = D = identity

    @realization(coordinate)
    def sigma_native(self, v, i):
        return v[0]

    r_native = Compose(coefficient, h)
    phi = response_weight_pairs
    rho = sum_products
