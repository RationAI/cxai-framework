"""SENN at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.detectors import coefficient, response_weight_pairs, sum_products
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Space.CONCEPTS, "response and coefficient pairs (2,k)"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[
    Tensor, Space.RESPONSE_AND_WEIGHT, "one response and its local coefficient"
]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (one response and its local coefficient)",
]


class SENN(Realization[X, Z, Y, W]):
    """SENN.

    Each block contains a response and a coefficient. The native readouts expose
    them separately. Recovery multiplies each pair and sums the products.

    Family: Unsupervised ante hoc

    Citation: <https://proceedings.neurips.cc/paper_files/paper/2018/file/3e9f0fc9b2f89e043bc6233994dfcf76-Paper.pdf>
    """

    extractor = Parameter(Callable)
    k = Parameter(int)
    h = Layer(extractor)
    E = D = identity

    def sigma_native(self, v, i):
        return v[0]

    r_native = Compose(coefficient, h)
    phi = response_weight_pairs
    rho = sum_products
    g = Suffix(Compose(rho, phi))
