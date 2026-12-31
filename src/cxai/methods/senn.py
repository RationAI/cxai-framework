"""SENN at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.detectors import coefficient, response_weight_pairs, sum_products
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.spaces import Space


class SENN(Method):
    """SENN.

    Each block contains a response and a coefficient. The native readouts expose
    them separately. Recovery multiplies each pair and sums the products.

    Family: Unsupervised ante hoc

    Citation: <https://proceedings.neurips.cc/paper_files/paper/2018/file/3e9f0fc9b2f89e043bc6233994dfcf76-Paper.pdf>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.CONCEPTS
    Vi = Space.RESPONSE_AND_WEIGHT

    extractor = Parameter(Callable)
    k = Parameter(int)
    h = Layer(extractor)
    E = D = identity

    def __init__(self, extractor: Callable, k: int):
        super().__init__(
            extractor=extractor, k=k, bound=dict(sigma_native=self.sigma_native)
        )

    def sigma_native(self, v, i):
        return v[0]

    r_native = Compose(coefficient, h)
    phi = response_weight_pairs
    rho = sum_products
    g = Suffix(Compose(rho, phi))
