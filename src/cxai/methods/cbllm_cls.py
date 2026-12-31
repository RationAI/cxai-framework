"""ClassifierCBLLM at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.attribution import AffineTerms
from cxai.components.channels import AffineHead, identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.model import Layer, ReferenceSum
from cxai.components.positions import identity_readout
from cxai.framework import Method
from cxai.spaces import Space


class ClassifierCBLLM(Method):
    """CB-LLM classification.

    The classifier reads rectified concept coordinates. Its signed class terms
    recover the selected logit after adding the bias.

    Family: Supervised ante hoc

    Citation: <https://proceedings.iclr.cc/paper_files/paper/2025/hash/de4ce91dfe56b919ee1c228d6a78f866-Abstract-Conference.html>
    """

    X = Space.TEXT
    Y = Space.LOGIT
    Z = Space.CONCEPTS
    Vi = Space.NONNEGATIVE

    extractor = Parameter(Callable)
    g = Parameter(AffineHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma_native = identity_readout
    phi = AffineTerms(g, D)
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)

    def __init__(self, extractor: Callable, g: AffineHead):
        super().__init__(extractor=extractor, g=g)
