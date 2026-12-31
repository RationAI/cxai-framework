"""CEM at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import identity
from cxai.components.definitions import Parameter
from cxai.components.detectors import MixedHead, SigmoidGate
from cxai.components.model import Layer
from cxai.framework import Method
from cxai.spaces import Space


class CEM(Method):
    """CEM.

    A sigmoid gate mixes each pair of concept embeddings. An affine classifier on
    the mixtures need not be affine in the original pairs.

    Family: Supervised ante hoc

    Citation: <https://arxiv.org/abs/2209.09056>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.CONCEPTS
    Vi = Space.EMBEDDING_PAIR

    extractor = Parameter(Callable)
    k = Parameter(int)
    sigma = Parameter(SigmoidGate)
    classifier = Parameter(Callable)

    h = Layer(extractor)
    E = D = identity

    g = MixedHead(sigma, classifier)

    def __init__(
        self, extractor: Callable, k: int, sigma: SigmoidGate, classifier: Callable
    ):
        super().__init__(extractor=extractor, k=k, sigma=sigma, classifier=classifier)
