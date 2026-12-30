"""CEM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import Parameter
from cxai.components.detectors import MixedHead, SigmoidGate
from cxai.components.model import Layer
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "positive and negative embedding pairs (2m, k)"
]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Space.EMBEDDING_PAIR, "one embedding pair (2m,)"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one embedding pair (2m,))"
]


class CEM(Realization[X, Z, Y, W]):
    """CEM.

    A sigmoid gate mixes each pair of concept embeddings. An affine classifier on
    the mixtures need not be affine in the original pairs.

    Family: Supervised ante hoc

    Citation: <https://arxiv.org/abs/2209.09056>
    """

    extractor = Parameter(Callable)
    k = Parameter(int)
    sigma = Parameter(SigmoidGate)
    classifier = Parameter(Callable)

    h = Layer(extractor)
    E = D = identity

    g = MixedHead(sigma, classifier)
