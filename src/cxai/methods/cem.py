"""CEM at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.channels import identity
from cxai.catalogue.definitions import Parameter, realization
from cxai.catalogue.detectors import SigmoidGate
from cxai.catalogue.model import Layer
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "positive and negative embedding pairs (2m, k)"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "R2m", "one embedding pair (2m,)"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one embedding pair (2m,))"
]


class CEM(Realization[X, Z, Y, W]):
    """CEM.

    Reference:
        https://arxiv.org/abs/2209.09056

    Family:
        Supervised ante hoc

    Description:
        A sigmoid gate mixes each pair of concept embeddings. An affine classifier on
        the mixtures need not be affine in the original pairs.
    """

    extractor = Parameter(Callable)
    k = Parameter(int)
    sigma = Parameter(SigmoidGate)
    classifier = Parameter(Callable)

    h = Layer(extractor)
    E = D = identity

    @realization(Suffix)
    def g(self, w):
        p = torch.stack([self.sigma(v, i) for i, v in enumerate(w.unbind(-1))])
        positive, negative = w.chunk(2, dim=0)
        return self.classifier((positive * p + negative * (1 - p)).T.reshape(-1))
