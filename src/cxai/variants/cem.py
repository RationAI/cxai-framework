"""CEM at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.vector import Suffix
from cxai.variants._parts import bottleneck

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "positive and negative embedding pairs (2m, k)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one embedding pair (2m,)"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one embedding pair (2m,))"
]


class CEM(Method[X, Z, Y, W]):
    def __init__(self, h, k, gate, classifier):
        def score(w):
            p = torch.stack([gate(v, i) for i, v in enumerate(w.unbind(-1))])
            positive, negative = w.chunk(2, dim=0)
            return classifier((positive * p + negative * (1 - p)).T.reshape(-1))

        super().__init__(**bottleneck(h, Suffix(score), k, sigma=gate))
