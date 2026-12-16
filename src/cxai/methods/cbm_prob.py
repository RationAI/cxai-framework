"""CBMProbabilities at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.detectors import Attributes
from cxai.catalogue.positions import identity_readout
from cxai.realization import Realization

from ._parts import bottleneck

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "predicted attribute probabilities"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one attribute probability"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one attribute probability)"
]


class CBMProbabilities(Realization[X, Z, Y, W]):
    def __init__(self, probabilities, head):
        super().__init__(
            **bottleneck(
                Attributes(probabilities),
                head,
                len(head.weight),
                sigma=identity_readout,
            )
        )
