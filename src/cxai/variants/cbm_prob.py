"""CBMProbabilities at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.channels import coordinate, identity
from cxai.catalogue.detectors import Attributes
from cxai.catalogue.positions import identity_readout
from cxai.framework import Decomposition
from cxai.inventory import Derived
from cxai.variants._parts import collect

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "predicted attribute probabilities"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one attribute probability"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one attribute probability)"
]


class CBMProbabilities(Method[X, Z, Y, W]):
    def __init__(self, probabilities, head):
        super().__init__(
            model=Decomposition(Attributes(probabilities), head),
            k=len(head.weight),
            pi=coordinate,
            sigma=identity_readout,
            split=lambda w: w.unbind(-1),
            collect=collect,
            **Derived(E=identity, D=identity),
        )
