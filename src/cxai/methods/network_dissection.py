"""NetworkDissection at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import coordinate
from cxai.catalogue.definitions import OnInputs, Parameter
from cxai.catalogue.detectors import threshold_display
from cxai.catalogue.model import Layer
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "VECG", "spatial feature tensor (H,W,d)"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "RG", "one channel field"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one channel field)"
]


class NetworkDissection(Realization[X, Z, Y, W]):
    """Network Dissection.

    Reference:
        https://arxiv.org/abs/1704.05796

    Family:
        Supervised post hoc

    Description:
        Each channel is a concept field. Its fitted threshold determines the displayed
        input mask.
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    levels = Parameter(Tensor)
    h = Layer(extractor)
    g = Suffix(head)

    def k(self):
        return len(self.levels)

    pi = coordinate
    ell = OnInputs(
        threshold_display,
        lambda self, x, i: (self.latent(x)[..., i], x.shape[:2], self.levels[i]),
    )

    def display(self, v, size, i):
        return threshold_display(v, size, self.levels[i])
