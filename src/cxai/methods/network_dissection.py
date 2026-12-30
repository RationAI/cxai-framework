"""NetworkDissection at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import coordinate
from cxai.components.definitions import Parameter
from cxai.components.detectors import threshold_display
from cxai.components.localization import ThresholdDisplay
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Realization
from cxai.spaces import Field, Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Field(Space.VECTOR), "spatial feature tensor (H,W,d)"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, Field(Space.REAL), "one channel field"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (one channel field)"
]


class NetworkDissection(Realization[X, Z, Y, W]):
    """Network Dissection.

    Each channel is a concept field. Its fitted threshold determines the displayed
    input mask.

    Family: Supervised post hoc

    Citation: <https://arxiv.org/abs/1704.05796>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    levels = Parameter(Tensor)
    h = Layer(extractor)
    g = Suffix(head)

    def k(self):
        return len(self.levels)

    pi = coordinate
    ell = ThresholdDisplay(threshold_display, levels=levels)

    def display(self, v, size, i):
        return threshold_display(v, size, self.levels[i])
