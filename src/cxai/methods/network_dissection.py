"""NetworkDissection at the fitted inference decomposition."""

from collections.abc import Callable

from torch import Tensor

from cxai.components.channels import coordinate
from cxai.components.definitions import Parameter
from cxai.components.detectors import threshold_display
from cxai.components.localization import ThresholdDisplay
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.spaces import Field, Space


class NetworkDissection(Method):
    """Network Dissection.

    Each channel is a concept field. Its fitted threshold determines the displayed
    input mask.

    Family: Supervised post hoc

    Citation: <https://arxiv.org/abs/1704.05796>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Field(Space.VECTOR)
    Vi = Field(Space.REAL)

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    levels = Parameter(Tensor)
    h = Layer(extractor)
    g = Suffix(head)

    def __init__(self, extractor: Callable, head: Callable, levels: Tensor):
        super().__init__(extractor=extractor, head=head, levels=levels)

    def k(self):
        return len(self.levels)

    pi = coordinate
    ell = ThresholdDisplay(threshold_display, levels=levels)

    def display(self, v, size, i):
        return threshold_display(v, size, self.levels[i])
