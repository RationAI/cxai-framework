"""Net2Vec at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.definitions import Parameter
from cxai.components.detectors import SegmentProbe, threshold_display
from cxai.components.localization import ThresholdDisplay
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Realization
from cxai.spaces import Field, Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Field(Space.VECTOR), "spatial feature tensor (H,W,d)"]
Y: TypeAlias = Annotated[Tensor, Space.LOGIT, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[
    Tensor, Field(Space.UNIT_INTERVAL), "cellwise segmentation probability"
]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (cellwise segmentation probability)",
]


class Net2Vec(Realization[X, Z, Y, W]):
    """Net2Vec.

    A logistic probe reads thresholded feature channels. Display a binary mask by
    applying the zero threshold to its interpolated logits.

    Family: Supervised post hoc

    Citation: <https://arxiv.org/abs/1801.03454>
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    detector = Parameter(SegmentProbe)
    h = Layer(extractor)
    g = Suffix(head)

    def k(self):
        return len(self.detector.bias)

    pi = detector.probe
    ell = ThresholdDisplay(threshold_display)

    def display(self, v, size, i):
        return threshold_display(v.logit(), size, 0.0)
