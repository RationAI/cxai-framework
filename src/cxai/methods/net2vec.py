"""Net2Vec at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.definitions import Parameter
from cxai.components.detectors import SegmentProbe, threshold_display
from cxai.components.localization import ThresholdDisplay
from cxai.components.model import Layer
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.spaces import Field, Space


class Net2Vec(Method):
    """Net2Vec.

    A logistic probe reads thresholded feature channels. Display a binary mask by
    applying the zero threshold to its interpolated logits.

    Family: Supervised post hoc

    Citation: <https://arxiv.org/abs/1801.03454>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Field(Space.VECTOR)
    Vi = Field(Space.UNIT_INTERVAL)

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    detector = Parameter(SegmentProbe)
    h = Layer(extractor)
    g = Suffix(head)

    def __init__(self, extractor: Callable, head: Callable, detector: SegmentProbe):
        super().__init__(extractor=extractor, head=head, detector=detector)

    def k(self):
        return len(self.detector.bias)

    pi = detector.probe
    ell = ThresholdDisplay(threshold_display)

    def display(self, v, size, i):
        return threshold_display(v.logit(), size, 0.0)
