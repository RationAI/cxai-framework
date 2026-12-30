"""Net2Vec at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs, Parameter
from cxai.catalogue.detectors import SegmentProbe, threshold_display
from cxai.catalogue.model import Layer
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "VECG", "spatial feature tensor (H,W,d)"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "IG", "cellwise segmentation probability"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (cellwise segmentation probability)",
]


class Net2Vec(Realization[X, Z, Y, W]):
    """Net2Vec.

    Reference:
        https://arxiv.org/abs/1801.03454

    Family:
        Supervised post hoc

    Description:
        A logistic probe reads thresholded feature channels. Display a binary mask by
        applying the zero threshold to its interpolated logits.
    """

    extractor = Parameter(Callable)
    head = Parameter(Callable)
    detector = Parameter(SegmentProbe)
    h = Layer(extractor)
    g = Suffix(head)

    def k(self):
        return len(self.detector.bias)

    pi = detector.probe
    ell = OnInputs(
        threshold_display,
        lambda self, x, i: (
            self.detector.logits(self.latent(x))[..., i],
            x.shape[:2],
            0.0,
        ),
    )

    def display(self, v, size, i):
        return threshold_display(v.logit(), size, 0.0)
