"""Net2Vec at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import threshold_display
from cxai.catalogue.vector import Suffix
from cxai.methods._parts import product
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "spatial feature tensor (H,W,d)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "cellwise segmentation probability"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (cellwise segmentation probability)"
]


class Net2Vec(Realization[X, Z, Y, W]):
    def __init__(self, h, head, detector):
        self.display = lambda v, size, i: threshold_display(v.logit(), size, 0.0)
        ell = OnInputs(
            threshold_display,
            lambda x, i: (detector.logits(h(x))[..., i], x.shape[:2], 0.0),
        )
        super().__init__(
            **product(h, Suffix(head), len(detector.bias), pi=detector.probe, ell=ell)
        )
