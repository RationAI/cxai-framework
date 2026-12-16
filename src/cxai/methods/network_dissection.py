"""NetworkDissection at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import coordinate
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import threshold_display
from cxai.catalogue.vector import Suffix
from cxai.methods._parts import product
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "spatial feature tensor (H,W,d)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one channel field"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (one channel field)"
]


class NetworkDissection(Realization[X, Z, Y, W]):
    def __init__(self, h, head, levels):
        self.display = lambda v, size, i: threshold_display(v, size, levels[i])
        ell = OnInputs(
            threshold_display, lambda x, i: (h(x)[..., i], x.shape[:2], levels[i])
        )
        super().__init__(
            **product(h, Suffix(head), len(levels), pi=coordinate, ell=ell)
        )
