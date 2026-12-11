"""PIPNet at the fitted inference decomposition recorded in Appendix B."""

from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.detectors import occurrence, relative_display
from cxai.catalogue.model import reference_sum
from cxai.catalogue.spatial import field_localizator
from cxai.inventory import Published
from cxai.variants._parts import bottleneck

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "patch by concept response tensor"]
Y: TypeAlias = Annotated[Tensor, "nonnegative class evidence"]
V: TypeAlias = Annotated[Tensor, "scalar field over image patches"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (scalar field over image patches)"
]


class PIPNet(Method[X, Z, Y, W]):
    def __init__(self, h, head):
        ell = field_localizator(h, relative_display)
        super().__init__(
            **bottleneck(
                h,
                head,
                len(head.weight),
                ell=ell,
                sigma=occurrence,
                **Published(
                    target="f",
                    phi=head.terms,
                    rho=partial(reference_sum, reference=head.bias),
                ),
            )
        )
