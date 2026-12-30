"""PIPNet at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.detectors import (
    MaxHead,
    occurrence,
    relative_display,
)
from cxai.components.localization import AlignedDisplay
from cxai.components.model import Layer, ReferenceSum
from cxai.framework import Realization
from cxai.spaces import Field, Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Space.CONCEPTS, "patch by concept response tensor"]
Y: TypeAlias = Annotated[Tensor, Space.EVIDENCE, "nonnegative class evidence"]
V: TypeAlias = Annotated[
    Tensor, Field(Space.UNIT_INTERVAL), "scalar field over image patches"
]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (scalar field over image patches)"
]


class PIPNet(Realization[X, Z, Y, W]):
    """PIP-Net.

    Each concept is a patch response field. The head weights spatial maxima after
    thresholding and reports a class evidence score.

    Family: Unsupervised ante hoc

    Citation: <https://openaccess.thecvf.com/content/CVPR2023/html/Nauta_PIP-Net_Patch-Based_Intuitive_Prototypes_for_Interpretable_Image_Classification_CVPR_2023_paper.html>
    """

    extractor = Parameter(Callable)
    g = Parameter(MaxHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma = occurrence
    ell = AlignedDisplay(relative_display)
    phi = g.terms
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)
