"""PIPNet at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import identity
from cxai.catalogue.definitions import Compose, OnInputs, Parameter
from cxai.catalogue.detectors import (
    MaxHead,
    occurrence,
    relative_display,
)
from cxai.catalogue.model import Layer, ReferenceSum
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "W", "patch by concept response tensor"]
Y: TypeAlias = Annotated[Tensor, "EVD", "nonnegative class evidence"]
V: TypeAlias = Annotated[Tensor, "IG", "scalar field over image patches"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (scalar field over image patches)"
]


class PIPNet(Realization[X, Z, Y, W]):
    """PIP-Net.

    Reference:
        https://openaccess.thecvf.com/content/CVPR2023/html/Nauta_PIP-Net_Patch-Based_Intuitive_Prototypes_for_Interpretable_Image_Classification_CVPR_2023_paper.html

    Family:
        Unsupervised ante hoc

    Description:
        Each concept is a patch response field. The head weights spatial maxima after
        thresholding and reports a class evidence score.
    """

    extractor = Parameter(Callable)
    g = Parameter(MaxHead)

    h = Layer(extractor)
    k = g.k
    E = D = identity
    sigma = occurrence
    ell = OnInputs(
        relative_display, lambda self, x, i: (self.latent(x)[..., i], x.shape[:2])
    )
    phi = g.terms
    rho = ReferenceSum(g.bias)
    r_native = Compose(phi, h)
