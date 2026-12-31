"""PIPNet at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.channels import identity
from cxai.components.definitions import Compose, Parameter
from cxai.components.detectors import (
    MaxHead,
    occurrence,
    relative_display,
)
from cxai.components.localization import AlignedDisplay
from cxai.components.model import Layer, ReferenceSum
from cxai.framework import Method
from cxai.spaces import Field, Space


class PIPNet(Method):
    """PIP-Net.

    Each concept is a patch response field. The head weights spatial maxima after
    thresholding and reports a class evidence score.

    Family: Unsupervised ante hoc

    Citation: <https://openaccess.thecvf.com/content/CVPR2023/html/Nauta_PIP-Net_Patch-Based_Intuitive_Prototypes_for_Interpretable_Image_Classification_CVPR_2023_paper.html>
    """

    X = Space.IMAGE
    Y = Space.EVIDENCE
    Z = Space.CONCEPTS
    Vi = Field(Space.UNIT_INTERVAL)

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

    def __init__(self, extractor: Callable, g: MaxHead):
        super().__init__(extractor=extractor, g=g)
