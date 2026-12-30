"""FACE at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.components.definitions import Parameter
from cxai.components.detectors import (
    ProbabilityHead,
)
from cxai.components.dictionaries import LinearDictionary
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, Space.VECTOR, "globally pooled feature vector"]
Y: TypeAlias = Annotated[
    Tensor, Space.DISTRIBUTION, "full predicted class distribution"
]
V: TypeAlias = Annotated[Tensor, Space.REAL, "signed least-squares coefficient"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (signed least-squares coefficient)",
]


class FACE(Realization[X, Z, Y, W]):
    """FACE.

    Pool the spatial features before changing coordinates. The head returns the
    entire probability distribution.

    Family: Unsupervised post hoc

    Citation: <https://proceedings.neurips.cc/paper_files/paper/2025/hash/3e59c3d09840b4e40a21a1f2ea771f89-Abstract-Conference.html>
    """

    features = Parameter(Callable)
    g = Parameter(ProbabilityHead)
    dictionary = Parameter(LinearDictionary)

    def h(self, x):
        return self.features(x).mean((0, 1))

    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
