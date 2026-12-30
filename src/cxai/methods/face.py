"""FACE at the fitted inference decomposition."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import Parameter, realization
from cxai.catalogue.detectors import (
    ProbabilityHead,
)
from cxai.catalogue.dictionaries import LinearDictionary
from cxai.catalogue.model import Layer
from cxai.framework import Realization

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "VEC", "globally pooled feature vector"]
Y: TypeAlias = Annotated[Tensor, "simplex", "full predicted class distribution"]
V: TypeAlias = Annotated[Tensor, "R", "signed least-squares coefficient"]
W: TypeAlias = Annotated[
    Tensor,
    V,
    "product of k blocks on the final axis (signed least-squares coefficient)",
]


class FACE(Realization[X, Z, Y, W]):
    """FACE.

    Reference:
        https://proceedings.neurips.cc/paper_files/paper/2025/hash/3e59c3d09840b4e40a21a1f2ea771f89-Abstract-Conference.html

    Family:
        Unsupervised post hoc

    Description:
        Pool the spatial features before changing coordinates. The head returns the
        entire probability distribution.
    """

    features = Parameter(Callable)
    g = Parameter(ProbabilityHead)
    dictionary = Parameter(LinearDictionary)

    @realization(Layer)
    def h(self, x):
        return self.features(x).mean((0, 1))

    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
