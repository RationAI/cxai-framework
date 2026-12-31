"""FACE at the fitted inference decomposition."""

from collections.abc import Callable

from cxai.components.definitions import Parameter
from cxai.components.detectors import (
    ProbabilityHead,
)
from cxai.components.dictionaries import LinearDictionary
from cxai.framework import Method
from cxai.spaces import Space


class FACE(Method):
    """FACE.

    Pool the spatial features before changing coordinates. The head returns the
    entire probability distribution.

    Family: Unsupervised post hoc

    Citation: <https://proceedings.neurips.cc/paper_files/paper/2025/hash/3e59c3d09840b4e40a21a1f2ea771f89-Abstract-Conference.html>
    """

    X = Space.IMAGE
    Y = Space.DISTRIBUTION
    Z = Space.VECTOR
    Vi = Space.REAL

    features = Parameter(Callable)
    g = Parameter(ProbabilityHead)
    dictionary = Parameter(LinearDictionary)

    def __init__(
        self, features: Callable, g: ProbabilityHead, dictionary: LinearDictionary
    ):
        super().__init__(
            features=features, g=g, dictionary=dictionary, bound=dict(h=self.h)
        )

    def h(self, x):
        return self.features(x).mean((0, 1))

    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
