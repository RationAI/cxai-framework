"""FACE at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.methods._parts import product
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "globally pooled feature vector"]
Y: TypeAlias = Annotated[Tensor, "full predicted class distribution"]
V: TypeAlias = Annotated[Tensor, "signed least-squares coefficient"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (signed least-squares coefficient)"
]


class FACE(Realization[X, Z, Y, W]):
    def __init__(self, features, head, dictionary):
        self.features, self.dictionary = features, dictionary
        super().__init__(
            **product(
                lambda x: features(x).mean((0, 1)),
                head,
                len(dictionary.atoms),
                pi=dictionary.probe,
                E=dictionary.encode,
                D=dictionary.decode,
            )
        )
