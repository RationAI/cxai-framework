"""FACE at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.variants._parts import product

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "globally pooled feature vector"]
Y: TypeAlias = Annotated[Tensor, "full predicted class distribution"]
V: TypeAlias = Annotated[Tensor, "signed least-squares coefficient"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (signed least-squares coefficient)"
]


class FACE(Method[X, Z, Y, W]):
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
