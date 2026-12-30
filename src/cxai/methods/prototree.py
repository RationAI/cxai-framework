"""ProtoTree at the fitted inference decomposition."""

from collections.abc import Callable, Sequence
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import (
    relative_display,
)
from cxai.components.positions import identity_readout
from cxai.framework import Realization
from cxai.spaces import Space

X: TypeAlias = Annotated[Tensor, Space.IMAGE, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[
    Tensor, Space.CONCEPTS, "right-branch probabilities at internal nodes"
]
Y: TypeAlias = Annotated[Tensor, Space.UNIT_INTERVAL, "selected class probability"]
V: TypeAlias = Annotated[Tensor, Space.UNIT_INTERVAL, "maximum patch response in [0,1]"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (maximum patch response in [0,1])"
]


class ProtoTree(Realization[X, Z, Y, W]):
    """ProtoTree.

    Each node routes on a maximum patch probability. A path is a sequence of node
    indices and branch directions. Leaf scores are averaged with their path
    probabilities.

    Family: Unsupervised ante hoc

    Citation: <https://arxiv.org/abs/2012.02046>
    """

    patch_probabilities = Parameter(Callable)
    paths = Parameter(Sequence)
    leaf_probabilities = Parameter(Tensor)

    def k(self):
        return 1 + max(index for path in self.paths for index, _ in path)

    def h(self, x):
        return self.patch_probabilities(x).amax((0, 1))

    def g(self, w):
        terms = []
        for path, leaf in zip(self.paths, self.leaf_probabilities, strict=True):
            mass = w.new_ones(())
            for index, right in path:
                mass = mass * (w[index] if right else 1 - w[index])
            terms.append(mass * leaf)
        return torch.stack(terms).sum()

    E = D = identity
    sigma = identity_readout
    ell = OnInputs(
        relative_display,
        lambda self, x, i: (self.patch_probabilities(x)[..., i], x.shape[:2]),
    )
