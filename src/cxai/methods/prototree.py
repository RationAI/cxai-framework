"""ProtoTree at the fitted inference decomposition."""

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from cxai.components.channels import identity
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import (
    relative_display,
)
from cxai.components.positions import identity_readout
from cxai.framework import Method
from cxai.spaces import Space


class ProtoTree(Method):
    """ProtoTree.

    Each node routes on a maximum patch probability. A path is a sequence of node
    indices and branch directions. Leaf scores are averaged with their path
    probabilities.

    Family: Unsupervised ante hoc

    Citation: <https://arxiv.org/abs/2012.02046>
    """

    X = Space.IMAGE
    Y = Space.UNIT_INTERVAL
    Z = Space.CONCEPTS
    Vi = Space.UNIT_INTERVAL

    patch_probabilities = Parameter(Callable)
    paths = Parameter(Sequence)
    leaf_probabilities = Parameter(Tensor)

    def __init__(
        self, patch_probabilities: Callable, paths: Sequence, leaf_probabilities: Tensor
    ):
        super().__init__(
            patch_probabilities=patch_probabilities,
            paths=paths,
            leaf_probabilities=leaf_probabilities,
            bound=dict(h=self.h, g=self.g),
        )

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
