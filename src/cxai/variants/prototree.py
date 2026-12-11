"""ProtoTree at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.detectors import relative_display
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.spatial import field_localizator
from cxai.catalogue.vector import Suffix
from cxai.variants._parts import bottleneck

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "right-branch probabilities at internal nodes"]
Y: TypeAlias = Annotated[Tensor, "selected class probability"]
V: TypeAlias = Annotated[Tensor, "maximum patch response in [0,1]"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (maximum patch response in [0,1])"
]


class ProtoTree(Method[X, Z, Y, W]):
    def __init__(self, patch_probabilities, paths, leaf_probabilities):
        """paths[leaf] contains (internal node index, takes right branch) pairs."""
        self.patch_probabilities = patch_probabilities

        def score(w):
            terms = []
            for path, leaf in zip(paths, leaf_probabilities, strict=True):
                mass = w.new_ones(())
                for index, right in path:
                    mass = mass * (w[index] if right else 1 - w[index])
                terms.append(mass * leaf)
            return torch.stack(terms).sum()

        k = 1 + max(index for path in paths for index, _ in path)
        super().__init__(
            **bottleneck(
                lambda x: patch_probabilities(x).amax((0, 1)),
                Suffix(score),
                k,
                sigma=identity_readout,
                ell=field_localizator(patch_probabilities, relative_display),
            )
        )
