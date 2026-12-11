"""CRAFT at the fitted inference decomposition recorded in Appendix B."""

from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import detector_cam
from cxai.catalogue.spatial import NMF
from cxai.catalogue.vector import Suffix
from cxai.variants._parts import product

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "pooled nonnegative feature vector"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "nonnegative coefficient"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (nonnegative coefficient)"
]


class CRAFT(Method[X, Z, Y, W]):
    def __init__(self, features, head, dictionary):
        def h(x):
            return features(x).mean((0, 1))

        nmf = NMF(dictionary)

        def arguments(x, i):
            z = features(x)
            # NNLS is locally linear on a fixed active set. Choose zero derivative at ties.
            w = nmf.encode(z.mean((0, 1)))
            active = w > 0
            gradient = torch.zeros_like(z[0, 0])
            if active[i]:
                inverse = torch.linalg.pinv(dictionary[active])
                gradient = inverse[:, (active[:i]).sum()]
            return z, gradient.expand_as(z) / (z.shape[0] * z.shape[1]), x.shape[:2]

        super().__init__(
            **product(
                h,
                Suffix(head),
                len(dictionary),
                pi=nmf.probe,
                E=nmf.encode,
                D=nmf.decode,
                ell=OnInputs(detector_cam, arguments),
            )
        )
