"""CRAFT at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.detectors import detector_cam
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.rules import sobol
from cxai.catalogue.spatial import NMF
from cxai.catalogue.vector import Suffix
from cxai.methods._parts import product
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "pooled nonnegative feature vector"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "nonnegative coefficient"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (nonnegative coefficient)"
]


class CRAFT(Realization[X, Z, Y, W]):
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

        # Reuse the same independent masks across inputs.
        masks = torch.rand(
            2,
            128,
            len(dictionary),
            dtype=dictionary.dtype,
            generator=torch.Generator().manual_seed(0),
        ).to(dictionary)

        def arguments_sobol(x):
            return (
                lambda w: head(nmf.decode(w)),
                self.representations(x),
                *masks.unbind(),
            )

        super().__init__(
            **product(
                h,
                Suffix(head),
                len(dictionary),
                pi=nmf.probe,
                native_activation=identity_readout,
                native_relevance=OnInputs(sobol, arguments_sobol),
                E=nmf.encode,
                D=nmf.decode,
                ell=OnInputs(detector_cam, arguments),
            )
        )
