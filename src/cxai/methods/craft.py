"""CRAFT at the fitted inference decomposition."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, TypeAlias

import torch
from torch import Tensor

from cxai.catalogue.channels import AffineHead
from cxai.catalogue.definitions import OnInputs, Parameter, realization
from cxai.catalogue.detectors import detector_cam
from cxai.catalogue.fitting import fit_nmf
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.rules import sobol
from cxai.catalogue.spatial import GAP, NMF
from cxai.catalogue.vector import Suffix
from cxai.framework import Realization
from cxai.methods._parts import image_fields

X: TypeAlias = Annotated[Tensor, "IM", "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "NON", "pooled nonnegative feature vector"]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "N", "nonnegative coefficient"]
W: TypeAlias = Annotated[
    Tensor, V, "product of k blocks on the final axis (nonnegative coefficient)"
]


@realization(Layer)
@dataclass(frozen=True)
class PooledLayer:
    features: Callable

    def __call__(self, x):
        return self.features(x).mean((0, 1))


class CRAFT(Realization[X, Z, Y, W]):
    r"""Concept Recursive Activation FacTorization.

    Reference:
        https://arxiv.org/abs/2211.10154

    Family:
        Unsupervised post hoc

    Description:
        CRAFT encodes a pooled vector by nonnegative least squares.
        The decoder forms $\sum_i C_i u_i$ from dictionary rows $u_i$.
        Sobol indices measure sensitivity to masking coefficients. Their sum need not equal the score.
        The constructor accepts a general scalar head. The fitting helper uses an affine one.
    """

    features = Parameter(Callable)
    g = Parameter(Suffix)
    dictionary = Parameter(NMF)

    h = PooledLayer(features)
    k = dictionary.k
    E = dictionary.encode
    D = dictionary.decode
    sigma_native = identity_readout
    r_native = OnInputs(
        sobol,
        lambda self, x: (
            lambda w: self.g(self.D(w)),
            self.representations(x),
            *self.masks.unbind(),
        ),
    )
    ell = OnInputs(detector_cam, lambda self, x, i: self._cam_inputs(x, i))

    def validate_parameters(self):
        head = self.g.head if isinstance(self.g, Suffix) else self.g
        if (
            isinstance(head, AffineHead)
            and head.weight.shape != self.dictionary.U.shape[1:]
        ):
            raise ValueError(
                "the dictionary and head must use the same feature channels"
            )

    @cached_property
    def masks(self):
        """Reuse the same independent masks across inputs."""
        u = self.dictionary.U
        return torch.rand(
            2,
            128,
            self.k,
            dtype=u.dtype,
            generator=torch.Generator(device=u.device).manual_seed(0),
            device=u.device,
        )

    def _cam_inputs(self, x, i):
        z = self.features(x)
        # NNLS is locally linear on a fixed active set. Choose zero derivative at ties.
        active = self.E(z.mean((0, 1))) > 0
        gradient = torch.zeros_like(z[0, 0])
        if active[i]:
            inverse = torch.linalg.pinv(self.dictionary.U[active])
            gradient = inverse[:, active[:i].sum()]
        size = (
            x.shape[-2:]
            if getattr(self.features, "channels_first", False)
            else x.shape[:2]
        )
        return z, gradient.expand_as(z) / (z.shape[0] * z.shape[1]), size

    @classmethod
    def fit(cls, model, crops, *, k, seed=0, max_iter=500):
        """Use preprocessed fitting crops, one pooled observation per crop."""
        states = (z.mean((0, 1)) for z in image_fields(model, crops))
        dictionary = fit_nmf(states, k, seed=seed, max_iter=max_iter)
        return cls.from_dictionary(model, dictionary)

    @classmethod
    def from_dictionary(cls, model, dictionary):
        if not isinstance(model.g, GAP):
            raise ValueError("CRAFT requires pooled features and a scalar affine head")

        head = AffineHead(model.g.weight, model.g.bias)
        return cls(model.h, Suffix(head) if cls.g.kind is Suffix else head, dictionary)
