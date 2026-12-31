"""CRAFT at the fitted inference decomposition."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import torch

from cxai.components.channels import AffineHead
from cxai.components.definitions import OnInputs, Parameter
from cxai.components.detectors import detector_cam
from cxai.components.fitting import fit_nmf
from cxai.components.positions import identity_readout
from cxai.components.rules import sobol
from cxai.components.spatial import GAP, NMF
from cxai.components.vector import Suffix
from cxai.framework import Method
from cxai.methods._parts import image_fields
from cxai.spaces import Space


@dataclass(frozen=True)
class PooledLayer:
    features: Callable

    def __call__(self, x):
        return self.features(x).mean((0, 1))


class CRAFT(Method):
    """CRAFT.

    CRAFT encodes a pooled vector by nonnegative least squares.
    The decoder sums the dictionary rows weighted by their coefficients.
    Sobol indices measure sensitivity to masking coefficients. Their sum need not equal the score.
    The constructor accepts a general scalar head. The fitting helper uses an affine one.

    Family: Unsupervised post hoc

    Citation: <https://arxiv.org/abs/2211.10154>
    """

    X = Space.IMAGE
    Y = Space.LOGIT
    Z = Space.NONNEGATIVE_VECTOR
    Vi = Space.NONNEGATIVE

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

    def __init__(self, features: Callable, g: Suffix, dictionary: NMF):
        super().__init__(features=features, g=g, dictionary=dictionary)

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

    def fit_state(self):
        return self.dictionary.state_dict()

    @classmethod
    def from_fit_state(cls, model, state):
        return cls.from_dictionary(model, NMF(**state))
