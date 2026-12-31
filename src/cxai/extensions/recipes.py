"""Reusable extensions and modifications. Concept blocks occupy the final axis."""

from dataclasses import dataclass
from functools import partial
from math import isfinite
from typing import Callable

import torch

from cxai.components.attribution import AffineSum, AffineTerms
from cxai.components.channels import sigmoid
from cxai.components.definitions import OnInputs, kind, owner
from cxai.components.detectors import norm_map
from cxai.components.dictionaries import Subspaces
from cxai.components.localization import (
    ActivationFromLocalization,
    BlockDisplay,
    check_grid,
    image_size,
)
from cxai.components.model import ReferenceSum, relevance_from_attribution
from cxai.components.positions import replicate
from cxai.components.rules import rational_presence, rescale_native
from cxai.components.spatial import (
    allocate_relevance,
    capped_sum,
    mask,
    spatial_sum,
    transfer,
)
from cxai.components.vector import AffineProbes, ProbeReconstruction


class Recipe:
    """A change declares its outputs and checks the operands it needs."""

    def check(self, method, *, modify=False):
        outputs = self.outputs(method)
        occupied = {name for name in outputs if getattr(method, name) is not None}
        if occupied and not modify:
            raise ValueError(
                f"{sorted(occupied)} already specified. Use modify() to replace a component"
            )
        if modify and not occupied:
            raise ValueError("no component to replace. Use extend() to add components")
        if occupied - {"r", "sigma"}:
            raise ValueError("only bounded activation and relevance can be replaced")

    def applicable(self, method, *, modify=False):
        """Check structural requirements. Fitting still validates numerical inputs."""
        try:
            self.check(method, modify=modify)
        except ValueError:
            return False
        return True


@dataclass(frozen=True)
class FromLocalization(Recipe):
    """Read presence from a bounded display of a single block, on a fixed grid."""

    aggregate: Callable
    size: tuple[int, int] | None = None

    def outputs(self, scope):
        ell = scope.ell
        if self.size is not None:
            if not isinstance(ell, BlockDisplay) or ell.apply is not mask:
                raise ValueError("only a relative image mask accepts a grid here")
            Mask(self.size)
        elif not isinstance(ell, (_BlockLocalization, FixedScaleNorm)):
            raise ValueError("need a display of one block on a fixed grid")
        return dict(sigma=ActivationFromLocalization, alpha=self.aggregate)

    def bind(self, method):
        display = getattr(method.ell, "display", None)
        if self.size is not None:
            display = Mask(self.size)
        if display is None:
            raise ValueError("need a display of one block on a fixed grid")
        return dict(
            sigma=ActivationFromLocalization(display, self.aggregate),
            alpha=self.aggregate,
        )


@dataclass(frozen=True)
class BlockMap(Recipe):
    """Display one concept block as a bounded field."""

    display: Callable

    def outputs(self, scope):
        return dict(ell=self.display)

    def bind(self, method):
        return dict(ell=_BlockLocalization(self.display, method))


@dataclass(frozen=True)
class _BlockLocalization(BlockDisplay):
    def validate_input(self, method, x):
        check_grid(method, x, self.apply)

    @property
    def display(self):
        return self.apply

    def __call__(self, x, i):
        field = super().__call__(x, i)
        if not torch.isfinite(field).all() or field.min() < 0 or field.max() > 1:
            raise ValueError("a bounded concept map must have values in [0, 1]")
        return field


@dataclass(frozen=True)
class Mask:
    """ICE's relative coefficient mask on a fixed input grid."""

    size: tuple[int, int]

    def __post_init__(self):
        if len(self.size) != 2 or min(self.size) < 1:
            raise ValueError("expected a positive height and width for the image grid")

    def __call__(self, field):
        return mask(field, self.size)


@dataclass(frozen=True)
class FixedScaleNorm(Recipe):
    """Bound each cell norm using a fixed positive scale and align to the input."""

    size: tuple[int, int]
    scale: float

    def __post_init__(self):
        if len(self.size) != 2 or min(self.size) < 1:
            raise ValueError("expected a positive height and width for the image grid")
        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("expected a finite positive scale")

    def outputs(self, scope):
        if not issubclass(kind(owner(scope.E, "encode")), Subspaces):
            raise ValueError("a fixed norm display requires spatial subspace blocks")
        return dict(ell=self)

    def bind(self, method):
        return BlockMap(self).bind(method)

    def __call__(self, field):
        t = norm_map(field)
        return replicate(rational_presence(t, scale=self.scale), self.size)


@dataclass(frozen=True)
class AffineAttribution(Recipe):
    """Request exact affine block terms and the corresponding reference sum."""

    def outputs(self, scope):
        from cxai.evaluation.guarantees import is_affine_decoder, is_affine_head

        if not is_affine_head(scope.g) or not is_affine_decoder(scope.D):
            raise ValueError("affine attribution requires an affine head and decoder")
        return self.terms(scope.g, scope.D)

    @staticmethod
    def terms(head, decoder):
        from cxai.components.attribution import unwrap
        from cxai.components.dictionaries import is_linear_decoder

        rho = (
            ReferenceSum(unwrap(head).bias)
            if is_linear_decoder(decoder)
            else AffineSum(head, decoder)
        )
        return dict(phi=AffineTerms(head, decoder), rho=rho)

    def bind(self, method):
        return self.terms(method.g, method.D)


@dataclass(frozen=True)
class RelevanceFromAttribution(Recipe):
    """Apply a bounded readout to the joint attribution vector."""

    readout: Callable

    def outputs(self, scope):
        if not scope.phi:
            raise ValueError("relevance from attribution requires attribution terms")
        if scope.tau:
            raise ValueError("the attribution already has a relevance readout")
        return dict(tau=self.readout, r=relevance_from_attribution)

    def bind(self, method):
        return dict(
            tau=self.readout,
            r=OnInputs(
                relevance_from_attribution,
                lambda x: (method.representations(x), method.phi, self.readout),
            ),
        )


class RescaleNativeActivation(Recipe):
    """Retain the native scalar and add its invertible arctangent rescaling."""

    def outputs(self, scope):
        if scope.sigma_native is None or scope.sigma is not None:
            raise ValueError("expected a native activation without a bounded readout")
        return dict(sigma=partial(rescale_native, scope.sigma_native))

    def bind(self, method):
        return dict(sigma=partial(rescale_native, method.sigma_native))


class SigmoidActivation(Recipe):
    """Read each signed separator margin as a soft presence."""

    def outputs(self, scope):
        if not issubclass(kind(owner(scope.pi, "probe")), AffineProbes):
            raise ValueError("expected signed separator margins")
        return dict(sigma=sigmoid)

    def bind(self, method):
        return dict(sigma=sigmoid)


@dataclass(frozen=True)
class FitProbeDecoder(Recipe):
    """Fit an affine decoder on calibration states using the existing separators."""

    states: torch.Tensor

    @staticmethod
    def supports(method):
        """Check the probe family before choosing calibration data."""
        return issubclass(kind(owner(method.pi, "probe")), AffineProbes)

    def outputs(self, scope):
        if not self.supports(scope):
            raise ValueError("expected a bank of affine separators")
        return dict(D=ProbeReconstruction)

    def bind(self, method):
        probes = method.pi.__self__
        if self.states.ndim != 2 or self.states.shape[1] != probes.directions.shape[1]:
            raise ValueError("calibration states must match the latent dimension")
        decoder = ProbeReconstruction.fit(
            method.representations_from_state, self.states
        )
        return dict(D=decoder.decode)


class PixelRelevance(Recipe):
    """Distribute bounded relevance using the magnitudes of pixel contributions."""

    def outputs(self, scope):
        if not (scope.ell_attr and scope.tau):
            raise ValueError(
                "pixel relevance needs an attribution map and a relevance readout"
            )
        return dict(ell_rel=allocate_relevance, alpha_rel=capped_sum)

    def bind(self, method):
        return dict(
            ell_rel=OnInputs.after(
                allocate_relevance, method.attribution_localization, method.relevances
            ),
            alpha_rel=capped_sum,
        )


class CellContributions(Recipe):
    """Distribute the signed terms of a pooled dictionary over input pixels."""

    def outputs(self, scope):
        if not callable(getattr(scope.phi, "per_cell", None)):
            raise ValueError("expected pooled per-cell dictionary contributions")
        return dict(ell_attr=transfer, alpha_attr=spatial_sum)

    def bind(self, method):
        return dict(
            ell_attr=OnInputs(
                transfer,
                lambda x: (
                    method.phi.per_cell(method.representations(x)),
                    image_size(method, x),
                ),
            ),
            alpha_attr=spatial_sum,
        )
