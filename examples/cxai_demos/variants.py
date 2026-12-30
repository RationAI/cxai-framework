"""Derived methods for the paper. The spatial examples use the vehicle image grid."""

from cxai import Parameter
from cxai.components import (
    AffineHead,
    ReferenceSum,
    magnitude,
    spatial_max,
    spatial_mean,
)
from cxai.components.attribution import AffineTerms
from cxai.components.localization import ActivationFromLocalization
from cxai.components.rules import minimum_indicator
from cxai.components.spatial import spatial_sum
from cxai.extensions.recipes import (
    CellContributions,
    FixedScaleNorm,
    Mask,
    RelevanceFromAttribution,
    RescaleNativeActivation,
    SigmoidActivation,
)
from cxai.methods import CRAFT, DCR, ICE, MCD, TCAV
from cxai_demos.datasets.vehicles import IMAGE_SIZE


class ICECoverage(ICE):
    alpha = spatial_mean
    sigma = ActivationFromLocalization(Mask(IMAGE_SIZE), alpha)


class ICEOccurrence(ICE):
    alpha = spatial_max
    sigma = ActivationFromLocalization(Mask(IMAGE_SIZE), alpha)


class ExtendedICE(ICECoverage):
    tau = magnitude
    r = RelevanceFromAttribution(tau)
    alpha_attr = spatial_sum
    ell_attr = CellContributions()


class BoundedICE(ICE):
    sigma = RescaleNativeActivation()


class MCDPresence(MCD):
    ell = FixedScaleNorm(size=IMAGE_SIZE, scale=0.5)
    alpha = spatial_max
    sigma = ActivationFromLocalization(ell, alpha)


class SoftTCAV(TCAV):
    sigma = SigmoidActivation()


class AffineCRAFT(CRAFT):
    g = Parameter(AffineHead)


class AttributedCRAFT(AffineCRAFT):
    phi = AffineTerms(AffineCRAFT.g, CRAFT.D)
    rho = ReferenceSum(AffineCRAFT.g.bias)


class LimitingDCR(DCR):
    tau = minimum_indicator
    r = RelevanceFromAttribution(tau)


VARIANTS = (
    ICECoverage,
    ICEOccurrence,
    ExtendedICE,
    BoundedICE,
    MCDPresence,
    SoftTCAV,
    AffineCRAFT,
    AttributedCRAFT,
    LimitingDCR,
)
