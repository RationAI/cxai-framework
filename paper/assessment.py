"""Collect structural checks, conditional cases and suggestions for the paper."""

from dataclasses import dataclass
from enum import Enum
from functools import partial

from cxai_demos.components import overview, specifications

from cxai import Guarantee, exact_induced_recovery, exact_reconstruction
from cxai.components import (
    channels,
    detectors,
    dictionaries,
    positions,
    rules,
    spatial,
    vector,
)
from cxai.components.attribution import unwrap
from cxai.components.contracts import InjectiveActivation
from cxai.components.definitions import (
    OnInputs,
    Parameter,
    kind,
    owner,
    same,
)
from cxai.components.localization import Aggregate, AlignedDisplay, BlockDisplay
from cxai.components.model import ReferenceSum
from cxai.evaluation.guarantees import (
    Rule,
    is_affine_decoder,
    is_affine_head,
    recovery_rule,
)
from cxai.extensions.recipes import (
    AffineAttribution,
    CellContributions,
    FitProbeDecoder,
    FixedScaleNorm,
    Mask,
    RelevanceFromAttribution,
    RescaleNativeActivation,
    SigmoidActivation,
)
from cxai.framework import Realization
from cxai.spaces import Space


def map_extension(scope):
    """Suggest a map derived from the representation of one concept."""
    ell = scope.binding("ell")
    if isinstance(ell, OnInputs) and ell.apply is detectors.relative_norm:
        return "fixed-scale-norm"
    if (
        isinstance(ell, channels.ChannelMap)
        and same(ell.layer, scope.binding("h"))
        and scope.binding("E") is channels.identity
    ):
        return "channel-field"
    if ell is None and issubclass(
        kind(owner(scope.binding("E"), "encode")), dictionaries.SimilarityDictionary
    ):
        return "cell-similarities"
    return None


def can_add_affine_attribution(method):
    """Check that the proposed block terms would recover the induced score."""
    method = overview(method).method
    recipe = AffineAttribution()
    if not recipe.applicable(method):
        return False
    return recovery_rule(method.g, method.D, **recipe.outputs(method)) is Rule.AFFINE


def applicable_extensions(method):
    """List possible additions without changing existing components."""
    s = overview(method)
    method = s.method
    extensions = []
    if can_add_affine_attribution(method):
        extensions.append("affine-attribution")
    if method.D is None and FitProbeDecoder.supports(method):
        extensions.append("fitted-decoder")
    if RelevanceFromAttribution(spatial.magnitude).applicable(method):
        extensions.append("relevance-from-attribution")
    if CellContributions().applicable(method):
        extensions.append("cell-contributions")
    if RescaleNativeActivation().applicable(method):
        extensions.append("invertible-rescaling")
    # The paper also considers possible readouts after choosing a fixed
    # grid or bounding a native map. These require additional input.
    ell = s.binding("ell")
    if (
        isinstance(ell, (BlockDisplay, FixedScaleNorm))
        and not isinstance(ell, AlignedDisplay)
        and (s.binding("sigma") is None or s.native_only("sigma"))
        and s.binding("alpha") is None
    ):
        extensions.append("activation-from-map")
    if construction := map_extension(s):
        extensions.append(construction)
    return tuple(extensions)


def applicable_modifications(method):
    """List alternative readouts that replace an existing component."""
    s = overview(method)
    modifications = []
    if (
        RelevanceFromAttribution(rules.minimum_indicator).applicable(
            s.method, modify=True
        )
        and recovery_rule(*(s.binding(k) for k in ("g", "D", "phi", "rho")))
        is Rule.MINIMUM
    ):
        modifications.append("minimum-indicator")
    if (
        SigmoidActivation().applicable(s.method, modify=True)
        and s.binding("sigma") is vector.positive_decision
    ):
        modifications.append("sigmoid")
    return tuple(modifications)


class Assumption(str, Enum):
    __str__ = str.__str__

    CONSERVATION = "conservative"
    MIXTURE = "mixed-embeddings"
    LOGIT = "pre-softmax"
    AFFINE = "affine-head"


CONDITIONS = {
    "conservative": "Propagation from the selected output to the channel partition conserves the score up to its offset.",
    "mixed-embeddings": "Use the mixed embeddings as the representation and their affine label head, then add the affine terms.",
    "pre-softmax": "Select a scalar linear logit before softmax and add the affine terms.",
    "affine-head": "Require an affine scalar head on the decoded state and add the affine terms.",
}
CONSTRUCTION = {
    "factored": "The head applies recovery to exactly the supplied terms.",
    "affine": "Apply the linear part of the induced head to each block and add the shared offset once.",
    "pooled": "The head uses pooled responses with the same weights and reference sum.",
    "paired": "The score sums the products of the paired factors.",
    "minimum": "The minimum of the gated literal truths is the class score.",
    "transfer": "The affine induced head permits adding block terms and a reference sum.",
    "residual": "The published recovery also requires an input-dependent residual.",
    "unknown": "No sufficient recovery rule established.",
}


@dataclass(frozen=True)
class Assessment:
    affine_head: bool
    affine_decoder: bool
    exact_state: bool
    decoder: bool
    recovery: bool
    rule: str
    induced: bool
    conditional_rule: str | None
    condition: Assumption | None
    lipschitz: str
    alternative: str
    presence: str
    native: bool
    block_map: str
    score_from_map: str
    map_construction: str | None
    extensions: tuple[str, ...]
    modifications: tuple[str, ...]

    @property
    def reason(self):
        return CONDITIONS[self.condition] if self.condition else CONSTRUCTION[self.rule]


def _conditional(scope, head, decoder, phi, rho):
    """Check the changed target or representation before reporting a conditional result."""

    if (
        isinstance(phi, channels.ChannelAttribution)
        and isinstance(rho, ReferenceSum)
        and decoder is channels.identity
    ):
        # Conservation is an explicit hypothesis about this propagation and reference.
        return Assumption.CONSERVATION, "conserved"
    if phi is not None or rho is not None or not is_affine_decoder(decoder):
        return None, None
    if isinstance(head, detectors.MixedHead) and decoder is channels.identity:
        assumption = Assumption.MIXTURE
    elif issubclass(kind(head), detectors.ProbabilityHead):
        assumption = Assumption.LOGIT
    elif kind(head) is vector.Suffix and scope.method.Y is Space.LOGIT:
        assumption = Assumption.AFFINE
    else:
        return None, None
    restricted = Parameter(channels.AffineHead)
    proof = recovery_rule(
        restricted, decoder, **AffineAttribution.terms(restricted, decoder)
    )
    return (assumption, proof) if proof else (None, None)


def _presence(scope, head, state):
    sigma = scope.binding("sigma") if scope.method.sigma is not None else None
    if sigma is None and RescaleNativeActivation().applicable(scope.method):
        sigma = RescaleNativeActivation().outputs(scope.method)["sigma"]
    if sigma is None:
        return "-"
    if (
        isinstance(sigma, partial)
        and sigma.func is rules.rescale_native
        and len(sigma.args) == 1
        and not sigma.keywords
    ):
        sigma = sigma.args[0]
    if (
        state
        and issubclass(kind(head), detectors.PooledHead)
        and sigma is kind(head).activation
    ):
        return "0"
    if issubclass(kind(sigma), InjectiveActivation):
        return "0" if state else "="
    return "y"


def _localization(scope):
    ell = scope.binding("ell")
    sigma = scope.binding("sigma_native")
    alpha = scope.binding("alpha_native")
    block = "unknown" if ell is not None else "unavailable"
    if isinstance(ell, AlignedDisplay):
        block = "conditional"
    elif isinstance(ell, (BlockDisplay, FixedScaleNorm)):
        block = "direct"
    score = "unavailable" if sigma is None or ell is None else "unknown"
    construction = map_extension(scope)
    same_reduction = isinstance(sigma, Aggregate) and same(alpha, sigma.apply)
    if isinstance(ell, BlockDisplay):
        if ell.apply is channels.identity and same_reduction:
            score = "direct"
        if (
            ell.apply is spatial.mask or isinstance(ell.apply, Mask)
        ) and sigma is rules.coverage:
            # Positive scaling preserves the relative mask but changes the mean.
            score = "counterexample"
    if (
        construction == "channel-field"
        and same_reduction
        and alpha is spatial.spatial_sum
    ):
        score = "conditional"
    if isinstance(ell, positions.CoordinateHistory):
        # Taking the final position and selecting a coordinate commute.
        h = scope.binding("h")
        if (
            isinstance(h, positions.FinalState)
            and same(h.states, ell.states)
            and scope.binding("pi") is channels.coordinate
            and alpha is positions.last
            and sigma is positions.identity_readout
        ):
            score = "direct"
    return block, score, construction


def assess(method):
    """Apply the same implications to class contracts or concrete bindings."""

    s = overview(method)
    method = s.method
    fitted = isinstance(method, Realization)
    g, d, phi, rho = (s.binding(k) for k in ("g", "D", "phi", "rho"))
    affine = is_affine_head(g)
    affine_decode = is_affine_decoder(d)
    state = exact_reconstruction(method) is Guarantee.GUARANTEED
    bound = "-"
    if d is not None and not state:
        bound = "R" if affine or issubclass(kind(g), detectors.ProbabilityHead) else "L"
    proof = recovery_rule(g, d, phi, rho)
    rule = proof or "unknown"
    condition, conditional_rule = (
        (None, None) if fitted else _conditional(s, g, d, phi, rho)
    )
    if can_add_affine_attribution(method):
        rule = "transfer"
    if isinstance(phi, detectors.ProjectedTerms) and d is None and rho is None:
        rule = "residual"
    alternative = ""
    if rule is Rule.POOLED:
        alternative = "pooled"
    elif condition in (Assumption.MIXTURE, Assumption.LOGIT):
        alternative = condition.value

    block, score, construction = _localization(s)
    return Assessment(
        affine_head=affine,
        affine_decoder=affine_decode,
        exact_state=state,
        decoder=d is not None,
        recovery=phi is not None and rho is not None,
        rule=rule,
        induced=exact_induced_recovery(method) is Guarantee.GUARANTEED,
        conditional_rule=conditional_rule,
        condition=condition,
        lipschitz=bound,
        alternative=alternative,
        presence=_presence(s, unwrap(g), state),
        native=s.native_only("sigma"),
        block_map=block,
        score_from_map=score,
        map_construction=construction,
        extensions=applicable_extensions(method),
        modifications=applicable_modifications(method),
    )


def compare(*methods):
    """Compare selected methods, or the entire review when no methods are supplied."""
    return {overview(m).key: assess(m) for m in methods or specifications()}
