"""Sufficient conditions on component contracts in exact arithmetic."""

from dataclasses import dataclass
from enum import Enum
from functools import partial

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
    exact_pair,
    is_affine_decoder,
    is_affine_head,
    recovery_rule,
)
from cxai.extensions.recipes import AffineAttribution, FixedScaleNorm, Mask
from cxai.framework import Realization
from cxai.spaces import Space

from .specifications import specification, specifications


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
    rule: Rule
    induced: bool
    conditional_rule: Rule | None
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

    scope = "reviewed"

    @property
    def reason(self):
        return CONDITIONS[self.condition] if self.condition else CONSTRUCTION[self.rule]

    def guarantees(self, *, assuming=None):
        """Apply one explicitly named additional hypothesis in its changed scope."""
        if assuming is not None and self.scope == "fitted":
            raise ValueError("use a method specification for conditional guarantees")
        if assuming is not None and assuming != self.condition:
            raise ValueError(f"Expected {self.condition!r} for this scope")
        exact = self.induced if assuming is None else self.conditional_rule is not None

        def status(available, proved):
            return "guaranteed" if proved else "unknown" if available else "unavailable"

        return dict(
            exact_reconstruction=status(self.decoder, self.exact_state),
            exact_induced_recovery=status(
                self.recovery and self.decoder or exact, exact
            ),
            exact_original_recovery=status(
                self.recovery or exact, exact and self.exact_state
            ),
            rule=self.rule.value,
            condition=self.condition.value if self.condition else None,
            reason=self.reason,
            extensions=list(self.extensions),
            modifications=list(self.modifications),
            scope=assuming or self.scope,
        )


class FittedAssessment(Assessment):
    scope = "fitted"


class FittedContract:
    """Inspect active bindings. A fitted object need not have a reviewed class."""

    def __init__(self, method):
        self.inventory = method.inventory()
        self.method = method

    def binding(self, slot):
        if slot.endswith("_native"):
            return getattr(self.method, slot, None)
        entry = self.inventory[slot]
        return entry.operation if entry else None

    def native_only(self, field):
        entry = self.inventory[field]
        return bool(entry and entry.native_scale)


def _conditional(scope, head, decoder, phi, rho):
    """Check the changed target or representation before reporting a conditional result."""

    if (
        isinstance(phi, channels.ChannelAttribution)
        and isinstance(rho, ReferenceSum)
        and decoder is channels.identity
    ):
        # Conservation is an explicit hypothesis about this propagation and reference.
        return Assumption.CONSERVATION, Rule.CONSERVED
    if phi is not None or rho is not None or not is_affine_decoder(decoder):
        return None, None
    if isinstance(head, detectors.MixedHead) and decoder is channels.identity:
        assumption = Assumption.MIXTURE
    elif issubclass(kind(head), detectors.ProbabilityHead):
        assumption = Assumption.LOGIT
    elif kind(head) is vector.Suffix and scope.Y is Space.LOGIT:
        assumption = Assumption.AFFINE
    else:
        return None, None
    restricted = Parameter(channels.AffineHead)
    proof = recovery_rule(
        restricted, decoder, **AffineAttribution.terms(restricted, decoder)
    )
    return (assumption, proof) if proof else (None, None)


def _presence(scope, head, state):
    sigma = scope.binding("sigma")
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


def _localization(scope, extensions):
    ell = scope.binding("ell")
    sigma = scope.binding("sigma_native")
    alpha = scope.binding("alpha_native")
    block = "unknown" if ell is not None else "unavailable"
    if isinstance(ell, AlignedDisplay):
        block = "conditional"
    elif isinstance(ell, (BlockDisplay, FixedScaleNorm)):
        block = "direct"
        if (
            scope.binding("sigma") is None or scope.native_only("sigma")
        ) and scope.binding("alpha") is None:
            extensions.append("activation-from-map")

    score = "unavailable" if sigma is None or ell is None else "unknown"
    construction = None
    same_reduction = isinstance(sigma, Aggregate) and same(alpha, sigma.apply)
    if isinstance(ell, BlockDisplay):
        if ell.apply is channels.identity and same_reduction:
            score = "direct"
        if (
            ell.apply is spatial.mask or isinstance(ell.apply, Mask)
        ) and sigma is rules.coverage:
            # Positive scaling preserves the relative mask but changes the mean.
            score = "counterexample"
    if isinstance(ell, OnInputs) and ell.apply is detectors.relative_norm:
        construction = "fixed-scale-norm"
    if (
        isinstance(ell, channels.ChannelMap)
        and same(ell.layer, scope.binding("h"))
        and scope.binding("E") is channels.identity
    ):
        construction = "channel-field"
        if same_reduction and alpha is spatial.spatial_sum:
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
    if ell is None and issubclass(
        kind(owner(scope.binding("pi"), "probe")), dictionaries.SimilarityDictionary
    ):
        construction = "cell-similarities"
    if construction:
        extensions.append(construction)
    return block, score, construction


def assess(method):
    """Apply the same implications to class contracts or concrete bindings."""

    fitted = isinstance(method, Realization)
    s = FittedContract(method) if fitted else specification(method)
    g, e, d, sigma, phi, rho = (
        s.binding(k) for k in ("g", "pi", "D", "sigma", "phi", "rho")
    )
    affine = is_affine_head(g)
    affine_decode = is_affine_decoder(d)
    state = exact_pair(s.binding("E"), d)
    bound = "-"
    if d is not None and not state:
        bound = "R" if affine or issubclass(kind(g), detectors.ProbabilityHead) else "L"
    proof = recovery_rule(g, d, phi, rho)
    rule = proof or Rule.UNKNOWN
    condition, conditional_rule = (
        (None, None) if fitted else _conditional(s, g, d, phi, rho)
    )
    extensions = []
    modifications = []
    if rule is Rule.MINIMUM and s.binding("tau") is None:
        modifications.append("minimum-indicator")
    if phi is None and rho is None and affine and affine_decode:
        if recovery_rule(g, d, **AffineAttribution.terms(g, d)):
            rule = Rule.TRANSFER
            extensions.append("affine-attribution")
    if isinstance(phi, detectors.ProjectedTerms) and d is None and rho is None:
        rule = Rule.RESIDUAL
    alternative = ""
    if rule is Rule.POOLED:
        alternative = "pooled"
    elif condition in (Assumption.MIXTURE, Assumption.LOGIT):
        alternative = condition.value

    if issubclass(kind(owner(e, "probe")), vector.AffineProbes):
        if d is None:
            extensions.append("fitted-decoder")
        if sigma is vector.positive_decision:
            modifications.append("sigmoid")
    if (
        phi is not None
        and (s.binding("r") is None or s.native_only("r"))
        and s.binding("tau") is None
    ):
        extensions.append("relevance-from-attribution")
    if callable(getattr(phi, "per_cell", None)) and s.binding("ell_attr") is None:
        extensions.append("cell-contributions")
    native = s.native_only("sigma")
    if native:
        extensions.append("invertible-rescaling")
    block, score, construction = _localization(s, extensions)
    cls = FittedAssessment if fitted else Assessment
    return cls(
        affine_head=affine,
        affine_decoder=affine_decode,
        exact_state=state,
        decoder=d is not None,
        recovery=phi is not None and rho is not None,
        rule=rule,
        induced=proof is not None,
        conditional_rule=conditional_rule,
        condition=condition,
        lipschitz=bound,
        alternative=alternative,
        presence=_presence(s, unwrap(g), state),
        native=native,
        block_map=block,
        score_from_map=score,
        map_construction=construction,
        extensions=tuple(extensions),
        modifications=tuple(modifications),
    )


def applicable_extensions(method):
    """List compatible additions that leave specified components intact."""
    return assess(method).extensions


def applicable_modifications(method):
    """List alternative readouts that replace an existing component."""
    return assess(method).modifications


def compare(*methods):
    """Compare selected methods, or the entire review when no methods are supplied."""
    return {specification(m).key: assess(m) for m in methods or specifications()}
