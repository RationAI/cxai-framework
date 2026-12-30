"""Sufficient conditions for the paper's reviewed families, in exact arithmetic.

Each rule assumes the joint construction contracts in the specification. A dash
means no conclusion. Tests against the adjudicated results are outside this module.
"""

from dataclasses import dataclass

from cxai.framework import Realization

from .specifications import SLOTS, specification, specifications

AFFINE_HEADS = {"affine-head", "pooled-head"}
AFFINE_DECODERS = {
    "pca",
    "identity-decoder",
    "left-inverse-ae",
    "components",
    "nmf",
    "change-coordinates",
    "sparseae",
    "group-ae",
    "fitted-decoder",
}
EXACT_PAIRS = {
    ("coordinate", "identity-decoder"),
    ("left-inverse-ae", "left-inverse-ae"),
    ("subspace", "components"),
}
CONDITIONS = {
    "conservative": "Propagation from the selected output to the channel partition conserves the score up to its offset.",
    "mixed-embeddings": "Use the mixed embeddings as the representation and their affine label head, then add the affine terms.",
    "pre-softmax": "Select a scalar linear logit before softmax and add the affine terms.",
    "affine-head": "Require an affine scalar head on the decoded state and add the affine terms.",
}
CONSTRUCTION = {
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
    condition: str | None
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
    def induced(self):
        return self.rule in ("affine", "pooled", "paired", "minimum")

    @property
    def reason(self):
        return CONDITIONS[self.condition] if self.condition else CONSTRUCTION[self.rule]

    def coding(self):
        """Translate results into the marks used in Appendix D."""

        def mark(established):
            return "y" if established else "-"

        transfer = self.rule == "transfer"
        lower = "T" if transfer else mark(self.recovery)
        exact = "T" if transfer else mark(self.induced)
        affine = mark(self.affine_head and self.affine_decoder)
        if self.condition:
            exact = {"conservative": "S", "affine-head": "H"}.get(self.condition, "A")
        if self.alternative:
            affine = "A"
        elif self.condition == "affine-head":
            affine = "H"
        if self.rule == "residual":
            exact = "-r"
        suffix = "*" if self.native else ""
        leakage = {"-": "-", "y": "B", "=": "B_0", "0": "B_0"}[self.presence]
        return dict(
            fidelity=mark(self.decoder),
            exactState=mark(self.exact_state),
            lipschitz=self.lipschitz,
            affineResidual=mark(self.decoder and self.affine_head),
            lower=lower,
            upper=lower if self.decoder else "-",
            exactScore=exact,
            affineRule=affine,
            presence=self.presence + suffix,
            leakage=leakage + suffix,
        )

    def guarantees(self, *, assuming=None):
        """Apply one explicitly named additional hypothesis in its changed scope."""
        if assuming is not None and self.scope == "fitted":
            raise ValueError("use a method specification for conditional guarantees")
        if assuming is not None and assuming != self.condition:
            raise ValueError(f"Expected {self.condition!r} for this scope")
        exact = self.induced or assuming is not None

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
            rule=self.rule,
            condition=self.condition,
            reason=self.reason,
            extensions=list(self.extensions),
            modifications=list(self.modifications),
            scope=assuming or self.scope,
        )


class FittedAssessment(Assessment):
    scope = "fitted"


class FittedContract:
    """Inspect active bindings. A fitted object need not have a reviewed class."""

    alternative = ""

    def __init__(self, method):
        from cxai.evaluation.guarantees import reconstructs, recovery_coupling

        self.inventory = method.inventory()
        self.method = method
        self.block_display = getattr(method.ell, "display", None)
        self.coupling = recovery_coupling(method)
        self.exact_state = reconstructs(method)
        declaration = vars(type(method)).get("specification")
        self.Y = declaration.Y if declaration else ""
        self.Vi = declaration.Vi if declaration else ""

    def operation(self, field):
        from cxai.catalogue.channels import AffineHead
        from cxai.catalogue.vector import Suffix

        entry = self.inventory[SLOTS[field]]
        if entry is None:
            return None
        op = entry.operation
        if field == "g" and type(op) is Suffix and type(op.head) is AffineHead:
            return "affine-head"
        try:
            return entry.key
        except TypeError:
            # Opaque functions are present but carry no catalogue contract.
            return "custom"

    def native_operation(self, field):
        from cxai.catalogue.definitions import definition_of

        op = getattr(self.method, SLOTS[field] + "_native", None)
        if op is None:
            return None
        try:
            return definition_of(op).key
        except TypeError:
            return "custom"

    def native_only(self, field):
        entry = self.inventory[SLOTS[field]]
        return bool(entry and entry.native_scale)


def assess(method):
    """Apply the same implications to class contracts or concrete bindings."""
    fitted = isinstance(method, Realization)
    s = FittedContract(method) if fitted else specification(method)
    g, e, d, sigma, phi, rho, ell, alpha = (
        s.operation(k) for k in ("g", "Ei", "A", "sigma", "Phi", "rho", "ell", "alpha")
    )
    affine = g in AFFINE_HEADS
    linear_decode = d in AFFINE_DECODERS
    state = s.exact_state if fitted else (e, d) in EXACT_PAIRS
    recovery = bool(phi and rho)
    bound = "-"
    if d and not state:
        bound = "R" if affine or g == "probability-head" else "L"
    rule, condition = "unknown", None
    extensions = []
    modifications = []
    if d and s.coupling == "matched-terms" and rho == "recovery-sum":
        if fitted and phi == "gradinput":
            # The concrete AffineTerms binding includes a checked affine offset.
            affine = linear_decode = True
            rule = "affine"
        elif (
            affine and linear_decode and phi in {"class-term", "allocmean", "gradinput"}
        ):
            rule = "affine"
        elif g in {"max-pooled-head", "focal-head"} and phi == "class-term" and state:
            rule = "pooled"
    elif state and (s.coupling, phi, rho) == (
        "paired-products",
        "paired-contribution",
        "recovery-product",
    ):
        rule = "paired"
    elif state and (s.coupling, phi, rho) == (
        "gated-minimum",
        "rule-relevance",
        "recovery-min",
    ):
        rule = "minimum"
        if not s.operation("tau"):
            modifications.append("minimum-indicator")
    elif state and (s.coupling, phi, rho) == ("propagation", "lrp", "recovery-sum"):
        condition = "conservative"
    elif not phi and not rho and linear_decode:
        if affine:
            rule = "transfer"
            extensions.append("affine-attribution")
        elif s.alternative in {"mixed-embeddings", "pre-softmax"}:
            condition = s.alternative
        elif not fitted and g == "suffix-head" and s.Y == "LOG":
            condition = "affine-head"
    elif phi == "class-term" and not d and not rho and s.coupling == "omitted-residual":
        rule = "residual"

    if e == "decision":
        if not d:
            extensions.append("fitted-decoder")
        if sigma == "indicator":
            modifications.append("sigmoid")
    if phi and (not s.operation("r") or s.native_only("r")) and not s.operation("tau"):
        extensions.append("relevance-from-attribution")
    if (g, e, phi) == ("pooled-head", "nmf", "allocmean") and not s.operation(
        "ellAttr"
    ):
        extensions.append("cell-contributions")

    # Presence determines C for injective scalar activations. It can also
    # suffice for f directly, even when it discards patch locations.
    native = s.native_only("sigma")
    presence = "-"
    if sigma:
        if native:
            extensions.append("invertible-rescaling")
        source = s.native_operation("sigma") if sigma == "rescale-native" else sigma
        injective = source in {"sigmoid", "identity-presence"}
        pooled = state and (g, sigma) in {
            ("max-pooled-head", "occurrence"),
            ("focal-head", "focal-score"),
        }
        presence = "0" if pooled or (injective and state) else "=" if injective else "y"

    # All spatial statements hold at fixed alignment. A supplied score may
    # be readable from a display even when the reverse implication fails.
    block = "unknown" if ell else "unavailable"
    fixed_norm = e == "subspace" and ell == "norm-map" and not s.native_only("ell")
    if (
        fixed_norm
        or (ell, e)
        in {
            ("concept-mask", "nmf"),
            ("concept-mask", "coordinate"),
            ("concept-mask", "segment-probe"),
            ("norm-map", "group-ae"),
        }
        or (ell == "replicate" and s.Vi.endswith("G"))
    ):
        block = "direct"
        if (not sigma or native) and not alpha:
            extensions.append("activation-from-map")
    elif ell == "interpolation" and s.Vi.endswith("G"):
        block = "conditional"
    construction = None
    if e == "subspace" and ell == "norm-map" and not fixed_norm:
        construction = "fixed-scale-norm"
    elif ell == "signed-sum" and e == "coordinate":
        construction = "channel-field"
    elif not ell and e == "similarity-ae":
        construction = "cell-similarities"
    if construction:
        extensions.append(construction)
    score = "unavailable"
    if s.native_operation("sigma") and ell:
        sigma = s.native_operation("sigma")
        score = "unknown"
        if (ell, alpha, sigma) in {
            ("replicate", "spatial-max", "spatial-max"),
            ("replicate", "spatial-last", "identity-presence"),
        }:
            score = "direct"
        if (ell, alpha, sigma) == ("signed-sum", "spatial-sum", "spatial-sum"):
            score = "conditional"
        if ell == "concept-mask" and sigma == "coverage":
            score = "counterexample"
    cls = FittedAssessment if fitted else Assessment
    return cls(
        affine,
        linear_decode,
        state,
        bool(d),
        recovery,
        rule,
        condition,
        bound,
        s.alternative,
        presence,
        native,
        block,
        score,
        construction,
        tuple(extensions),
        tuple(modifications),
    )


def applicable_extensions(method):
    return assess(method).extensions


def applicable_modifications(method):
    return assess(method).modifications


def compare(*methods):
    return {specification(m).key: assess(m) for m in methods or specifications()}
