"""Manuscript notation. Several implementations can share one printed label."""

from dataclasses import dataclass
from inspect import getdoc

from cxai_demos.references import doc_field

from cxai import methods
from cxai.components import (
    channels,
    cluster,
    detectors,
    dictionaries,
    localization,
    model,
    positions,
    rules,
    spatial,
    tokens,
    vector,
)
from cxai.components.attribution import AffineSum, AffineTerms
from cxai.components.definitions import Compose
from cxai.methods.craft import PooledLayer
from cxai.spaces import Field, Space

FAMILY_CODES = {
    "Supervised ante hoc": "AS",
    "Unsupervised ante hoc": "AU",
    "Supervised post hoc": "PS",
    "Unsupervised post hoc": "PU",
}


def family(spec):
    return FAMILY_CODES[doc_field(spec.method, "Family")]


def title(spec):
    return getdoc(spec.method).splitlines()[0].removesuffix(".")


COLUMNS = dict(
    h="h",
    g="g",
    Ei="pi",
    sigma="sigma",
    A="D",
    r="r",
    Phi="phi",
    rho="rho",
    tau="tau",
    ell="ell",
    alpha="alpha",
    ellAttr="ell_attr",
    alphaAttr="alpha_attr",
    ellRel="ell_rel",
    alphaRel="alpha_rel",
)
COLUMN_NAMES = {slot: column for column, slot in COLUMNS.items()}

SPACE_CODES = {
    Space.IMAGE: "IM",
    Space.MASKED_IMAGE: "MSK",
    Space.GRAPH: "GRAPH",
    Space.TEXT: "TXT",
    Space.WITH_CONTEXT: "AUX",
    Space.NONNEGATIVE_VECTOR: "NON",
    Space.VECTOR: "VEC",
    Space.CONCEPTS: "W",
    Space.LOGIT: "LOG",
    Space.CENTERED_LOGIT: "CLOG",
    Space.EVIDENCE: "EVD",
    Space.DISTRIBUTION: "simplex",
    Space.UNIT_INTERVAL: "I",
    Space.EMBEDDING_AND_TRUTH: "B",
    Space.SUBSPACE: "Hi",
    Space.NONNEGATIVE: "N",
    Space.REAL: "R",
    Space.RESPONSE_AND_WEIGHT: "R2",
    Space.EMBEDDING_PAIR: "R2m",
    Space.BINARY: "bit",
    Field(Space.NONNEGATIVE_VECTOR): "NONG",
    Field(Space.VECTOR): "VECG",
    Field(Space.COEFFICIENT_GROUP): "BiG",
    Field(Space.SUBSPACE): "HiG",
    Field(Space.UNIT_INTERVAL): "IG",
    Field(Space.NONNEGATIVE): "NG",
    Field(Space.REAL): "RG",
}

SPACE_TEX = {
    "I": r"$[0,1]$",
    "simplex": r"$\Delta^{m-1}$",
    "W": r"$\mathcal V$",
    "R": r"$\mathbb R$",
    "R2m": r"$\mathbb R^{2m}$",
    "B": r"$B$",
    "N": r"$\mathbb R_+$",
    "R2": r"$\mathbb R^2$",
    "NG": r"$\mathbb R_+^G$",
    "IG": r"$[0,1]^G$",
    "RG": r"$\mathbb R^G$",
    "HiG": r"$H_i^G$",
    "bit": r"$\{0,1\}$",
    "Hi": r"$H_i$",
    "BiG": r"$B_i^G$",
    "VECG": r"$\mathrm{VEC}^G$",
    "NONG": r"$\mathrm{NON}^G$",
}

# Label, then implementations sharing that label in the paper.
LABELS = {
    "affine-head": ("AFF", channels.AffineHead),
    "allocmean": ("MEAN", spatial.SpatialTerms),
    "attribute-extractor": ("ATTR", detectors.Attributes),
    "change-coordinates": ("LIN", dictionaries.LinearDictionary),
    "class-coefficient": ("COEF", detectors.coefficient),
    "class-term": (
        "TERM",
        tokens.class_terms,
        detectors.ProjectedTerms,
        AffineTerms,
        detectors.component_terms,
        tokens.absolute_terms,
        detectors.MaxHead.terms,
    ),
    "components": ("COMP", dictionaries.sum_components),
    "concept-cam": (
        "CAM",
        detectors.concept_cam,
        methods.IBD.ell_attr,
        methods.MCD.ell_attr,
    ),
    "concept-mask": ("MASK", spatial.mask, detectors.threshold_display),
    "coordinate": ("CP", channels.coordinate, methods.SENN.sigma_native),
    "coverage": ("MEAN", rules.coverage),
    "dcr-gate": ("RG", detectors.RuleGate),
    "decision": ("AFF", vector.AffineProbes),
    "density-sensitivity": (
        "SENS",
        detectors.density_sensitivity,
        methods.CAR.r_native,
    ),
    "detector-gradcam": ("GCAM", detectors.detector_cam),
    "detector-ig": (
        "IG",
        rules.detector_ig,
        methods.CAR.ell_native,
        methods.ClassifSAE.ell_native,
    ),
    "focal-head": ("FOC", detectors.FocalHead),
    "focal-score": ("FOC", rules.focal_score),
    "group-ae": ("GROUP", dictionaries.GroupDictionary),
    "identity-decoder": ("ID", channels.identity),
    "identity-presence": ("ID", positions.IdentityReadout),
    "indicator": ("THR", vector.positive_decision),
    "interpolation": ("INT", detectors.relative_display, detectors.resize),
    "kernel-score": ("KER", detectors.KernelProbe),
    "layer-extractor": (
        "LAY",
        model.Layer,
        positions.FinalState,
        PooledLayer,
        methods.FACE.h,
        methods.ProtoTree.h,
    ),
    "left-inverse-ae": ("LEFT", dictionaries.LeftInverse),
    "lrp": ("LRP", channels.ChannelAttribution),
    "max-pooled-head": ("MP", detectors.MaxHead),
    "nearest": ("NC", cluster.NearestCentre, methods.GCExplainer.pi),
    "nmf": ("NMF", spatial.NMF),
    "norm-map": ("NORM", detectors.norm_map, detectors.relative_norm),
    "occurrence": ("MAX", detectors.occurrence),
    "paired-contribution": ("PAIR", detectors.response_weight_pairs),
    "pooled-head": ("GAP", spatial.GAP),
    "positive-sensitivity": ("POS", vector.positive_sensitivity),
    "probability-head": ("PAFF", detectors.ProbabilityHead),
    "recovery-min": ("MIN", rules.Minimum),
    "recovery-product": ("SP", detectors.sum_products),
    "recovery-sum": (
        "RS",
        model.reference_sum,
        model.ReferenceSum,
        AffineSum,
    ),
    "replicate": (
        "REP",
        positions.CoordinateHistory,
        positions.position_response,
        localization.BlockDisplay,
    ),
    "rule-relevance": ("DCR", detectors.RuleGate.literals),
    "segment-probe": ("SEG", detectors.SegmentProbe),
    "sigmoid": ("SIG", channels.Sigmoid),
    "sigmoid-gate": ("GATE", detectors.SigmoidGate),
    "signed-sum": ("SIGN", channels.signed_field, channels.ChannelMap),
    "similarity-ae": ("SIM", dictionaries.SimilarityDictionary),
    "sobol": ("SOB", rules.sobol),
    "sparseae": ("SAE", dictionaries.SparseDictionary),
    "spatial-last": ("LAST", positions.last),
    "spatial-max": ("MAX", spatial.spatial_max),
    "spatial-sum": ("SUM", spatial.spatial_sum),
    "stored-presence": ("PRES", detectors.LastCoordinate),
    "subspace": ("SUB", dictionaries.Subspaces),
    "suffix-head": (
        "SUF",
        vector.Suffix,
        detectors.MixedHead,
        methods.ProtoTree.g,
    ),
    "support-scores": (
        "SUPP",
        cluster.designated_support,
        detectors.on_support,
        methods.HUMCD.ell_attr,
    ),
    "topk-ae": ("TOP", dictionaries.TopKDictionary),
    "union": ("UNION", rules.union),
}
KEY = {op: key for key, (_, *ops) in LABELS.items() for op in ops}


@dataclass(frozen=True)
class Symbol:
    key: str
    native: bool = False
    grid: bool = False
    absolute: bool = False

    def code(self):
        label = LABELS[self.key][0]
        if self.absolute:
            label = f"|{label}|"
        return label + "G" * self.grid + "~" * self.native


def symbol(op, spec=None, slot=None):
    """Mark cellwise operations and absolute values in printed tables."""
    grid = (
        slot in {"pi", "E", "D"}
        and isinstance(spec.Vi, Field)
        and spec.Z is not Space.CONCEPTS
        and op.implementation
        not in {detectors.SegmentProbe, dictionaries.SimilarityDictionary}
    )
    absolute = (
        isinstance(op.binding, Compose) and op.binding.outer is tokens.absolute_terms
    )
    return Symbol(KEY[op.implementation], op.native, grid, absolute)


def coding(spec, number):
    row = dict(id=f"{number:02d}", method=title(spec))
    for name in ("X", "Y", "Z", "Vi"):
        row[name] = SPACE_CODES[getattr(spec, name)]
    for field, slot in COLUMNS.items():
        entries = spec.entries(slot)
        if field in ("ellRel", "alphaRel") and not entries:
            continue
        row[field] = "/".join(symbol(op, spec, slot).code() for op in entries) or "-"
    return dict(row, family=family(spec))


def marks(result):
    """Translate results into the marks used in Appendix D."""

    def mark(established):
        return "y" if established else "-"

    transfer = result.rule == "transfer"
    lower = "T" if transfer else mark(result.recovery)
    exact = "T" if transfer else mark(result.induced)
    affine = mark(result.affine_head and result.affine_decoder)
    if result.condition:
        exact = {"conservative": "S", "affine-head": "H"}.get(result.condition, "A")
    if result.alternative:
        affine = "A"
    elif result.condition == "affine-head":
        affine = "H"
    if result.rule == "residual":
        exact = "-r"
    suffix = "*" if result.native else ""
    leakage = {"-": "-", "y": "B", "=": "B_0", "0": "B_0"}[result.presence]
    return dict(
        fidelity=mark(result.decoder),
        exactState=mark(result.exact_state),
        lipschitz=result.lipschitz,
        affineResidual=mark(result.decoder and result.affine_head),
        lower=lower,
        upper=lower if result.decoder else "-",
        exactScore=exact,
        affineRule=affine,
        presence=result.presence + suffix,
        leakage=leakage + suffix,
    )
