"""Sufficient recovery conditions on the fitted operations, independent of method names."""

from functools import partial

import torch

from cxai.catalogue.channels import AffineHead, identity
from cxai.catalogue.definitions import Attribute, Parameter
from cxai.catalogue.detectors import (
    ComponentMeans,
    MaxHead,
    RuleGate,
    component_terms,
    response_weight_pairs,
    sum_products,
)
from cxai.catalogue.dictionaries import LeftInverse, Subspaces, sum_components
from cxai.catalogue.model import ReferenceSum, reference_sum
from cxai.catalogue.rules import Minimum
from cxai.catalogue.spatial import GAP, NMF, MeanContribution
from cxai.catalogue.tokens import class_terms
from cxai.catalogue.vector import Suffix
from cxai.constructions import AffineTerms, affine_bias


def declared_coupling(cls):
    """Match parameter references, independent of any fitted numbers."""
    head, phi, rho = cls.g, cls.phi, cls.rho
    if isinstance(phi, Attribute) and phi.owner.kind is RuleGate:
        if (
            phi == phi.owner.literals
            and head == phi.owner.predict
            and cls.D is identity
            and type(rho) is Minimum
        ):
            return "gated-minimum"
        return ""

    if not (
        isinstance(head, Parameter)
        and isinstance(rho, ReferenceSum)
        and rho.reference == head.bias
        and isinstance(cls.D, Attribute)
        and cls.D.name == "decode"
    ):
        return ""
    decoder = cls.D.owner
    if isinstance(phi, AffineTerms):
        if (
            head.kind is AffineHead
            and decoder.kind is NMF
            and phi.head is head
            and phi.decoder == cls.D
        ):
            return "matched-terms"
        return ""
    if head.kind is not GAP:
        return ""
    if (
        decoder.kind is NMF
        and isinstance(phi, MeanContribution)
        and phi.dictionary == decoder.U
        and phi.head is head
    ):
        return "matched-terms"
    if (
        decoder.kind is Subspaces
        and isinstance(phi, ComponentMeans)
        and phi.weight == head.weight
    ):
        return "matched-terms"
    return ""


def _recovers_induced(method):
    phi, rho, head, decode = method.phi, method.rho, method.g, method.D
    if phi is None or rho is None or decode is None:
        return False
    gate = getattr(phi, "__self__", None)
    if isinstance(gate, RuleGate):
        return (
            phi == gate.literals
            and decode is identity
            and head == gate.predict
            and type(rho) is Minimum
        )
    if phi is response_weight_pairs:
        return (
            decode is identity
            and isinstance(head, Suffix)
            and head.head is sum_products
            and rho is sum_products
        )
    if isinstance(rho, ReferenceSum):
        bias = rho.reference
    elif (
        isinstance(rho, partial)
        and rho.func is reference_sum
        and not rho.args
        and not rho.keywords.keys() - {"reference"}
    ):
        bias = rho.keywords.get("reference", 0)
    else:
        return False
    if isinstance(phi, AffineTerms):
        return (
            phi.head is head
            and phi.decoder is decode
            and bool(bias == affine_bias(method))
        )
    owner = getattr(decode, "__self__", None)
    if (
        isinstance(owner, LeftInverse)
        and decode == owner.decode
        and isinstance(head, AffineHead)
    ):
        weights = owner.inverse @ head.weight
        return (
            isinstance(phi, partial)
            and phi.func is class_terms
            and isinstance(phi.keywords.get("weights"), torch.Tensor)
            and torch.equal(phi.keywords["weights"], weights)
            and bool(bias == head.bias - owner.bias @ weights)
        )
    if not isinstance(head, (GAP, AffineHead, MaxHead)) or bias != head.bias:
        return False
    if isinstance(phi, MeanContribution):
        return (
            isinstance(owner, NMF)
            and decode == owner.decode
            and owner.U is phi.dictionary
            and phi.head is head
        )
    if decode is sum_components:
        if isinstance(phi, ComponentMeans):
            return isinstance(head, GAP) and phi.weight is head.weight
        return (
            type(head) is AffineHead
            and isinstance(phi, partial)
            and phi.func is component_terms
            and phi.keywords.get("weight") is head.weight
        )
    if decode is identity:
        return (isinstance(head, MaxHead) and phi == head.terms) or (
            type(head) is AffineHead
            and isinstance(phi, partial)
            and phi.func is class_terms
            and phi.keywords.get("weights") is head.weight
        )
    return False


def recovery_coupling(method):
    """Recognize shared parameters on the fitted operations, even after extension."""
    if not _recovers_induced(method):
        return ""
    if type(method.rho) is Minimum:
        return "gated-minimum"
    if method.rho is sum_products:
        return "paired-products"
    return "matched-terms"


def reconstructs(method):
    owner = getattr(method.E, "__self__", None)
    return (
        (method.E is identity and method.D is identity)
        or (
            isinstance(owner, Subspaces)
            and method.E == owner.encode
            and method.D is sum_components
        )
        or (
            isinstance(owner, LeftInverse)
            and method.E == owner.encode
            and method.D == owner.decode
        )
    )


def guarantees(method, *, assuming=None):
    """Sufficient structural certificates in exact arithmetic, assuming component contracts."""
    from cxai.review import assess

    return assess(method).guarantees(assuming=assuming)
