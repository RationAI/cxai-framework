"""Sufficient recovery conditions on the fitted operations, independent of method names."""

from functools import partial

import torch

from cxai.catalogue.channels import AffineHead, identity
from cxai.catalogue.detectors import (
    MaxHead,
    RuleGate,
    component_means,
    component_terms,
    response_weight_pairs,
    sum_products,
)
from cxai.catalogue.dictionaries import LeftInverse, Subspaces, sum_components
from cxai.catalogue.model import reference_sum
from cxai.catalogue.rules import rule_recovery, rule_terms
from cxai.catalogue.spatial import GAP, NMF, MeanContribution
from cxai.catalogue.tokens import class_terms
from cxai.catalogue.vector import Suffix
from cxai.constructions import AffineTerms, affine_bias


def _recovers_induced(method):
    phi, rho, head, decode = method.phi, method.rho, method.g, method.D
    if phi is None or rho is None or decode is None:
        return False
    if isinstance(phi, partial) and phi.func is rule_terms:
        return (
            decode is identity
            and len(phi.args) == 1
            and isinstance(phi.args[0], RuleGate)
            and isinstance(head, Suffix)
            and head.head == phi.args[0].predict
            and rho is rule_recovery
        )
    if phi is response_weight_pairs:
        return (
            decode is identity
            and isinstance(head, Suffix)
            and head.head is sum_products
            and rho is sum_products
        )
    if not isinstance(rho, partial) or rho.func is not reference_sum:
        return False
    bias = rho.keywords.get("reference", 0)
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
        return (
            isinstance(phi, partial)
            and phi.keywords.get("weight") is head.weight
            and (
                (type(head) is AffineHead and phi.func is component_terms)
                or (isinstance(head, GAP) and phi.func is component_means)
            )
        )
    if decode is identity:
        return (isinstance(head, MaxHead) and phi == head.terms) or (
            type(head) is AffineHead
            and isinstance(phi, partial)
            and phi.func is class_terms
            and phi.keywords.get("weights") is head.weight
        )
    return False


def guarantees(method):
    """Sufficient structural certificates in exact arithmetic, assuming component contracts."""

    owner = getattr(method.E, "__self__", None)
    state = (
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
    induced = _recovers_induced(method)

    def status(available, proved):
        return "guaranteed" if proved else "unknown" if available else "unavailable"

    recovery = method.phi is not None and method.rho is not None
    return {
        "exact_reconstruction": status(method.D is not None, state),
        "exact_induced_recovery": status(recovery and method.D is not None, induced),
        "exact_original_recovery": status(recovery, state and induced),
    }
