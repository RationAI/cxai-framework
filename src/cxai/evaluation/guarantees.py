"""Structural proofs on declarations and fitted realizations, in exact arithmetic."""

from enum import Enum

from cxai.components.attribution import AffineSum, AffineTerms, affine_bias, unwrap
from cxai.components.channels import identity
from cxai.components.contracts import (
    AffineScore,
    ExactAutoencoder,
)
from cxai.components.definitions import Attribute, Compose, Parameter, kind, owner, same
from cxai.components.detectors import PooledHead, sum_products
from cxai.components.dictionaries import is_affine_decoder, is_linear_decoder
from cxai.components.model import ReferenceSum
from cxai.components.rules import Minimum


class Rule(str, Enum):
    """The implication used, or the remaining obstacle to recovery."""

    __str__ = str.__str__

    CONSERVED = "conserved"
    AFFINE = "affine"
    POOLED = "pooled"
    PAIRED = "paired"
    MINIMUM = "minimum"
    FACTORED = "factored"
    TRANSFER = "transfer"
    RESIDUAL = "residual"
    UNKNOWN = "unknown"


def is_affine_head(head):
    head = unwrap(head)
    return issubclass(head if isinstance(head, type) else kind(head), AffineScore)


def exact_pair(encoder, decoder):
    """A left inverse is guaranteed only for its own encoder."""
    if encoder is identity:
        return decoder is identity
    source = owner(encoder, "encode")
    return issubclass(kind(source), ExactAutoencoder) and same(decoder, source.decode)


def reconstructs(method):
    return exact_pair(method.E, method.D)


def _matches_reference(head, decoder, rho):
    if isinstance(rho, AffineSum):
        if not same(rho.head, head) or not same(rho.decoder, decoder):
            return False
        if isinstance(head, Parameter) or isinstance(decoder, Attribute):
            return True
    if not isinstance(rho, ReferenceSum):
        return False
    if isinstance(unwrap(head), Parameter) or isinstance(decoder, Attribute):
        return is_linear_decoder(decoder) and same(rho.reference, unwrap(head).bias)
    return bool(rho.reference == affine_bias(head, decoder))


def recovery_rule(head, decoder, phi, rho):
    """Prove rho(phi(v)) = head(decoder(v)) from shared operands, or abstain."""
    if phi is None or rho is None or decoder is None:
        return None
    if isinstance(phi, AffineTerms):
        if (
            same(phi.head, head)
            and same(phi.decoder, decoder)
            and is_affine_head(head)
            and is_affine_decoder(decoder)
            and _matches_reference(head, decoder, rho)
        ):
            return Rule.AFFINE
        return None

    score = unwrap(head)
    if decoder is not identity:
        return None
    if type(score) is Compose and same(score.inner, phi) and same(score.outer, rho):
        # The equality follows from composition. Only the explanation depends on rho.
        if isinstance(rho, Minimum):
            return Rule.MINIMUM
        if rho is sum_products:
            return Rule.PAIRED
        return Rule.FACTORED
    if (
        issubclass(kind(score), PooledHead)
        and same(phi, score.terms)
        and isinstance(rho, ReferenceSum)
    ):
        if same(rho.reference, score.bias) or (
            not isinstance(score, Parameter) and bool(rho.reference == score.bias)
        ):
            return Rule.POOLED
    return None


def guarantees(method, *, assuming=None):
    """Sufficient structural certificates, assuming the component contracts."""
    from cxai.review import assess

    return assess(method).guarantees(assuming=assuming)
