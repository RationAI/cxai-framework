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
from cxai.framework import Method, Realization


class Guarantee(Enum):
    """Only a proved identity is true in a boolean check."""

    GUARANTEED = "guaranteed"
    UNKNOWN = "unknown"
    UNAVAILABLE = "unavailable"

    def __bool__(self):
        return self is Guarantee.GUARANTEED


class Rule(str, Enum):
    """The structural identity that proves recovery."""

    __str__ = str.__str__

    AFFINE = "affine"
    POOLED = "pooled"
    PAIRED = "paired"
    MINIMUM = "minimum"
    FACTORED = "factored"


def is_affine_head(head):
    head = unwrap(head)
    return issubclass(head if isinstance(head, type) else kind(head), AffineScore)


def exact_pair(encoder, decoder):
    """A left inverse is guaranteed only for its own encoder."""
    if encoder is identity:
        return decoder is identity
    source = owner(encoder, "encode")
    return issubclass(kind(source), ExactAutoencoder) and same(decoder, source.decode)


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


def exact_reconstruction(method: type[Method] | Realization) -> Guarantee:
    """Check whether D(E(z)) = z for every admissible latent state.

    The encoder and decoder must be a matched pair. A fitted instance is
    checked using its actual operations, including any replacements.
    """
    decoder = method.D
    if decoder is None:
        return Guarantee.UNAVAILABLE
    if exact_pair(method.E, decoder):
        return Guarantee.GUARANTEED
    return Guarantee.UNKNOWN


def exact_induced_recovery(method: type[Method] | Realization) -> Guarantee:
    """Check whether ρ(Φ(v)) = g(D(v)) for every admissible representation.

    Only the supplied attribution and recovery rules count. Possible
    extensions and additional assumptions do not establish this identity.
    """
    g, d, phi, rho = method.g, method.D, method.phi, method.rho
    if d is None or phi is None or rho is None:
        return Guarantee.UNAVAILABLE
    if recovery_rule(g, d, phi, rho) is not None:
        return Guarantee.GUARANTEED
    return Guarantee.UNKNOWN


def exact_original_recovery(method: type[Method] | Realization) -> Guarantee:
    """Check whether ρ(Φ(E(h(x)))) = f(x) for every admissible input.

    Exact reconstruction and induced recovery suffice. Without a decoder,
    the question still makes sense if Φ and ρ exist, but this proof cannot apply.
    """
    if method.phi is None or method.rho is None:
        return Guarantee.UNAVAILABLE
    if (
        exact_reconstruction(method) is Guarantee.GUARANTEED
        and exact_induced_recovery(method) is Guarantee.GUARANTEED
    ):
        return Guarantee.GUARANTEED
    return Guarantee.UNKNOWN
