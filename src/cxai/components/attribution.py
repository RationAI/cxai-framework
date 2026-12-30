"""Block contributions and offsets for affine induced scores."""

from collections.abc import Callable
from dataclasses import dataclass, field

from .definitions import Attribute, Parameter
from .model import ReferenceSum


def unwrap(head):
    """A suffix delegates unchanged. Arbitrary compositions may transform the input."""
    from .vector import Suffix

    return head.head if type(head) is Suffix else head


@dataclass(frozen=True)
class AffineTerms:
    """Apply the linear part of head after decoder to each final-axis block."""

    head: Callable
    decoder: Callable

    def _weighted(self, w):
        """Apply the decoder's transpose to the selected linear functional."""
        from .channels import identity
        from .detectors import component_terms
        from .dictionaries import sum_components

        head = unwrap(self.head)
        if self.decoder is identity:
            return w * head.weight
        if self.decoder is sum_components:
            return component_terms(w, weight=head.weight)
        pullback = getattr(getattr(self.decoder, "__self__", None), "pullback", None)
        if pullback is not None:
            return w * pullback(head.weight)
        return None

    def __call__(self, w):
        from .rules import grad_input

        terms = self._weighted(unwrap(self.head).pool(w))
        if terms is None:
            # Custom affine decoders can use automatic differentiation.
            terms = grad_input(lambda v: self.head(self.decoder(v)), w)
        if terms.ndim == 1:
            return terms
        return terms.reshape(-1, w.shape[-1]).sum(0)


def affine_bias(head, decoder):
    """Evaluate the constant term, including a decoder's translation."""
    head = unwrap(head)
    dictionary = getattr(decoder, "__self__", None)
    return (
        head.bias
        if dictionary is None
        else head.bias + dictionary.score_offset(head.weight)
    )


@dataclass(frozen=True)
class AffineSum(ReferenceSum):
    """Sum the block terms and restore the induced score at zero."""

    head: Callable
    decoder: Callable

    reference: float = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.head, Parameter) and not isinstance(
            self.decoder, Attribute
        ):
            super().__init__(affine_bias(self.head, self.decoder))
