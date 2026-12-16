"""Cuts for causal models with a position-wise final linear vocabulary head."""

from torch import nn

from cxai.catalogue.channels import AffineHead
from cxai.framework import Decomposition


class LastTokenHead(AffineHead):
    def __call__(self, z):
        return super().__call__(z[-1])


def token_model(hidden, unembedding: nn.Linear, *, target: int) -> Decomposition:
    """Explain one next-token logit. hidden must include the final normalization.

    Retain the whole prefix in the state. Pass a callable on a single unpadded
    prefix returning the exact tensor immediately before the linear head.
    """
    if (
        not isinstance(unembedding, nn.Linear)
        or not 0 <= target < unembedding.out_features
    ):
        raise ValueError("expected a linear unembedding and a valid vocabulary index")

    def h(prefix):
        z = hidden(prefix)
        if (
            z.ndim != 2
            or not len(z)
            or len(z) != len(prefix)
            or z.shape[1] != unembedding.in_features
        ):
            raise ValueError(
                "expected one hidden vector per token in a nonempty prefix"
            )
        return z

    bias = (
        float(unembedding.bias[target].detach())
        if unembedding.bias is not None
        else 0.0
    )
    return Decomposition(
        h, LastTokenHead(unembedding.weight[target].detach().clone(), bias)
    )
