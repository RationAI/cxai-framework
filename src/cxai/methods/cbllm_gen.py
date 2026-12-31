"""Generative CB-LLM, https://lilywenglab.github.io/CB-LLMs/."""

from collections.abc import Callable

from cxai.components.channels import AffineHead, coordinate
from cxai.components.definitions import Parameter
from cxai.components.positions import (
    CoordinateHistory,
    FinalState,
    identity_readout,
    last,
)
from cxai.framework import Method
from cxai.spaces import Space


class GenerativeCBLLM(Method):
    """CB-LLM generation.

    The selected vocabulary row reads named rectified coordinates followed by
    auxiliary features. The token map reports each named coordinate throughout the
    prefix.

    Family: Supervised ante hoc

    Citation: <https://proceedings.iclr.cc/paper_files/paper/2025/hash/de4ce91dfe56b919ee1c228d6a78f866-Abstract-Conference.html>

    See also the [OpenReview discussion](https://openreview.net/forum?id=db1WNQ79wx).
    """

    X = Space.TEXT
    Y = Space.LOGIT
    Z = Space.WITH_CONTEXT
    Vi = Space.NONNEGATIVE

    token_states = Parameter(Callable)
    g = Parameter(AffineHead)
    k = Parameter(int)

    h = FinalState(token_states)

    pi = coordinate
    sigma_native = identity_readout
    ell_native = CoordinateHistory(token_states)
    alpha_native = last

    def __init__(self, token_states: Callable, g: AffineHead, k: int):
        super().__init__(token_states=token_states, g=g, k=k)

    def validate_parameters(self):
        if not 0 < self.k < self.g.k:
            raise ValueError(
                "expected named coordinates followed by auxiliary coordinates"
            )
