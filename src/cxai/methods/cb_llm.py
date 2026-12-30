"""Generative CB-LLM, https://lilywenglab.github.io/CB-LLMs/."""

from collections.abc import Callable
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.catalogue.channels import AffineHead, coordinate
from cxai.catalogue.definitions import OnInputs, Parameter, realization
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import identity_readout, last, position_response
from cxai.framework import Realization

Prefix = TypeVar("Prefix")
X: TypeAlias = Annotated[Prefix, "TXT", "nonempty token prefix of length T"]
Z: TypeAlias = Annotated[
    Tensor, "AUX", "final named and auxiliary activations (k + d_aux,)"
]
Y: TypeAlias = Annotated[Tensor, "LOG", "selected next-token logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "N", "one rectified concept response, scalar ()"]
W: TypeAlias = Annotated[Tensor, V, "final named responses (k,)"]


class GenerativeCBLLM(Realization[X, Z, Y, W]):
    """CB-LLM generation.

    Reference:
        https://openreview.net/forum?id=db1WNQ79wx

    Family:
        Supervised ante hoc

    Description:
        The selected vocabulary row reads named rectified coordinates followed by
        auxiliary features. The token map reports each named coordinate throughout the
        prefix.
    """

    token_states = Parameter(Callable)
    g = Parameter(AffineHead)
    k = Parameter(int)

    @realization(Layer)
    def h(self, x):
        return self.token_states(x)[-1]

    pi = coordinate
    sigma_native = identity_readout
    ell_native = OnInputs(
        position_response, lambda self, x, i: (self.token_states(x), i)
    )
    alpha_native = last

    def validate_parameters(self):
        if not 0 < self.k < self.g.k:
            raise ValueError(
                "expected named coordinates followed by auxiliary coordinates"
            )
