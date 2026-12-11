"""Generative CB-LLM, https://lilywenglab.github.io/CB-LLMs/."""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.channels import AffineHead, coordinate
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import identity_readout, last, position_response
from cxai.catalogue.spatial import stack_concepts
from cxai.framework import Decomposition
from cxai.inventory import Entry

Prefix = TypeVar("Prefix")
X: TypeAlias = Annotated[Prefix, "nonempty token prefix of length T"]
Z: TypeAlias = Annotated[Tensor, "final named and auxiliary activations (k + d_aux,)"]
Y: TypeAlias = Annotated[Tensor, "selected next-token logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one rectified concept response, scalar ()"]
W: TypeAlias = Annotated[Tensor, "final named responses (k,)"]


class GenerativeCBLLM(Method[X, Z, Y, W]):
    """The selected vocabulary row reads named rectified coordinates followed by auxiliary features."""

    def __init__(
        self, token_states: Callable[[X], Tensor], head: AffineHead, *, k: int
    ):
        if not 0 < k < head.weight.numel():
            raise ValueError(
                "expected named coordinates followed by auxiliary coordinates"
            )
        self.token_states = token_states
        super().__init__(
            model=Decomposition(Layer(lambda x: token_states(x)[-1]), head),
            k=k,
            collect=partial(stack_concepts, like=head.weight),
            split=lambda w: w.unbind(-1),
            pi=coordinate,
            sigma=Entry(identity_readout, "derived", native_scale=True),
            ell=Entry(
                OnInputs(position_response, lambda x, i: (token_states(x), i)),
                "published",
                native_scale=True,
            ),
            alpha=Entry(last, "derived", native_scale=True),
        )
