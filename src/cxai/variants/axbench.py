"""AxBench difference-in-means sequence detection, https://arxiv.org/abs/2501.17148."""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias, TypeVar

from torch import Tensor

from cxai.assembly import Method
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.model import Layer
from cxai.catalogue.positions import position_response
from cxai.catalogue.spatial import spatial_max, stack_concepts
from cxai.catalogue.vector import AffineProbes, Suffix
from cxai.framework import Decomposition
from cxai.inventory import Entry

Prefix = TypeVar("Prefix")
X: TypeAlias = Annotated[Prefix, "nonempty token prefix of length T"]
Z: TypeAlias = Annotated[Tensor, "all token states (T, d)"]
Y: TypeAlias = Annotated[Tensor, "selected next-token logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one concept response per token (T,)"]
W: TypeAlias = Annotated[Tensor, "token-by-concept responses (T, k)"]


class AxBenchDiM(Method[X, Z, Y, W]):
    """Project every token on each normalized difference of supplied concept-state means."""

    def __init__(
        self,
        token_states: Callable[[X], Z],
        suffix: Callable[[Z], Y],
        *,
        positive: Tensor,
        comparison: Tensor,
    ):
        if positive.shape != comparison.shape or positive.ndim != 2:
            raise ValueError("expected matching concept × feature mean matrices")
        self.probes = AffineProbes(
            positive - comparison, positive.new_zeros(len(positive))
        )
        maximum = partial(spatial_max, dim=0)
        super().__init__(
            model=Decomposition(Layer(token_states), Suffix(suffix)),
            k=len(positive),
            collect=partial(stack_concepts, like=positive),
            split=lambda w: w.unbind(-1),
            pi=self.probes.probe,
            sigma=Entry(
                OnInputs(maximum, lambda v, i: (v,)), "published", native_scale=True
            ),
            ell=Entry(
                OnInputs(position_response, lambda x, i: (self.representations(x), i)),
                "published",
                native_scale=True,
            ),
            alpha=Entry(maximum, "published", native_scale=True),
        )
