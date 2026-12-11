"""Single-layer channel conditions of Concept Relevance Propagation (Achtibat et al., 2023)."""

from collections.abc import Callable
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.assembly import Method
from cxai.variants._parts import collect
from cxai.catalogue.channels import (
    ChannelAttribution,
    conditioned_maps,
    coordinate,
    identity,
    signed_field,
)
from cxai.catalogue.definitions import OnInputs
from cxai.catalogue.model import Layer, reference_sum
from cxai.catalogue.spatial import spatial_sum
from cxai.catalogue.vector import Suffix
from cxai.framework import Decomposition
from cxai.inventory import Derived, Published

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "selected layer with k channels (H, W, k)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one channel field (H, W)"]
W: TypeAlias = Annotated[Tensor, "all channel fields (H, W, k)"]


class CRP(Method[X, Z, Y, W]):
    """Condition conservative rules on each channel of one spatial layer.

    to_layer(z) propagates the selected score to its H × W × k layer.
    to_input(x, masked_terms) propagates that channel's seed to RGB.
    """

    def __init__(
        self,
        h: Callable[[X], Z],
        head: Callable[[Z], Y],
        *,
        channels: int,
        to_layer: Callable[[Z], Tensor],
        to_input: Callable[[X, Tensor], Tensor],
    ):
        super().__init__(
            model=Decomposition(Layer(h), Suffix(head)),
            k=channels,
            collect=collect,
            split=lambda w: w.unbind(-1),
            pi=coordinate,
            **Published(
                target="f",
                phi=ChannelAttribution(to_layer),
                rho=reference_sum,
                ell_attr=OnInputs(
                    signed_field,
                    lambda x: (
                        conditioned_maps(x, to_layer(self.latent(x)), to_input),
                    ),
                ),
            ),
            **Derived(target="f", E=identity, D=identity, alpha_attr=spatial_sum),
        )
