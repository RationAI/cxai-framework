"""Single-layer channel conditions of Concept Relevance Propagation (Achtibat et al., 2023)."""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.channels import (
    ChannelAttribution,
    conditioned_maps,
    coordinate,
    identity,
    signed_field,
)
from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.model import Layer, reference_sum
from cxai.catalogue.spatial import spatial_sum, stack_concepts
from cxai.catalogue.vector import Suffix
from cxai.framework import Decomposition
from cxai.realization import Realization

X: TypeAlias = Annotated[Tensor, "RGB image (height, width, 3)"]
Z: TypeAlias = Annotated[Tensor, "selected layer with k channels (H, W, k)"]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "one channel field (H, W)"]
W: TypeAlias = Annotated[Tensor, "all channel fields (H, W, k)"]


class CRP(Realization[X, Z, Y, W]):
    """Condition conservative rules on each channel of one spatial layer.

    to_layer(z) propagates the selected score to its H × W × k layer.
    to_input(x, masked_terms) propagates that channel's seed to RGB.
    reference is the constant part of the score kept outside the propagation.
    """

    def __init__(
        self,
        h: Callable[[X], Z],
        head: Callable[[Z], Y],
        *,
        channels: int,
        to_layer: Callable[[Z], Tensor],
        to_input: Callable[[X, Tensor], Tensor],
        reference: float = 0.0,
    ):
        @realization(signed_field)
        def activation_map(x, i):
            layer = self.latent(x)
            seed = layer.new_zeros(layer.shape)
            seed[..., i] = layer[..., i]
            return to_input(x, seed).sum(-1)

        super().__init__(
            model=Decomposition(Layer(h), Suffix(head)),
            k=channels,
            collect=stack_concepts,
            split=lambda w: w.unbind(-1),
            pi=coordinate,
            native_activation=realization(spatial_sum)(lambda v, i: v.sum()),
            native_localization=activation_map,
            native_aggregation=spatial_sum,
            native_relevance=OnInputs.after(ChannelAttribution(to_layer), self.latent),
            phi=ChannelAttribution(to_layer),
            rho=partial(reference_sum, reference=reference),
            ell_attr=OnInputs(
                signed_field,
                lambda x: (conditioned_maps(x, to_layer(self.latent(x)), to_input),),
            ),
            E=identity,
            D=identity,
            alpha_attr=spatial_sum,
        )
