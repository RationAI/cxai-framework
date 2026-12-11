"""Appendix C additions to the published ICE construction."""

from collections.abc import Callable
from functools import partial

from torch import Tensor

from cxai.catalogue.spatial import FixedImageGrid, magnitude, spatial_max, spatial_sum
from cxai.extensions import Chosen, FromArchitecture, Principled
from cxai.extensions.from_attribution import relevance_from_localized_attribution
from cxai.extensions.from_localization import activation_from_localization
from cxai.variants.ice import ICE


def extend_ice(
    method: ICE,
    *,
    size: tuple[int, int],
    alpha: Callable[[Tensor], float] = spatial_max,
    enabled: bool = True,
) -> None:
    """Extend a configured ICE instance on a fixed input grid.

    MAX reads occurrence from each published mask and MEAN reads coverage.
    The pooled class head supplies the cell contributions for localization.
    """
    if not callable(alpha):
        raise TypeError("alpha must be a callable concept aggregator")
    grid = FixedImageGrid(size)
    concept_mask = partial(method.ell.apply, size=grid.size)
    activation = activation_from_localization(concept_mask, alpha)
    attribution_map = grid.transfer_from(method.representations, method.phi.per_cell)

    method.install_extension(
        Principled(sigma=activation, alpha=alpha),
        FromArchitecture(
            target="f_A", ell_attr=attribution_map, alpha_attr=spatial_sum
        ),
        Chosen(target="f_A", tau=magnitude),
        relevance_from_localized_attribution(method, magnitude),
        validate_input=grid.check,
        enabled=enabled,
    )
