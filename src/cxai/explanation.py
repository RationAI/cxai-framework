"""Evaluate the available explanations, sharing intermediate results for one input."""

from ._cache import shared_computations


class UndefinedLocalization(ValueError):
    """The localization rule has no value on this input."""


class Explanation(dict):
    """Available numerical results and any undefined localizations."""

    def __init__(self, **values):
        super().__init__(values)
        self.undefined_maps = {}


def explain(
    method, x, *, allow_undefined_maps=False, concepts_only=False
) -> Explanation:
    """Collect all available explanations for one input, reusing intermediate values.

    Missing components produce no entry. If allow_undefined_maps is true, a
    localization undefined on this input is recorded in result.undefined_maps.
    Set concepts_only to skip the prediction, reconstruction and recovery branches.
    """
    with shared_computations(method, x):
        result = Explanation()
        if not concepts_only:
            result.update(z=method.latent(x), f=method.predict(x))
        has_representation = method.E is not None or method.pi is not None
        slots = method.inventory()
        if has_representation:
            result["C"] = method.representations(x)
            if not concepts_only and method.D is not None:
                result["reconstructed"] = method.reconstruct(x)
                result["f_A"] = method.induced_predict(x)
            if method.phi is not None:
                result["phi"] = method.attributions(x)
                if not concepts_only and method.rho is not None:
                    result["recovered"] = method.recover_from_attributions(x)
            if method._selection.native("sigma") is not None:
                result["native_scores"] = method.native_scores(x)
            if slots["sigma"] and not slots["sigma"].native_scale:
                result["c"] = method.presences(x)
        original_r = method._selection.original_relevance
        if original_r and not original_r.native_scale and slots["r"] is not original_r:
            result["original_relevance"] = original_r.operation(x)
        if method._selection.native("r") is not None:
            result["native_relevance"] = method.native_relevance(x)
        if (method.r is not None and not slots["r"].native_scale) or (
            method.r is None and "phi" in result and method.tau is not None
        ):
            result["r"] = method.relevances(x)
        if method.r_dec is not None:
            result["r_dec"] = method.r_dec(x)
        if method._selection.native("ell") is not None:
            result["native_maps"] = method.native_maps(x)
        localizations = (
            (
                "concept_maps",
                slots["ell"] and not slots["ell"].native_scale,
                method.concept_localizations,
            ),
            ("attribution_maps", method.ell_attr, method.attribution_localization),
            ("relevance_maps", method.ell_rel, method.relevance_localization),
        )
        for key, supplied, localize in localizations:
            if supplied:
                try:
                    result[key] = localize(x)
                except UndefinedLocalization as error:
                    if not allow_undefined_maps:
                        raise
                    result.undefined_maps[key] = str(error)
        return result
