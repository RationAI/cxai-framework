"""Evaluate the available explanations, sharing intermediate results for one input."""

from contextvars import ContextVar
from functools import wraps

# One explanation can traverse the same composition through several components.
# Share its intermediate values only for this method, input object, and call.
_evaluation = ContextVar("cxai_evaluation", default=None)


def shared(operation):
    @wraps(operation)
    def evaluate(self, x):
        active = _evaluation.get()
        if active is None or active[0] is not self or active[1] is not x:
            return operation(self, x)
        values = active[2]
        if operation not in values:
            values[operation] = operation(self, x)
        return values[operation]

    return evaluate


class UndefinedLocalization(ValueError):
    """The localization rule has no value on this input."""


class Explanation(dict):
    """Numerical results with prediction targets indexed by the same output keys."""

    def __init__(self, **values):
        super().__init__(values)
        self.undefined_maps = {}
        self.targets = {}
        self.output_indices = {}

    def target_label(self, key):
        """Name the entire scalar prediction or the selected coordinate of a vector prediction."""
        target = self.targets.get(key, "")
        if key in self.output_indices:
            return f"{target}[{self.output_indices[key]}]"
        return target


def explain(method, x, *, allow_undefined_maps=False) -> Explanation:
    """Evaluate the compositions supplied by the active inventory."""
    token = _evaluation.set((method, x, {}))
    try:
        result = Explanation(z=method.latent(x), f=method.predict(x))
        has_representation = method.E is not None or method.pi is not None
        slots = method.inventory()
        if has_representation:
            result["C"] = method.representations(x)
            if method.D is not None:
                result["reconstructed"] = method.reconstruct(x)
                result["f_A"] = method.induced_predict(x)
            if method.phi is not None:
                result["phi"] = method.attributions(x)
                if method.rho is not None:
                    result["recovered"] = method.recover_from_attributions(x)
            if method._selection.native("sigma") is not None:
                result["native_scores"] = method.native_scores(x)
            if slots["sigma"] and not slots["sigma"].native_scale:
                result["c"] = method.presences(x)
        native_r = method.published_inventory()["r"]
        if native_r and native_r.native_scale:
            result["native_relevance"] = method.native_relevance(x)
            result.targets["native_relevance"] = native_r.target
        if (method.r is not None and not slots["r"].native_scale) or (
            method.r is None and "phi" in result and method.tau is not None
        ):
            result["r"] = method.relevances(x)
        if method.r_dec is not None:
            result["r_dec"] = method.r_dec(x)
        if method._selection.native("ell") is not None:
            result["native_maps"] = method.native_maps(x)
        localizations = (
            ("concept_maps", slots["ell"] and not slots["ell"].native_scale, method.concept_localizations),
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
        for key, slot in (
            ("phi", "phi"),
            ("recovered", "rho"),
            ("r", "r"),
            ("r_dec", "r_dec"),
            ("attribution_maps", "ell_attr"),
            ("relevance_maps", "ell_rel"),
        ):
            entry = slots.get(slot)
            if key == "r" and entry is None:
                entry = slots.get("tau")
            if key in result and entry and entry.target:
                result.targets[key] = entry.target
                if entry.output_index is not None:
                    result.output_indices[key] = entry.output_index
        return result
    finally:
        _evaluation.reset(token)
