"""Assemble typed mathematical objects and evaluate their compositions."""

from collections.abc import Callable
from typing import Generic

from cxai.explanation import Explanation, explain, shared
from cxai.framework import ConceptAutoencoder, Decomposition, W, X, Y, Z
from cxai.inventory import Inventory


class Method(Generic[X, Z, Y, W]):
    """An assembled method. Concept products default to tuples."""

    def __init__(
        self,
        *,
        model: Decomposition[X, Z, Y],
        k: int,
        autoencoder: ConceptAutoencoder[Z, W] | None = None,
        split: Callable | None = None,
        collect: Callable = tuple,
        rho: Callable | None = None,
        **operations: Callable,
    ):
        if k < 1:
            raise ValueError("expected at least one concept")
        if autoencoder is not None:
            if "E" in operations or "D" in operations:
                raise ValueError("supply the autoencoder or its individual operations")
            operations.update(E=autoencoder.E, D=autoencoder.D)
        if rho is not None:
            operations["rho"] = rho
        self._selection = Inventory(h=model.h, g=model.g, **operations)
        self.k = k
        self._split = split
        self._collect = collect
        self._validate_input = None

    def install_extension(
        self,
        additions,
        *other_groups,
        validate_input=None,
        enabled=True,
        alternatives=(),
    ):
        """Install groups of additions to missing components on this instance."""
        self._selection.install(
            additions, *other_groups, enabled=enabled, alternatives=alternatives
        )
        self._validate_input = validate_input

    @property
    def model(self):
        return Decomposition(self.h, self.g)

    def published_inventory(self):
        """Read every original component, including displays with extended alternatives."""
        return self._selection.published_entries()

    @property
    def extended(self):
        return self._selection.enabled

    @extended.setter
    def extended(self, value):
        self._selection.enabled = value

    @property
    def alpha(self):
        """The active concept localization aggregator, when supplied."""
        return self.__getattr__("alpha")

    @alpha.setter
    def alpha(self, aggregate: Callable):
        self._selection.set_alpha(aggregate)

    def inventory(self):
        return self._selection.entries()

    def __getattr__(self, name):
        if name in Inventory.slots or name == "r_dec":
            entry = self._selection.get(name)
            return entry.operation if entry is not None else None
        raise AttributeError(name)

    def _require(self, slot):
        operation = getattr(self, slot)
        if operation is None:
            raise ValueError(f"the current method leaves {slot} unspecified")
        return operation

    @property
    def autoencoder(self) -> ConceptAutoencoder[Z, W] | None:
        if self.E is None or self.D is None:
            return None
        return ConceptAutoencoder(self.E, self.D)

    @shared
    def latent(self, x: X) -> Z:
        if self.extended and self._validate_input:
            self._validate_input(x)
        return self.h(x)

    def predict(self, x: X) -> Y:
        """Original prediction g(h(x))."""
        return self.g(self.latent(x))

    @shared
    def representations(self, x: X) -> W:
        """Joint concept representation C(x), from the encoder or all probes."""
        if self.E is not None:
            return self.E(self.latent(x))
        return self._collect(self._blocks(x))

    @shared
    def _blocks(self, x):
        if self.E is not None and self._split is not None:
            return tuple(self._split(self.representations(x)))
        if self.pi is not None:
            z = self.latent(x)
            return tuple(self.pi(z, i) for i in range(self.k))
        if self.E is not None:
            return self.representations(x)
        raise ValueError("the current method leaves both E and pi unspecified")

    @shared
    def reconstruct(self, x: X) -> Z:
        """Reconstructed latent state D(C(x))."""
        return self._require("D")(self.representations(x))

    def induced_predict(self, x: X) -> Y:
        return self.g(self.reconstruct(x))

    def _native_operation(self, slot):
        operation = self._selection.native(slot)
        if operation is None:
            raise ValueError(f"no native-scale {slot} supplied")
        return operation

    @shared
    def native_scores(self, x: X):
        score = self._native_operation("sigma")
        return self._collect([score(v, i) for i, v in enumerate(self._blocks(x))])

    @shared
    def native_maps(self, x: X):
        localize = self._native_operation("ell")
        return self._collect([localize(x, i) for i in range(self.k)])

    def presences(self, x: X):
        """Apply each activation to its concept block."""
        activate = self._require("sigma")
        if self._selection.get("sigma").native_scale:
            raise ValueError("use native_scores for the unbounded concept response")
        return self._collect([activate(v, i) for i, v in enumerate(self._blocks(x))])

    @shared
    def attributions(self, x: X):
        return self._require("phi")(self.representations(x))

    def recover_from_attributions(self, x: X) -> Y:
        """Evaluate the chosen recovery rule ρ on Φ(C(x))."""
        return self._require("rho")(self.attributions(x))

    @shared
    def relevances(self, x: X):
        """Evaluate r(x), or its supplied factorization τ(Φ(C(x)))."""
        entry = self._selection.get("r")
        if entry and entry.native_scale:
            raise ValueError("use native_relevance for the method's unbounded score")
        if self.r is not None or self.tau is None:
            return self._require("r")(x)
        return self.tau(self.attributions(x))

    def native_relevance(self, x: X):
        return self._native_operation("r")(x)

    def concept_localizations(self, x: X):
        localize = self._require("ell")
        if self._selection.get("ell").native_scale:
            raise ValueError("use native_maps for the unbounded token responses")
        return self._collect([localize(x, i) for i in range(self.k)])

    @shared
    def attribution_localization(self, x: X):
        return self._require("ell_attr")(x)

    def relevance_localization(self, x: X):
        return self._require("ell_rel")(x)

    def explain(self, x: X, *, allow_undefined_maps=False) -> Explanation:
        return explain(self, x, allow_undefined_maps=allow_undefined_maps)
