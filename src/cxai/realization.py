"""Assemble typed mathematical objects and evaluate their compositions."""

from collections.abc import Callable
from copy import copy
from typing import Generic

from cxai._cache import shared, shared_encoding
from cxai.catalogue.spatial import stack_concepts
from cxai.constructions import compose
from cxai.framework import (
    Attribution,
    ConceptAutoencoder,
    Decomposition,
    FittedDictionary,
    W,
    X,
    Y,
    Z,
)
from cxai.inventory import Inventory


class Realization(Generic[X, Z, Y, W]):
    """A fitted, possibly partial realization. Tensor blocks use the final axis."""

    def __init__(
        self,
        *,
        model: Decomposition[X, Z, Y],
        k: int | None = None,
        autoencoder: ConceptAutoencoder[Z, W] | FittedDictionary[Z, W] | None = None,
        split: Callable | None = None,
        collect: Callable = tuple,
        activation=None,
        localization=None,
        attribution=None,
        recovery=None,
        relevance=None,
        localize=False,
        native_activation: Callable | None = None,
        native_relevance: Callable | None = None,
        native_localization: Callable | None = None,
        native_aggregation: Callable | None = None,
        **operations: Callable,
    ):
        if autoencoder is not None and not isinstance(autoencoder, ConceptAutoencoder):
            if k is not None and k != autoencoder.k:
                raise ValueError("k disagrees with the fitted autoencoder")
            k = autoencoder.k
            if "pi" in operations or split is not None or collect is not tuple:
                raise ValueError(
                    "the fitted dictionary already determines probes and tensor layout"
                )
            operations["pi"] = autoencoder.probe

            def split(w):
                return w.unbind(-1)

            collect = stack_concepts
            self.dictionary = autoencoder
            autoencoder = ConceptAutoencoder(autoencoder.encode, autoencoder.decode)
        if k is None or k < 1:
            raise ValueError("expected at least one concept")
        if autoencoder is not None:
            if "E" in operations or "D" in operations:
                raise ValueError("supply the autoencoder or its individual operations")
            operations.update(E=autoencoder.E, D=autoencoder.D)
        if "pi" not in operations and "E" not in operations:
            raise ValueError("specify an encoder or concept probes")
        self._extended = False
        self._fit_id = object()
        self._selection = Inventory(
            h=model.h,
            g=model.g,
            native_activation=native_activation,
            native_relevance=native_relevance,
            native_localization=native_localization,
            native_aggregation=native_aggregation,
            **operations,
        )
        self.k = k
        self._split = split
        self._collect = collect
        self._validate_input = None
        self._image_grid = None
        if localize or any(
            c is not None
            for c in (activation, localization, attribution, recovery, relevance)
        ):
            compose(
                self,
                activation=activation,
                localization=localization,
                attribution=attribution,
                recovery=recovery,
                relevance=relevance,
                localize=localize,
            )

    def _branch(self):
        """Share fitted parameters, keeping the component inventories independent."""
        result = copy(self)
        result._extended = True
        result._selection = copy(self._selection)
        return result

    def extend(
        self,
        *,
        activation=None,
        localization=None,
        attribution=None,
        recovery=None,
        relevance=None,
        localize=False,
    ):
        """Return a realization with extra components, leaving this one unchanged."""
        result = self._branch()
        compose(
            result,
            activation=activation,
            localization=localization,
            attribution=attribution,
            recovery=recovery,
            relevance=relevance,
            localize=localize,
        )
        return result

    def components(self) -> dict[str, Callable]:
        """The active callable components, without unspecified slots."""
        return {
            key: entry.operation for key, entry in self.inventory().items() if entry
        }

    def _install(self, *groups, validate_input=None, alternatives=()):
        """Bind a recipe's components to its fresh branch."""
        self._selection.add(*groups, alternatives=alternatives)
        if validate_input is not None:
            self._validate_input = validate_input

    @property
    def model(self):
        return Decomposition(self.h, self.g)

    @property
    def extended(self):
        return self._extended

    def inventory(self):
        return self._selection.entries()

    def __setattr__(self, name, value):
        if name in Inventory.names:
            raise AttributeError(
                f"{name} is a component. Use extend() to add components."
            )
        super().__setattr__(name, value)

    def __getattr__(self, name):
        if name in Inventory.names:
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

    @shared_encoding
    def latent(self, x: X) -> Z:
        if self._image_grid is not None:
            if tuple(self.image_size(x)) != tuple(self._image_grid):
                raise ValueError("input does not match the fixed localization grid")
        if self._validate_input:
            self._validate_input(x)
        return self.h(x)

    def image_size(self, x):
        extractor = getattr(self.h, "extract", self.h)
        return (
            x.shape[-2:] if getattr(extractor, "channels_first", False) else x.shape[:2]
        )

    def predict(self, x: X) -> Y:
        """Original prediction g(h(x))."""
        return self.g(self.latent(x))

    def representations_from_state(self, z):
        if self.E is not None:
            return self.E(z)
        return self._collect([self._require("pi")(z, i) for i in range(self.k)])

    @shared_encoding
    def representations(self, x: X) -> W:
        """Joint concept representation C(x), from the encoder or all probes."""
        if self.E is None:
            return self._collect(self._blocks(x))
        return self.E(self.latent(x))

    @shared_encoding
    def _blocks(self, x):
        if self.E is not None and self._split is not None:
            blocks = tuple(self._split(self.representations(x)))
            if len(blocks) != self.k:
                raise ValueError("encoder returned the wrong number of concept blocks")
            return blocks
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
        values = [activate(v, i) for i, v in enumerate(self._blocks(x))]
        for value in values:
            if getattr(value, "ndim", 0) != 0 or not 0 <= value <= 1:
                raise ValueError(
                    "each activation must return a scalar presence in [0, 1]"
                )
        return self._collect(values)

    @property
    def attribution(self):
        """The complete triplet when all three operations are specified."""
        if self.phi is None or self.rho is None or self.tau is None:
            return None
        return Attribution(self.phi, self.rho, self.tau)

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
            values = self._require("r")(x)
        else:
            values = self.tau(self.attributions(x))
        if len(values) != self.k or any(not 0 <= value <= 1 for value in values):
            raise ValueError("expected one relevance in [0, 1] per concept")
        return values

    def native_relevance(self, x: X):
        return self._native_operation("r")(x)

    def concept_localizations(self, x: X):
        localize = self._require("ell")
        if self._selection.get("ell").native_scale:
            raise ValueError("use native_maps for the native-scale responses")
        return self._collect([localize(x, i) for i in range(self.k)])

    @shared
    def attribution_localization(self, x: X):
        return self._require("ell_attr")(x)

    def relevance_localization(self, x: X):
        return self._require("ell_rel")(x)
