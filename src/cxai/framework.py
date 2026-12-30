"""The model given to a method and the components of a fitted CXAI realization."""

from collections.abc import Callable
from dataclasses import InitVar, dataclass, field
from typing import Generic, Protocol, TypeAlias, TypeVar

from ._cache import shared, shared_encoding
from .components.spatial import stack_concepts
from .inventory import COMPONENTS, inventory

X = TypeVar("X")  # object
Z = TypeVar("Z")  # latent state
Y = TypeVar("Y")  # model output
W = TypeVar("W")  # compatible tuples of concept representations


@dataclass(frozen=True)
class Decomposition(Generic[X, Z, Y]):
    """Compute a latent state with h and pass it to the prediction head g."""

    h: Callable[[X], Z]
    g: Callable[[Z], Y]

    def latent(self, inputs):
        """Iterate over unbatched states, including signals of different lengths."""
        return (self.h(x) for x in inputs)

    def __call__(self, x: X) -> Y:
        return self.g(self.h(x))


class FittedDictionary(Protocol[Z, W]):
    """A tensor dictionary exposes a concept axis shared by its encoder and probes."""

    @property
    def k(self) -> int: ...
    def encode(self, z: Z) -> W: ...
    def decode(self, w: W) -> Z: ...
    def probe(self, z: Z, i: int): ...


@dataclass(frozen=True, kw_only=True, eq=False)
class Realization(Generic[X, Z, Y, W]):
    """Components of a fitted method. None leaves a component unspecified.

    pi(z, i) selects block i. sigma(v, i) reads only that block.
    Native scores remain available when bounded readouts are added.
    """

    model: Decomposition[X, Z, Y]
    k: int | None = None
    pi: Callable[[Z, int], object] | None = None
    E: Callable[[Z], W] | None = None
    D: Callable[[W], Z] | None = None
    sigma: Callable | None = None
    r: Callable | None = None
    phi: Callable | None = None
    rho: Callable | None = None
    tau: Callable | None = None
    ell: Callable | None = None
    alpha: Callable | None = None
    ell_attr: Callable | None = None
    alpha_attr: Callable | None = None
    ell_rel: Callable | None = None
    alpha_rel: Callable | None = None

    sigma_native: Callable | None = None
    r_native: Callable | None = None
    ell_native: Callable | None = None
    alpha_native: Callable | None = None
    r_dec: Callable | None = None

    autoencoder: InitVar[FittedDictionary[Z, W] | None] = None
    split: Callable | None = None
    collect: Callable = tuple
    recipes: InitVar[tuple] = ()

    _fit_id: object = field(default_factory=object, init=False, repr=False)
    _validate_input = _original_r = None
    _base_spec = None
    extended = False

    @property
    def h(self):
        return self.model.h

    @property
    def g(self):
        return self.model.g

    def __post_init__(self, autoencoder, recipes):
        if autoencoder is not None:
            if self.k is not None and self.k != autoencoder.k:
                raise ValueError("k disagrees with the fitted autoencoder")
            if self.split is not None or self.collect is not tuple:
                raise ValueError("the fitted dictionary determines the tensor layout")
            object.__setattr__(self, "dictionary", autoencoder)
            object.__setattr__(self, "k", autoencoder.k)
            object.__setattr__(self, "split", lambda w: w.unbind(-1))
            object.__setattr__(self, "collect", stack_concepts)
            self._install(
                dict(pi=autoencoder.probe, E=autoencoder.encode, D=autoencoder.decode)
            )
        if self.k is None or self.k < 1:
            raise ValueError("expected at least one concept")
        if self.pi is None and self.E is None:
            raise ValueError("specify an encoder or concept probes")
        for name in COMPONENTS:
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise TypeError(f"{name} must be callable")
        for recipe in recipes:
            self._apply(recipe, modify=False)
        if self._base_spec is not None:
            if self.specification is not self._base_spec:
                from .declarations import apply_changes

                apply_changes(self)
            self.specification.validate(self)

    def __init_subclass__(cls):
        super().__init_subclass__()
        from .components.definitions import Parameter
        from .declarations import declare

        if cls._base_spec is not None:
            from .declarations import derive

            derive(cls, cls.__base__)
        elif any(isinstance(v, Parameter) for v in vars(cls).values()):
            declare(cls)

    @classmethod
    def from_realization(cls, base):
        """Apply the remaining declarations to a fitted ancestor without refitting."""
        if (
            cls._base_spec is None
            or type(base) not in cls.__mro__
            or base._base_spec is None
        ):
            raise TypeError("expected an instance of a declared ancestor method")
        base.specification.validate(base)
        result = base._branch(cls)
        from .declarations import apply_changes

        apply_changes(result, start=type(base))
        cls.specification.validate(result)
        return result

    def _apply(self, recipe, *, modify):
        from .review.specifications import changes
        from .review.theory import FittedContract

        changes(FittedContract(self), recipe, modify=modify)
        self._install(recipe.bind(self), alternatives=("r", "sigma") if modify else ())

    def _branch(self, cls=None):
        """Share fitted operations with a new object, without running a fitter."""
        result = object.__new__(cls or type(self))
        result.__dict__.update(vars(self), extended=True)
        return result

    def extend(self, *recipes, **components):
        """Add missing components. Keyword names are exactly the realization fields."""
        if not recipes and not components:
            raise ValueError("specify components to add")
        result = self._branch(Realization)
        result._install(components)
        for recipe in recipes:
            result._apply(recipe, modify=False)
        return result

    def modify(self, *recipes, **components):
        """Replace an existing bounded activation or relevance on a fresh branch."""
        if not recipes and not components:
            raise ValueError("specify at least one modification")
        if any(
            key not in ("r", "sigma") or getattr(self, key) is None
            for key in components
        ):
            raise ValueError(
                "only existing r or sigma can be replaced. Use extend() for new components"
            )
        result = self._branch(Realization)
        result._install(components, alternatives=("r", "sigma"))
        for recipe in recipes:
            result._apply(recipe, modify=True)
        return result

    def _install(self, *groups, validate_input=None, alternatives=()):
        """Bind components during construction of a fresh realization only."""
        for group in groups:
            for name, operation in group.items():
                if (
                    name not in COMPONENTS or name in ("h", "g")
                ) and name not in alternatives:
                    raise ValueError(f"unknown or fixed component: {name}")
                if not callable(operation):
                    raise TypeError(f"{name} must be callable")
                current = getattr(self, name)
                if current is not None:
                    if name not in alternatives:
                        raise ValueError(f"component already specified: {name}")
                    if name == "r" and self._original_r is None:
                        object.__setattr__(self, "_original_r", current)
                object.__setattr__(self, name, operation)
                if name == "model" and self._base_spec is not None:
                    # Moving the cut also changes the two bound class fields.
                    object.__setattr__(self, "h", operation.h)
                    object.__setattr__(self, "g", operation.g)
        if validate_input is not None:
            object.__setattr__(self, "_validate_input", validate_input)

    def components(self):
        """All specified functions, retaining native and bounded readouts separately."""
        return {
            name: op for name in COMPONENTS if (op := getattr(self, name)) is not None
        }

    def inventory(self):
        """Return the active implementation and scale for each component slot."""
        return inventory(self)

    def _require(self, slot):
        operation = getattr(self, slot)
        if operation is None:
            raise ValueError(f"the current method leaves {slot} unspecified")
        return operation

    @shared_encoding
    def latent(self, x: X) -> Z:
        """Compute h(x) after checking input and localization grid constraints."""
        for op in (self.ell, self.sigma):
            display = getattr(op, "display", None)
            grid = getattr(display, "size", None)
            if isinstance(grid, tuple) and tuple(self.image_size(x)) != grid:
                raise ValueError("input does not match the fixed localization grid")
        if self._validate_input:
            self._validate_input(x)
        return self.h(x)

    def image_size(self, x):
        """Read the input height and width using the extractor’s channel layout."""
        extractor = getattr(self.h, "extract", self.h)
        return (
            x.shape[-2:] if getattr(extractor, "channels_first", False) else x.shape[:2]
        )

    def predict(self, x: X) -> Y:
        """Original prediction g(h(x))."""
        return self.g(self.latent(x))

    def E_i(self, z: Z, i: int):
        """One component of the encoder, indexed from zero."""
        if not 0 <= i < self.k:
            raise IndexError(i)
        if self.pi is not None:
            return self.pi(z, i)
        v = self._require("E")(z)
        return tuple(self.split(v) if self.split else v)[i]

    def C_i(self, x: X, i: int):
        """The extracted representation E_i(h(x)), before any activation."""
        return self.E_i(self.latent(x), i)

    def representations_from_state(self, z):
        """Encode a latent state jointly or collect its individual probe outputs."""
        if self.E is not None:
            return self.E(z)
        return self.collect([self._require("pi")(z, i) for i in range(self.k)])

    @shared_encoding
    def representations(self, x: X) -> W:
        """Joint concept representation C(x), from the encoder or all probes."""
        if self.E is None:
            return self.collect(self._blocks(x))
        return self.E(self.latent(x))

    @shared_encoding
    def _blocks(self, x):
        if self.E is not None and self.split is not None:
            blocks = tuple(self.split(self.representations(x)))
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
        """Apply the prediction head to the reconstructed state g(D(C(x)))."""
        return self.g(self.reconstruct(x))

    @shared
    def native_scores(self, x: X):
        """Read one scalar per block on the original activation scale."""
        score = self._require("sigma_native")
        return self.collect([score(v, i) for i, v in enumerate(self._blocks(x))])

    @shared
    def native_maps(self, x: X):
        """Collect one map per concept on the original scale."""
        localize = self._require("ell_native")
        return self.collect([localize(x, i) for i in range(self.k)])

    def presences(self, x: X):
        """Apply each activation to its concept block."""
        if self.sigma is None and self.sigma_native is not None:
            raise ValueError("use native_scores for the unbounded concept response")
        activate = self._require("sigma")
        values = [activate(v, i) for i, v in enumerate(self._blocks(x))]
        for value in values:
            if getattr(value, "ndim", 0) != 0 or not 0 <= value <= 1:
                raise ValueError(
                    "each activation must return a scalar presence in [0, 1]"
                )
        return self.collect(values)

    @shared
    def attributions(self, x: X):
        """Apply the attribution rule to the joint concept representation."""
        return self._require("phi")(self.representations(x))

    def recover_from_attributions(self, x: X) -> Y:
        """Evaluate the chosen recovery rule ρ on Φ(C(x))."""
        return self._require("rho")(self.attributions(x))

    @shared
    def relevances(self, x: X):
        """Evaluate r(x), or its supplied factorization τ(Φ(C(x)))."""
        if (
            self.r is None
            and self.r_native is not None
            and (self.tau is None or self.r_dec is not None)
        ):
            raise ValueError("use native_relevance for the method's unbounded score")
        if self.r is not None or self.tau is None:
            values = self._require("r")(x)
        else:
            values = self.tau(self.attributions(x))
        if len(values) != self.k or any(not 0 <= value <= 1 for value in values):
            raise ValueError("expected one relevance in [0, 1] per concept")
        return values

    def native_relevance(self, x: X):
        """Read relevance on the scale supplied by the method."""
        return self._require("r_native")(x)

    def concept_localizations(self, x: X):
        """Collect one bounded localization map per concept."""
        if self.ell is None and self.ell_native is not None:
            raise ValueError("use native_maps for the native-scale responses")
        localize = self._require("ell")
        return self.collect([localize(x, i) for i in range(self.k)])

    @shared
    def attribution_localization(self, x: X):
        """Return the attribution assigned to each input location and concept."""
        return self._require("ell_attr")(x)

    def relevance_localization(self, x: X):
        """Return the relevance assigned to each input location and concept."""
        return self._require("ell_rel")(x)


Method: TypeAlias = type[Realization]
"""A class declaring a family of realizations."""
