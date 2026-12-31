"""The model given to a method and the components of a fitted CXAI realization."""

from collections.abc import Callable
from dataclasses import InitVar, dataclass, field
from typing import Generic, Protocol, TypeVar

from ._cache import shared, shared_encoding
from .components.definitions import Attribute, Parameter, bind_components
from .components.spatial import stack_concepts

SLOTS = (
    "h",
    "g",
    "pi",
    "sigma",
    "E",
    "D",
    "r",
    "phi",
    "rho",
    "tau",
    "ell",
    "alpha",
    "ell_attr",
    "alpha_attr",
    "ell_rel",
    "alpha_rel",
)
NATIVE = ("sigma", "r", "ell", "alpha")
COMPONENTS = (*SLOTS, "r_dec", *(name + "_native" for name in NATIVE))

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
    """A tensor dictionary encodes concept blocks along the last axis."""

    @property
    def k(self) -> int: ...
    def encode(self, z: Z) -> W: ...
    def decode(self, w: W) -> Z: ...


@dataclass(frozen=True, kw_only=True, eq=False)
class Realization(Generic[X, Z, Y, W]):
    """Components of a fitted method. None leaves a component unspecified.

    Supply a joint E or individual probes pi. E_i(z, i) selects block i
    in either case. sigma(v, i) reads only that block.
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
    extended = False

    @property
    def h(self):
        return self.model.h

    @property
    def g(self):
        return self.model.g

    def __post_init__(self, autoencoder, recipes):
        if autoencoder is not None:
            if self.E is not None or self.pi is not None:
                raise ValueError("the autoencoder already determines the encoder")
            if self.k is not None and self.k != autoencoder.k:
                raise ValueError("k disagrees with the fitted autoencoder")
            if self.split is not None or self.collect is not tuple:
                raise ValueError("the fitted dictionary determines the tensor layout")
            object.__setattr__(self, "dictionary", autoencoder)
            object.__setattr__(self, "k", autoencoder.k)
            object.__setattr__(self, "split", lambda w: w.unbind(-1))
            object.__setattr__(self, "collect", stack_concepts)
            self._install(dict(E=autoencoder.encode, D=autoencoder.decode))
        if self.k is None or self.k < 1:
            raise ValueError("expected at least one concept")
        if self.pi is not None and self.E is not None:
            raise ValueError("declare either E or pi, not both")
        if self.pi is None and self.E is None:
            raise ValueError("specify an encoder or concept probes")
        for name in COMPONENTS:
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise TypeError(f"{name} must be callable")
        for recipe in recipes:
            self._apply(recipe, modify=False)

    def _apply(self, recipe, *, modify):
        recipe.check(self, modify=modify)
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
                if (name == "pi" and self.E is not None) or (
                    name == "E" and self.pi is not None
                ):
                    raise ValueError("declare either E or pi, not both")
                current = getattr(self, name)
                if current is not None:
                    if name not in alternatives:
                        raise ValueError(f"component already specified: {name}")
                    if name == "r" and self._original_r is None:
                        object.__setattr__(self, "_original_r", current)
                object.__setattr__(self, name, operation)
                if name == "model" and isinstance(self, Method):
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

    def _require(self, slot):
        operation = getattr(self, slot)
        if operation is None:
            raise ValueError(f"the current method leaves {slot} unspecified")
        return operation

    @shared_encoding
    def latent(self, x: X) -> Z:
        """Compute h(x) after any explicit input checks."""
        for op in (self.ell, self.sigma):
            validate = getattr(op, "validate_input", None)
            if validate is not None:
                validate(self, x)
        if self._validate_input:
            self._validate_input(x)
        return self.h(x)

    def predict(self, x: X) -> Y:
        """Original prediction g(h(x))."""
        return self.g(self.latent(x))

    def E_i(self, z: Z, i: int):
        """One component of the encoder, indexed from zero."""
        if not 0 <= i < self.k:
            raise IndexError(i)
        if self.pi is not None:
            return self.pi(z, i)
        return self._split(self.E(z))[i]

    def _split(self, representation):
        blocks = tuple(self.split(representation) if self.split else representation)
        if len(blocks) != self.k:
            raise ValueError("encoder returned the wrong number of concept blocks")
        return blocks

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
        if self.E is not None:
            return self._split(self.representations(x))
        z = self.latent(x)
        return tuple(self.pi(z, i) for i in range(self.k))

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

    @property
    def has_relevance(self):
        """A direct bounded relevance or a factorization for the same prediction."""
        return self.r is not None or (
            self.phi is not None and self.tau is not None and self.r_dec is None
        )

    @shared
    def relevances(self, x: X):
        """Evaluate r(x), or its supplied factorization τ(Φ(C(x)))."""
        if not self.has_relevance:
            if self.r_native is not None:
                raise ValueError(
                    "use native_relevance for the method's unbounded score"
                )
            raise ValueError("the current method leaves r unspecified")
        if self.r is not None:
            values = self.r(x)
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


class Method(Realization):
    """A method class declares shared operations. Its instances bind the parameters.

    A subclass of an existing method may add components, change a readout,
    or restrict a free head. The original constructor and fitted parameters
    are reused.
    """

    def __init_subclass__(cls):
        super().__init_subclass__()
        if cls.E is not None and cls.pi is not None:
            raise TypeError("declare either E or pi, not both")
        if cls.__base__ is Method:
            cls._root = cls
            return
        from .components.attribution import AffineTerms
        from .components.contracts import AffineScore
        from .components.vector import Suffix
        from .extensions.recipes import Recipe

        parent = cls.__base__
        for name, op in vars(cls).items():
            if name == "g":
                if not (
                    isinstance(parent.g, Parameter)
                    and parent.g.kind is Suffix
                    and isinstance(op, Parameter)
                    and issubclass(op.kind, AffineScore)
                    and parent.phi is None
                ):
                    raise ValueError(
                        "only a free scalar head can be restricted to AffineHead"
                    )
            elif (
                isinstance(op, Parameter)
                or name in ("E", "pi", "k", "__init__")
                or (
                    name in COMPONENTS
                    and getattr(parent, name) is not None
                    and name not in ("r", "sigma")
                )
            ):
                raise TypeError(f"cannot override {name} in a declared method")
            if isinstance(op, Recipe):
                for other, value in op.outputs(parent).items():
                    if other != name and getattr(cls, other) is not value:
                        raise ValueError(f"{name} requires matching {other}")
            if isinstance(op, AffineTerms) and not issubclass(cls.g.kind, AffineScore):
                raise ValueError("affine terms require an affine head")

    def __init__(self, *, bound=None, **parameters):
        cls = type(self)
        root = cls._root
        values = {}
        for name, value in parameters.items():
            parameter = getattr(cls, name)
            if not isinstance(value, parameter.kind):
                raise TypeError(f"{name} requires {parameter.kind.__name__}")
            values[getattr(root, name)] = value
            object.__setattr__(self, name, value)
        components = bind_components(self, root, values, bound or {})
        model = Decomposition(components.pop("h"), components.pop("g"))
        object.__setattr__(self, "h", model.h)
        object.__setattr__(self, "g", model.g)
        k = components.pop("k")
        super().__init__(
            model=model,
            k=k,
            split=lambda w: w.unbind(-1),
            collect=stack_concepts,
            **components,
        )
        self.validate_parameters()
        self._apply_variants(root)

    def validate_parameters(self):
        """Check any joint constraints on the fitted parameters."""

    @classmethod
    def from_realization(cls, base):
        """Add the declarations of a subclass to an existing fit."""
        if not isinstance(base, Method) or not issubclass(cls, type(base)):
            raise TypeError("expected an instance of a declared ancestor method")
        result = base._branch(cls)
        result._apply_variants(type(base))
        return result

    def _apply_variants(self, parent):
        from .components.vector import Suffix
        from .extensions.recipes import Recipe

        lineage = type(self).__mro__
        for step in reversed(lineage[: lineage.index(parent)]):
            if "g" in vars(step):
                head = self.g.head if type(self.g) is Suffix else self.g
                if not isinstance(head, step.g.kind):
                    raise ValueError(
                        f"expected a {step.g.kind.__name__} prediction head"
                    )
                object.__setattr__(self, "model", Decomposition(self.h, head))
                object.__setattr__(self, "g", head)
            # A new expression can reuse any of the original fitted parameters.
            values = {
                getattr(step, name): getattr(self, name)
                for name, parameter in vars(step._root).items()
                if isinstance(parameter, (Parameter, Attribute))
            }
            bound = {
                name: op.bind(self)[name]
                for name, op in vars(step).items()
                if isinstance(op, Recipe)
            }
            components = bind_components(self, step, values, bound)
            components.pop("g", None)
            self._install(components, alternatives=("sigma", "r"))
            object.__setattr__(self, "extended", True)
