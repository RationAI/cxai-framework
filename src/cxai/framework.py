"""Typed maps of the framework. Contributions denotes the concept-indexed product A^k."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

X = TypeVar("X")  # object
Z = TypeVar("Z")  # latent state
Y = TypeVar("Y")  # model output
V = TypeVar("V")  # one concept representation
W = TypeVar("W")  # compatible tuples of concept representations
Contributions = TypeVar("Contributions")  # product A^k, one contribution per concept
R = TypeVar("R")  # vector of bounded relevances
Field = TypeVar("Field")  # signal on the input's spatial domain
T = TypeVar("T")  # localized quantity


Concept = Callable[[X], float]  # c: X → [0,1]
ConceptProbe = Callable[[Z], V]
ConceptActivation = Callable[[V], float]
Relevance = Callable[[X], R]  # defined on objects even without an attribution


@dataclass(frozen=True)
class Decomposition(Generic[X, Z, Y]):
    h: Callable[[X], Z]
    g: Callable[[Z], Y]

    def latent(self, inputs):
        """Iterate over unbatched states, including signals of different lengths."""
        return (self.h(x) for x in inputs)

    def __call__(self, x: X) -> Y:
        return self.g(self.h(x))


@dataclass(frozen=True)
class ConceptExtractor(Generic[Z, V]):
    pi: ConceptProbe[Z, V]
    sigma: ConceptActivation[V]

    def __call__(self, z: Z) -> float:
        return self.sigma(self.pi(z))


class FittedDictionary(Protocol[Z, W]):
    """A tensor dictionary exposes a concept axis shared by its encoder and probes."""

    @property
    def k(self) -> int: ...
    def encode(self, z: Z) -> W: ...
    def decode(self, w: W) -> Z: ...
    def probe(self, z: Z, i: int): ...


@dataclass(frozen=True)
class ConceptAutoencoder(Generic[Z, W]):
    E: Callable[[Z], W]
    D: Callable[[W], Z]

    def induced(self, model: Decomposition[X, Z, Y]) -> Decomposition[X, W, Y]:
        """The extractor is C = E ∘ h and the head is γ = g ∘ D."""
        return Decomposition(lambda x: self.E(model.h(x)), lambda w: model.g(self.D(w)))


@dataclass(frozen=True)
class Attribution(Generic[W, Contributions, Y, R]):
    """Φ assigns contributions, ρ recovers a prediction, and τ reads relevance."""

    phi: Callable[[W], Contributions]
    rho: Callable[[Contributions], Y]
    tau: Callable[[Contributions], R]

    def recover(self, w: W) -> Y:
        return self.rho(self.phi(w))

    def relevance(self, w: W) -> R:
        return self.tau(self.phi(w))


@dataclass(frozen=True)
class Localization(Generic[X, Field, T]):
    ell: Callable[[X], Field]
    alpha: Callable[[Field], T]

    def aggregate(self, x: X) -> T:
        return self.alpha(self.ell(x))
