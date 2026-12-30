"""Catalogue identities shared by executable constructions and their documentation."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from inspect import Parameter as Argument


@dataclass(frozen=True)
class Construction:
    key: str
    abbreviation: str
    title: str
    implementation: Callable
    math: tuple[tuple[str, str], ...]


catalogue: dict[str, Construction] = {}


def construction(key: str, abbreviation: str, title: str, **math: str):
    """Register the operation and its mathematical fields for both documentation and paper tables."""

    def register(implementation):
        if key in catalogue:
            raise ValueError(f"duplicate catalogue key: {key}")
        definition = Construction(
            key, abbreviation, title, implementation, tuple(math.items())
        )
        implementation.__construction__ = definition
        catalogue[key] = definition
        return implementation

    return register


def definition_of(operation: Callable) -> Construction:
    while isinstance(operation, partial):
        operation = operation.func
    owner = getattr(operation, "__self__", None)
    definition = getattr(operation, "__construction__", None)
    if definition is None:
        definition = getattr(owner, "__construction__", None)
    if definition is None:
        raise TypeError(f"{operation!r} has no catalogue definition")
    return definition


@dataclass(frozen=True)
class Compose:
    """Apply outer to the result of inner."""

    outer: Callable
    inner: Callable

    @property
    def __construction__(self):
        return definition_of(self.outer)

    def __call__(self, x):
        return self.outer(self.inner(x))


@dataclass(frozen=True)
class OnInputs:
    """Apply a catalogue rule to arguments computed from the framework slot's inputs.

    When those arguments have already been computed, calling apply directly
    reuses the same rule without repeating the model inference.
    """

    apply: Callable
    arguments: Callable

    @classmethod
    def after(cls, rule: Callable, *inputs: Callable):
        """Compose a catalogue rule with the functions supplying its arguments."""

        def arguments(*args):
            return tuple(get_input(*args) for get_input in inputs)

        return cls(rule, arguments)

    @property
    def __construction__(self) -> Construction:
        return definition_of(self.apply)

    def __call__(self, *args):
        return self.apply(*self.arguments(*args))


def realization(rule):
    """Mark a backend or domain specialization of an existing catalogue rule."""

    def decorate(operation):
        operation.__construction__ = definition_of(rule)
        return operation

    return decorate


@dataclass(frozen=True, eq=False)
class Parameter:
    """One typed constructor argument, shared wherever the declaration uses it."""

    kind: type
    default: object = Argument.empty

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return Attribute(self, name)

    @property
    def __construction__(self):
        return definition_of(self.kind)


@dataclass(frozen=True)
class Attribute:
    """A member of one specific parameter, e.g. the selected head's bias."""

    owner: Parameter
    name: str

    @property
    def __construction__(self):
        member = getattr(self.owner.kind, self.name)
        return getattr(member, "__construction__", None) or definition_of(self.owner)
