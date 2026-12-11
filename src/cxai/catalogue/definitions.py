"""Catalogue identities shared by executable constructions and their documentation."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial


@dataclass(frozen=True)
class Construction:
    key: str
    abbreviation: str
    title: str
    implementation: Callable


catalogue: dict[str, Construction] = {}


def construction(key: str, abbreviation: str, title: str):
    """Document a function or a configured family of operations, such as NMF."""

    def register(implementation):
        if key in catalogue:
            raise ValueError(f"duplicate catalogue key: {key}")
        definition = Construction(key, abbreviation, title, implementation)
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
