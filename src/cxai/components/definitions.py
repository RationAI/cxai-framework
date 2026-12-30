"""Declare shared parameters and compose functions without running the model."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from inspect import Parameter as Argument
from inspect import getattr_static, isfunction, ismethod


@dataclass(frozen=True)
class Compose:
    """Apply outer to the result of inner."""

    outer: Callable
    inner: Callable

    def __call__(self, x):
        return self.outer(self.inner(x))


@dataclass(frozen=True)
class OnInputs:
    """Apply a function to arguments computed from the framework slot's inputs.

    When those arguments have already been computed, calling apply directly
    reuses the same rule without repeating the model inference.
    """

    apply: Callable
    arguments: Callable

    @classmethod
    def after(cls, rule: Callable, *inputs: Callable):
        """Compose a function with the functions supplying its arguments."""

        def arguments(*args):
            return tuple(get_input(*args) for get_input in inputs)

        return cls(rule, arguments)

    def __call__(self, *args):
        return self.apply(*self.arguments(*args))


@dataclass(frozen=True, eq=False)
class Parameter:
    """One typed constructor argument, shared wherever the declaration uses it."""

    kind: type
    default: object = Argument.empty

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return Attribute(self, name)


@dataclass(frozen=True)
class Attribute:
    """A member of one specific parameter, e.g. the selected head's bias."""

    owner: Parameter
    name: str


def implementation(op):
    """Return the function or class behind a declaration or a fitted component."""
    from .localization import Aggregate, BlockDisplay

    if isinstance(op, Aggregate):
        return implementation(op.apply)
    if isinstance(op, BlockDisplay):
        from .channels import identity

        if op.apply is identity:
            return BlockDisplay
        return implementation(op.apply)
    if isinstance(op, Parameter):
        return op.kind
    if isinstance(op, Attribute):
        owner = op.owner.kind
        if op.name in ("encode", "decode", "probe") and not isinstance(
            getattr_static(owner, op.name), staticmethod
        ):
            return owner
        return getattr(owner, op.name)
    if isinstance(op, partial):
        return implementation(op.func)
    if isinstance(op, Compose):
        return implementation(op.outer)
    if isinstance(op, OnInputs):
        return implementation(op.apply)
    if ismethod(op):
        if op.__name__ in ("encode", "decode", "probe"):
            return type(op.__self__)
        return op.__func__
    return op if isinstance(op, type) or isfunction(op) else type(op)


def kind(op):
    """The type of the operation itself, including any input transformation."""
    return op.kind if isinstance(op, Parameter) else type(op)


def same(left, right):
    """Shared operands, including fresh lookups of the same bound method."""
    if isinstance(left, Attribute):
        return isinstance(right, Attribute) and left == right
    if ismethod(left):
        return (
            ismethod(right)
            and left.__self__ is right.__self__
            and left.__func__ is right.__func__
        )
    return left is right


def owner(op, member):
    """Return the parameter or fitted object supplying this particular member."""
    if isinstance(op, Attribute):
        return op.owner if op.name == member else None
    if ismethod(op) and same(op, getattr(op.__self__, member, None)):
        return op.__self__
    return None
