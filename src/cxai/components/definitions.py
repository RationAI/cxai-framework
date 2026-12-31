"""Declare shared parameters and compose functions without running the model."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from inspect import isfunction, ismethod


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

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return Attribute(self, name)


@dataclass(frozen=True)
class Attribute:
    """A member of one specific parameter, e.g. the selected head's bias."""

    owner: Parameter
    name: str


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


def bind_components(method, cls, values, callbacks):
    """Bind the parameters in a class's component expressions, preserving sharing."""
    from dataclasses import fields, is_dataclass, replace

    from ..framework import COMPONENTS
    from .localization import BlockDisplay

    bound = {}

    def resolve(op):
        if isinstance(op, Parameter):
            return values[op]
        if isinstance(op, Attribute):
            if op in values:
                return values[op]
            values[op] = getattr(values[op.owner], op.name)
            return values[op]
        if isinstance(op, Compose) and op.inner is cls.h:
            return Compose(resolve(op.outer), method.latent)
        if isinstance(op, partial):
            if id(op) not in bound:
                bound[id(op)] = partial(
                    op.func,
                    *(resolve(a) for a in op.args),
                    **{key: resolve(v) for key, v in op.keywords.items()},
                )
            return bound[id(op)]
        if isinstance(op, OnInputs):
            return type(op)(resolve(op.apply), partial(op.arguments, method))
        if is_dataclass(op) and not isinstance(op, type):
            # Bind shared operations once, including phi reused as native relevance.
            key = id(op)
            if key not in bound:
                args = {
                    f.name: resolve(getattr(op, f.name)) for f in fields(op) if f.init
                }
                if isinstance(op, BlockDisplay):
                    args["method"] = method
                bound[key] = replace(op, **args)
            return bound[key]
        return op

    result = {}
    for name in (*COMPONENTS, "k"):
        if name not in vars(cls):
            continue
        op = getattr(cls, name)
        if name in callbacks:
            result[name] = callbacks[name]
        elif name == "k" and isfunction(op):
            result[name] = method.k()
        else:
            result[name] = resolve(op)
    return result
