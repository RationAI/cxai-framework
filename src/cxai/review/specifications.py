"""Inspect method declarations and validate the bindings of fitted realizations."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import get_args

from cxai.components import channels
from cxai.components.definitions import implementation
from cxai.inventory import SLOTS
from cxai.spaces import Field, Space


@dataclass(frozen=True)
class Component:
    binding: Callable
    native: bool = False

    @property
    def implementation(self):
        return implementation(self.binding)


@dataclass(frozen=True)
class MethodSpec:
    """A method class and the components it declares.

    Bindings retain the actual shared parameters of the declaration.
    """

    key: str
    method: type
    X: Space | Field | None
    Y: Space | Field | None
    Z: Space | Field | None
    Vi: Space | Field | None
    components: tuple[tuple[str, Component], ...]

    @property
    def implementation(self):
        return f"{self.method.__module__.split('.')[-1]}.{self.method.__name__}"

    def entries(self, slot):
        return tuple(op for name, op in self.components if name == slot)

    def binding(self, slot):
        """Keep the operands and wrappers that are omitted from printed labels."""
        entries = self.entries(slot.removesuffix("_native"))
        if slot.endswith("_native"):
            return next((e.binding for e in entries if e.native), None)
        return entries[-1].binding if entries else None

    def operation(self, slot):
        """Return the implementing class or function, preferring a bounded readout."""
        entries = self.entries(slot)
        return entries[-1].implementation if entries else None

    def native_operation(self, slot):
        return next((e.implementation for e in self.entries(slot) if e.native), None)

    def native_only(self, slot):
        entries = self.entries(slot)
        return bool(entries) and all(e.native for e in entries)

    def check_inventory(self, realization):
        """Check operations and scales. This cannot verify parameter sharing."""
        inventory = realization.inventory()
        for field in SLOTS:
            entry = inventory[field]
            actual = []
            native = getattr(realization, field + "_native", None)
            if native is not None:
                actual.append((implementation(native), True))
            if entry and not entry.native_scale:
                op = entry.operation
                if field == "g" and self.operation(field) is channels.AffineHead:
                    from cxai.components.vector import Suffix

                    if type(op) is Suffix:
                        op = op.head
                actual.append((implementation(op), False))
            expected = [(e.implementation, e.native) for e in self.entries(field)]
            if actual != expected:
                raise ValueError(
                    f"{self.key} {field}: expected {expected}, found {actual}"
                )

    def validate(self, realization):
        """Check the base construction, including declared joint constraints."""
        from cxai.evaluation.guarantees import (
            exact_pair,
            reconstructs,
            recovery_rule,
        )

        self.check_inventory(realization)
        declared = recovery_rule(*(self.binding(k) for k in ("g", "D", "phi", "rho")))
        if (
            declared
            and recovery_rule(
                realization.g, realization.D, realization.phi, realization.rho
            )
            != declared
        ):
            raise ValueError(
                f"{self.key}: inconsistent head, decoder or recovery parameters"
            )
        if exact_pair(self.binding("E"), self.binding("D")) and not reconstructs(
            realization
        ):
            raise ValueError(f"{self.key}: expected a matched encoder and decoder")


def _spaces(cls):
    """Read the input, latent, output and block spaces from Realization[X, Z, Y, W]."""
    types = get_args(vars(cls).get("__orig_bases__", (None,))[0])
    if len(types) != 4 or not all(get_args(t) for t in types):
        return (None,) * 4
    x, z, y, w = types
    _, block, *_ = get_args(w)
    return tuple(get_args(t)[1] for t in (x, z, y, block))


def project(cls):
    """Project a method declaration onto the operations it uses."""
    from cxai.components.definitions import Attribute

    x, z, y, block = _spaces(cls)
    module = cls.__module__.split(".")[-1]
    key = (
        module.replace("_", "-")
        if cls.__module__.startswith("cxai.methods.")
        else cls.__name__
    )
    fields = vars(cls)
    components = []
    for field in SLOTS:
        for name in (field + "_native", field):
            if name in fields:
                components.append(
                    (field, Component(fields[name], native=name != field))
                )
    if not {"h", "g", "pi", "k"} <= fields.keys():
        raise TypeError("declare h, g, pi and k")
    if isinstance(cls.pi, Attribute) and "E" in fields:
        dictionary = cls.pi.owner
        if not (
            cls.pi == dictionary.probe
            and cls.k == dictionary.k
            and cls.E == dictionary.encode
            and cls.D == dictionary.decode
        ):
            raise ValueError("the dictionary must supply k, pi, E and D together")
    if ("E" in fields) != ("D" in fields):
        raise TypeError("declare E and D together or supply only the probes")
    return MethodSpec(
        key=key,
        method=cls,
        X=x,
        Y=y,
        Z=z,
        Vi=block,
        components=tuple(components),
    )


def changes(scope, recipe, *, modify):
    """Check the same preconditions on declarations and active operations."""
    outputs = recipe.outputs(scope)
    occupied = {
        field
        for field in outputs
        if scope.binding(field) is not None and not scope.native_only(field)
    }
    if occupied and not modify:
        raise ValueError(
            f"{sorted(occupied)} already specified. Use modify() to replace a component"
        )
    if modify and not occupied:
        raise ValueError("no component to replace. Use extend() to add components")
    if occupied - {"r", "sigma"}:
        raise ValueError("only bounded activation and relevance can be replaced")
    return outputs


@lru_cache(maxsize=1)
def declared_methods():
    """The public method classes ordered by key."""
    from cxai import methods

    return tuple(
        sorted(
            (getattr(methods, name) for name in methods.__all__),
            key=lambda cls: cls.specification.key,
        )
    )


def specifications():
    """Return the declarations of the built-in methods."""
    return tuple(cls.specification for cls in declared_methods())


def specification(method):
    """Return the same declaration given a class, its key or the declaration itself."""
    if isinstance(method, MethodSpec):
        return method
    if isinstance(method, type) and "specification" in vars(method):
        return method.specification
    for s in specifications():
        if isinstance(method, str) and method == s.key:
            return s
    raise KeyError(f"No specification for {method!r}")
