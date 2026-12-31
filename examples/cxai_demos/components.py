"""Read the actual class or instance attributes for example and paper tables."""

from dataclasses import dataclass
from functools import partial
from inspect import getattr_static, isfunction, ismethod

from cxai import methods
from cxai.components.channels import coordinate, identity
from cxai.components.definitions import Attribute, Compose, OnInputs, Parameter
from cxai.extensions.recipes import Recipe
from cxai.framework import NATIVE, SLOTS


def implementation(op):
    """Return the function or class behind a declaration or a fitted component."""
    from cxai.components.localization import Aggregate, BlockDisplay

    if isinstance(op, Aggregate):
        return implementation(op.apply)
    if isinstance(op, BlockDisplay):
        from cxai.components.channels import identity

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


def method_key(cls):
    return cls.__module__.split(".")[-1].replace("_", "-")


def declared_methods():
    return sorted((getattr(methods, name) for name in methods.__all__), key=method_key)


@dataclass(frozen=True)
class Component:
    operation: object
    native: bool = False

    @property
    def implementation(self):
        return implementation(self.operation)


def _probe_source(method):
    """Identify the operation that defines E_i for display in a table."""
    if method.pi is not None:
        return method.pi
    if method.E is identity:
        return coordinate
    return method.E


@dataclass(frozen=True)
class Overview:
    """A read-only view. No copied definitions or separate method registry."""

    method: object

    @property
    def key(self):
        return method_key(self.method)

    @property
    def implementation(self):
        return f"{self.method.__module__.split('.')[-1]}.{self.method.__name__}"

    def binding(self, slot):
        if slot == "pi":
            return _probe_source(self.method)
        op = getattr(self.method, slot)
        if isinstance(op, Recipe):
            return op.outputs(self.method._root)[slot]
        if op is None and slot in NATIVE:
            return getattr(self.method, slot + "_native")
        return op

    def native_only(self, slot):
        return (
            slot in NATIVE
            and getattr(self.method, slot) is None
            and self.binding(slot) is not None
        )

    def entries(self, slot):
        result = []
        if slot in NATIVE and (native := self.binding(slot + "_native")) is not None:
            result.append(Component(native, True))
        if not self.native_only(slot) and (op := self.binding(slot)) is not None:
            result.append(Component(op))
        return result

    def operation(self, slot):
        op = self.binding(slot)
        return implementation(op) if op is not None else None


def overview(method):
    if isinstance(method, Overview):
        return method
    if isinstance(method, str):
        method = next(cls for cls in declared_methods() if method_key(cls) == method)
    return Overview(method)


def specifications():
    return tuple(map(overview, declared_methods()))


def inventory(method):
    """Group native and bounded values for displaying side-by-side comparisons."""
    result = dict.fromkeys(SLOTS)
    view = overview(method)
    for name in SLOTS:
        entries = view.entries(name)
        if entries:
            result[name] = entries[-1]
        if len(entries) == 2:
            result[name + "_native"] = entries[0]
    return result


def compare_components(original, extended):
    """Compare fitted operations, including changes in scale, in component order."""
    before = inventory(original)
    for slot, current in inventory(extended).items():
        previous = before.get(slot)
        if previous is None and current is None:
            continue
        if slot.endswith("_native") and previous is None:
            # When a bounded readout is added, the original column already shows
            # the native score. Avoid listing the same function as a new addition.
            old = before.get(slot.removesuffix("_native"))
            if old and old.native and old.operation is current.operation:
                continue
        changed = (
            previous is None
            or current is None
            or previous.operation is not current.operation
            or previous.native != current.native
        )
        yield slot, previous, current, changed
