"""Project realization fields into the catalogue view used by the paper and demos."""

from collections.abc import Callable
from dataclasses import dataclass

from cxai.catalogue.definitions import Construction, definition_of


@dataclass(frozen=True)
class Entry:
    operation: Callable
    native_scale: bool = False

    @property
    def construction(self) -> Construction:
        return definition_of(self.operation)

    @property
    def key(self) -> str:
        return self.construction.key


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


def inventory(method):
    result = dict.fromkeys(SLOTS)
    for name, op in method.components().items():
        if name.endswith("_native"):
            slot = name.removesuffix("_native")
            if result[slot] is None:
                result[slot] = Entry(op, native_scale=True)
            else:
                result[name] = Entry(op, native_scale=True)
        else:
            result[name] = Entry(op)
    return result


def compare_components(original, extended):
    """Compare fitted operations, including changes in scale, in component order."""
    before = original.inventory()
    for slot, current in extended.inventory().items():
        previous = before.get(slot)
        if previous is None and current is None:
            continue
        if slot.endswith("_native") and previous is None:
            # When a bounded readout is added, the original column already shows
            # the native score. Avoid listing the same function as a new addition.
            old = before.get(slot.removesuffix("_native"))
            if old and old.native_scale and old.operation is current.operation:
                continue
        changed = (
            previous is None
            or current is None
            or previous.operation is not current.operation
            or previous.native_scale != current.native_scale
        )
        yield slot, previous, current, changed
