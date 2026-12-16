"""Inspect component operations and their numeric scales."""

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


class Inventory:
    slots = (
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
    names = frozenset((*slots, "r_dec", "r_native"))

    def __init__(
        self,
        *,
        native_activation=None,
        native_relevance=None,
        native_localization=None,
        native_aggregation=None,
        **operations: Callable,
    ):
        entries = {slot: Entry(op) for slot, op in operations.items()}
        for slot, op in (
            ("sigma", native_activation),
            ("r_native" if "r" in entries else "r", native_relevance),
            ("ell", native_localization),
            ("alpha", native_aggregation),
        ):
            if op is not None:
                if slot in entries:
                    raise ValueError(f"{slot} is already specified")
                entries[slot] = Entry(op, native_scale=True)
        self._validate(entries)
        self._entries = entries
        self._native = {
            slot: entry for slot, entry in entries.items() if entry.native_scale
        }
        self.original_relevance = entries.get("r")

    @classmethod
    def _validate(cls, entries):
        unknown = entries.keys() - cls.names
        if unknown:
            raise ValueError(f"unknown framework slots: {sorted(unknown)}")
        for slot, entry in entries.items():
            if not callable(entry.operation):
                raise TypeError(f"{slot} must be callable")

    def add(self, *groups, alternatives=()):
        additions = {}
        for group in groups:
            for slot, operation in group.items():
                if slot in additions:
                    raise ValueError(f"duplicate component: {slot}")
                current = self.get(slot)
                if current and not current.native_scale and slot not in alternatives:
                    raise ValueError(f"component already specified: {slot}")
                additions[slot] = Entry(operation)
        updated = self._entries | additions
        self._validate(updated)
        self._entries = updated

    def native(self, slot):
        entry = self._native.get(slot + "_native", self._native.get(slot))
        return entry.operation if entry else None

    def get(self, slot):
        return self._entries.get(slot)

    def entries(self):
        return dict.fromkeys(self.slots) | self._entries
