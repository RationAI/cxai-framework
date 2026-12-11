"""Catalogue provenance and selection of published and extended method components."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

from cxai.catalogue.definitions import Construction, definition_of

Target = Literal["f", "f_A", "f_ref"]
SCORE_SLOTS = frozenset(
    (
        "phi",
        "rho",
        "r",
        "r_dec",
        "tau",
        "ell_attr",
        "alpha_attr",
        "ell_rel",
        "alpha_rel",
    )
)


@dataclass(frozen=True)
class Entry:
    operation: Callable
    provenance: str
    native_scale: bool = False
    target: Target | None = None
    output_index: int | None = None

    @property
    def construction(self) -> Construction:
        return definition_of(self.operation)

    @property
    def key(self) -> str:
        return self.construction.key


class Components(dict[str, Entry]):
    provenance: str

    def __init__(self, *, target: Target | None = None, **operations: Callable):
        super().__init__(
            (
                slot,
                Entry(
                    operation,
                    self.provenance,
                    target=target if slot in SCORE_SLOTS else None,
                ),
            )
            for slot, operation in operations.items()
        )


class Published(Components):
    provenance = "published"


class Derived(Components):
    """Components read directly from the published construction."""

    provenance = "derived"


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

    def __init__(self, **published: Callable):
        self._check_slots(published)
        self._published = {
            name: op if isinstance(op, Entry) else Entry(op, "published")
            for name, op in published.items()
        }
        self._check_targets(self._published)
        self._additions = {}
        self._enabled = False

    def _check_slots(self, entries):
        unknown = entries.keys() - (*self.slots, "r_dec")
        if unknown:
            raise ValueError(f"unknown framework slots: {sorted(unknown)}")

    @staticmethod
    def _check_targets(entries):
        phi, rho = entries.get("phi"), entries.get("rho")
        if (
            phi
            and rho
            and (phi.target, phi.output_index) != (rho.target, rho.output_index)
        ):
            raise ValueError(
                "attribution and recovery must refer to the same prediction"
            )

    def install(self, additions, *other_groups, enabled, alternatives=()):
        fixed = dict(additions)
        for group in other_groups:
            repeated = fixed.keys() & group.keys()
            if repeated:
                raise ValueError(
                    f"multiple origins for framework slots: {sorted(repeated)}"
                )
            fixed.update(group)
        self._check_slots(fixed)
        overlap = {
            slot
            for slot in self._published.keys() & fixed.keys()
            if not self._published[slot].native_scale
        }
        overlap.difference_update(alternatives)
        if overlap:
            raise ValueError(
                f"extension would replace published slots: {sorted(overlap)}"
            )
        self._check_targets(self._published | fixed)
        self._additions = fixed
        self._enabled = enabled

    @property
    def enabled(self):
        return self._enabled

    @enabled.setter
    def enabled(self, value):
        if value and not self._additions:
            raise ValueError("install an extension before enabling it")
        self._enabled = value

    def set_alpha(self, alpha: Callable):
        """Replace an installed aggregator and the activation derived from it together."""
        if not callable(alpha):
            raise TypeError("alpha must be a callable concept aggregator")
        sigma = self._additions.get("sigma")
        if (
            sigma is None
            or "alpha" not in self._additions
            or not hasattr(sigma.operation, "with_aggregator")
        ):
            raise ValueError(
                "the installed extension has no activation derived from an aggregator"
            )
        self._additions = {
            **self._additions,
            "alpha": replace(self._additions["alpha"], operation=alpha),
            "sigma": replace(sigma, operation=sigma.operation.with_aggregator(alpha)),
        }

    def native(self, slot):
        entry = self._published.get(slot)
        return entry.operation if entry and entry.native_scale else None

    def get(self, slot):
        if self.enabled and slot in self._additions:
            return self._additions[slot]
        return self._published.get(slot)

    def published_entries(self):
        return {slot: self._published.get(slot) for slot in self.slots}

    def entries(self):
        entries = {slot: self.get(slot) for slot in self.slots}
        if self.get("r_dec") is not None:
            entries["r_dec"] = self.get("r_dec")
        return entries
