"""Evidence for the reviewed scope. No theorem outcomes are input columns."""

import csv
import inspect
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.resources import files
from typing import get_args

from cxai.catalogue import all_constructions
from cxai.catalogue.definitions import definition_of

# Paper notation -> executable component slot.
SLOTS = dict(
    h="h",
    g="g",
    Ei="pi",
    sigma="sigma",
    A="D",
    r="r",
    Phi="phi",
    rho="rho",
    tau="tau",
    ell="ell",
    alpha="alpha",
    ellAttr="ell_attr",
    alphaAttr="alpha_attr",
    ellRel="ell_rel",
    alphaRel="alpha_rel",
)


@dataclass(frozen=True)
class Component:
    key: str
    native: bool = False
    inferred: bool = False
    grid: bool = False
    absolute: bool = False

    @classmethod
    def parse(cls, value, catalogue):
        match = re.fullmatch(r"(\|?)([a-z0-9-]+)\1(\^?)(\+?)(~?)", value)
        if not match or match[2] not in catalogue:
            raise ValueError(f"Unknown construction or qualifier {value!r}")
        return cls(
            match[2], bool(match[5]), bool(match[4]), bool(match[3]), bool(match[1])
        )

    def code(self, catalogue):
        label = catalogue[self.key].abbreviation
        if self.absolute:
            label = f"|{label}|"
        return label + "G" * self.grid + "+" * self.inferred + "~" * self.native


@dataclass(frozen=True)
class MethodSpec:
    """One reviewed scope. A component key denotes the full catalogue contract.

    In particular COMP includes the complementary block and LEFT requires full
    rank. Coupling records how operations share parameters and the score target.
    """

    id: str
    key: str
    method: str
    family: str
    implementation: str
    X: str
    Y: str
    Z: str
    Vi: str
    components: tuple[tuple[str, Component], ...]
    coupling: str
    alternative: str
    source: str
    publication: str

    def entries(self, column):
        return tuple(op for name, op in self.components if name == column)

    def operation(self, column):
        entries = self.entries(column)
        return entries[-1].key if entries else None

    def native_operation(self, column):
        return next((e.key for e in self.entries(column) if e.native), None)

    def native_only(self, column):
        entries = self.entries(column)
        return bool(entries) and all(e.native for e in entries)

    def coding(self, catalogue):
        data = {
            field: getattr(self, field) for field in ("id", "method", "X", "Y", "Z")
        }
        data["Vi"] = self.Vi
        for field in SLOTS:
            if field in ("ellRel", "alphaRel") and not self.entries(field):
                continue
            data[field] = (
                "/".join(e.code(catalogue) for e in self.entries(field)) or "-"
            )
        return dict(data, family=self.family)

    def check_inventory(self, realization):
        """Check identifiers and scales. This cannot verify parameter sharing."""
        inventory = realization.inventory()
        for field, slot in SLOTS.items():
            entry = inventory[slot]
            actual = []
            native = getattr(realization, slot + "_native", None)
            if native is not None:
                actual.append((definition_of(native).key, True))
            if entry and not entry.native_scale:
                op = entry.operation
                if field == "g" and self.operation(field) == "affine-head":
                    from cxai.catalogue.vector import Suffix

                    if type(op) is Suffix:
                        op = op.head
                actual.append((definition_of(op).key, False))
            expected = [(e.key, e.native) for e in self.entries(field)]
            if actual != expected:
                raise ValueError(
                    f"{self.key} {field}: expected {expected}, found {actual}"
                )
        if bool(inventory["E"]) != bool(self.operation("A")):
            raise ValueError(f"{self.key} encoder and autoencoder scope differ")

    def validate(self, realization):
        """Check the base construction, including declared joint constraints."""
        from cxai.evaluation.guarantees import reconstructs, recovery_coupling

        from .theory import EXACT_PAIRS

        self.check_inventory(realization)
        if self.coupling and recovery_coupling(realization) != self.coupling:
            raise ValueError(
                f"{self.key}: inconsistent head, decoder or recovery parameters"
            )
        if (
            self.operation("Ei"),
            self.operation("A"),
        ) in EXACT_PAIRS and not reconstructs(realization):
            raise ValueError(f"{self.key}: expected a matched encoder and decoder")


def component(operation, *, native=False, inferred=False, grid=False):
    """Qualify an executable catalogue operation for its use in a method."""
    return Component(definition_of(operation).key, native, inferred, grid)


def _space_codes(cls):
    """Read the input, latent, output and block spaces from Realization[X, Z, Y, W]."""
    types = get_args(vars(cls).get("__orig_bases__", (None,))[0])
    if len(types) != 4 or not all(get_args(t) for t in types):
        return ("",) * 4
    x, z, y, w = types
    _, block, *_ = get_args(w)
    return tuple(get_args(t)[1] for t in (x, z, y, block))


def project(cls):
    """Read each catalogue identifier from its executable component."""
    from cxai.catalogue.definitions import Attribute
    from cxai.evaluation.guarantees import declared_coupling

    x, z, y, block = _space_codes(cls)
    key = cls.__name__.lower()
    fields = vars(cls)
    components = []
    for field, slot in SLOTS.items():
        for name in (slot + "_native", slot):
            if name in fields:
                op = component(
                    fields[name],
                    native=name != slot,
                    grid=field in ("Ei", "A") and block.endswith("G"),
                )
                components.append((field, op))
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
        id="",
        key=key,
        method=cls.__name__,
        family="",
        implementation=f"{cls.__module__.split('.')[-1]}.{cls.__name__}",
        X=x,
        Y=y,
        Z=z,
        Vi=block,
        components=tuple(components),
        coupling=declared_coupling(cls),
        alternative="",
        source="",
        publication=key,
    )


def changes(scope, recipe, *, modify):
    """Check the same preconditions on declarations and active operations."""
    outputs = recipe.outputs(scope)
    occupied = {
        field
        for field in outputs
        if scope.operation(field) and not scope.native_only(field)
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


def declared_methods():
    """Methods whose reviewed scope lives on the executable class."""
    from cxai.methods import CRAFT, DCR, ICE, MCD, TCAV

    return (CRAFT, DCR, ICE, MCD, TCAV)


# Editorial decisions belong to the comparison, never to the executable method.
# The '+' marks are our reading of what the publication leaves implicit.
_REVIEW = {
    "craft": ("12", ()),
    "dcr": ("14", ("D", "phi", "rho")),
    "ice": ("21", ("r_native",)),
    "mcd": ("24", ()),
    "tcav": ("39", ("sigma",)),
}


def publication(cls):
    """Read the three documentation fields used in the review and examples."""
    doc = inspect.getdoc(cls) or ""
    match = re.search(
        r"^Reference:\s+(https?://\S+)\s+Family:\s+([^\n]+)\s+Description:\s+(.+)",
        doc,
        re.MULTILINE | re.DOTALL,
    )
    if not match:
        raise ValueError(
            f"{cls.__name__} needs Reference, Family and Description in its docstring"
        )
    return match.groups()


def reviewed(cls):
    """Enrich an executable specification only when building the literature review."""
    spec = cls.specification
    row, inferred = _REVIEW[spec.key]
    source, family, _ = publication(cls)
    code = {
        "Supervised ante hoc": "AS",
        "Unsupervised ante hoc": "AU",
        "Supervised post hoc": "PS",
        "Unsupervised post hoc": "PU",
    }[family]
    if set(inferred) - vars(cls).keys():
        raise ValueError(f"{spec.key}: missing inferred component")
    return replace(
        spec,
        id=row,
        family=code,
        source=source,
        method="ICE NMF" if spec.key == "ice" else spec.method,
        components=tuple(
            (
                field,
                replace(op, inferred=SLOTS[field] + "_native" * op.native in inferred),
            )
            for field, op in spec.components
        ),
    )


@lru_cache(maxsize=1)
def specifications():
    catalogue = all_constructions()
    result = [reviewed(cls) for cls in declared_methods()]
    with (
        files(__package__)
        .joinpath("methods.csv")
        .open(encoding="utf-8", newline="") as stream
    ):
        for record in csv.DictReader(stream):
            components = tuple(
                (slot, Component.parse(value, catalogue))
                for slot in SLOTS
                for value in record.pop(slot, "").split("/")
                if value
            )
            spec = MethodSpec(**record, components=components)
            result.append(spec)
    result.sort(key=lambda s: s.id)
    for spec in result:
        if spec.family not in {"AS", "AU", "PS", "PU"} or not all(
            spec.operation(s) for s in ("h", "g", "Ei")
        ):
            raise ValueError(f"invalid scope for {spec.key}")
    for field in ("key", "id", "implementation"):
        if len({getattr(s, field) for s in result}) != len(result):
            raise ValueError(f"duplicate {field}")
    return tuple(result)


def specification(method):
    """Return a class contract, or the full literature row for a review identifier."""
    if isinstance(method, MethodSpec):
        return method
    if isinstance(method, type) and "specification" in vars(method):
        return method.specification
    for s in specifications():
        if isinstance(method, str) and method == s.key:
            return s
        if (
            isinstance(method, type)
            and f"{method.__module__}.{method.__name__}"
            == "cxai.methods." + s.implementation
        ):
            return s
    raise KeyError(f"No reviewed specification for {method!r}")
