"""Bind a method's class attributes once, in declaration order."""

import inspect
from dataclasses import fields, is_dataclass, replace
from functools import partial

from .components.channels import coordinate, identity
from .components.definitions import Attribute, Compose, OnInputs, Parameter
from .components.localization import BlockDisplay
from .components.spatial import stack_concepts
from .framework import Decomposition, Realization
from .inventory import COMPONENTS, SLOTS


def binder(self, values):
    """Substitute fitted parameters into a declaration, sharing repeated terms."""
    bound = {}

    def resolve(op):
        if isinstance(op, Parameter):
            return values[op]
        if isinstance(op, Attribute):
            if op in values:
                return values[op]
            return getattr(values[op.owner], op.name)
        if isinstance(op, Compose) and op.inner is type(self).h:
            return Compose(resolve(op.outer), self.latent)
        if isinstance(op, partial):
            if id(op) not in bound:
                bound[id(op)] = partial(
                    op.func,
                    *(resolve(a) for a in op.args),
                    **{key: resolve(v) for key, v in op.keywords.items()},
                )
            return bound[id(op)]
        if isinstance(op, OnInputs):
            return type(op)(resolve(op.apply), partial(op.arguments, self))
        if is_dataclass(op) and not isinstance(op, type):
            # Bind shared operations once, including phi reused as native relevance.
            key = id(op)
            if key not in bound:
                args = {
                    f.name: resolve(getattr(op, f.name)) for f in fields(op) if f.init
                }
                if isinstance(op, BlockDisplay):
                    args["method"] = self
                bound[key] = replace(op, **args)
            return bound[key]
        return op

    return resolve


def declare(cls):
    """Compile a constructor and a specification from the same fields."""
    from .review.specifications import project

    # A joint encoder already determines all of its coordinate probes.
    if "E" in vars(cls):
        if "pi" in vars(cls):
            raise TypeError("declare either E or pi, not both")
        if cls.E is identity:
            cls.pi = coordinate
        elif isinstance(cls.E, Attribute) and cls.E.name == "encode":
            cls.pi = cls.E.owner.probe
        else:
            raise TypeError("expected a dictionary encoder or the identity")
    members = vars(cls)
    if "__init__" in members:
        raise TypeError("Parameter fields already define the constructor")
    parameters = [
        inspect.Parameter(
            name,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=op.kind,
            default=op.default,
        )
        for name, op in members.items()
        if isinstance(op, Parameter)
    ]
    signature = inspect.Signature(parameters)
    slots = set(COMPONENTS) | {"k", "collect", "split"}
    declarations = {
        name: op
        for name, op in members.items()
        if name in slots or isinstance(op, Parameter)
    }

    def __init__(self, *args, **kwargs):
        supplied = type(self).__signature__.bind(*args, **kwargs)
        supplied.apply_defaults()
        values = {}
        components = {}
        for name, value in supplied.arguments.items():
            kind = getattr(type(self), name).kind
            if not isinstance(value, kind):
                raise TypeError(f"{name} requires {kind.__name__}")
            values[members[name]] = value

        resolve = binder(self, values)
        for name, op in declarations.items():
            if (
                inspect.isfunction(op)
                and op.__qualname__ == f"{cls.__qualname__}.{name}"
            ):
                value = op.__get__(self)
                if name == "k":
                    value = value()
            else:
                value = resolve(op)
            if name in slots and name not in ("h", "g"):
                components[name] = value
            else:
                object.__setattr__(self, name, value)

        components.setdefault("split", lambda w: w.unbind(-1))
        components.setdefault("collect", stack_concepts)
        Realization.__init__(self, model=Decomposition(self.h, self.g), **components)
        if "validate_parameters" in members:
            self.validate_parameters()

    cls.__signature__ = signature
    cls.__init__ = __init__
    cls._base_spec = cls.specification = project(cls)


def derive(cls, parent):
    """Project the fields written in a subclass onto its parent's contract."""
    from .components.attribution import AffineTerms
    from .components.contracts import AffineScore
    from .components.vector import Suffix
    from .review.specifications import Component

    spec = parent.specification
    protected = (
        set(COMPONENTS)
        | set(parent.__signature__.parameters)
        | {"k", "__init__", "collect", "split", "extensions", "modifications", "head"}
    )
    components = list(spec.components)
    for name, op in list(vars(cls).items()):
        if name not in protected and not isinstance(op, Parameter):
            continue
        if name == "g" and isinstance(op, Parameter):
            if (
                not issubclass(op.kind, AffineScore)
                or spec.binding("phi") is not None
                or not isinstance(parent.g, Parameter)
                or parent.g.kind is not Suffix
            ):
                raise ValueError(
                    "only a free scalar head can be restricted to AffineHead"
                )
            sig = parent.__signature__
            cls.__signature__ = sig.replace(
                parameters=[
                    p.replace(annotation=op.kind) if p.name == name else p
                    for p in sig.parameters.values()
                ]
            )
        elif (
            name not in SLOTS
            or name == "E"
            or isinstance(op, Parameter)
            or (getattr(parent, name, None) is not None and name not in ("r", "sigma"))
        ):
            raise TypeError(f"cannot override {name} in a declared method")

        if hasattr(type(op), "outputs"):
            outputs = op.outputs(spec)
            for other, value in outputs.items():
                if other != name and getattr(cls, other) is not value:
                    raise ValueError(f"{name} requires matching {other}")
            op = outputs[name]
        if isinstance(op, AffineTerms) and not issubclass(cls.g.kind, AffineScore):
            raise ValueError("affine terms require an affine head")
        components = [(f, c) for f, c in components if f != name or c.native]
        components.append((name, Component(op)))

    cls.specification = replace(
        spec,
        key=cls.__name__,
        method=cls,
        components=tuple(components),
    )


def apply_changes(method, start=None):
    """Bind only the declarations between the fitted ancestor and this class."""
    from .components.vector import Suffix

    cls = type(method)
    lineage = cls.__mro__
    if start is None:
        start = next(c for c in lineage if "_base_spec" in vars(c))
    for step in reversed(lineage[: lineage.index(start)]):
        if "g" in vars(step):
            head = method.g.head if type(method.g) is Suffix else method.g
            if type(head) is not step.g.kind:
                raise ValueError(f"expected a {step.g.kind.__name__} prediction head")
            if head is not method.g:
                object.__setattr__(method, "model", Decomposition(method.h, head))
                object.__setattr__(method, "g", head)
        values = {
            getattr(step, name): getattr(method, name)
            for name in step.__signature__.parameters
        }
        # A fresh lookup of a bound method would lose the shared decoder identity.
        for slot in ("pi", "E", "D"):
            ref = getattr(step, slot)
            if isinstance(ref, Attribute):
                values[ref] = getattr(method, slot)
        resolve = binder(method, values)
        for name, op in vars(step).items():
            if name in COMPONENTS and name != "g":
                value = (
                    op.bind(method)[name]
                    if hasattr(type(op), "outputs")
                    else resolve(op)
                )
                method._install({name: value}, alternatives=("sigma", "r"))
    object.__setattr__(method, "extended", True)
