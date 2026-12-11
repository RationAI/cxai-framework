"""Reusable constructions. Load the complete catalogue independently of any worked example."""

from importlib import import_module
from pkgutil import iter_modules

from cxai.catalogue.definitions import Construction, catalogue


def all_constructions() -> dict[str, Construction]:
    """Import catalogue modules and return all definitions in stable key order."""
    for module in iter_modules(__path__, __name__ + "."):
        import_module(module.name)
    return dict(sorted(catalogue.items()))
