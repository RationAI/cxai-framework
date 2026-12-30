"""Reusable constructions. Load the complete catalogue independently of any worked example."""

from importlib import import_module
from pkgutil import iter_modules

from cxai.catalogue.definitions import Construction, catalogue

from .channels import AffineHead
from .dictionaries import LinearDictionary, SparseDictionary, Subspaces
from .fitting import (
    fit_nmf,
    fit_pca,
    fit_separators,
    fit_sparse_autoencoder,
    fit_subspaces,
)
from .model import Layer, ReferenceSum, reference_sum
from .spatial import GAP, NMF, magnitude, spatial_max, spatial_mean
from .vector import AffineProbes, Suffix

__all__ = [
    "fit_nmf",
    "fit_pca",
    "fit_separators",
    "fit_sparse_autoencoder",
    "fit_subspaces",
    "GAP",
    "NMF",
    "magnitude",
    "spatial_mean",
    "spatial_max",
    "AffineHead",
    "LinearDictionary",
    "SparseDictionary",
    "Subspaces",
    "Layer",
    "Suffix",
    "AffineProbes",
    "ReferenceSum",
    "reference_sum",
    "all_constructions",
]


def all_constructions() -> dict[str, Construction]:
    """Import catalogue modules and return all definitions in stable key order."""
    for module in iter_modules(__path__, __name__ + "."):
        import_module(module.name)
    return dict(sorted(catalogue.items()))
