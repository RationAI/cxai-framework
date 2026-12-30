"""Reusable components for concept-based explanations."""

from .channels import AffineHead
from .contracts import AffineDecoder, AffineScore, ExactAutoencoder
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
    "AffineScore",
    "AffineDecoder",
    "ExactAutoencoder",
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
]
