"""Fit and persist concept components independently of a frozen network."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .components import (
    GAP,
    NMF,
    Layer,
    SparseDictionary,
    Subspaces,
    fit_pca,
    fit_sparse_autoencoder,
)
from .components.dictionaries import PCA
from .components.vector import AffineProbes
from .extensions.recipes import AffineAttribution
from .framework import Realization


@dataclass(frozen=True)
class Scope:
    """Identify a fixed predictor, cut and scalar output, even for one token."""

    model: str
    layer: str
    target: str

    def __post_init__(self):
        if not all(
            isinstance(s, str) and s.strip()
            for s in (self.model, self.layer, self.target)
        ):
            raise ValueError("specify model, layer and target as nonempty strings")


def fit(method, model, inputs, **params):
    """Fit on unbatched training examples. CRAFT takes crops, TCAV needs labels.

    PCA and SAE here are generic dictionary compositions with affine attribution.
    For the unextended residual SAE use 'residual-sae' instead.
    """
    from .methods import CRAFT, ICE, MCD, TCAV, ResidualSAE

    methods = {
        "ice": ICE,
        "mcd": MCD,
        "craft": CRAFT,
        "tcav": TCAV,
        "residual-sae": ResidualSAE,
    }
    kind = methods.get(method, method)
    if isinstance(kind, type) and issubclass(kind, (ICE, MCD, CRAFT, TCAV)):
        return kind.fit(model, inputs, **params)
    if kind not in ("pca", "sae", ResidualSAE):
        raise ValueError("expected ice, mcd, craft, tcav, pca, sae or residual-sae")

    def states():
        for x in inputs:
            with torch.no_grad():
                z = model.h(x)
            yield z

    fitter = fit_pca if kind == "pca" else fit_sparse_autoencoder
    dictionary = fitter(states(), **params)
    if kind is ResidualSAE:
        return kind(model.h, model.g, dictionary)
    return Realization(
        model=model, autoencoder=dictionary, recipes=(AffineAttribution(),)
    )


def save_fit(method, path, *, scope: Scope):
    """Save base parameters only. Reapply any extension explicitly after loading."""
    from .methods import CRAFT, ICE, MCD, TCAV, ResidualSAE

    if method.extended:
        raise ValueError("save the base realization before extending it")
    dictionary = getattr(method, "dictionary", None)
    if isinstance(method, TCAV):
        kind = "tcav"
        state = dict(
            normals=method.separators.normals,
            intercepts=method.separators.intercepts,
            shape=method.state_shape,
        )
    elif isinstance(method, (ICE, CRAFT)):
        kind = "ice" if isinstance(method, ICE) else "craft"
        state = dict(U=dictionary.U, exact_rays=dictionary.exact_rays)
    elif isinstance(method, MCD) and isinstance(dictionary, Subspaces):
        kind = "mcd"
        state = dict(bases=[b for b, _ in dictionary.factors])
    elif isinstance(method, ResidualSAE) and type(dictionary) is SparseDictionary:
        kind = "residual-sae"
        state = vars(dictionary)
    elif type(method) is Realization and type(dictionary) in (PCA, SparseDictionary):
        from .components.attribution import AffineTerms

        if (
            not isinstance(method.phi, AffineTerms)
            or method.sigma
            or method.ell
            or method.r
            or method.tau
        ):
            raise ValueError(
                "only the unmodified affine dictionary composition can be saved"
            )
        if type(dictionary) is PCA:
            kind = "pca"
            state = dict(atoms=dictionary.atoms, offset=dictionary.offset)
        else:
            kind = "sae"
            state = vars(dictionary)
    else:
        raise ValueError("unsupported fit, save its component parameters explicitly")
    torch.save(dict(version=1, scope=asdict(scope), kind=kind, state=state), Path(path))
    return kind


def load_fit(path, model, *, scope: Scope, device="cpu", expected=None):
    """Reattach component weights to the externally supplied frozen decomposition."""
    from .methods import CRAFT, ICE, MCD, TCAV, ResidualSAE

    record = torch.load(path, map_location=device, weights_only=True)
    if record["version"] != 1 or record["scope"] != asdict(scope):
        raise ValueError("fit version, model, layer or target mismatch")
    state, kind = record["state"], record["kind"]
    if expected is not None and kind != expected:
        raise ValueError(f"expected {expected}, found {kind}")
    if kind in {"ice", "mcd", "craft"} and not isinstance(model.g, GAP):
        raise ValueError("a pooled affine image head is required")
    if kind == "tcav":
        return TCAV.from_separators(
            model, AffineProbes(state["normals"], state["intercepts"]), state["shape"]
        )
    if kind == "ice":
        return ICE(Layer(model.h), model.g, dictionary=NMF(**state))
    if kind == "mcd":
        return MCD(Layer(model.h), model.g, Subspaces(**state))
    if kind == "craft":
        return CRAFT.from_dictionary(model, NMF(**state))
    if kind == "residual-sae":
        return ResidualSAE(model.h, model.g, SparseDictionary(**state))
    if kind in {"pca", "sae"}:
        dictionary = PCA(**state) if kind == "pca" else SparseDictionary(**state)
        return Realization(
            model=model, autoencoder=dictionary, recipes=(AffineAttribution(),)
        )
    raise ValueError(f"unsupported fit {kind!r}")
