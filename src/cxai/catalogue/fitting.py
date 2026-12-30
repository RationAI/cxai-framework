"""Fit reusable catalogue components to latent states, independently of any model."""

import numpy as np
import torch

from .dictionaries import PCA, SparseDictionary, Subspaces
from .spatial import NMF
from .vector import AffineProbes


def cells(states):
    """Stack positions of variable-size signals. Samples must share the feature dimension."""
    rows = []
    for z in states:
        if not z.ndim or not z.numel() or (rows and rows[0].shape[1] != z.shape[-1]):
            raise ValueError("states must share a nonempty feature axis")
        rows.append(z.detach().reshape(-1, z.shape[-1]))
    if not rows:
        raise ValueError("provide nonempty fitting states")
    data = torch.cat(rows)
    if not data.is_floating_point() or not data.isfinite().all():
        raise ValueError("expected finite floating-point features")
    return data


def fit_nmf(states, k, *, seed=0, max_iter=500):
    """Fit nonnegative factors by coordinate descent. New coefficients use NNLS."""
    from sklearn.decomposition import NMF as Solver

    data = cells(states)
    if not 1 <= k <= min(data.shape) or (data < 0).any():
        raise ValueError("NMF needs nonnegative data and k <= min(cells, channels)")
    solver = Solver(
        n_components=k, init="nndsvda", random_state=seed, max_iter=max_iter
    )
    solver.fit(data.cpu().double().numpy())
    return NMF(torch.as_tensor(solver.components_).to(data), exact_rays=True)


def fit_pca(states, k):
    """Center all observed positions and fit a rank-k PCA autoencoder."""
    return PCA.fit(cells(states), k)


def fit_sparse_autoencoder(states, k, *, steps=300, penalty=0.01, lr=0.01, seed=0):
    """Full-batch ReLU SAE with an L1 penalty and unit decoder rows."""
    if k < 1 or steps < 1 or penalty < 0 or lr <= 0:
        raise ValueError("invalid SAE hyperparameters")
    data = cells(states)
    rng = torch.Generator(device=data.device).manual_seed(seed)
    mean = data.mean(0)
    init = torch.randn(
        k, data.shape[-1], generator=rng, device=data.device, dtype=data.dtype
    )
    atoms = torch.nn.Parameter(torch.nn.functional.normalize(init))
    analysis = torch.nn.Parameter(atoms.detach().clone())
    bias = torch.nn.Parameter(data.new_zeros(k))
    optimizer = torch.optim.Adam([atoms, analysis, bias], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        w = ((data - mean) @ analysis.T + bias).relu()
        loss = (w @ atoms + mean - data).square().sum(1).mean() + penalty * w.sum(
            1
        ).mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            atoms.copy_(torch.nn.functional.normalize(atoms))
    return SparseDictionary(
        analysis.detach(), (bias - mean @ analysis.T).detach(), atoms.detach(), mean
    )


def fit_subspaces(states, k, *, rank=1, seed=0, max_cells=512, sparsity=5):
    """Sparse subspace clustering (OMP affinity) followed by PCA in each cluster.

    k counts discovered subspaces. Subspaces adds one complementary block.
    Bound the quadratic affinity matrix by sampling nonzero positions.
    """
    from sklearn.cluster import SpectralClustering
    from sklearn.linear_model import orthogonal_mp

    data = cells(states)
    points = data[data.norm(dim=1) > 0]
    if min(k, rank, sparsity, max_cells) < 1 or k * rank > data.shape[1]:
        raise ValueError("need positive sizes and k * rank <= feature dimension")
    if len(points) > max_cells:
        order = np.random.default_rng(seed).choice(
            len(points), max_cells, replace=False
        )
        points = points[order]
    n = len(points)
    if n < k * (rank + 1):
        raise ValueError("too few nonzero cells for the requested subspaces")
    if k == 1:
        labels = np.zeros(n, dtype=int)
    else:
        x = torch.nn.functional.normalize(points.double()).cpu().numpy()
        affinity = np.zeros((n, n))
        for i in range(n):
            others = np.arange(n) != i
            weights = orthogonal_mp(
                x[others].T, x[i], n_nonzero_coefs=min(sparsity, n - 1, x.shape[1])
            )
            affinity[i, others] = np.abs(np.atleast_1d(weights))
        labels = SpectralClustering(
            n_clusters=k,
            affinity="precomputed",
            random_state=seed,
            assign_labels="cluster_qr",
        ).fit_predict(affinity + affinity.T)
    bases = []
    for i in range(k):
        cluster = points[labels == i]
        centered = cluster - cluster.mean(0)
        if len(cluster) <= rank or torch.linalg.matrix_rank(centered) < rank:
            raise ValueError(
                "insufficient cluster rank, reduce k or rank or fit on more data"
            )
        bases.append(torch.linalg.svd(centered, full_matrices=False).Vh[:rank].T)
    return Subspaces(bases)


def fit_separators(states, labels):
    """One regularized logistic separator per binary annotation column."""
    from sklearn.linear_model import LogisticRegression

    states = torch.stack([z.detach().flatten() for z in states])
    labels = torch.as_tensor(labels).detach().cpu().numpy()
    if labels.ndim == 1:
        labels = labels[:, None]
    if labels.ndim != 2 or len(labels) != len(states) or not labels.shape[1]:
        raise ValueError("one row of binary concept annotations per example")
    if any(set(col) != {0, 1} for col in labels.T):
        raise ValueError("each concept needs both positive and negative examples")
    x = states.cpu().double().numpy()
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1
    fits = [
        LogisticRegression(max_iter=1000).fit((x - mean) / scale, y) for y in labels.T
    ]
    normals = np.concatenate([m.coef_ for m in fits]) / scale
    offsets = np.concatenate([m.intercept_ for m in fits]) - normals @ mean
    return AffineProbes(states.new_tensor(normals), states.new_tensor(offsets))
