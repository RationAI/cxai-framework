"""Region-based concept discovery for the two Kandinsky CNNs."""

import torch
from sklearn.cluster import KMeans
from torch.nn.functional import one_hot

from cxai.components import Suffix
from cxai.components.cluster import NearestCentre
from cxai.components.fitting import fit_nmf, fit_separators
from cxai.components.spatial import RegionReplacement
from cxai.extensions.post_hoc import extend_crop_dictionary, extend_vector_probe
from cxai.methods.ace import ACE
from cxai.methods.craft import CRAFT

REGION_METHODS = ("ace", "craft")


def method_input(method, chw):
    """The segment and crop methods operate directly on HWC images."""
    return chw.movedim(0, -1) if isinstance(method, (ACE, CRAFT)) else chw


def pooled_head(cut):
    def head(z):
        return z @ cut.g.weight + cut.g.bias

    return head


def quadrants(side):
    axis = torch.arange(side) >= side // 2
    return 2 * axis[:, None].long() + axis[None, :].long()


class AbsoluteReplacement(RegionReplacement):
    """Both positive and negative separator changes can localize a signed probe."""

    def concept(self, x, score, target):
        return self(x, score, target, absolute=True).squeeze(-1)


@torch.no_grad()
def fit_regions(cuts, reference, method, *, seed, k=4):
    """Fit once, then reuse the discovered blocks for each selected logit.

    Inputs are the same training images used for ICE and MCD. Only image
    geometry defines the crops. No object masks or concept labels are read.
    """
    if method not in REGION_METHODS:
        raise ValueError("choose ace or craft")
    cut = cuts[0]
    side = reference.shape[-1]
    regions = quadrants(side)
    blank = torch.ones_like(reference[0].movedim(0, -1))

    def features(x):
        return cut.h(x.movedim(-1, 0))

    def pooled(x):
        return features(x).mean((0, 1))

    if method == "craft":
        # Pool features after running the CNN independently on each crop.
        half = side // 2
        crops = reference.unfold(2, half, half).unfold(3, half, half)
        crops = crops.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, half, half)
        dictionary = fit_nmf(
            (cut.h(x).mean((0, 1)) for x in crops), k, seed=seed, max_iter=3000
        )
        pairs = []
        for target in cuts:
            original = CRAFT(features, Suffix(pooled_head(target)), dictionary)
            extended = extend_crop_dictionary(
                original, example_representation=reference.new_zeros(k)
            )
            pairs.append((original, extended))
        return pairs

    # ACE variant: use the four disjoint quadrants as candidate segments.
    # Place each on a white canvas in its original position, skipping empty patches.
    def patches(x):
        for j in range(4):
            support = (regions == j) & (x != blank).any(-1)
            if support.any():
                yield support, pooled(torch.where(support[..., None], x, blank))

    hwc = reference.movedim(1, -1)
    states = torch.stack([state for x in hwc for _, state in patches(x)])
    clustering = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(states.numpy())
    nearest = NearestCentre(torch.as_tensor(clustering.cluster_centers_))
    separators = fit_separators(
        states, one_hot(torch.from_numpy(clustering.labels_).long(), k)
    )

    def segments(x, i):
        masks = [support for support, z in patches(x) if nearest(z)[i]]
        return torch.stack(masks or [torch.zeros_like(regions, dtype=torch.bool)])

    calibration = torch.stack([pooled(x) for x in hwc])
    replacement = AbsoluteReplacement(regions, blank, include_insertion=True)
    pairs = []
    for target in cuts:
        original = ACE(pooled, pooled_head(target), separators, segments=segments)
        pairs.append(
            (original, extend_vector_probe(original, calibration, replacement))
        )
    return pairs
