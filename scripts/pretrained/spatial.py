"""Logit-specific explanations of the last ResNet feature grid."""

from copy import deepcopy

import torch
from meeting_birds import png
from torch.nn import functional as F
from torchvision import transforms

from cxai.catalogue import Layer, Suffix
from cxai.catalogue.channels import AffineHead, ChannelAttribution
from cxai.catalogue.detectors import component_terms
from cxai.catalogue.dictionaries import Subspaces
from cxai.catalogue.spatial import (
    GAP,
    NMF,
    MeanContribution,
    allocate_relevance,
    magnitude,
)
from cxai.methods.craft import CRAFT
from cxai.methods.ice import ICE
from cxai.methods.mcd import MCD

from .discovery import ARCHIVE, bank_for, examples
from .vision import backbone


def identity(x):
    return x


def fields(x):
    return x.movedim(-1, 0).tolist()


def exemplars(root, target, responses, indices):
    """Three separate reference photos per concept. Use the strongest cell or crop."""
    preprocess = transforms.Compose(
        [transforms.Resize(256), transforms.CenterCrop(224)]
    )
    images = [preprocess(img) for _, img in examples(root, target)]
    return reference_patches(images, responses, indices)


def reference_patches(images, responses, indices):
    n, side = responses.shape[:2]
    result = {}
    for j, i in enumerate(indices):
        peaks, positions = responses[..., j].reshape(n, -1).max(1)
        # Zero responses cannot provide evidence for a channel name.
        if (peaks > 0).sum() < 3:
            continue
        result[str(i)] = []
        for k in peaks.topk(3).indices.tolist():
            row, col = divmod(int(positions[k]), side)

            def start(v):
                return 56 * v if side == 3 else max(0, min(112, 32 * v - 40))

            y, x = start(row), start(col)
            result[str(i)].append(png(images[k].crop((x, y, x + 112, y + 112))))
    return result


def bank_exemplars(root, bank, method):
    """Use exactly the same reference fields offline and for a live query."""
    if method == "mcd":
        refs = Subspaces(bank[method]).encode(bank["grids"]).norm(dim=-2)
    elif method == "ice":
        refs = NMF(bank[method]).encode(bank["grids"])
    elif method == "craft":
        refs = (
            NMF(bank[method])
            .encode(bank["patches"])
            .reshape(-1, 3, 3, len(bank[method]))
        )
    else:
        raise ValueError("Unknown dictionary method")
    return exemplars(root, bank["target"], refs, range(refs.shape[-1]))


def conditioned(root, image, layer, selected):
    """Channel-conditioned epsilon-plus LRP, summed in input tiles for display."""
    from zennit.composites import EpsilonPlus
    from zennit.torchvision import ResNetCanonizer

    model, preprocess = backbone(root, "resnet50")
    # Canonization mutates modules. Never install hooks on the shared backbone.
    net = deepcopy(model).requires_grad_(False)
    for module in net.modules():
        if isinstance(module, torch.nn.ReLU):
            module.inplace = False
    pixels = preprocess.transforms[-1](transforms.functional.to_tensor(image))
    x = pixels[None].requires_grad_()
    rule = EpsilonPlus(canonizers=[ResNetCanonizer()], zero_params=["bias"])
    maps = {}
    with torch.enable_grad(), rule.context(net) as propagate:
        z = propagate(x)
        for i in selected:
            seed = torch.zeros_like(z)
            seed[0, i] = layer[..., i]
            (rgb,) = torch.autograd.grad(z, x, seed, retain_graph=True)
            maps[i] = F.avg_pool2d(rgb.sum(1), 32, divisor_override=1)[0].detach()
    return maps


def explain_grid(root, method, image, grid, w, bias, info, extended):
    target = info["target"]
    head = GAP(w, bias)
    torch.testing.assert_close(
        head(grid), grid.new_tensor(info["score"]), atol=3e-5, rtol=1e-5
    )
    info.update(method=method)
    cells = grid.shape[0] * grid.shape[1]
    if method == "crp":
        # The affine head allocates the logit minus its intercept exactly.
        def to_layer(z):
            return z * w / cells

        effects = to_layer(grid)
        terms = ChannelAttribution(to_layer)(grid)
        ids = torch.where(
            (terms.abs() >= terms.abs().topk(3).values[-1]) & (terms != 0)
        )[0].tolist()
        propagated = conditioned(root, image, effects, ids)
        info.update(
            conditioned={str(i): a.tolist() for i, a in propagated.items()},
            weights=(w / cells).tolist(),
            induced=float(head(grid)),
        )
        if (root / ARCHIVE).exists() and ids:
            net, transform = backbone(root, "resnet50")
            px = torch.stack([transform(img) for _, img in examples(root, target)])
            refs = net(px)[:, ids].permute(0, 2, 3, 1)
            info["exemplars"] = exemplars(root, target, refs, ids)
        names = [f"Channel {i}" for i in range(len(w))]
        response = grid.sum((0, 1))
        maps = grid
    else:
        bank = bank_for(root, target)
        info.update(references=bank["references"])
        if method == "ice":
            dictionary = bank["ice"]
            method_obj = ICE(Layer(identity), head, dictionary=NMF(dictionary))
            activations = method_obj.representations(grid)
            response = activations.mean((0, 1))
            linear = MeanContribution(dictionary, head)
            effects = linear.per_cell(activations)
            terms = method_obj.attributions(grid)
            info["weights"] = linear.class_weights.tolist()
            maps = method_obj.concept_localizations(grid).float()
            names = [f"ICE {i+1}" for i in range(len(response))]
        elif method == "mcd":
            spaces = Subspaces(bank["mcd"])
            method_obj = MCD(Layer(identity), head, spaces)
            blocks = method_obj.representations(grid)
            response = blocks.norm(dim=-2).mean((0, 1))
            terms = method_obj.attributions(grid)
            effects = component_terms(blocks, weight=w) / cells
            maps = method_obj.native_maps(grid)
            names = [f"Subspace {i+1}" for i in range(len(response) - 1)] + ["Residual"]
        elif method == "craft":
            dictionary = bank["craft"]
            method_obj = CRAFT(identity, Suffix(AffineHead(w, bias)), NMF(dictionary))
            response = method_obj.representations(grid)
            maps = method_obj.concept_localizations(grid)
            names = [f"CRAFT {i+1}" for i in range(len(response))]
            info["sobol"] = method_obj.native_relevance(grid).tolist()
            if extended:
                # Sobol indices do not sum to a logit. Use the affine decoder separately.
                weights = dictionary @ w
                terms = response * weights
                effects = allocate_relevance(maps, terms)
                info["weights"] = weights.tolist()
        else:
            raise ValueError("Unknown spatial explainer")
        info.update(
            induced=float(method_obj.induced_predict(grid)),
            exemplars=bank_exemplars(root, bank, method),
        )
    info.update(
        names=names, size=len(names), native=response.tolist(), native_maps=fields(maps)
    )
    if method == "craft" and not extended:
        return info
    recovered = terms.sum() + bias
    torch.testing.assert_close(
        recovered, grid.new_tensor(info["induced"]), atol=3e-5, rtol=1e-5
    )
    torch.testing.assert_close(effects.sum((0, 1)), terms, atol=2e-5, rtol=1e-5)
    info.update(
        baseline=bias,
        recovered=float(recovered),
        terms=terms.tolist(),
        native_relevance=terms.abs().tolist(),
        effects=fields(effects),
    )
    if extended:
        # Keep signed channel terms separate from approximate input propagation.
        source = effects.clone()
        if method == "crp":
            for i, field in propagated.items():
                if field.abs().sum() > 0:
                    source[..., i] = field
        r = magnitude(terms.double())
        relevance = allocate_relevance(source.double(), r)
        torch.testing.assert_close(relevance.sum((0, 1)), r)
        info.update(
            r=r.tolist(),
            relevance=fields(relevance),
            c=magnitude(response).tolist(),
            maps=fields(maps.clamp(0, 1)),
        )
    return info
