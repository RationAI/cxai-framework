"""Frozen LF-CBM classifiers and their released linear baselines."""

import hashlib
from functools import lru_cache

import torch

from cxai.components.channels import AffineHead
from cxai.methods.lf_cbm import LFCBM
from meeting_birds import localize, png
from pretrained_assets import CLIP_SHA


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@lru_cache(maxsize=1)
def backbone(root, name):
    from torchvision import models, transforms
    if name == "clip_RN50":
        import clip

        path = root / "RN50.pt"
        with path.open("rb") as file:
            digest = hashlib.sha256()
            for chunk in iter(lambda: file.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != CLIP_SHA:
            raise ValueError("Unexpected CLIP checkpoint")
        net, preprocess = clip.load(str(path), device="cpu")
        return net.visual.eval(), preprocess
    if name == "resnet18_cub":
        from pytorchcv.models.resnet_cub import resnet18_cub

        net = resnet18_cub()
        net.load_state_dict(load(root / "cub/resnet18_cub-2333-200d8b9c.pth"))
        layers = list(net.features.children())[:-1]
    else:
        net = models.resnet50()
        net.load_state_dict(load(root / "resnet50-0676ba61.pth"))
        layers = list(net.children())[:-2]
    grid = torch.nn.Sequential(*layers).eval()
    return grid, transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def attention_cells(pool, patches):
    """Split CLIP's mean-token attention output over the visual grid.

    Each head has its own softmax. Allocate the global token and output bias
    uniformly, leaving the projected patch terms at their source positions.
    """
    _, width, h, w = patches.shape
    x = patches[0].flatten(1).T
    x = torch.cat([x.mean(0, keepdim=True), x]) + pool.positional_embedding
    heads = pool.num_heads

    def split(t):
        return t.view(len(t), heads, width // heads)

    q = split(pool.q_proj(x[:1]))
    k = split(pool.k_proj(x))
    weights = ((q * k).sum(-1) / (width // heads) ** 0.5).softmax(0)
    v = (split(pool.v_proj(x)) * weights.unsqueeze(-1)).flatten(1)
    return pool.c_proj(h * w * v[1:] + v[0]).view(h, w, -1)


@lru_cache(maxsize=1)
def features(root, name, image_bytes):
    from torchvision import transforms
    from PIL import Image

    image = Image.frombytes("RGB", (224, 224), image_bytes)
    net, preprocess = backbone(root, name)
    if name == "clip_RN50":
        # Capture the actual input of the published attention pool.
        patches = []
        hook = net.attnpool.register_forward_pre_hook(
            lambda module, args: patches.append(args[0])
        )
        try:
            pooled = net(preprocess(image)[None])[0]
        finally:
            hook.remove()
        grid = attention_cells(net.attnpool, patches[0])
        torch.testing.assert_close(grid.mean((0, 1)), pooled, atol=2e-5, rtol=2e-5)
    else:
        x = preprocess.transforms[-1](transforms.functional.to_tensor(image))
        grid = net(x[None])[0].permute(1, 2, 0)
        pooled = grid.mean((0, 1))
    return grid, pooled


@lru_cache(maxsize=1)
def imagenet_head(root):
    checkpoint = load(root / "resnet50-0676ba61.pth")
    return checkpoint["fc.weight"], checkpoint["fc.bias"]


@torch.no_grad()
def classify(
    root, dataset, model, image, labels, extended, method="terms", target=None
):
    from torchvision import transforms

    clip = dataset.startswith("cifar")
    name = "clip_RN50" if clip else "resnet18_cub" if dataset == "cub" else "resnet50"
    resize = transforms.Resize(
        224 if clip else 256,
        interpolation=transforms.InterpolationMode.BICUBIC
        if clip
        else transforms.InterpolationMode.BILINEAR,
    )
    image = transforms.CenterCrop(224)(resize(image))
    cells, pooled = features(root, name, image.tobytes())
    folder = root / "saved_models" / f"{dataset}_{model}"

    def take(key):
        return load(folder / (key + ".pt"))

    grid = cells
    if model == "resnet50":
        weight, bias = imagenet_head(root)
        mean, std = torch.zeros_like(pooled), torch.ones_like(pooled)
    else:
        mean, std = take("proj_mean").flatten(), take("proj_std").flatten()
        weight, bias = take("W_g"), take("b_g")
    if model == "lf_cbm":
        names = (folder / "concepts.txt").read_text().splitlines()
        proj = take("W_c")
        pooled = proj @ pooled
        cells = cells @ proj.T
    else:
        names = [f"Feature {i}" for i in range(len(mean))]
    if weight.shape != (len(labels), len(names)) or torch.any(std <= 0):
        raise ValueError("Checkpoint does not match labels")
    z = (pooled - mean) / std
    logits = weight @ z + bias
    winner = int(logits.argmax())
    y = winner if target is None else target
    if type(y) is not int or not 0 <= y < len(labels):
        raise ValueError("Invalid target class")
    head = AffineHead(weight[y], float(bias[y]))
    info = dict(
        image=png(image),
        answer=labels[winner],
        winner_score=float(logits[winner]),
        winner=winner,
        target=y,
        target_name=labels[y],
        score=float(logits[y]),
        top=[(labels[j], float(logits[j])) for j in logits.topk(5).indices],
    )
    if method != "terms":
        from .spatial import explain_grid

        # The target is fixed before reconstruction. Fold the selected classifier
        # row through centering, scaling and (for LF-CBM) the concept projection.
        w = weight[y] / std
        intercept = bias[y] - w @ mean
        if model == "lf_cbm":
            w = w @ proj
        return explain_grid(
            root, method, image, grid, w, float(intercept), info, extended
        )
    info.update(names=names, native=z.tolist(), size=len(names))
    if model == "lf_cbm":
        realization = LFCBM(lambda x: x, head)
        terms = realization.attributions(z)
        info.update(
            induced=float(realization.induced_predict(z)),
            native_relevance=terms.abs().tolist(),
        )
    elif extended:
        terms = z * weight[y]
    else:
        return info
    recovered = head.bias + terms.sum()
    torch.testing.assert_close(recovered, logits[y], atol=2e-5, rtol=1e-5)
    info.update(
        weights=weight[y].tolist(),
        terms=terms.tolist(),
        baseline=head.bias,
        recovered=float(recovered),
    )
    if extended:
        standardized = (cells - mean) / std
        signed, r, maps = localize(standardized, weight[y], terms)
        info.update(
            c=z.sigmoid().tolist(),
            r=r.tolist(),
            maps=standardized.sigmoid().movedim(-1, 0).tolist(),
            effects=signed.movedim(-1, 0).tolist(),
            relevance=maps.movedim(-1, 0).tolist(),
        )
    return info
