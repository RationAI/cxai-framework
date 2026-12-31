"""Build the optional in-sample ResNet-50 ICE example (requires torchvision)."""

import json

import torch
from build_explorer import WEB, image_data, inventory, pack
from cxai_demos.report import explain
from PIL import Image
from sklearn.datasets import load_sample_images
from threadpoolctl import threadpool_limits

from cxai import decompose
from cxai.components import Layer, magnitude, spatial_mean
from cxai.extensions.recipes import (
    CellContributions,
    FromLocalization,
    PixelRelevance,
    RelevanceFromAttribution,
)
from cxai.methods import ICE


@torch.no_grad()
def photo_models():
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V1
    network = resnet50(weights=weights).eval()
    transform = weights.transforms()
    inputs = {
        label: transform(Image.fromarray(image))
        for label, image in zip(
            ("china", "flower"), load_sample_images().images, strict=True
        )
    }
    # One shared, class-independent dictionary makes the blocks comparable.
    model = decompose(network, layer="layer4", target=0)
    dictionary = ICE.fit(model, inputs.values(), k=4).dictionary
    rgb = {
        key: (
            x.movedim(0, -1) * torch.tensor(transform.std)
            + torch.tensor(transform.mean)
        ).clamp(0, 1)
        for key, x in inputs.items()
    }
    models, predictions = {}, {}
    for key, x in inputs.items():
        logits = network(x[None])[0]
        predictions[key] = {}
        for y in logits.topk(2).indices.tolist():
            target = weights.meta["categories"][y]
            predictions[key][target] = logits[y]
            head = decompose(network, layer="layer4", target=y).g
            ice = ICE(Layer(model.h), head, dictionary=dictionary)
            extended = ice.extend(
                FromLocalization(spatial_mean, size=tuple(x.shape[-2:])),
                RelevanceFromAttribution(magnitude),
                CellContributions(),
                PixelRelevance(),
            )
            models[target] = (ice, extended)
    return inputs, rgb, models, predictions


@torch.no_grad()
def photos():
    inputs, rgb, models, predictions = photo_models()
    samples = {}
    for key, x in inputs.items():
        sample = dict(
            image=image_data(rgb[key]),
            targets={},
            concepts=[f"Pattern {i+1}" for i in range(4)],
        )
        for target, score in predictions[key].items():
            ice, extended = models[target]
            sample["components"] = inventory(ice, extended)
            reports = []
            for method in (ice, extended):
                report = explain(method, x)
                torch.testing.assert_close(report["f"], score, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(
                    report["recovered"], report["f_A"], rtol=1e-4, atol=1e-5
                )
                # Omit the large channel tensors, retaining the actual explanation maps.
                for field in ("z", "reconstructed"):
                    del report[field]
                reports.append(dict(report, undefined={}, bias=ice.g.bias))
            sample["targets"][target] = reports
            print(key, target, float(report["f"]), float(report["f_A"]), report["phi"])
        samples[key] = sample
    return samples


if __name__ == "__main__":
    with threadpool_limits(2):
        data = photos()
    (WEB / "photos.json").write_text(
        json.dumps({key: pack(v) for key, v in data.items()})
    )
