"""Fit several explanations to a common layer and score on unseen inputs."""

import argparse
import json
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from cxai import Realization, decompose, evaluate, explain
from cxai.components import (
    fit_pca,
    fit_sparse_autoencoder,
    magnitude,
    spatial_max,
    spatial_mean,
)
from cxai.extensions.recipes import AffineAttribution, FromLocalization
from cxai.methods import ICE, MCD, TCAV


def digits(seed):
    from cxai_demos.training import train_digits

    run = train_digits(seed)
    tcav = TCAV.fit(run.model, run.train, run.concept_labels)
    return (
        run.model,
        run.network,
        run.target,
        run.target_images,
        run.test,
        {
            "accuracy": run.accuracy,
            "tcav_positive_fraction_ink_and_center": tcav.cohort_score(
                run.test[run.test_labels == run.target]
            ).tolist(),
        },
    )


def photos(directory, target):
    """Use a pretrained ResNet. Supply separate fit/ and test/ image folders."""
    from PIL import Image
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V1
    network = resnet50(weights=weights).eval()
    transform = weights.transforms()
    if directory is None:
        from sklearn.datasets import load_sample_images

        a, b = [transform(Image.fromarray(x)) for x in load_sample_images().images]
        fit, test = [a], [b]
    else:

        def read(split):
            images = []
            for p in sorted((directory / split).rglob("*")):
                if p.suffix.lower() in (".png", ".jpeg", ".jpg"):
                    with Image.open(p) as im:
                        images.append(transform(im.convert("RGB")))
            if not images:
                raise ValueError(f"no photos under {directory / split}")
            return images

        fit, test = read("fit"), read("test")
    if target is None:
        with torch.no_grad():
            target = int(network(fit[0][None]).argmax())
    return (
        decompose(network, layer="layer4", target=target),
        network,
        target,
        fit,
        test,
        {"target_name": weights.meta["categories"][target]},
    )


def compare(model, network, target, fit, test, k, seed):
    with torch.no_grad():
        states = list(model.latent(fit))
        torch.testing.assert_close(
            model(test[0]), network(test[0][None])[0, target], rtol=1e-4, atol=1e-5
        )
    results = {}
    ice = ICE.fit(model, fit, k=k, seed=seed)
    mcd = MCD.fit(model, fit, k=k, seed=seed, max_cells=240)
    pca = Realization(
        model=model, autoencoder=fit_pca(states, k), attribution=AffineAttribution()
    )
    sae = Realization(
        model=model,
        autoencoder=fit_sparse_autoencoder(states, k, seed=seed),
        attribution=AffineAttribution(),
    )
    with torch.no_grad():
        for name, method in [("ICE", ice), ("MCD", mcd), ("PCA", pca), ("SAE", sae)]:
            results[name] = dict(blocks=method.k, **evaluate(method, test))
        for readout in (spatial_mean, spatial_max):
            extended = ice.extend(
                activation=FromLocalization(readout, size=test[0].shape[-2:]),
                relevance=magnitude,
            )
            example = explain(extended, test[0])
            results[readout.__name__] = example["c"].tolist()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--photos", action="store_true", help="use ResNet-50 instead of digits"
    )
    parser.add_argument(
        "--directory", type=Path, help="fit/ and test/ folders for ResNet"
    )
    parser.add_argument(
        "--target",
        type=int,
        help="ResNet class index, default top class on first fit photo",
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        natural = args.photos or args.directory is not None
        if not natural and args.target is not None:
            parser.error("--target requires --photos or --directory")
        model, net, y, fit, test, details = (
            photos(args.directory, args.target) if natural else digits(args.seed)
        )
        results = compare(model, net, y, fit, test, args.k, args.seed)
        print(
            json.dumps(
                dict(
                    seed=args.seed,
                    target=y,
                    fit=len(fit),
                    test=len(test),
                    **details,
                    **results,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
