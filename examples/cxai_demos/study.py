"""Compare concept methods on a fixed digit or ImageNet class logit."""

import argparse
from collections.abc import Mapping
from pathlib import Path
import hashlib

import torch

from cxai import Scope, decompose
from cxai.study import _csv, run_study


def _photos(args):
    from PIL import Image, ImageOps

    try:
        from torchvision.models import resnet50, ResNet50_Weights
    except ImportError as exc:
        raise SystemExit(
            "Install torchvision for photo experiments. See paper/README.md."
        ) from exc

    if args.target is None or not 0 <= args.target < 1000:
        raise ValueError("choose --target in [0,999] for the ResNet logit")
    weights = ResNet50_Weights.IMAGENET1K_V1
    net = resnet50(weights=None if args.weights else weights)
    if args.weights:
        net.load_state_dict(
            torch.load(args.weights, weights_only=True, map_location="cpu")
        )
    net.eval()
    transform = weights.transforms()

    def read(path):
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")

    class Photos(Mapping):
        def __init__(self, split):
            self.files = {}
            for path in sorted((args.directory / split).rglob("*")):
                if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                    continue
                x = transform(read(path))
                key = hashlib.sha256(x.numpy().tobytes()).hexdigest()
                if key in self.files:
                    raise ValueError(f"duplicate preprocessed image {path}")
                self.files[key] = path

        def __len__(self):
            return len(self.files)

        def __iter__(self):
            return iter(self.files)

        def __getitem__(self, key):
            return transform(read(self.files[key]))

    scope = Scope(
        "ResNet50-"
        + (
            hashlib.sha256(args.weights.read_bytes()).hexdigest()
            if args.weights
            else weights.name
        ),
        "layer4",
        str(args.target),
    )
    calibration = (
        Photos("calibration") if (args.directory / "calibration").is_dir() else None
    )
    return (
        net,
        decompose(net, target=args.target, layer="layer4"),
        scope,
        Photos("fit"),
        Photos("test"),
        calibration,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--digits", action="store_true")
    source.add_argument(
        "--directory",
        type=Path,
        help="Class-specific fit/ and held-out test/ photographs",
    )
    parser.add_argument(
        "--weights", type=Path, help="Local ResNet-50 state dict, V1 preprocessing"
    )
    parser.add_argument("--target", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reuse",
        type=Path,
        help="Prior run with the same model, fitting set and settings",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["ice", "mcd", "pca", "sae"],
        default=["ice", "mcd", "pca", "sae"],
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--ice-presence", choices=["mean", "max", "native"])
    parser.add_argument("--check-maps", action="store_true")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    if args.ice_presence and "ice" not in args.methods:
        parser.error("--ice-presence needs ice in --methods")
    torch.set_num_threads(2)
    if args.digits:
        from cxai_demos.training import train_digits

        if args.weights or (args.target is not None and not 0 <= args.target < 10):
            parser.error("digits expects a target from 0 to 9 and trains its own model")
        target = 3 if args.target is None else args.target
        sample = train_digits(args.seed, target=target)
        net, model = sample.network, sample.model
        scope = Scope(f"digits-cnn-seed-{args.seed}", "features", str(target))
        # Hold out the same stratified sample for readouts across all ICE variants.
        from sklearn.model_selection import train_test_split

        fit_ids, readout_ids = train_test_split(
            range(len(sample.train)),
            random_state=args.seed,
            test_size=0.25,
            stratify=sample.train_labels,
        )
        train = {
            f"train-{i}": sample.train[i]
            for i in fit_ids
            if sample.train_labels[i] == target
        }
        calibration = (
            {f"train-{i}": sample.train[i] for i in readout_ids}
            if args.ice_presence
            else None
        )
        test = {f"test-{i}": v for i, v in enumerate(sample.test)}
    else:
        net, model, scope, train, test, calibration = _photos(args)
        target = args.target
    recipes = {name: dict(k=args.k) for name in args.methods}
    if "mcd" in recipes:
        recipes["mcd"].update(rank=args.rank, max_cells=240)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        results = run_study(
            model,
            scope=scope,
            predict=lambda x: net(x.unsqueeze(0))[0, target],
            train=train,
            test=test,
            recipes=recipes,
            output=args.output,
            seed=args.seed,
            reuse=args.reuse,
            tolerance=args.tolerance,
            check_maps=args.check_maps,
            ice_presence=args.ice_presence,
            calibration=calibration,
        )
    if args.directory:
        _csv(
            args.output / "images.csv",
            [
                dict(id=k, path=str(v.relative_to(args.directory)))
                for split in (train, test, calibration)
                if split is not None
                for k, v in split.files.items()
            ],
        )
    print((args.output / "summary.csv").read_text())
    if any(v["above_tolerance"] for v in results.values()):
        raise SystemExit("Numerical deviations exceed tolerance. Inspect summary.json.")


if __name__ == "__main__":
    main()
