"""Fit class-specific concept banks on ImageNetV2 with a frozen ImageNet backbone."""

import argparse
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import tarfile

from PIL import Image
import torch
from torch.nn.functional import normalize

from cxai.components.fitting import fit_nmf, fit_subspaces
from .vision import backbone, load

ARCHIVE = "imagenetv2-matched-frequency.tar.gz"
URL = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/" + ARCHIVE
BANK = "resnet50-0676ba61-layer4-v2"
K = 6


@lru_cache(maxsize=1)
def files(archive):
    # The authors distribute an uncompressed tar despite the .gz filename.
    # Only read JPEG members. Never extract paths from the remote archive.
    result = {}
    with tarfile.open(archive, "r:") as src:
        for member in src:
            path = Path(member.name)
            if (
                member.isfile()
                and path.suffix == ".jpeg"
                and path.parent.name.isdecimal()
                and 0 < member.size <= 20_000_000
            ):
                result.setdefault(int(path.parent.name), []).append(
                    (path.name, member.offset_data, member.size)
                )
    return result


def examples(root, target):
    archive = root / ARCHIVE
    entries = sorted(files(archive).get(target, []))
    if len(entries) != 10:
        raise ValueError(f"Expected ten ImageNetV2 photographs for class {target}")
    with archive.open("rb") as src:
        for name, offset, size in entries:
            src.seek(offset)
            with Image.open(BytesIO(src.read(size)), formats=["JPEG"]) as image:
                yield name, image.convert("RGB")


def learn(grids, patches):
    # ICE uses whole-image cells. CRAFT uses a pooled vector for each crop.
    ice = fit_nmf(grids, K, max_iter=3000)
    craft = fit_nmf(patches, K, max_iter=3000)
    spaces = fit_subspaces(grids, K, rank=4, max_cells=320)
    return dict(
        ice=normalize(ice.U),
        craft=normalize(craft.U),
        mcd=torch.stack([b for b, _ in spaces.factors]),
    )


@torch.no_grad()
def fit(root, target):
    net, transform = backbone(root, "resnet50")
    filenames, images = zip(*examples(root, target), strict=True)
    pixels = torch.stack([transform(img) for img in images])
    grids = net(pixels).permute(0, 2, 3, 1).contiguous()
    crops = pixels.unfold(2, 112, 56).unfold(3, 112, 56)
    crops = crops.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, 112, 112)
    patches = torch.cat([net(batch).mean((2, 3)) for batch in crops.split(10)])
    bank = learn(grids, patches)
    bank.update(
        target=target,
        references=list(filenames),
        grids=grids,
        patches=patches,
        backbone=BANK,
    )
    return bank


@lru_cache(maxsize=3)
def bank_for(root, target):
    path = root / BANK / f"{target}.pt"
    if not path.exists():
        from tempfile import NamedTemporaryFile

        bank = fit(root, target)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            torch.save(bank, tmp)
        Path(tmp.name).replace(path)
    bank = load(path)
    if bank["target"] != target or bank["backbone"] != BANK:
        raise ValueError(
            "Concept bank belongs to a different classifier layer or target"
        )
    return bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--classes", nargs="+", type=int)
    args = parser.parse_args()
    root = args.root
    if args.download:
        from pretrained_assets import fetch

        fetch(root / ARCHIVE, URL)
    labels = (root / "imagenet.txt").read_text().splitlines()
    if args.classes:
        targets = args.classes
    else:
        from .vision import classify

        targets = set()
        for photo in sorted((root / "photos").glob("*.jpg")):
            with Image.open(photo) as img:
                result = classify(
                    root, "imagenet", "resnet50", img.convert("RGB"), labels, False
                )
            targets.add(result["target"])
    for target in sorted(targets):
        bank = bank_for(root, target)
        print(target, labels[target], len(bank["references"]), "references", flush=True)


if __name__ == "__main__":
    main()
