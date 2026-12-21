"""Prepare local inference assets. No fitting, feature search or naming."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor

LF = "https://raw.githubusercontent.com/Trustworthy-ML-Lab/Label-free-CBM/main/data"
ARCHIVE = "1fOUVzBpEt75s5IzY1HqcXiu6x9a830u7"
CLIP_SHA = "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"
PHOTOS = [
    "n02391049_zebra",
    "n02980441_castle",
    "n02123159_tiger_cat",
    "n09246464_cliff",
    "n03063599_coffee_mug",
    "n02504013_Indian_elephant",
    "n01532829_house_finch",
    "n02814533_beach_wagon",
]


def fetch(path, url):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    with urlopen(url, timeout=120) as response, temp.open("wb") as file:
        shutil.copyfileobj(response, file)
    temp.replace(path)


def rows(dataset, config):
    url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split=test&offset=0&length=20"
    with urlopen(url, timeout=60) as response:
        return json.load(response)


def examples(root, group):
    if group == "photos":
        for key in PHOTOS:
            fetch(
                root / "photos" / (key + ".jpg"),
                f"https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/{key}.JPEG",
            )
    elif group == "language":
        records = rows("EleutherAI/lambada_openai", "default")
        samples = [
            records["rows"][i]["row"]["text"].rsplit(" ", 1)
            for i in [9, 6, 3, 10, 14, 16, 18]
        ]
        (root / "prefixes.json").write_text(json.dumps(samples))
    else:
        samples = rows(
            "uoft-cs/" + group, "plain_text" if group == "cifar10" else group
        )
        label = samples["features"][1]
        seen = set()
        for row in samples["rows"]:
            example = row["row"]
            name = label["type"]["names"][example[label["name"]]]
            if name in seen:
                continue
            fetch(
                root / group / f"{row['row_idx']:02}-{name}.png", example["img"]["src"]
            )
            seen.add(name)
            if len(seen) == 10:
                break


def prepare(root, groups, layers, archive):
    root.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda group: examples(root, group), groups))
    if "language" in groups:
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            fetch(
                root / ("gpt2.safetensors" if name == "model.safetensors" else name),
                "https://huggingface.co/openai-community/gpt2/resolve/main/" + name,
            )
        for i in layers:
            point = "11.hook_resid_post" if i == 12 else f"{i}.hook_resid_pre"
            fetch(
                root / f"sae-{i}.safetensors",
                f"https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted/resolve/main/blocks.{point}/sae_weights.safetensors",
            )
    if set(groups) - {"language"}:
        if not archive:
            archive = root / "lf-cbm.zip"
            fetch(
                archive,
                "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
                + ARCHIVE,
            )
        if not zipfile.is_zipfile(archive):
            raise ValueError(
                "Download the authors’ saved_models zip manually and pass --archive PATH."
            )
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if n.startswith("saved_models/") and n.endswith((".pt", ".txt")):
                    z.extract(n, root)
        for name in groups:
            if name in ("cifar10", "cifar100"):
                fetch(
                    root / "RN50.pt",
                    f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA}/RN50.pt",
                )
                fetch(root / (name + ".txt"), f"{LF}/{name}_classes.txt")
            elif name == "photos":
                fetch(
                    root / "resnet50-0676ba61.pth",
                    "https://download.pytorch.org/models/resnet50-0676ba61.pth",
                )
                fetch(root / "imagenet.txt", LF + "/imagenet_classes.txt")
                fetch(root / "places365.txt", LF + "/categories_places365_clean.txt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    groups = ["language", "photos", "cifar10", "cifar100"]
    p.add_argument("--groups", nargs="+", choices=groups, default=groups)
    p.add_argument(
        "--layers", nargs="+", type=int, choices=range(13), default=range(13)
    )
    p.add_argument(
        "--archive", type=Path, help="Local LF-CBM saved_models zip from the authors"
    )
    args = p.parse_args()
    prepare(args.root, args.groups, args.layers, args.archive)
