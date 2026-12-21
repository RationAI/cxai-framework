"""Name ImageNet components from reference patches independently of the query."""

import argparse
from base64 import b64decode
from collections import Counter
from hashlib import sha256
from io import BytesIO
from functools import lru_cache
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from meeting_birds import png
from .discovery import BANK, K, bank_for

PROMPT = (
    "Three separate photo crops are shown side by side. What distinctive visual detail "
    "appears in at least two crops? Describe the pattern, color and part together. "
    "Reply with a 2 to 6 word label only. If no detail repeats, reply unclear."
)
MODEL = "Qwen3VL-2B-Instruct-Q4_K_M.gguf"
PROJECTOR = "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"


def panel(crops):
    sheet = Image.new("RGB", (288, 96))
    for j, crop in enumerate(crops):
        with Image.open(BytesIO(b64decode(crop.split(",")[1]))) as image:
            sheet.paste(image.resize((96, 96), Image.Resampling.LANCZOS), (96 * j, 0))
    return png(sheet)


def label(reply):
    name = reply.strip().strip('"“”').rstrip(".")
    if (
        not name
        or len(name.split()) > 6
        or len(name) > 65
        or name.lower() in {"none", "unknown", "unclear", "n/a"}
        or any(c in name for c in "?!\n")
    ):
        return None
    return name[0].upper() + name[1:]


@lru_cache(maxsize=1)
def catalogue():
    return json.loads(Path(__file__).with_name("reference_labels.json").read_text())


def describe(root, target, method, crops, call=None, models=(MODEL, PROJECTOR)):
    """Cache per reference set and component. No input, prediction or class name in prompt."""
    records = {}
    folder = root / BANK / "names" / str(target) / method
    for i, patches in crops.items():
        # A complement collects everything left over. Never give it a semantic label.
        if len(patches) != 3 or (method == "mcd" and int(i) == K):
            continue
        image = panel(patches)
        key = sha256(json.dumps([models, PROMPT, image]).encode()).hexdigest()
        path = folder / f"{i}-{key}.json"
        entry = catalogue().get(f"{BANK}/{target}/{method}/{i}")
        reviewed = entry is not None and key == entry["key"]
        if reviewed:
            reply = entry["reply"]
        elif path.is_file():
            reply = json.loads(path.read_text())["reply"]
        elif call is not None:
            reply = call(PROMPT, image)
            folder.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=folder, delete=False) as tmp:
                json.dump(dict(reply=reply, prompt=PROMPT, models=models), tmp)
            Path(tmp.name).replace(path)
        else:
            continue
        records[i] = dict(
            image=image,
            reply=reply,
            reviewed=reviewed,
            name=entry["label"] if reviewed else label(reply),
        )
    return records


def assign(root, result, call=None, models=(MODEL, PROJECTOR)):
    records = describe(
        root, result["target"], result["method"], result["exemplars"], call, models
    )
    if not records:
        return
    names = result["names"].copy()
    counts = Counter(rec["name"] for rec in records.values())
    for i, rec in records.items():
        name = rec["name"]
        if name:
            names[int(i)] = (
                name
                if counts[name] == 1 and result["method"] != "crp"
                else f"{name} ({result['names'][int(i)]})"
            )
    result["naming"] = dict(
        names=names, model=models[0], prompt=PROMPT, records=records
    )


def main():
    from cxai_demos.language_agent import VisualNamer
    from meeting_observer import LocalCalls
    from .spatial import bank_exemplars

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--classes", nargs="+", type=int)
    args = parser.parse_args()
    root = args.root
    targets = args.classes or sorted(int(p.stem) for p in (root / BANK).glob("*.pt"))
    if not targets:
        parser.error("Fit the reference banks first or specify --classes")
    net = VisualNamer(root / MODEL, root / PROJECTOR).model
    try:
        for target in targets:
            bank = bank_for(root, target)
            for method in ("ice", "mcd", "craft"):
                crops = bank_exemplars(root, bank, method)
                records = describe(root, target, method, crops, LocalCalls(net).vision)
                print(
                    target,
                    method,
                    {i: r["name"] for i, r in records.items()},
                    flush=True,
                )
    finally:
        net.close()


if __name__ == "__main__":
    main()
