"""Add held-out CUB-200-2011 images and LF-CBM to the local demo."""

import argparse
from base64 import b64encode
from io import BytesIO
from math import fsum
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from cxai.agents import catalogue
from cxai.components.channels import AffineHead
from cxai.methods.lf_cbm import LFCBM


def records(path):
    return dict(line.split(" ", 1) for line in path.read_text().splitlines())


def crop(path):
    """The published ResNet-18 transform up to tensor normalization."""
    with Image.open(path) as original:
        image = original.convert("RGB")
    w, h = image.size
    size = (256 * w // min(w, h), 256 * h // min(w, h))
    image = image.resize(size, Image.Resampling.BILINEAR)
    x, y = (round((d - 224) / 2) for d in size)
    return image.crop((x, y, x + 224, y + 224))


def png(image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + b64encode(buf.getvalue()).decode()


def localize(cells, weight, terms):
    """Distribute bounded relevance over the magnitude of the signed cell terms."""
    attribution = cells * weight / (cells.shape[0] * cells.shape[1])
    torch.testing.assert_close(attribution.sum((0, 1)), terms, atol=1e-5, rtol=1e-5)
    relevance = -torch.expm1(-terms.abs())
    mass = attribution.abs().sum((0, 1))
    fractions = attribution.abs() / torch.where(mass > 0, mass, 1)
    maps = fractions * relevance
    torch.testing.assert_close(maps.sum((0, 1)), relevance)
    return attribution, relevance, maps


class Birds:
    def __init__(self, root):
        from pytorchcv.models.resnet_cub import resnet18_cub

        self.data = root / "CUB_200_2011"
        self.labels = records(self.data / "image_class_labels.txt")
        split = records(self.data / "train_test_split.txt")
        self.paths = {
            i: p
            for i, p in records(self.data / "images.txt").items()
            if split[i] == "0"
        }
        names = records(self.data / "classes.txt")
        self.classes = [
            names[str(i)].split(".", 1)[1].replace("_", " ") for i in range(1, 201)
        ]
        base = root / "saved_models/cub_lf_cbm"
        self.catalogue = catalogue((base / "concepts.txt").read_text().splitlines())
        self.names = [entry.name for entry in self.catalogue]

        def load(path):
            return torch.load(path, weights_only=True, map_location="cpu")

        self.proj, self.mean, self.std, self.weight, self.bias = (
            load(base / (key + ".pt"))
            for key in ("W_c", "proj_mean", "proj_std", "W_g", "b_g")
        )
        if (
            self.weight.shape != (len(self.classes), len(self.names))
            or (self.std <= 0).any()
        ):
            raise ValueError("Check the LF-CBM checkpoint and concept list")
        net = resnet18_cub()
        net.load_state_dict(load(root / "resnet18_cub-2333-200d8b9c.pth"))
        self.features = net.eval().features
        self.grid = torch.nn.Sequential(*list(self.features.children())[:-1])

    def project(self, vectors):
        return (vectors @ self.proj.T - self.mean) / self.std

    @staticmethod
    def normalize(x):
        mean = x.new_tensor([0.485, 0.456, 0.406])
        std = x.new_tensor([0.229, 0.224, 0.225])
        return ((x - mean) / std).permute(2, 0, 1).unsqueeze(0)

    def concepts(self, x):
        return self.project(self.features(self.normalize(x)).flatten(1))[0]

    @torch.inference_mode()
    def infer(self, key):
        if key not in self.paths:
            raise ValueError(f"{key} is not a CUB test image")
        image = crop(self.data / "images" / self.paths[key])
        x = torch.from_numpy(np.array(image)).float() / 255
        batch = self.normalize(x)
        z = self.project(self.features(batch).flatten(1))[0]
        logits = self.weight @ z + self.bias
        y = int(logits.argmax())
        label = self.classes[int(self.labels[key]) - 1]
        answer = self.classes[y]
        weight, bias = self.weight[y], float(self.bias[y])
        cells = self.project(self.grid(batch)[0].permute(1, 2, 0))
        # At the concept cut the latent state is the pooled standardized projection.
        method = LFCBM(self.concepts, AffineHead(weight, bias))
        terms = method.attributions(x)
        induced = method.induced_predict(x)
        recovered = method.recover_from_attributions(x)
        for actual, expected in [
            (cells.mean((0, 1)), z),
            (terms, z * weight),
            (method.predict(x), logits[y]),
            (induced, logits[y]),
            (recovered, logits[y]),
        ]:
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        signed, r, maps = localize(cells, weight, terms)
        return dict(
            image=png(image),
            file=self.paths[key],
            label=label,
            answer=answer,
            score=float(logits[y]),
            f_A=float(induced),
            recovered=float(recovered),
            logits=logits.tolist(),
            bias=bias,
            weight=weight.tolist(),
            z=z.tolist(),
            phi=terms.tolist(),
            c=z.sigmoid().tolist(),
            # Display a bounded field. Mean log-odds followed by sigmoid recovers c.
            concept_maps=cells.double().sigmoid().movedim(-1, 0).tolist(),
            r=r.tolist(),
            attribution_maps=signed.movedim(-1, 0).tolist(),
            relevance_maps=maps.movedim(-1, 0).tolist(),
        )

    def examples(self, keys):
        return dict(
            order=list(keys),
            names=self.names,
            classes=self.classes,
            images={k: self.infer(k) for k in keys},
        )


def check_species(birds):
    """Run one complete explanation per species without saving the photographs."""
    from meeting_agent import meeting_run

    first = {}
    for key in birds.paths:
        first.setdefault(birds.labels[key], key)
    if len(first) != len(birds.classes):
        raise ValueError("Missing test species")
    correct = 0
    errors = []
    for key in first.values():
        data = {"birds": birds.examples([key])}
        row = data["birds"]["images"][key]
        trace = meeting_run(data, ("birds", "resnet18", "lf-cbm", key))["trace"]
        if any(
            reader["name"] not in trace["writer"]["text"] for reader in trace["readers"]
        ):
            raise ValueError(f"Omitted a selected name on image {key}")
        correct += row["answer"] == row["label"]
        errors.append(abs(fsum([row["bias"], *row["phi"]]) - row["score"]))
    print(
        f"First test image per species: {correct}/{len(errors)} correct, maximum absolute recovery error {max(errors):.8g}"
    )


def save_birds(data, archive):
    from meeting import ROOT, embedded
    from meeting_recordings import replay

    bundle = dict(
        data=data["birds"],
        recordings=replay(data, archive, birds=True),
        blind=replay(data, archive, birds=True, agent="blind"),
        located=replay(data, archive, birds=True, agent="located"),
        context=replay(data, archive, birds=True, agent="context"),
    )
    from meeting_agent import add_selection_data

    add_selection_data(data, bundle["located"])
    path = ROOT / "docs/local/birds.js"
    path.parent.mkdir(exist_ok=True)
    path.write_text("window.localBirds=" + embedded(bundle) + ";\n")
    return path


def main():
    from meeting import ROOT
    from meeting_agent import run_all
    from serve_explorer import demo_examples

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Local CUB images, metadata and LF-CBM weights"
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        default="721 4555 10662 10543 896 4077 179".split(),
        help="Test image IDs",
    )
    parser.add_argument(
        "--check-species",
        action="store_true",
        help="Also run the first test image per species",
    )
    args = parser.parse_args()
    data = demo_examples()
    birds = Birds(args.root)
    data["birds"] = birds.examples(args.ids)
    run_all(data)
    for key, sample in data["birds"]["images"].items():
        print(
            key,
            sample["label"],
            "->",
            sample["answer"],
            sample["trace"]["reporter"]["text"],
        )
    path = save_birds(data, ROOT / "docs/local/observations.json")
    print(path)
    if args.check_species:
        check_species(birds)


if __name__ == "__main__":
    main()
