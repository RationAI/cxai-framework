"""Find independent examples of the strongest channels and SAE coordinates."""

from collections import Counter, defaultdict
import gzip
import json

import torch

from .naming import MODEL, PROMPT, label, panel

TEXT_PROMPT = (
    "Each line ends at a token marked with [[ ]]. One feature activates strongly "
    "at those tokens. Name a pattern shared by the marked tokens or their preceding "
    "contexts. Give only a short label (2 to 6 words). If no pattern repeats, reply unclear."
)


def backbone_name(dataset):
    if dataset.startswith("cifar"):
        return "clip_RN50"
    return "resnet18_cub" if dataset == "cub" else "resnet50"


def coordinates(choice, result):
    dataset, model, method, _ = choice
    from cxai.agents.selection import observation_threshold, select

    selected = sorted(select(result["r"], observation_threshold(result["r"])))
    if dataset == "language":
        return f"gpt2-{method}", {i: result["ids"][i] for i in selected}
    if method == "terms" and model != "lf_cbm":
        return backbone_name(dataset), {i: i for i in selected}
    return None, {}


@torch.no_grad()
def text_examples(root, features, excluded):
    from .language import network, dictionary

    net, tokenizer = network(root)
    encoders = {}
    for key, ids in features.items():
        cut = int(key.split("-")[1])
        d = dictionary(root, cut)
        encoders[cut] = d.analysis[ids].T.contiguous(), d.bias[ids]
    dictionary.cache_clear()
    del d
    corpus = []
    with (root / "lambada-ref.jsonl").open() as stream:
        for index, line in enumerate(stream):
            text = json.loads(line)["text"]
            if index < 20 or any(prefix in text for prefix in excluded):
                continue
            ids = [net.config.bos_token_id, *tokenizer.encode(text).ids[:63]]
            corpus.append(ids)
            if len(corpus) == 512:
                break
    if len(corpus) != 512:
        raise ValueError("Expected 512 independent LAMBADA passages")
    peaks = defaultdict(list)
    for start in range(0, len(corpus), 8):
        batch = corpus[start : start + 8]
        tokens = torch.tensor([ids + [0] * (64 - len(ids)) for ids in batch])
        valid = torch.arange(64)[None, :] < torch.tensor(list(map(len, batch)))[:, None]
        states = net.transformer(
            tokens, use_cache=False, output_hidden_states=True
        ).hidden_states
        for cut, (analysis, bias) in encoders.items():
            state = states[cut] if cut < 12 else net.transformer.h[-1](states[-2])[0]
            values = ((state - state.mean(-1, keepdim=True)) @ analysis + bias).relu()
            scores, positions = values.masked_fill(~valid[..., None], 0).max(1)
            peaks[cut].extend(zip(scores.tolist(), positions.tolist()))
    for cut, rows in peaks.items():
        key = f"gpt2-{cut}"
        records = {}
        for j, feature in enumerate(features[key]):
            ranked = sorted(
                ((s[j], p[j], i) for i, (s, p) in enumerate(rows) if s[j] > 0),
                reverse=True,
            )
            snippets = []
            for _, pos, i in ranked:
                ids = corpus[i]
                prefix = tokenizer.decode(ids[max(1, pos - 8) : pos])
                word = tokenizer.decode([ids[pos]]) if pos else "[Start]"
                snippet = f"{prefix}[[{word}]]".replace("\n", " ")
                snippets.append(snippet)
                if len(snippets) == 4:
                    break
            if len(snippets) >= 2:
                records[feature] = dict(text="\n".join(snippets))
        yield key, records


@torch.no_grad()
def image_examples(root, features):
    from .discovery import examples
    from .spatial import reference_patches
    from .vision import features as encode, backbone
    from torchvision import transforms

    for name, ids in features.items():
        resize = transforms.Resize(
            224 if name == "clip_RN50" else 256,
            interpolation=transforms.InterpolationMode.BICUBIC
            if name == "clip_RN50"
            else transforms.InterpolationMode.BILINEAR,
        )
        crop = transforms.CenterCrop(224)
        images, fields = [], []
        for target in range(0, 1000, 5):
            _, img = next(examples(root, target))
            image = crop(resize(img))
            images.append(image)
            fields.append(encode(root, name, image.tobytes())[0][..., ids])
        patches = reference_patches(images, torch.stack(fields), ids)
        yield name, {i: dict(image=panel(crops)) for i, crops in patches.items()}
        encode.cache_clear()
        backbone.cache_clear()


def prepare(root, staging):
    groups = defaultdict(set)
    excluded = set()
    for path in sorted(staging.glob("*.gz")):
        if "-terms-" not in path.name and not path.name.startswith("language-"):
            continue
        data = json.loads(gzip.decompress(path.read_bytes()))
        result = data["extended"]
        key, coords = coordinates(data["choice"], result)
        if key:
            groups[key].update(coords.values())
        if "text" in result:
            excluded.add(result["text"])
    refs = root / "feature-references"
    refs.mkdir(exist_ok=True)
    for language in (True, False):
        features = {
            k: sorted(v) for k, v in groups.items() if k.startswith("gpt2-") == language
        }
        if not features:
            continue
        examples = (
            text_examples(root, features, excluded)
            if language
            else image_examples(root, features)
        )
        for key, records in examples:
            print(key, len(records), "of", len(features[key]), flush=True)
            (refs / f"{key}.json").write_text(json.dumps(records))


def repeated_token(snippets):
    """Use a directly inspectable label when most marked tokens agree."""
    words = [
        line.split("[[", 1)[-1][:-2].strip().casefold()
        for line in snippets.splitlines()
    ]
    word, count = Counter(words).most_common(1)[0]
    if not word or "�" in word or count <= len(words) / 2:
        return None
    if word == "[start]":
        return "Start of passage"
    return f"Token ‘{word}’"


def assign_features(root, choice, result, calls, model=MODEL):
    """Reuse a feature's reference evidence across queries and target logits."""
    key, coords = coordinates(choice, result)
    if not coords:
        return
    path = root / "feature-references" / f"{key}.json"
    if not path.is_file():
        return
    refs = json.loads(path.read_text())
    text = key.startswith("gpt2-")
    prompt = TEXT_PROMPT if text else PROMPT
    records = {}
    names = result["names"].copy()
    for i, feature in coords.items():
        evidence = refs.get(str(feature))
        if not evidence:
            continue
        reply = (
            calls.language(prompt, (evidence["text"],))
            if text
            else calls.vision(prompt, evidence["image"])
        )
        repeated = repeated_token(evidence["text"]) if text else None
        name = repeated if text else label(reply)
        if name:
            names[i] = f"{name} ({names[i]})"
        records[str(i)] = dict(
            **evidence, reply=reply, name=name, reviewed=False, repeated=bool(repeated)
        )
    if records:
        source = (
            "Each line ends at a peak activation of this layer’s feature in a different LAMBADA passage. The namer sees up to four lines from a separate set of 512 passages. The summary names a feature by its token only if that token has a majority after ignoring case and spacing. Other suggestions stay here for inspection."
            if text
            else "The namer sees three high-response patches for this channel, each from a different photo in a separate set of 200 ImageNetV2 images."
        )
        result["naming"] = dict(
            names=names, records=records, source=source, model=model, prompt=prompt
        )
