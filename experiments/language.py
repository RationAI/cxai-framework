"""Small causal language experiment on a text file or bundled dataset descriptions."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits
from torch import nn

from cxai import Realization, evaluate, token_model
from cxai.components import fit_sparse_autoencoder, magnitude, spatial_max
from cxai.extensions.recipes import (
    AffineAttribution,
    BlockMap,
    FromLocalization,
    RelevanceFromAttribution,
)


def run(text, k, seed):
    torch.manual_seed(seed)
    words = re.findall(r"\w+|[^\w\s]", text.lower())
    split = int(len(words) * 0.8)
    if len(words) - split < 32:
        raise ValueError("provide at least 160 tokens")
    vocab = ["<unk>"] + [w for w, _ in Counter(words[:split]).most_common(1999)]
    lookup = {w: i for i, w in enumerate(vocab)}
    tokens = torch.tensor([lookup.get(w, 0) for w in words])
    embed = nn.Embedding(len(vocab), 32)
    recurrent = nn.GRU(32, 32, batch_first=True)
    head = nn.Linear(32, len(vocab))
    opt = torch.optim.Adam(
        nn.ModuleList([embed, recurrent, head]).parameters(), lr=0.01
    )

    def hidden(prefix):
        return recurrent(embed(prefix))[0]

    samples = tokens[:split].unfold(0, 13, 12)
    for _ in range(8):
        for batch in samples[torch.randperm(len(samples))].split(32):
            logits = head(hidden(batch[:, :-1]))
            loss = nn.functional.cross_entropy(
                logits.flatten(0, 1), batch[:, 1:].flatten()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    embed.eval()
    recurrent.eval()
    head.eval()
    target = next(i for i, w in enumerate(vocab) if w.isalpha())
    model = token_model(hidden, head, target=target)
    train = samples[:128, :-1]
    test = [
        tokens[i : i + length]
        for i, length in zip(range(split, len(words) - 12, 12), [5, 9, 12] * 32)
    ]
    ae = fit_sparse_autoencoder(model.latent(train), k, seed=seed)
    method = Realization(
        model=model,
        autoencoder=ae,
        recipes=(
            AffineAttribution(),
            BlockMap(lambda v: -torch.expm1(-v)),
            FromLocalization(spatial_max),
            RelevanceFromAttribution(magnitude),
        ),
    )
    x = test[0]
    torch.testing.assert_close(method.predict(x), head(hidden(x))[-1, target])
    torch.testing.assert_close(
        method.concept_localizations(x).amax(0), method.presences(x)
    )
    return dict(
        seed=seed,
        target=vocab[target],
        train_tokens=split,
        test_prefixes=len(test),
        prefix=[vocab[i] for i in x],
        **evaluate(method, test),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if args.corpus:
        text = args.corpus.read_text(encoding="utf-8")
    else:
        from sklearn.datasets import load_diabetes, load_digits, load_iris, load_wine

        text = "\n".join(
            load().DESCR for load in [load_iris, load_digits, load_wine, load_diabetes]
        )
    with threadpool_limits(limits=1):
        print(json.dumps(run(text, args.k, args.seed), indent=2))
