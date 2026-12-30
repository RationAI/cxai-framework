"""Read two handwritten digits independently, then add their predicted values."""

from functools import partial

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.functional import one_hot

from cxai.components import Layer
from cxai.components.channels import AffineHead
from cxai.components.model import reference_sum
from cxai.components.spatial import GAP, NMF
from cxai.components.tokens import class_terms
from cxai.methods.cbm_prob import CBMProbabilities
from cxai.methods.ice import ICE


def fit():
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32)[:, None] / 16
    y = torch.tensor(digits.target)
    train, test = train_test_split(
        range(len(y)), test_size=0.2, random_state=42, stratify=y
    )
    with torch.random.fork_rng():
        torch.manual_seed(42)
        models = {
            "cnn": nn.Sequential(
                nn.Conv2d(1, 24, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(24, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(512, 64),
                nn.ReLU(),
                nn.Linear(64, 10),
            ),
            "linear": nn.Sequential(nn.Flatten(), nn.Linear(64, 10)),
        }
        for key, net in models.items():
            optimizer = torch.optim.Adam(
                net.parameters(), lr=0.003 if key == "cnn" else 0.02
            )
            for _ in range(24):
                for batch in torch.tensor(train)[torch.randperm(len(train))].split(64):
                    optimizer.zero_grad()
                    nn.functional.cross_entropy(net(x[batch]), y[batch]).backward()
                    optimizer.step()
            net.eval()
    return x, y, train, test, models


def methods(net, reference, k=6):
    """Two decompositions of exactly the same hard digit bottleneck."""

    def cells(pair):
        predicted = net(pair).argmax(-1)
        return one_hot(predicted, 10).float().view(1, 2, 10)

    weights = torch.arange(10, dtype=torch.float32)
    head = AffineHead(weights.repeat(2), 0.0)
    cbm = CBMProbabilities(lambda pair: cells(pair).flatten(), head).extend(
        phi=partial(class_terms, weights=head.weight), rho=reference_sum
    )
    # For one-hot features the scatter matrix is diagonal. The leading
    # coordinate axes attain the unconstrained rank-k optimum and are
    # nonnegative, so they also solve this NMF problem exactly.
    counts = net(reference).argmax(-1).bincount(minlength=10)
    axes = counts.argsort(descending=True, stable=True)[:k]
    dictionary = NMF(torch.eye(10)[axes])
    ice = ICE(Layer(cells), GAP(2 * weights, 0.0), dictionary=dictionary)
    return cbm, ice, axes


def pair_accuracy(predictions, labels):
    """Fraction of exact sums across unordered pairs of different held-out images."""
    left, right = torch.triu_indices(len(labels), len(labels), offset=1)
    correct = predictions[left] + predictions[right] == labels[left] + labels[right]
    return dict(correct=int(correct.sum()), total=len(correct))
