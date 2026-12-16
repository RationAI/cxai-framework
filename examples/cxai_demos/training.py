"""A small, reproducible model and data for the library tutorial."""

from dataclasses import dataclass

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn

from cxai import Decomposition, decompose


@dataclass(frozen=True)
class DigitsRun:
    """Trained classifier and aligned samples for fitting and held-out evaluation."""

    network: nn.Module
    model: Decomposition
    target: int
    train: torch.Tensor
    train_labels: torch.Tensor
    test: torch.Tensor
    test_labels: torch.Tensor
    accuracy: float

    @property
    def target_images(self):
        return self.train[self.train_labels == self.target]

    @property
    def concept_labels(self):
        """Two binary annotations per training image, independent of digit class."""
        ink = self.train.mean((1, 2, 3))
        return torch.stack((ink > ink.median(), self.train[:, 0, 3, 3] > 0.5), dim=1)


def train_digits(seed=13, *, target=3) -> DigitsRun:
    """Train the CNN and select the digit logit to explain."""
    with torch.random.fork_rng(), threadpool_limits(limits=1):
        torch.manual_seed(seed)
        return _digits(seed, target)


def _digits(seed, target):
    """Train a small CNN on real handwritten digits distributed with scikit-learn."""
    x, y = load_digits(return_X_y=True)
    train, test, labels, truth = train_test_split(
        x, y, random_state=seed, stratify=y, test_size=0.2
    )

    def images(data):
        return torch.tensor(data, dtype=torch.float32).reshape(-1, 1, 8, 8) / 16

    train, test = images(train), images(test)
    labels = torch.tensor(labels, dtype=torch.long)
    features = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 24, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1),
        nn.ReLU(),
    )
    head = nn.Linear(32, 10)
    network = nn.Sequential(features, nn.AdaptiveAvgPool2d(1), nn.Flatten(), head)
    opt = torch.optim.Adam(network.parameters(), lr=0.004)
    for _ in range(15):
        for ix in torch.randperm(len(train)).split(64):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(network(train[ix]), labels[ix])
            loss.backward()
            opt.step()
    network.eval()
    truth = torch.as_tensor(truth)
    with torch.no_grad():
        accuracy = float((network(test).argmax(1) == truth).float().mean())
    model = decompose(features, classifier=head, target=target)
    return DigitsRun(network, model, target, train, labels, test, truth, accuracy)
