"""Small labelled graphs, designated-node queries and their signal domains."""

from dataclasses import dataclass

import torch
from torch import Tensor


DTYPE = torch.float64


@dataclass(frozen=True)
class Graph:
    """An undirected simple graph. Each node has a binary marker feature."""

    markers: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if not self.markers or any(v not in (0, 1) for v in self.markers):
            raise ValueError("expected at least one node and binary marker features")
        pairs = {tuple(sorted(edge)) for edge in self.edges}
        if len(pairs) != len(self.edges) or any(
            not 0 <= u < v < len(self.markers) for u, v in pairs
        ):
            raise ValueError("expected distinct undirected edges between valid nodes")

    def adjacency(self) -> Tensor:
        a = torch.zeros((len(self.markers), len(self.markers)), dtype=DTYPE)
        for u, v in self.edges:
            a[u, v] = a[v, u] = 1
        return a


@dataclass(frozen=True)
class NodeQuery:
    graph: Graph
    node: int

    def __post_init__(self):
        if self.node not in range(len(self.graph.markers)):
            raise ValueError("designated node is outside the graph")

    @property
    def positions(self) -> tuple[int, ...]:
        """Node IDs in localization order. LAST reads the designated node."""
        return tuple(v for v in range(len(self.graph.markers)) if v != self.node) + (
            self.node,
        )


def path(markers: tuple[int, ...]) -> Graph:
    return Graph(markers, tuple((v, v + 1) for v in range(len(markers) - 1)))


def calibration_graph() -> Graph:
    return path((1, 0, 0, 0))


def dataset() -> dict[str, Graph]:
    return {
        "Marked endpoint": path((1, 0, 0, 0, 0, 0)),
        "Marked interior": path((0, 0, 1, 0, 0)),
    }
