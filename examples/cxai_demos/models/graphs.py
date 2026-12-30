"""A fixed one-layer message-passing node classifier."""

import torch
from torch import Tensor

from cxai_demos.datasets.graphs import DTYPE, Graph, NodeQuery
from cxai.components.channels import AffineHead


def node_states(graph: Graph) -> Tensor:
    """Aggregate the messages (1, marker/4) from each neighbor. Shape (nodes, 2)."""
    markers = torch.tensor(graph.markers, dtype=DTYPE)
    messages = torch.stack((torch.ones_like(markers), markers / 4), dim=-1)
    return graph.adjacency() @ messages


def designated_state(x: NodeQuery) -> Tensor:
    return node_states(x.graph)[x.node]


def ordered_states(x: NodeQuery) -> Tensor:
    return node_states(x.graph)[list(x.positions)]


def node_head() -> AffineHead:
    return AffineHead(torch.tensor([1.0, 4.0], dtype=DTYPE), -2.25)


def neighbor_terms(x: NodeQuery) -> Tensor:
    """Exact incoming terms in original node-ID order, before adding the head intercept."""
    messages = 1 + torch.tensor(x.graph.markers, dtype=DTYPE)
    return x.graph.adjacency()[x.node] * messages
