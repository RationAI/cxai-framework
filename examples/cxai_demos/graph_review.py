"""Graph-level examples for frequency coordinates and prototype similarities."""

from cxai_demos.models.graphs import node_head, node_states
from cxai.methods.graph_cbm import GraphCBM
from cxai.methods.protgnn import ProtGNN


def graph_cbm():
    def support(graph, i):
        # One-round rooted WL signatures for unmarked endpoints with an unmarked
        # neighbour and marked endpoints with an unmarked neighbour.
        a = graph.adjacency()
        labels = a.new_tensor(graph.markers)
        roots = (labels == i) & (a.sum(1) == 1) & ((a @ labels) == 0)
        return (roots | ((a @ roots.to(a)) > 0)).to(a)

    return GraphCBM(lambda graph: node_states(graph).mean(0), node_head(), support)


def protgnn():
    def h(graph):
        z = node_states(graph).mean(0)
        distances = (z - z.new_tensor([[1.65, 0.0], [2.0, 0.25]])).square().sum(-1)
        return ((distances + 1) / (distances + 0.01)).log()

    return ProtGNN(h, node_head())
