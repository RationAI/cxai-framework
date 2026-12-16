"""Generated from worked_instances.ipynb by scripts/build_docs.py."""
# ruff: noqa: E402

from cxai_demos.datasets import graphs
from cxai_demos.models import graphs as graph_model
from cxai.methods.gcexplainer import GCExplainer
from scipy.cluster.vq import kmeans2
import torch


def graph_gcexplainer() -> GCExplainer:
    states = graph_model.node_states(graphs.calibration_graph())
    # Fixed endpoint and interior seeds keep cluster ordering reproducible.
    centres, _ = kmeans2(states.numpy(), states[[0, 1]].numpy(), minit="matrix", missing="raise")
    return GCExplainer(graph_model.designated_state, graph_model.node_head(), centres=torch.from_numpy(centres))


from cxai.extensions.gcexplainer import extend_gcexplainer


def extend_graph_gcexplainer(method: GCExplainer) -> GCExplainer:
    return extend_gcexplainer(method, ordered_states=graph_model.ordered_states,
                       calibration_states=graph_model.node_states(graphs.calibration_graph()))
