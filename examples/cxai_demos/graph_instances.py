"""Worked graph realizations shared by the notebooks and demos."""

import torch
from scipy.cluster.vq import kmeans2

from cxai.extensions.gcexplainer import extend_gcexplainer
from cxai.methods.gcexplainer import GCExplainer
from cxai_demos.datasets import graphs
from cxai_demos.models import graphs as graph_model


def graph_gcexplainer() -> GCExplainer:
    states = graph_model.node_states(graphs.calibration_graph())
    # Fixed endpoint and interior seeds keep cluster ordering reproducible.
    centres, _ = kmeans2(
        states.numpy(), states[[0, 1]].numpy(), minit="matrix", missing="raise"
    )
    return GCExplainer(
        graph_model.designated_state,
        graph_model.node_head(),
        centres=torch.from_numpy(centres),
    )


def extend_graph_gcexplainer(method: GCExplainer) -> GCExplainer:
    return extend_gcexplainer(
        method,
        ordered_states=graph_model.ordered_states,
        calibration_states=graph_model.node_states(graphs.calibration_graph()),
    )
