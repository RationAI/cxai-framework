import pytest
import torch
from cxai_demos.datasets import graphs
from cxai_demos.graph_instances import extend_graph_gcexplainer, graph_gcexplainer
from cxai_demos.models import graphs as graph_model
from cxai_demos.report import explain

from cxai.components.cluster import NearestCentre


def test_node_membership_and_exemplars():
    m = graph_gcexplainer()
    graph = graphs.dataset()["Marked endpoint"]
    for node, score in [(1, 0.75), (3, -0.25)]:
        x = graphs.NodeQuery(graph, node)
        assert m.predict(x) == score
        assert m.presences(x).tolist() == [0, 1]
        assert "attribution_maps" not in explain(m, x)
        assert m.D is None
        torch.testing.assert_close(
            graph_model.neighbor_terms(x).sum() + graph_model.node_head().bias,
            m.predict(x),
        )
    assert graph_model.neighbor_terms(graphs.NodeQuery(graph, 1)).tolist() == [
        2,
        0,
        1,
        0,
        0,
        0,
    ]


def test_localizations_and_recovery_for_every_designation():
    m = graph_gcexplainer()
    original = m
    m = extend_graph_gcexplainer(original)
    for graph in [*graphs.dataset().values(), graphs.Graph((1,), ())]:
        for node in range(len(graph.markers)):
            x = graphs.NodeQuery(graph, node)
            out = explain(m, x)
            assert x.positions[-1] == node
            torch.testing.assert_close(
                out["concept_maps"],
                m.membership(graph_model.node_states(graph))[list(x.positions)],
            )
            for op, field, target in [
                (m.alpha, "concept_maps", "c"),
                (m.alpha_attr, "attribution_maps", "phi"),
                (m.alpha_rel, "relevance_maps", "r"),
            ]:
                torch.testing.assert_close(op(out[field]), out[target])
            assert out["attribution_maps"][:-1].count_nonzero() == 0
            active = int(out["C"].argmax())
            torch.testing.assert_close(
                out["reconstructed"], m.membership.centres[active]
            )
            torch.testing.assert_close(
                m.g(m.D(torch.zeros_like(out["C"]))) + out["phi"].sum(), out["f_A"]
            )
    assert original.ell is original.phi is original.D is None


def test_permuting_node_ids_preserves_fields():
    g = graphs.dataset()["Marked endpoint"]
    perm = [3, 0, 4, 5, 1, 2]
    markers = tuple(g.markers[perm.index(v)] for v in range(len(perm)))
    new = graphs.Graph(markers, tuple((perm[u], perm[v]) for u, v in g.edges))
    m = graph_gcexplainer()
    m = extend_graph_gcexplainer(m)
    a, b = graphs.NodeQuery(g, 1), graphs.NodeQuery(new, perm[1])
    first, second = explain(m, a), explain(m, b)
    for key in ["f", "f_A", "C", "phi", "r"]:
        torch.testing.assert_close(first[key], second[key])
    for key in ["concept_maps", "attribution_maps", "relevance_maps"]:
        correspondence = [b.positions.index(perm[node]) for node in a.positions]
        torch.testing.assert_close(first[key], second[key][correspondence])


def test_ties_and_invalid_inputs():
    bank = NearestCentre(torch.tensor([[0.0], [2.0]]))
    assert bank(torch.tensor([1.0])).tolist() == [1, 0]
    with pytest.raises(ValueError):
        graphs.NodeQuery(graphs.calibration_graph(), -1)
    with pytest.raises(ValueError):
        graphs.Graph((0, 1), ((0, 1), (1, 0)))
