"""Small fixed fitted parameters for the Appendix B image decompositions."""

import torch
from torch.nn.functional import normalize

from cxai.catalogue.channels import AffineHead
from cxai.catalogue.detectors import (
    FocalHead,
    KernelProbe,
    MaxHead,
    ProbabilityHead,
    RuleGate,
    SegmentProbe,
    SigmoidGate,
)
from cxai.catalogue.dictionaries import (
    LeftInverse,
    LinearDictionary,
    SimilarityDictionary,
    Subspaces,
)
from cxai.catalogue.spatial import GAP
from cxai.catalogue.vector import AffineProbes
from cxai.models.vehicles import part_field
from cxai.variants.ace import ACE
from cxai.variants.car import CAR
from cxai.variants.cbm_prob import CBMProbabilities
from cxai.variants.cbm_zero import CBMZero
from cxai.variants.cem import CEM
from cxai.variants.conceptshap import ConceptSHAP
from cxai.variants.craft import CRAFT
from cxai.variants.dcr import DCR
from cxai.variants.dn_cbm import DNCBM
from cxai.variants.face import FACE
from cxai.variants.hu_mcd import HUMCD
from cxai.variants.ibd import IBD
from cxai.variants.labo import LaBo
from cxai.variants.lf_cbm import LFCBM
from cxai.variants.mcd import MCD
from cxai.variants.net2vec import Net2Vec
from cxai.variants.network_dissection import NetworkDissection
from cxai.variants.pcbm import PCBM
from cxai.variants.pcbm_h import HybridPCBM
from cxai.variants.pipnet import PIPNet
from cxai.variants.protopnet import ProtoPNet
from cxai.variants.protopool import ProtoPool
from cxai.variants.prototree import ProtoTree
from cxai.variants.selective_cbm import SelectiveCBM
from cxai.variants.senn import SENN


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


WEIGHTS = tensor([1.0, -0.5, 0.75])
DIRECTIONS = tensor([[1.0, 0.2, 0], [0, 1, 0.2], [0.1, 0, 1]])
HEAD = AffineHead(WEIGHTS, 0.15)


def field(x):
    return part_field(x)[..., :3]


def pooled(x):
    return field(x).mean((0, 1))


def patch_similarity(x):
    distance = (field(x).unsqueeze(-2) - DIRECTIONS).square().sum(-1)
    return ((1 + distance) / (0.01 + distance)).log()


def concept_fields(x):
    return field(x) @ DIRECTIONS.T / DIRECTIONS.square().sum(-1)


def projections(x):
    return concept_fields(x).mean((0, 1))


def embedding_pairs(x):
    v = pooled(x)
    return torch.stack((v, 0.5 * v, -0.3 * v, -0.1 * v))


def truth_logits(x):
    return field(x) @ DIRECTIONS.T


def rule_blocks(x):
    v = pooled(x)
    return torch.stack((v, 0.5 * v, truth_logits(x).mean((0, 1)).sigmoid()))


def cbm_prob():
    return CBMProbabilities(lambda x: pooled(x).sigmoid(), HEAD)


def cem():
    return CEM(
        embedding_pairs,
        3,
        SigmoidGate(tensor([1.0, 0.3, -0.5, 0.2]), 0),
        AffineHead(WEIGHTS.repeat_interleave(2), 0.1),
    )


def dcr():
    return DCR(
        rule_blocks,
        3,
        RuleGate(lambda w: w[0].sigmoid(), lambda w: (w[1] + w[0].mean()).sigmoid()),
    )


def pcbm():
    return PCBM(projections, HEAD)


def pcbm_h():
    return HybridPCBM(
        lambda x: torch.cat((projections(x), pooled(x))),
        AffineHead(torch.cat((WEIGHTS, 0.4 * WEIGHTS)), 0.15),
        3,
    )


def lf_cbm():
    return LFCBM(lambda x: ((pooled(x) @ DIRECTIONS.T) - 0.1) / 0.5, HEAD)


def labo():
    return LaBo(
        lambda x: normalize(pooled(x), dim=-1) @ normalize(DIRECTIONS, dim=-1).T,
        AffineHead(WEIGHTS.softmax(0), 0.0),
    )


def dn_cbm():
    return DNCBM(lambda x: (pooled(x) @ DIRECTIONS.T - 0.01).relu(), HEAD)


def similarities(x):
    return normalize(pooled(x), dim=-1) @ normalize(DIRECTIONS, dim=-1).T


def selective_cbm():
    return SelectiveCBM(lambda x: (similarities(x) - 0.1).relu(), HEAD)


def senn():
    return SENN(lambda x: torch.stack((pooled(x), WEIGHTS + 0.1 * pooled(x))), 3)


def protopnet():
    return ProtoPNet(patch_similarity, MaxHead(WEIGHTS, 0.15))


def protopool():
    return ProtoPool(patch_similarity, FocalHead(WEIGHTS, 0.15))


def prototree():
    paths = [[(0, False)], [(0, True), (1, False)], [(0, True), (1, True)]]
    return ProtoTree(
        lambda x: torch.exp(
            -torch.linalg.vector_norm(field(x).unsqueeze(-2) - DIRECTIONS[:2], dim=-1)
        ),
        paths,
        tensor([0.15, 0.55, 0.8]),
    )


def pipnet():
    return PIPNet(
        lambda x: (field(x) @ DIRECTIONS.T).softmax(-1),
        MaxHead(WEIGHTS.abs(), 0.0, 0.1),
    )


def separators():
    return AffineProbes(DIRECTIONS, tensor([-0.15, -0.15, -0.15]))


def ace():
    return ACE(pooled, HEAD, separators())


def car():
    positive = DIRECTIONS[:, None, :]
    negative = torch.zeros_like(positive)

    def kernel(z, points):
        return torch.exp(-(points - z).square().sum(-1))

    probe = KernelProbe(
        torch.cat((positive, negative), 1),
        tensor([[1.0, -1.0]]).repeat(3, 1),
        tensor([0.45, 0.45, 0.45]),
        kernel,
    )
    return CAR(lambda x: x.mean((0, 1)) * 0.2, HEAD, probe, positive, negative)


def spatial_score(z):
    return HEAD(z.mean((0, 1)))


def net2vec():
    return Net2Vec(
        field,
        spatial_score,
        SegmentProbe(tensor([0.5] * 3), DIRECTIONS, tensor([-0.2] * 3)),
    )


def network_dissection():
    return NetworkDissection(field, spatial_score, tensor([0.5] * 3))


def ibd():
    return IBD(
        field,
        GAP(WEIGHTS, 0.15),
        AffineProbes(DIRECTIONS, tensor([0.0] * 3)),
        tensor([1.0, 0.4, -0.3]),
    )


def cbm_zero():
    normals = torch.cat((DIRECTIONS, tensor([[1.0, 1.0, 0.0]])))
    return CBMZero(
        pooled,
        LeftInverse(normals, tensor([0.1, 0.2, 0.0, 0.05])),
        torch.stack((WEIGHTS, -0.3 * WEIGHTS)),
        tensor([0.1, -0.2]),
        0,
    )


def subspaces():
    return Subspaces([DIRECTIONS[0, :, None], DIRECTIONS[1, :, None]])


def mcd():
    return MCD(field, GAP(WEIGHTS, 0.15), subspaces())


def hu_mcd():
    def segment_state(sample):
        x, mask = sample
        return pooled(x * mask[..., None])

    return HUMCD(segment_state, HEAD, subspaces())


def craft():
    return CRAFT(field, HEAD, DIRECTIONS)


def face():
    return FACE(
        field,
        ProbabilityHead(torch.stack((WEIGHTS, -WEIGHTS)), tensor([0.1, -0.1])),
        LinearDictionary(DIRECTIONS[:2]),
    )


def conceptshap():
    dictionary = SimilarityDictionary(
        DIRECTIONS, 0.25, lambda w: (w @ DIRECTIONS).relu() @ DIRECTIONS.T
    )
    return ConceptSHAP(field, spatial_score, dictionary)
