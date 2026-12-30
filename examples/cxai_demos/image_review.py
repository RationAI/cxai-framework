"""Small fixed fitted parameters for the reviewed image decompositions."""

import torch
from torch.nn.functional import normalize

from cxai.components import NMF, Layer, Suffix
from cxai.components.channels import AffineHead
from cxai.components.detectors import (
    FocalHead,
    KernelProbe,
    MaxHead,
    ProbabilityHead,
    RuleGate,
    SegmentProbe,
    SigmoidGate,
)
from cxai.components.dictionaries import (
    LeftInverse,
    LinearDictionary,
    SimilarityDictionary,
    Subspaces,
)
from cxai.components.spatial import GAP
from cxai.components.vector import AffineProbes
from cxai.methods.ace import ACE
from cxai.methods.car import CAR
from cxai.methods.cbm_prob import CBMProbabilities
from cxai.methods.cbm_zero import CBMZero
from cxai.methods.cem import CEM
from cxai.methods.conceptshap import ConceptSHAP
from cxai.methods.craft import CRAFT
from cxai.methods.dcr import DCR
from cxai.methods.dn_cbm import DNCBM
from cxai.methods.face import FACE
from cxai.methods.hu_mcd import HUMCD
from cxai.methods.ibd import IBD
from cxai.methods.labo import LaBo
from cxai.methods.lf_cbm import LFCBM
from cxai.methods.mcd import MCD
from cxai.methods.net2vec import Net2Vec
from cxai.methods.network_dissection import NetworkDissection
from cxai.methods.pcbm import PCBM
from cxai.methods.pcbm_h import HybridPCBM
from cxai.methods.pipnet import PIPNet
from cxai.methods.protopnet import ProtoPNet
from cxai.methods.protopool import ProtoPool
from cxai.methods.prototree import ProtoTree
from cxai.methods.selective_cbm import SelectiveCBM
from cxai.methods.senn import SENN
from cxai_demos.models.vehicles import spatial_model, spatial_parts
from cxai_demos.vehicle_instances import vehicle_ice


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


# Illustrative class readouts in vehicle class order (Bicycle, Motorcycle).
WEIGHTS = tensor([[1.0, -0.5, 0.75], [0.4, -0.25, 1.5]])
DIRECTIONS = tensor([[1.0, 0.2, 0], [0, 1, 0.2], [0.1, 0, 1]])


def head(y):
    return AffineHead(WEIGHTS[y], 0.15)


def field(x):
    return spatial_parts(x)[..., :3]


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


def cbm_prob(y=0):
    return CBMProbabilities(lambda x: pooled(x).sigmoid(), head(y))


def cem(y=0):
    return CEM(
        embedding_pairs,
        3,
        SigmoidGate(tensor([1.0, 0.3, -0.5, 0.2]), 0),
        AffineHead(WEIGHTS[y].repeat_interleave(2), 0.1),
    )


def dcr(y=0):
    polarity = (1, -1)[y]
    return DCR(
        Layer(rule_blocks),
        3,
        RuleGate(
            lambda w: (polarity * w[0]).sigmoid(),
            lambda w: (w[1] + polarity * w[0].mean()).sigmoid(),
        ),
    )


def pcbm(y=0):
    return PCBM(projections, head(y))


def pcbm_h(y=0):
    return HybridPCBM(
        lambda x: torch.cat((projections(x), pooled(x))),
        AffineHead(torch.cat((WEIGHTS[y], 0.4 * WEIGHTS[y])), 0.15),
        3,
    )


def lf_cbm(y=0):
    return LFCBM(lambda x: ((pooled(x) @ DIRECTIONS.T) - 0.1) / 0.5, head(y))


def labo(y=0):
    return LaBo(
        lambda x: normalize(pooled(x), dim=-1) @ normalize(DIRECTIONS, dim=-1).T,
        AffineHead(WEIGHTS[y].softmax(0), 0.0),
    )


def dn_cbm(y=0):
    return DNCBM(lambda x: (pooled(x) @ DIRECTIONS.T - 0.01).relu(), head(y))


def similarities(x):
    return normalize(pooled(x), dim=-1) @ normalize(DIRECTIONS, dim=-1).T


def selective_cbm(y=0):
    return SelectiveCBM(lambda x: (similarities(x) - 0.1).relu(), head(y))


def senn(y=0):
    return SENN(lambda x: torch.stack((pooled(x), WEIGHTS[y] + 0.1 * pooled(x))), 3)


def protopnet(y=0):
    return ProtoPNet(patch_similarity, MaxHead(WEIGHTS[y], 0.15))


def protopool(y=0):
    return ProtoPool(patch_similarity, FocalHead(WEIGHTS[y], 0.15))


def prototree(y=0):
    paths = [[(0, False)], [(0, True), (1, False)], [(0, True), (1, True)]]
    bicycle = tensor([0.15, 0.55, 0.8])
    return ProtoTree(
        lambda x: torch.exp(
            -torch.linalg.vector_norm(field(x).unsqueeze(-2) - DIRECTIONS[:2], dim=-1)
        ),
        paths,
        (bicycle, 1 - bicycle)[y],
    )


def pipnet(y=0):
    return PIPNet(
        lambda x: (field(x) @ DIRECTIONS.T).softmax(-1),
        MaxHead(WEIGHTS[y].abs(), 0.0, 0.1),
    )


def separators():
    return AffineProbes(DIRECTIONS, tensor([-0.15, -0.15, -0.15]))


def ace(y=0):
    def segments(x, i):
        # Toy segments are grid cells assigned to the closest fitted centre.
        z = field(x)
        distances = (z[..., None, :] - DIRECTIONS).square().sum(-1)
        support = (distances.argmin(-1) == i) & (z.norm(dim=-1) > 0)
        return torch.nn.functional.interpolate(
            support[None, None].to(x), size=x.shape[:2], mode="nearest"
        )[0]

    return ACE(pooled, head(y), separators(), segments=segments)


def car(y=0):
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
    return CAR(lambda x: x.mean((0, 1)) * 0.2, head(y), probe, positive, negative)


def spatial_score(y):
    return GAP(WEIGHTS[y], 0.15)


def net2vec(y=0):
    return Net2Vec(
        field,
        spatial_score(y),
        SegmentProbe(tensor([0.5] * 3), DIRECTIONS, tensor([-0.2] * 3)),
    )


def network_dissection(y=0):
    return NetworkDissection(field, spatial_score(y), tensor([0.5] * 3))


def ibd(y=0):
    return IBD(
        field,
        GAP(WEIGHTS[y], 0.15),
        AffineProbes(DIRECTIONS, tensor([0.0] * 3)),
        tensor([[1.0, 0.4, -0.3], [0.5, -0.2, 1.25]])[y],
    )


def cbm_zero(y=0):
    normals = torch.cat((DIRECTIONS, tensor([[1.0, 1.0, 0.0]])))
    return CBMZero.from_classifier(
        pooled,
        LeftInverse(normals, tensor([0.1, 0.2, 0.0, 0.05])),
        torch.stack((WEIGHTS[0], -0.3 * WEIGHTS[0])),
        tensor([0.1, -0.2]),
        y,
    )


def subspaces():
    return Subspaces([DIRECTIONS[0, :, None], DIRECTIONS[1, :, None]])


def mcd(y=0):
    """Use the same three rays as ICE. The residual spans the basket channel."""
    model = spatial_model(y)
    rays = vehicle_ice(y).dictionary.U
    return MCD(Layer(model.h), model.g, Subspaces([v[:, None] for v in rays]))


def hu_mcd(y=0):
    def segment_state(sample):
        x, mask = sample
        return pooled(x * mask[..., None])

    return HUMCD(segment_state, head(y), subspaces())


def craft(y=0):
    return CRAFT(field, Suffix(head(y)), NMF(DIRECTIONS))


def face():
    return FACE(
        field,
        ProbabilityHead(torch.stack((WEIGHTS[0], -WEIGHTS[0])), tensor([0.1, -0.1])),
        LinearDictionary(DIRECTIONS[:2]),
    )


def conceptshap(y=0):
    dictionary = SimilarityDictionary(
        DIRECTIONS, 0.25, lambda w: (w @ DIRECTIONS).relu() @ DIRECTIONS.T
    )
    return ConceptSHAP(field, spatial_score(y), dictionary)
