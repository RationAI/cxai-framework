"""Token examples with the original context retained at each model decomposition."""

import torch

from cxai.catalogue.channels import AffineHead
from cxai.catalogue.dictionaries import (
    GroupDictionary,
    SparseDictionary,
    TopKDictionary,
)
from cxai.models.text import token_states, vocabulary_row
from cxai.variants.cbllm_cls import ClassifierCBLLM
from cxai.variants.classifsae import ClassifSAE
from cxai.variants.mlp_sae import MLPSAE
from cxai.variants.residual_sae import ResidualSAE
from cxai.variants.sasa import SASA

ATOMS = torch.eye(3, dtype=torch.float64)
ROW = vocabulary_row("cup")


def cbllm_cls():
    return ClassifierCBLLM(
        lambda x: token_states(x)[-1, :2].relu(), AffineHead(ROW.weight[:2], 0.1)
    )


def dictionary():
    return SparseDictionary(ATOMS, ATOMS.new_zeros(3), ATOMS, ATOMS.new_zeros(3))


def suffix(z):
    return ROW(z[-1] + 0.1 * z.mean(0))


def residual_sae():
    return ResidualSAE(token_states, suffix, dictionary())


def mlp_sae():
    def h(x):
        residual = token_states(x)
        return (0.5 * residual).relu(), residual

    def g(state):
        combined = state[0] + state[1]
        return ROW(torch.nn.functional.layer_norm(combined[-1], (3,)))

    return MLPSAE(h, g, dictionary())


def classifsae():
    def h(x):
        z = token_states(x)
        return z[-1], z[:-1]

    def g(state):
        return suffix(torch.cat((state[1], state[0][None])))

    return ClassifSAE(
        h, g, TopKDictionary(ATOMS, ATOMS.new_zeros(3), ATOMS, ATOMS.new_zeros(3), 2)
    )


def sasa():
    analysis = torch.stack((ATOMS, ATOMS.roll(1, 0) * 0.4), 1)
    return SASA(
        token_states,
        suffix,
        GroupDictionary(
            analysis, analysis, 2, ATOMS.new_zeros(2, 3), ATOMS.new_zeros(3)
        ),
    )
