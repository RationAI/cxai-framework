"""Token examples with the original context retained at each model decomposition."""

import torch

from cxai.components.channels import AffineHead
from cxai.components.dictionaries import (
    GroupDictionary,
    SparseDictionary,
    TopKDictionary,
)
from cxai_demos.datasets.text import TARGETS
from cxai_demos.models.text import token_states
from cxai.methods.cbllm_cls import ClassifierCBLLM
from cxai.methods.classifsae import ClassifSAE
from cxai.methods.mlp_sae import MLPSAE
from cxai.methods.residual_sae import ResidualSAE
from cxai.methods.sasa import SASA

ATOMS = torch.eye(3, dtype=torch.float64)
# Toy vessel classifier. Columns read the pouring, beverage and preposition states.
CLASS_WEIGHTS = ATOMS.new_tensor([[1, 2, 1], [-1, 2, -1]])


def class_head(target):
    return AffineHead(CLASS_WEIGHTS[TARGETS.index(target)], 0.0)


def cbllm_cls(target="cup"):
    return ClassifierCBLLM(
        lambda x: token_states(x)[-1, :2].relu(),
        AffineHead(class_head(target).weight[:2], 0.1),
    )


def dictionary():
    return SparseDictionary(ATOMS, ATOMS.new_zeros(3), ATOMS, ATOMS.new_zeros(3))


def contextual_head(target):
    head = class_head(target)
    return lambda z: head(z[-1] + 0.1 * z.mean(0))


def residual_sae(target="cup"):
    return ResidualSAE(token_states, contextual_head(target), dictionary())


def mlp_sae(target="cup"):
    head = class_head(target)

    def h(x):
        residual = token_states(x)
        return (0.5 * residual).relu(), residual

    def g(state):
        combined = state[0] + state[1]
        return head(torch.nn.functional.layer_norm(combined[-1], (3,)))

    return MLPSAE(h, g, dictionary())


def classifsae(target="cup"):
    head = contextual_head(target)

    def h(x):
        z = token_states(x)
        return z[-1], z[:-1]

    def g(state):
        return head(torch.cat((state[1], state[0][None])))

    return ClassifSAE(
        h,
        g,
        TopKDictionary(ATOMS, ATOMS.new_zeros(3), ATOMS, ATOMS.new_zeros(3), 2),
        embeddings=token_states,
        selected_state=lambda states: states[-1],
    )


def sasa(target="cup"):
    analysis = torch.stack((ATOMS, ATOMS.roll(1, 0) * 0.4), 1)
    return SASA(
        token_states,
        contextual_head(target),
        GroupDictionary(
            analysis, analysis, 2, ATOMS.new_zeros(2, 3), ATOMS.new_zeros(3)
        ),
    )
