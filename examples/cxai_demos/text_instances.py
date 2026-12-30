"""Worked text realizations shared by the notebooks and demos."""

import torch

from cxai.extensions.axbench import extend_axbench
from cxai.extensions.cb_llm import extend_cb_llm
from cxai.methods.axbench import AxBenchDiM
from cxai.methods.cbllm_gen import GenerativeCBLLM
from cxai_demos.datasets import text
from cxai_demos.models import text as text_model


def text_cbllm(target: str = "cup") -> GenerativeCBLLM:
    return GenerativeCBLLM(
        text_model.token_states, text_model.vocabulary_row(target), k=len(text.CONCEPTS)
    )


def extend_text_cbllm(method: GenerativeCBLLM) -> GenerativeCBLLM:
    return extend_cb_llm(method, reference=method.g.weight.new_zeros(1))


def text_axbench(target: str = "cup") -> AxBenchDiM:
    model = text_model.sequence_model(target)
    pouring = model.h(("poured",))[-1]
    beverage = torch.stack([model.h((word,))[-1] for word in ("tea", "water")]).mean(0)
    neutral = model.h(("she",))[-1]
    return AxBenchDiM.from_means(
        model.h,
        model.g,
        positive=torch.stack([pouring, beverage]),
        comparison=torch.stack([neutral, neutral]),
    )


def extend_text_axbench(method: AxBenchDiM) -> AxBenchDiM:
    calibration = [
        method.latent((word,)) for word in ("she", "poured", "tea", "into", "from")
    ]
    return extend_axbench(method, calibration_states=torch.cat(calibration))
