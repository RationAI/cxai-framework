"""GPT-2 Small with released JBloom residual dictionaries, loaded one at a time."""

from functools import lru_cache
import torch

from cxai.components.dictionaries import SparseDictionary
from cxai.methods.residual_sae import ResidualSAE


@lru_cache(maxsize=1)
def network(root):
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config.from_json_file(root / "config.json")
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = GPT2LMHeadModel(config)
    # Construct attention masks on CPU and share the tied unembedding.
    state = load_file(root / "gpt2.safetensors")
    state = {k: v for k, v in state.items() if not k.endswith(".attn.bias")}
    model.transformer.load_state_dict(state, strict=True, assign=True)
    mask = torch.ones(config.n_positions, config.n_positions, dtype=torch.bool).tril()[
        None, None
    ]
    for layer in model.transformer.h:
        layer.attn.bias = mask
        layer.attn.masked_bias = torch.tensor(-1e4)
    model.tie_weights()
    return model.eval().requires_grad_(False), Tokenizer.from_file(
        str(root / "tokenizer.json")
    )


@lru_cache(maxsize=1)
def dictionary(root, cut):
    from safetensors.torch import load_file

    params = load_file(root / f"sae-{cut}.safetensors")
    enc, offset = params["W_enc"], params["b_dec"]
    return SparseDictionary(
        enc.T, params["b_enc"] - offset @ enc, params["W_dec"], offset
    )


def removal_path(head, decoded, atoms, w, limit=12):
    """Select existing coefficients by |w ∂score/∂w|, then measure exact changes.

    A term is the score *before* removal minus the score after it. The
    remainder includes every untested coordinate. Interactions make order matter.
    """
    state = decoded.detach().requires_grad_()
    start = head(state)
    gradient = torch.autograd.grad(start, state)[0]
    priorities = (w * (gradient @ atoms.T)).abs().flatten()
    order = priorities.argsort(descending=True, stable=True)[:limit]
    signed = torch.zeros_like(w)
    path = []
    previous = start.detach()
    state = decoded.clone()
    for pos in order.tolist():
        if priorities[pos] == 0:
            break
        token, feature = divmod(pos, w.shape[1])
        state[token] -= w[token, feature] * atoms[feature]
        score = head(state)
        signed[token, feature] = previous - score
        path.append(dict(token=token, feature=feature, score=float(score)))
        previous = score
    return signed, float(previous), path


def predict(root, cut, text, extended):
    model, tokenizer = network(root)
    ids = [model.config.bos_token_id, *tokenizer.encode(text).ids]
    if len(ids) > 128 or not text.strip():
        raise ValueError("Enter 1 to 127 GPT-2 tokens.")
    tokens = ["[Start]"] + [tokenizer.decode([i]) for i in ids[1:]]
    d = dictionary(root, cut)
    with torch.no_grad():
        output = model.transformer(
            torch.tensor([ids]), use_cache=False, output_hidden_states=True
        )
        if cut < 12:
            states = output.hidden_states[cut][0]
        else:
            # The last hidden state returned by Transformers is already normalized.
            states = model.transformer.h[-1](output.hidden_states[-2])[0][0]
        # JBloom dictionaries use centered writing weights. LayerNorm discards
        # this per-token constant in every remaining GPT-2 sublayer.
        states = states - states.mean(-1, keepdim=True)
        logits = model.lm_head(output.last_hidden_state[0, -1])
        target = int(logits.argmax())

    def suffix(x):
        x = x[None]
        for j in range(cut, 12):
            x = model.transformer.h[j](x)[0]
        return model.transformer.ln_f(x[0, -1]) @ model.lm_head.weight[target]

    method = ResidualSAE(lambda _: states, suffix, d)
    torch.testing.assert_close(suffix(states), logits[target], atol=0.001, rtol=0.0001)
    w = method.representations(tuple(tokens))
    induced = suffix(d.decode(w))
    # Store only active features. Every omitted coordinate is zero throughout.
    active = torch.where(w.amax(0) > 0)[0]
    compact = w[:, active]
    info = dict(
        tokens=tokens,
        text=text,
        answer=tokenizer.decode([target]),
        score=float(logits[target]),
        induced=float(induced),
        size=d.k,
        ids=active.tolist(),
        names=[f"Feature {int(i)}" for i in active],
        top=[
            (tokenizer.decode([int(i)]), float(logits[i]))
            for i in logits.topk(5).indices
        ],
        native=compact.amax(0).tolist(),
        responses=compact.T.tolist(),
    )
    if extended:
        signed, baseline, path = removal_path(
            suffix, d.decode(w), d.atoms[active], compact
        )
        info["path"] = path
        terms = signed.sum(0)
        relevance = -torch.expm1(-terms.abs())
        maps = signed.abs() / signed.abs().sum(0).clamp_min(1e-30) * relevance
        info.update(
            baseline=baseline,
            terms=terms.tolist(),
            recovered=baseline + float(terms.sum()),
            c=(-torch.expm1(-compact.amax(0))).tolist(),
            r=relevance.tolist(),
            maps=(-torch.expm1(-compact)).T.tolist(),
            effects=signed.T.tolist(),
            relevance=maps.T.tolist(),
        )
    return info
