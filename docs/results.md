# Method tables

7 of 39 reviewed variants have executable configurations. 5 also have an executable extension.

A dash in a published row means that the method leaves the component unspecified. Only implemented extensions receive a second row. The paper links use the manuscript identifiers.

Targets in parentheses identify the original prediction (f), the decoded prediction (f_A), or the decoded prediction with auxiliary features fixed to a reference (f_ref).

Unmarked entries are published. † marks a derived component and ‡ a native-scale response. Extension marks indicate a principled construction (ᴾ), architecture (ᴬ), adapter (ᴿ) or choice (ᶜ).

## Vehicles

| Variant · paper | X | Z | Y | Vᵢ | W |
| --- | --- | --- | --- | --- | --- |
| [CBM logits](../examples/vehicles/worked_instances.ipynb#cbm-logits) · [cbm-logits](https://proceedings.mlr.press/v119/koh20a.html) | RGB image (height, width, 3) | k named concept logits (k,) | selected class logit, scalar () | one named concept logit, scalar () | k named concept logits (k,) |
| [TCAV](../examples/vehicles/worked_instances.ipynb#tcav) · [tcav](https://proceedings.mlr.press/v80/kim18d.html) | RGB image (height, width, 3) | selected latent vector (d,) | selected class logit, scalar () | one signed separator distance, scalar () | k signed separator distances (k,) |
| [ICE](../examples/vehicles/worked_instances.ipynb#ice) · [ice](https://doi.org/10.1609/aaai.v35i13.17389) | RGB image (height, width, 3) | nonnegative latent features (H, W, d) | selected class logit, scalar () | one nonnegative concept field (H, W) | all k concept fields (H, W, k) |
| [CRP](../examples/vehicles/worked_instances.ipynb#crp) · [crp](https://doi.org/10.1038/s42256-023-00711-8) | RGB image (height, width, 3) | selected layer with k channels (H, W, k) | selected class logit, scalar () | one channel field (H, W) | all channel fields (H, W, k) |

| Method | Extractor h | Head g | Probe πᵢ, activation σᵢ | Autoencoder (E, D) |
| --- | --- | --- | --- | --- |
| [CBM logits](../examples/vehicles/worked_instances.ipynb#cbm-logits) · published | [LAY](catalogue.md#layer-extractor) | [AFF](catalogue.md#affine-head) | [CP](catalogue.md#coordinate), [SIG](catalogue.md#sigmoid) | [ID](catalogue.md#identity-decoder)† |
| [TCAV](../examples/vehicles/worked_instances.ipynb#tcav) · published | [LAY](catalogue.md#layer-extractor) | [SUF](catalogue.md#suffix-head) | [AFF](catalogue.md#decision), [THR](catalogue.md#indicator)† | — |
| [TCAV](../examples/vehicles/worked_instances.ipynb#tcav) · extended | [LAY](catalogue.md#layer-extractor) | [SUF](catalogue.md#suffix-head) | [AFF](catalogue.md#decision), [THR](catalogue.md#indicator)† | [LS](catalogue.md#fitted-decoder)ᴾ |
| [ICE](../examples/vehicles/worked_instances.ipynb#ice) · published | [LAY](catalogue.md#layer-extractor) | [GAP](catalogue.md#pooled-head) | [NMF](catalogue.md#nmf), — | [NMF](catalogue.md#nmf) |
| [ICE](../examples/vehicles/worked_instances.ipynb#ice) · extended | [LAY](catalogue.md#layer-extractor) | [GAP](catalogue.md#pooled-head) | [NMF](catalogue.md#nmf), [αᵢ ∘ mᵢ](catalogue.md#activation-from-localization)ᴾ | [NMF](catalogue.md#nmf) |
| [CRP](../examples/vehicles/worked_instances.ipynb#crp) · published | [LAY](catalogue.md#layer-extractor) | [SUF](catalogue.md#suffix-head) | [CP](catalogue.md#coordinate), — | [ID](catalogue.md#identity-decoder)† |

| Method | Relevance r | Attribution Φ, τ | Recovery ρ | Concept ℓᵢ, αᵢ | Attribution ℓ, α | Relevance ℓ, α |
| --- | --- | --- | --- | --- | --- | --- |
| [CBM logits](../examples/vehicles/worked_instances.ipynb#cbm-logits) · published | — | — | — | — | — | — |
| [TCAV](../examples/vehicles/worked_instances.ipynb#tcav) · published | [POS](catalogue.md#positive-sensitivity) (f) | — | — | — | — | — |
| [TCAV](../examples/vehicles/worked_instances.ipynb#tcav) · extended | [POS](catalogue.md#positive-sensitivity) (f), [rΦ](catalogue.md#relevance-from-attribution)ᴾ (f_A) | [IG](catalogue.md#ig)ᴿ (f_A), [MAG](catalogue.md#magnitude)ᶜ (f_A) | — | [RPL](catalogue.md#region-replacement-map)ᴿ, [CAP](catalogue.md#spatial-cap)ᴿ | [RPL](catalogue.md#region-replacement-map)ᴿ (f_A), [SUM](catalogue.md#spatial-sum)ᴿ (f_A) | [MAG](catalogue.md#relmap)ᴾ (f_A), [CAP](catalogue.md#spatial-cap)ᴾ (f_A) |
| [ICE](../examples/vehicles/worked_instances.ipynb#ice) · published | — | [MEAN](catalogue.md#allocmean) (f_A), — | [SUM](catalogue.md#reference-sum) (f_A) | [MASK](catalogue.md#concept-mask), — | — | — |
| [ICE](../examples/vehicles/worked_instances.ipynb#ice) · extended | [rΦ](catalogue.md#relevance-from-attribution)ᴾ (f_A) | [MEAN](catalogue.md#allocmean) (f_A), [MAG](catalogue.md#magnitude)ᶜ (f_A) | [SUM](catalogue.md#reference-sum) (f_A) | [MASK](catalogue.md#concept-mask), [MAX](catalogue.md#spatial-max)ᴾ | [TR](catalogue.md#transfer)ᴬ (f_A), [SUM](catalogue.md#spatial-sum)ᴬ (f_A) | [MAG](catalogue.md#relmap)ᴾ (f_A), [CAP](catalogue.md#spatial-cap)ᴾ (f_A) |
| [CRP](../examples/vehicles/worked_instances.ipynb#crp) · published | — | [LRP](catalogue.md#lrp) (f), — | [SUM](catalogue.md#reference-sum) (f) | — | [SIGN](catalogue.md#signed-sum) (f), [SUM](catalogue.md#spatial-sum)† (f) | — |

## Text

| Variant · paper | X | Z | Y | Vᵢ | W |
| --- | --- | --- | --- | --- | --- |
| [Generative CB-LLM](../examples/text/worked_instances.ipynb#generative-cb-llm) · [cbllm-gen](https://openreview.net/forum?id=db1WNQ79wx) | nonempty token prefix of length T | final named and auxiliary activations (k + d_aux,) | selected next-token logit, scalar () | one rectified concept response, scalar () | final named responses (k,) |
| [AxBench DiM](../examples/text/worked_instances.ipynb#axbench-dim) · [axbench](https://arxiv.org/abs/2501.17148) | nonempty token prefix of length T | all token states (T, d) | selected next-token logit, scalar () | one concept response per token (T,) | token-by-concept responses (T, k) |

| Method | Extractor h | Head g | Probe πᵢ, activation σᵢ | Autoencoder (E, D) |
| --- | --- | --- | --- | --- |
| [Generative CB-LLM](../examples/text/worked_instances.ipynb#generative-cb-llm) · published | [LAY](catalogue.md#layer-extractor) | [AFF](catalogue.md#affine-head) | [CP](catalogue.md#coordinate), [ID](catalogue.md#identity-presence)†‡ | — |
| [Generative CB-LLM](../examples/text/worked_instances.ipynb#generative-cb-llm) · extended | [LAY](catalogue.md#layer-extractor) | [AFF](catalogue.md#affine-head) | [CP](catalogue.md#coordinate), [SIG](catalogue.md#sigmoid)ᴾ | [REF](catalogue.md#complete)ᴿ |
| [AxBench DiM](../examples/text/worked_instances.ipynb#axbench-dim) · published | [LAY](catalogue.md#layer-extractor) | [SUF](catalogue.md#suffix-head) | [AFF](catalogue.md#decision), [MAX](catalogue.md#spatial-max)‡ | — |
| [AxBench DiM](../examples/text/worked_instances.ipynb#axbench-dim) · extended | [LAY](catalogue.md#layer-extractor) | [SUF](catalogue.md#suffix-head) | [AFF](catalogue.md#decision), [αᵢ ∘ mᵢ](catalogue.md#activation-from-localization)ᴾ | [LS](catalogue.md#fitted-decoder)ᴾ |

| Method | Relevance r | Attribution Φ, τ | Recovery ρ | Concept ℓᵢ, αᵢ | Attribution ℓ, α | Relevance ℓ, α |
| --- | --- | --- | --- | --- | --- | --- |
| [Generative CB-LLM](../examples/text/worked_instances.ipynb#generative-cb-llm) · published | — | — | — | [REP](catalogue.md#replicate)‡, [LAST](catalogue.md#spatial-last)†‡ | — | — |
| [Generative CB-LLM](../examples/text/worked_instances.ipynb#generative-cb-llm) · extended | [REP](catalogue.md#replacement-relevance)ᴿ (f), [rΦ](catalogue.md#relevance-from-attribution)ᴾ (f_ref) | [TERM](catalogue.md#class-term)ᴬ (f_ref), [MAG](catalogue.md#magnitude)ᶜ (f_ref) | — | [REP](catalogue.md#replicate)ᴬ, [LAST](catalogue.md#spatial-last)† | [SCALE](catalogue.md#scale-concept)ᴿ (f_ref), [SUM](catalogue.md#spatial-sum)ᴿ (f_ref) | [SCALE](catalogue.md#scale-concept)ᴿ (f), [CAP](catalogue.md#spatial-cap)ᴿ (f) |
| [AxBench DiM](../examples/text/worked_instances.ipynb#axbench-dim) · published | — | — | — | [REP](catalogue.md#replicate)‡, [MAX](catalogue.md#spatial-max)‡ | — | — |
| [AxBench DiM](../examples/text/worked_instances.ipynb#axbench-dim) · extended | [rΦ](catalogue.md#relevance-from-attribution)ᴾ (f_A) | [IG](catalogue.md#ig)ᴿ (f_A), [MAG](catalogue.md#magnitude)ᶜ (f_A) | — | [REP](catalogue.md#replicate)ᴬ, [MAX](catalogue.md#spatial-max) | [SIGN](catalogue.md#signed-sum)ᴿ (f_A), [SUM](catalogue.md#spatial-sum)ᴿ (f_A) | [MAG](catalogue.md#relmap)ᴾ (f_A), [CAP](catalogue.md#spatial-cap)ᴾ (f_A) |

## Graphs

| Variant · paper | X | Z | Y | Vᵢ | W |
| --- | --- | --- | --- | --- | --- |
| [GCExplainer](../examples/graphs/worked_instances.ipynb#gcexplainer) · [gcexplainer](https://arxiv.org/abs/2107.11889) | graph with a designated node | final state of the designated node (d,) | selected node-class logit, scalar () | binary membership in one cluster, scalar () | one-hot cluster membership (k,) |

| Method | Extractor h | Head g | Probe πᵢ, activation σᵢ | Autoencoder (E, D) |
| --- | --- | --- | --- | --- |
| [GCExplainer](../examples/graphs/worked_instances.ipynb#gcexplainer) · published | [LAY](catalogue.md#layer-extractor) | [SUF](catalogue.md#suffix-head) | [NC](catalogue.md#nearest), [ID](catalogue.md#identity-presence) | — |
| [GCExplainer](../examples/graphs/worked_instances.ipynb#gcexplainer) · extended | [LAY](catalogue.md#layer-extractor) | [SUF](catalogue.md#suffix-head) | [NC](catalogue.md#nearest), [ID](catalogue.md#identity-presence) | [LS](catalogue.md#fitted-decoder)ᴾ |

| Method | Relevance r | Attribution Φ, τ | Recovery ρ | Concept ℓᵢ, αᵢ | Attribution ℓ, α | Relevance ℓ, α |
| --- | --- | --- | --- | --- | --- | --- |
| [GCExplainer](../examples/graphs/worked_instances.ipynb#gcexplainer) · published | — | — | — | — | — | — |
| [GCExplainer](../examples/graphs/worked_instances.ipynb#gcexplainer) · extended | [rΦ](catalogue.md#relevance-from-attribution)ᴾ (f_A) | [OCC](catalogue.md#occlude)ᴿ (f_A), [MAG](catalogue.md#magnitude)ᶜ (f_A) | — | [REP](catalogue.md#replicate)ᴬ, [LAST](catalogue.md#spatial-last)ᴬ | [SUPP](catalogue.md#support-scores)ᴿ (f_A), [SUM](catalogue.md#spatial-sum)ᴿ (f_A) | [MAG](catalogue.md#relmap)ᴾ (f_A), [CAP](catalogue.md#spatial-cap)ᴾ (f_A) |

## Awaiting implementation

`cbm-prob`, `cem`, `dcr`, `pcbm`, `pcbm-h`, `lf-cbm`, `labo`, `graph-cbm`, `cbllm-cls`, `dn-cbm`, `selective-cbm`, `senn`, `protopnet`, `protopool`, `prototree`, `pipnet`, `protgnn`, `car`, `net2vec`, `network-dissection`, `ibd`, `cbm-zero`, `ace`, `mcd`, `craft`, `face`, `conceptshap`, `hu-mcd`, `mlp-sae`, `residual-sae`, `classifsae`, `sasa`.
