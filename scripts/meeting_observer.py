"""Adapt meeting datasets and local model calls to the shared agent pipeline."""

from functools import partial

import numpy as np

from cxai.agents import explain_localized, observe_where

from cxai.agents import observe_and_describe, observe_and_read, write


def signals(data, choice, row, *, include_concept, indices=None):
    """Request the concept field only for the two-view profile."""
    dataset, _, method, key = choice
    selected = row["trace"]["selected"] if indices is None else indices
    if dataset == "vehicles":
        from build_explorer import unpack

        x = data["vehicles"][key]["image"]
        out = unpack(row["numeric"])
        for i in selected:
            yield (
                x,
                (np.array(out["concept_maps"])[..., i] if include_concept else None),
                np.array(out["relevance_maps"])[..., i],
            )
    elif dataset == "pairs":
        x = data["pairs"]["images"][key]
        for i in selected:
            concept = row["concepts"][i]
            yield (
                x,
                concept["support"] if include_concept else None,
                concept["relevance"],
            )
    elif dataset == "birds":
        for i in selected:
            yield (
                row["image"],
                row["concept_maps"][i] if include_concept else None,
                row["relevance_maps"][i],
            )
    elif dataset == "digits":
        from meeting_agent import digit_relevance

        x = data["digits"]["images"][key]["image"]
        out = row["output"]
        _, maps = digit_relevance(out)
        for i in selected:
            sides = maps[i, 0]
            if not include_concept:
                yield x, None, sides[None, :]
                continue
            if method == "ice":
                presence = np.array(out["concept_maps"])[:, 0, i]
            else:
                presence = np.zeros(2)
                presence[i // 10] = out["c"][i]
            yield x, presence[None, :], sides[None, :]
    elif dataset == "words":
        x = data["words"][key]["tokens"]
        out, other = row["outputs"]
        if include_concept and not np.allclose(
            out["concept_maps"], other["concept_maps"]
        ):
            raise ValueError("The two targets require separate concept observations")
        for i in selected:
            yield (
                x,
                np.array(out["concept_maps"])[:, i] if include_concept else None,
                np.array(out["relevance_maps"])[:, i],
            )
    else:
        raise ValueError("Unknown input modality")


def observed_run(data, choice, vision, language, *, realization, agent="observer"):
    """Replace only the descriptions. Retain the selector, terms and recovery."""
    from meeting_agent import prepare, lookup
    from meeting_realizations import missing

    if realization not in ("original", "extended"):
        raise ValueError("Unknown realization")
    if agent not in ("blind", "context", "observer", "located"):
        raise ValueError("Unknown observation profile")
    gaps = missing(
        choice, lookup(data, choice), agent, extended=realization == "extended"
    )
    if gaps:
        raise ValueError("Missing inputs: " + ", ".join(gaps))
    if realization != "extended":
        raise ValueError("The recorded pipeline is for the extended realization")

    if agent == "located":
        row, names, rule, scores, inputs, relevance, values, _ = prepare(
            data, choice, with_peaks=False
        )

        def evidence(i):
            x, _, field = next(
                signals(data, choice, row, include_concept=False, indices=[i])
            )
            return x, field

        trace = explain_localized(
            rule,
            scores[0],
            names,
            [p for _, p, _ in inputs],
            relevance,
            values,
            evidence,
            partial(
                observe_where,
                vision=vision,
                language=language,
                background=data.get("backgrounds", {}).get(choice[0], "white"),
                # These inputs are natively tiled. Other images carry relevance
                # mass distributed over a uniform grid of pixels or patches.
                encoding="tiles" if choice[0] in ("pairs", "digits") else "mass",
                digit_slots=choice[0] == "digits",
                drawing=choice[0] == "vehicles",
            ),
        )
        for reader in trace["readers"]:
            reader["relevanceView"] = reader.pop("relevance_view")
        return trace

    row, _, rule, _, inputs, relevance, values, _ = prepare(data, choice)
    selected = row["trace"]["selected"]
    readers = []
    views = signals(data, choice, row, include_concept=agent == "observer")
    for i, (x, p, q) in zip(selected, views, strict=True):
        name, presence, _ = inputs[i]
        if agent in ("blind", "context"):
            reader = observe_and_describe(
                name,
                presence,
                x,
                q,
                vision=vision,
                language=language,
                centered=choice[0] == "birds",
                context=agent == "context",
            )
            view = reader.pop("relevance_view")
            readers.append(dict(reader, index=i, relevanceView=view))
            continue
        reader = observe_and_read(
            name,
            presence,
            relevance[i],
            x,
            p,
            q,
            vision=vision,
            language=language,
            centered=choice[0] == "birds",
        )
        # The offline viewer stores identical views just once.
        concept = reader.pop("concept_view")
        relevant = reader.pop("relevance_view")
        readers.append(
            dict(
                reader,
                index=i,
                conceptView=concept,
                relevanceView=None if relevant is concept else relevant,
            )
        )
    terms = {r["index"]: (r["description"], values[r["index"]]) for r in readers}
    return dict(readers=readers, writer=write(rule, terms))


class LocalCalls:
    """Independent greedy calls. Only the vision call gets an image."""

    def __init__(self, network, cache=None):
        self.net = network
        self.cache = cache

    def _cached(self, kind, key, generate):
        from hashlib import sha256

        if self.cache is None:
            return generate()["choices"][0]["message"]["content"]
        path = self.cache / kind / sha256(key.encode()).hexdigest()
        if path.exists():
            return path.read_text()
        result = generate()["choices"][0]["message"]["content"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result)
        return result

    def vision(self, prompt, image):
        content = [
            dict(type="image_url", image_url={"url": image}),
            dict(type="text", text=prompt),
        ]
        return self._cached(
            "visual",
            prompt + image,
            lambda: self.net.create_chat_completion(
                messages=[dict(role="user", content=content)],
                temperature=0,
                max_tokens=36,
                stop=["\n"],
            ),
        )

    def language(self, question, inputs):
        from llama_cpp.llama_chat_format import get_chat_completion_handler

        prompt = "\n".join((question, *inputs))
        return self._cached(
            "text",
            prompt,
            lambda: get_chat_completion_handler("chatml")(
                llama=self.net,
                messages=[dict(role="user", content=prompt)],
                temperature=0,
                max_tokens=28,
                stop=["\n"],
            ),
        )

    def close(self):
        self.net.close()
