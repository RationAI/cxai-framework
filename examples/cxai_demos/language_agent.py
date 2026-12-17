"""Optional local agent. Only a public GGUF model and llama-cpp-python are needed."""

from pathlib import Path


class LocalAgent:
    def __init__(self, path):
        from llama_cpp import Llama

        self.name = Path(path).name
        self.model = Llama(model_path=str(path), n_ctx=4096, n_threads=4, verbose=False)

    def __call__(self, question, inputs):
        prompt = "\n".join((*inputs, "", question))
        result = self.model.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=160,
        )
        return result["choices"][0]["message"]["content"]


class VisualNamer:
    """A fresh visual prompt per concept, using context images and localized crops."""

    prompt = (
        "In the top left picture, what specific part is outlined in pink? The other "
        "panels show close-ups of that part. Reply with only the part name in up to four words."
    )
    shapes = "What is the common foreground object in color? Ignore gray objects. Give its color and shape in two words."
    photos = (
        "Name the specific visible feature in full color. Ignore faded grayscale regions. "
        "Answer only with a short noun phrase of up to three words."
    )

    def __init__(self, path, projector):
        from llama_cpp import Llama
        from llama_cpp.llama_chat_format import MTMDChatHandler

        self.model = Llama(
            model_path=str(path),
            chat_handler=MTMDChatHandler(str(projector), verbose=False, use_gpu=False),
            n_ctx=4096,
            n_threads=4,
            verbose=False,
        )

    def __call__(self, images, *, prompt=None):
        content = [{"type": "image_url", "image_url": {"url": url}} for url in images]
        content.append({"type": "text", "text": prompt or self.prompt})
        result = self.model.create_chat_completion(
            messages=[dict(role="user", content=content)],
            temperature=0,
            max_tokens=20,
            stop=["\n"],
        )
        return result["choices"][0]["message"]["content"]


def summarize_terms(terms, call, read, write, *, votes=False):
    """One reader per attribution. The writer has only the reader responses."""
    readers = []
    for term in terms:
        cue = f"{term['name']} contributes {term['value']:+.3f}.".replace(".000.", ".")
        if votes:
            vote = "Yes" if term["value"] > 0 else "No"
            cue += f" This supports {vote}."
        readers.append(dict(inputs=[cue], question=read, raw=call(read, (cue,))))
    observations = tuple(r["raw"] for r in readers)
    writer = dict(
        inputs=list(observations), question=write, raw=call(write, observations)
    )
    return dict(readers=readers, writer=writer)
