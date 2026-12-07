"""Prompts some embedding models were trained with, and need around the text at use time too.

fastembed runs the model only: it doesn't add these prompts itself, so the adapter does.
Without them the model still works, but finds the right passages less often.
"""

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingPrompts:
    """How a model expects a search query and a document to be written. `{text}` is the text."""

    query_template: str = "{text}"
    document_template: str = "{text}"

    def query(self, text: str) -> str:
        return self.query_template.format(text=text)

    def document(self, text: str) -> str:
        return self.document_template.format(text=text)

    @property
    def fingerprint(self) -> str | None:
        """Short hash of both templates; None when the text goes to the model as is.

        Vectors made with other prompts are not comparable, so the fingerprint becomes part of
        the name stored next to every vector: editing a prompt makes indexing embed again.
        """
        if self == _NO_PROMPTS:
            return None
        parts = json.dumps([self.query_template, self.document_template])
        return hashlib.sha256(parts.encode()).hexdigest()[:8]


# Registry: model name -> prompts, from each model's card. A model not listed gets the text as is.
_PROMPTS: dict[str, EmbeddingPrompts] = {
    "google/embeddinggemma-300m": EmbeddingPrompts(
        query_template="task: search result | query: {text}",
        document_template="title: none | text: {text}",
    ),
    "intfloat/multilingual-e5-large": EmbeddingPrompts(
        query_template="query: {text}",
        document_template="passage: {text}",
    ),
}

_NO_PROMPTS = EmbeddingPrompts()


def prompts_for(model_name: str) -> EmbeddingPrompts:
    return _PROMPTS.get(model_name, _NO_PROMPTS)
