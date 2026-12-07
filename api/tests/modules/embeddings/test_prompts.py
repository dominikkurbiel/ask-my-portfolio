"""Some embedding models are trained with a prompt around the text, and need it at use time too."""

from collections.abc import Iterable, Iterator

import numpy as np
import pytest
from numpy.typing import NDArray

from app.modules.embeddings import FastEmbedEmbedder
from app.modules.embeddings.providers.prompts import EmbeddingPrompts, prompts_for

GEMMA = "google/embeddinggemma-300m"
E5 = "intfloat/multilingual-e5-large"
MPNET = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


def test_gemma_wraps_a_query_in_its_retrieval_prompt() -> None:
    assert prompts_for(GEMMA).query("Czy zna Pythona?") == (
        "task: search result | query: Czy zna Pythona?"
    )


def test_gemma_wraps_a_document_in_its_document_prompt() -> None:
    assert prompts_for(GEMMA).document("Backend: Node.js") == "title: none | text: Backend: Node.js"


def test_e5_prefixes_queries_and_passages() -> None:
    prompts = prompts_for(E5)

    assert prompts.query("Python?") == "query: Python?"
    assert prompts.document("Backend") == "passage: Backend"


@pytest.mark.parametrize("model_name", [MPNET, "some/unknown-model"])
def test_a_model_without_prompts_gets_the_text_unchanged(model_name: str) -> None:
    prompts = prompts_for(model_name)

    assert prompts.query("Python?") == "Python?"
    assert prompts.document("Backend") == "Backend"


class _RecordingModel:
    """Stands in for fastembed's TextEmbedding: records what text reaches the model."""

    def __init__(self) -> None:
        self.passages: list[str] = []
        self.queries: list[str] = []

    def passage_embed(self, texts: Iterable[str]) -> Iterator[NDArray[np.float32]]:
        for text in texts:
            self.passages.append(text)
            yield np.zeros(3, dtype=np.float32)

    def query_embed(self, text: str) -> Iterator[NDArray[np.float32]]:
        self.queries.append(text)
        yield np.zeros(3, dtype=np.float32)


async def test_the_fastembed_adapter_sends_the_prompted_text_to_the_model() -> None:
    embedder = FastEmbedEmbedder(GEMMA)
    model = _RecordingModel()
    embedder._model = model  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]

    await embedder.embed_documents(["Backend: Node.js"])
    await embedder.embed_query("Python?")

    assert model.passages == ["title: none | text: Backend: Node.js"]
    assert model.queries == ["task: search result | query: Python?"]


def test_the_vectors_of_a_prompted_model_are_named_after_its_prompts() -> None:
    # The name is stored next to every vector, and indexing re-embeds when it changes: vectors
    # made with other prompts are not comparable, even from the same model
    name = FastEmbedEmbedder(GEMMA).model_name

    assert name.startswith(f"{GEMMA}#prompts-")
    assert name == FastEmbedEmbedder(GEMMA).model_name  # stable between runs


def test_a_model_without_prompts_keeps_its_plain_name() -> None:
    assert FastEmbedEmbedder(MPNET).model_name == MPNET


def test_changing_a_prompt_changes_the_fingerprint() -> None:
    gemma = prompts_for(GEMMA)
    edited = EmbeddingPrompts(
        query_template="task: question answering | query: {text}",
        document_template=gemma.document_template,
    )

    assert edited.fingerprint != gemma.fingerprint
    assert prompts_for(MPNET).fingerprint is None
