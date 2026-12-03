"""Text embeddings behind a small port, so the rest of the app never depends on a model."""

from app.config import Settings
from app.modules.embeddings.port import Embedder, Vector
from app.modules.embeddings.providers.fake import FakeEmbedder
from app.modules.embeddings.providers.fastembed import FastEmbedEmbedder


def create_embedder(settings: Settings) -> Embedder:
    """The embedder the app uses: fastembed with the model from settings."""
    return FastEmbedEmbedder(settings.embedding_model, settings.embedding_cache_dir)


__all__ = ["Embedder", "FakeEmbedder", "FastEmbedEmbedder", "Vector", "create_embedder"]
