
import torch

from sentence_transformers import (
    SentenceTransformer
)


class EmbeddingModel:
    """
    Wrapper around the BGE embedding model.
    """

    def __init__(
        self,
        model_name: str
    ):

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model = (
            SentenceTransformer(
                model_name,
                device=self.device
            )
        )

    def embed_documents(
        self,
        texts,
        batch_size: int = 32
    ):

        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

    def embed_query(
        self,
        query
    ):

        return self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )
