
import torch

from sentence_transformers import (
    CrossEncoder
)


class DocumentReranker:

    def __init__(
        self,
        model_name: str
    ):

        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model = CrossEncoder(
            model_name,
            device=device
        )

    def rerank(
        self,
        query,
        candidate_results,
        child_documents,
        top_k=5
    ):

        pairs = [
            [
                query,
                child_documents[
                    index
                ].page_content
            ]
            for index, _ in candidate_results
        ]

        scores = self.model.predict(
            pairs
        )

        reranked = sorted(
            zip(
                candidate_results,
                scores
            ),
            key=lambda item: item[1],
            reverse=True
        )

        return reranked[:top_k]
