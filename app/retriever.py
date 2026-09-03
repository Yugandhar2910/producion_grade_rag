
import numpy as np


def reciprocal_rank_fusion(
    ranked_lists,
    k=60
):
    """
    Combine ranked lists using RRF.
    """

    scores = {}

    for ranked_list in ranked_lists:

        for rank, index in enumerate(
            ranked_list,
            start=1
        ):

            scores[index] = (
                scores.get(index, 0)
                + 1 / (k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )


class HybridRetriever:

    def __init__(
        self,
        faiss_index,
        bm25_index,
        embedding_model,
        hyde_generator,
        rrf_k=60
    ):

        self.faiss_index = faiss_index

        self.bm25_index = bm25_index

        self.embedding_model = (
            embedding_model
        )

        self.hyde_generator = (
            hyde_generator
        )

        self.rrf_k = rrf_k

    def retrieve(
        self,
        query,
        candidate_k=20
    ):

        # ----------------------------------------
        # Original query → FAISS
        # ----------------------------------------

        original_embedding = (
            self.embedding_model
            .embed_query(query)
            .astype("float32")
        )

        _, original_indices = (
            self.faiss_index.search(
                original_embedding,
                candidate_k
            )
        )

        original_ranked = [
            int(index)
            for index in original_indices[0]
            if index != -1
        ]


        # ----------------------------------------
        # Original query → BM25
        # ----------------------------------------

        query_tokens = (
            query.lower().split()
        )

        bm25_scores = (
            self.bm25_index
            .get_scores(query_tokens)
        )

        bm25_ranked = (
            np.argsort(
                bm25_scores
            )[-candidate_k:][::-1]
            .tolist()
        )


        # ----------------------------------------
        # Query → HyDE → FAISS
        # ----------------------------------------

        hypothetical_document = (
            self.hyde_generator
            .generate(query)
        )

        hyde_embedding = (
            self.embedding_model
            .embed_query(
                hypothetical_document
            )
            .astype("float32")
        )

        _, hyde_indices = (
            self.faiss_index.search(
                hyde_embedding,
                candidate_k
            )
        )

        hyde_ranked = [
            int(index)
            for index in hyde_indices[0]
            if index != -1
        ]


        # ----------------------------------------
        # RRF
        # ----------------------------------------

        fused = reciprocal_rank_fusion(
            [
                original_ranked,
                hyde_ranked,
                bm25_ranked
            ],
            k=self.rrf_k
        )

        return fused[:candidate_k]
