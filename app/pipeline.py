
class RAGPipeline:

    def __init__(
        self,
        retriever,
        reranker,
        parent_store,
        generator,
        child_documents
    ):

        self.retriever = retriever

        self.reranker = reranker

        self.parent_store = parent_store

        self.generator = generator

        self.child_documents = (
            child_documents
        )

    def answer_question(
        self,
        query,
        candidate_k=20,
        top_k=5
    ):

        # ----------------------------------------
        # 1. Hybrid retrieval
        # ----------------------------------------

        candidates = (
            self.retriever.retrieve(
                query,
                candidate_k
            )
        )


        # ----------------------------------------
        # 2. Cross-encoder reranking
        # ----------------------------------------

        reranked = (
            self.reranker.rerank(
                query,
                candidates,
                self.child_documents,
                top_k
            )
        )


        # ----------------------------------------
        # 3. Child → Parent
        # ----------------------------------------

        parent_ids = []

        for (index, _), _ in reranked:

            child = (
                self.child_documents[
                    index
                ]
            )

            parent_id = (
                child.metadata[
                    "parent_id"
                ]
            )

            if parent_id not in parent_ids:
                parent_ids.append(
                    parent_id
                )


        parents = (
            self.parent_store.get(
                parent_ids
            )
        )


        # ----------------------------------------
        # 4. Gemini generation
        # ----------------------------------------

        answer = (
            self.generator.generate(
                query,
                parents
            )
        )


        # ----------------------------------------
        # 5. Source metadata
        # ----------------------------------------

        sources = [
            {
                "document_id":
                    parent.metadata.get(
                        "document_id"
                    ),

                "parent_id":
                    parent.metadata.get(
                        "parent_id"
                    ),

                "source":
                    parent.metadata.get(
                        "source"
                    ),

                "start_page":
                    parent.metadata.get(
                        "start_page"
                    ),

                "end_page":
                    parent.metadata.get(
                        "end_page"
                    )
            }
            for parent in parents
        ]


        return {
            "answer": answer,
            "sources": sources,
            "retrieved_children": reranked,
            "retrieved_parents": parents
        }
