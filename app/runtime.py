
from app.config import (
    FAISS_INDEX_FILE,
    CHILD_FILE,
    BM25_CORPUS_FILE,
    PARENT_FILE,
    EMBEDDING_MODEL_NAME,
    RERANKER_MODEL_NAME,
    GEMINI_MODEL_NAME,
    RRF_K
)

from app.vector_store import (
    load_faiss_index,
    load_child_documents
)

from app.bm25_store import (
    load_bm25_corpus,
    build_bm25_index
)

from app.persistence import (
    load_parent_documents
)

from app.embeddings import (
    EmbeddingModel
)

from app.hyde import (
    HyDEGenerator
)

from app.retriever import (
    HybridRetriever
)

from app.reranker import (
    DocumentReranker
)

from app.generator import (
    ParentStore,
    RAGGenerator
)

from app.pipeline import (
    RAGPipeline
)


def load_runtime():
    """
    Load all persisted RAG artifacts and
    construct the runtime query pipeline.

    This function does NOT:
    - load the PDF
    - create chunks
    - generate document embeddings
    - build FAISS
    - build BM25

    Those operations belong to build_index.py.
    """

    print("=" * 60)
    print("LOADING RAG RUNTIME")
    print("=" * 60)


    # ==================================================
    # 1. Load persisted FAISS index
    # ==================================================

    faiss_index = load_faiss_index(
        FAISS_INDEX_FILE
    )

    print(
        "FAISS vectors:",
        faiss_index.ntotal
    )


    # ==================================================
    # 2. Load persisted child documents
    # ==================================================

    children = load_child_documents(
        CHILD_FILE
    )

    print(
        "Child documents:",
        len(children)
    )


    # ==================================================
    # 3. Load persisted BM25 corpus
    # ==================================================

    tokenized_documents = (
        load_bm25_corpus(
            BM25_CORPUS_FILE
        )
    )

    bm25_index = build_bm25_index(
        tokenized_documents
    )

    print(
        "BM25 documents:",
        len(tokenized_documents)
    )


    # ==================================================
    # 4. Load persisted parents
    # ==================================================

    parents = load_parent_documents(
        PARENT_FILE
    )


    # ==================================================
    # 5. Build Parent Store
    # ==================================================

    parent_store = ParentStore()

    parent_store.add(
        parents
    )

    print(
        "Parent store loaded:",
        len(parents)
    )


    # ==================================================
    # 6. Load BGE embedding model
    # ==================================================

    embedding_model = EmbeddingModel(
        EMBEDDING_MODEL_NAME
    )

    print(
        "Embedding model loaded:",
        EMBEDDING_MODEL_NAME
    )


    # ==================================================
    # 7. Load HyDE Gemini model
    # ==================================================

    hyde_generator = HyDEGenerator(
        GEMINI_MODEL_NAME
    )

    print(
        "HyDE model loaded:",
        GEMINI_MODEL_NAME
    )


    # ==================================================
    # 8. Create Hybrid Retriever
    # ==================================================

    retriever = HybridRetriever(
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        embedding_model=embedding_model,
        hyde_generator=hyde_generator,
        rrf_k=RRF_K
    )


    # ==================================================
    # 9. Load Cross-Encoder
    # ==================================================

    reranker = DocumentReranker(
        RERANKER_MODEL_NAME
    )

    print(
        "Reranker loaded:",
        RERANKER_MODEL_NAME
    )


    # ==================================================
    # 10. Create Gemini Generator
    # ==================================================

    generator = RAGGenerator(
        GEMINI_MODEL_NAME
    )


    # ==================================================
    # 11. Create final RAG pipeline
    # ==================================================

    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        parent_store=parent_store,
        generator=generator,
        child_documents=children
    )


    print("=" * 60)
    print("RAG RUNTIME READY")
    print("=" * 60)


    return pipeline
