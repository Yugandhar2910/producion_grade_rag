
from app.config import (
    PDF_PATH,
    PAGES_PER_PARENT,
    CHILD_CHUNK_SIZE,
    CHILD_CHUNK_OVERLAP,
    EMBEDDING_MODEL_NAME,
    PARENT_FILE,
    FAISS_INDEX_FILE,
    CHILD_FILE,
    BM25_CORPUS_FILE
)

from app.ingestion import (
    load_pdf
)

from app.chunking import (
    create_parent_documents,
    create_child_documents
)

from app.embeddings import (
    EmbeddingModel
)

from app.vector_store import (
    build_faiss_index,
    save_faiss_index,
    save_child_documents
)

from app.bm25_store import (
    tokenize_documents,
    build_bm25_index,
    save_bm25_corpus
)

from app.persistence import (
    save_parent_documents
)


def build_index():

    print("=" * 60)
    print("STARTING OFFLINE INDEXING")
    print("=" * 60)


    # ----------------------------------------
    # 1. Load PDF
    # ----------------------------------------

    pages = load_pdf(
        PDF_PATH
    )

    print(
        f"Pages loaded: {len(pages)}"
    )


    # ----------------------------------------
    # 2. Create parents
    # ----------------------------------------

    parents = (
        create_parent_documents(
            pages,
            PAGES_PER_PARENT
        )
    )

    print(
        f"Parents created: {len(parents)}"
    )


    # ----------------------------------------
    # 3. Persist parents
    # ----------------------------------------

    save_parent_documents(
        parents,
        PARENT_FILE
    )


    # ----------------------------------------
    # 4. Create children
    # ----------------------------------------

    children = (
        create_child_documents(
            parents,
            CHILD_CHUNK_SIZE,
            CHILD_CHUNK_OVERLAP
        )
    )

    print(
        f"Children created: {len(children)}"
    )


    # ----------------------------------------
    # 5. Generate embeddings
    # ----------------------------------------

    embedding_model = (
        EmbeddingModel(
            EMBEDDING_MODEL_NAME
        )
    )

    texts = [
        child.page_content
        for child in children
    ]

    embeddings = (
        embedding_model
        .embed_documents(
            texts
        )
    )

    print(
        "Embedding dimensions:",
        embeddings.shape[1]
    )


    # ----------------------------------------
    # 6. Build FAISS
    # ----------------------------------------

    faiss_index = (
        build_faiss_index(
            embeddings
        )
    )

    save_faiss_index(
        faiss_index,
        FAISS_INDEX_FILE
    )

    save_child_documents(
        children,
        CHILD_FILE
    )

    print(
        f"FAISS vectors: "
        f"{faiss_index.ntotal}"
    )


    # ----------------------------------------
    # 7. Build BM25
    # ----------------------------------------

    tokenized_documents = (
        tokenize_documents(
            children
        )
    )

    bm25_index = (
        build_bm25_index(
            tokenized_documents
        )
    )

    save_bm25_corpus(
        tokenized_documents,
        BM25_CORPUS_FILE
    )

    print(
        f"BM25 documents: "
        f"{len(tokenized_documents)}"
    )


    print("=" * 60)
    print("INDEXING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    build_index()
