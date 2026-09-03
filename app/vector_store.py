
import json

import faiss
import numpy as np


def build_faiss_index(
    embeddings
):
    """
    Build an exact FAISS inner-product index.

    Embeddings must already be normalized.
    """

    embedding_matrix = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = (
        embedding_matrix.shape[1]
    )

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(
        embedding_matrix
    )

    return index


def save_faiss_index(
    index,
    index_path
):
    """
    Persist FAISS index to disk.
    """

    index_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(
        index,
        str(index_path)
    )


def load_faiss_index(
    index_path
):
    """
    Load FAISS index from disk.
    """

    return faiss.read_index(
        str(index_path)
    )


def save_child_documents(
    child_documents,
    child_file
):
    """
    Persist child Documents as JSONL.
    """

    child_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        child_file,
        "w",
        encoding="utf-8"
    ) as file:

        for child in child_documents:

            record = {
                "page_content":
                    child.page_content,

                "metadata":
                    child.metadata
            }

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                )
                + "\n"
            )


def load_child_documents(
    child_file
):
    """
    Load child Documents from JSONL.
    """

    from langchain_core.documents import (
        Document
    )

    documents = []

    with open(
        child_file,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            record = json.loads(line)

            documents.append(
                Document(
                    page_content=
                        record["page_content"],

                    metadata=
                        record["metadata"]
                )
            )

    return documents
