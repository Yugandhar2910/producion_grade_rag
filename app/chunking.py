
import uuid

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


def create_parent_documents(
    page_documents,
    pages_per_parent: int = 3
):
    """
    Convert page documents into parent documents.

    Every parent contains consecutive pages.
    """

    parent_documents = []

    for start in range(
        0,
        len(page_documents),
        pages_per_parent
    ):

        pages = page_documents[
            start:start + pages_per_parent
        ]

        if not pages:
            continue

        parent_text = "\n\n".join(
            page.page_content
            for page in pages
        )

        first_page = pages[0].metadata.get(
            "page",
            start
        )

        last_page = pages[-1].metadata.get(
            "page",
            start + len(pages) - 1
        )

        document_id = pages[0].metadata[
            "document_id"
        ]

        parent_id = (
            f"parent_{uuid.uuid4().hex[:12]}"
        )

        metadata = dict(
            pages[0].metadata
        )

        metadata.update(
            {
                "document_id": document_id,
                "parent_id": parent_id,
                "start_page": first_page + 1,
                "end_page": last_page + 1,
            }
        )

        parent_documents.append(
            Document(
                page_content=parent_text,
                metadata=metadata
            )
        )

    return parent_documents


def create_child_documents(
    parent_documents,
    chunk_size: int = 800,
    chunk_overlap: int = 120
):
    """
    Split parent documents into smaller
    retrieval chunks.
    """

    splitter = (
        RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )
    )

    child_documents = []

    for parent in parent_documents:

        children = splitter.split_documents(
            [parent]
        )

        for child in children:

            child.metadata.update(
                {
                    "parent_id":
                        parent.metadata[
                            "parent_id"
                        ],

                    "document_id":
                        parent.metadata[
                            "document_id"
                        ],

                    "start_page":
                        parent.metadata[
                            "start_page"
                        ],

                    "end_page":
                        parent.metadata[
                            "end_page"
                        ],

                    "chunk_id":
                        f"chunk_{uuid.uuid4().hex[:12]}"
                }
            )

            child_documents.append(
                child
            )

    return child_documents
