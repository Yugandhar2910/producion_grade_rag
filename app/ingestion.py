
from pathlib import Path
import hashlib

from langchain_community.document_loaders import (
    PyMuPDFLoader
)


def create_document_id(
    pdf_path: str | Path
) -> str:
    """
    Create a deterministic document ID.

    The same PDF path produces the same ID.
    """

    pdf_path = Path(
        pdf_path
    ).resolve()

    hash_value = hashlib.sha256(
        str(pdf_path).encode("utf-8")
    ).hexdigest()[:16]

    return f"doc_{hash_value}"


def load_pdf(
    pdf_path: str | Path
):
    """
    Load a PDF.

    Returns one LangChain Document
    per PDF page.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            "Expected a PDF file."
        )

    loader = PyMuPDFLoader(
        str(pdf_path)
    )

    documents = loader.load()

    document_id = create_document_id(
        pdf_path
    )

    for document in documents:

        document.metadata[
            "document_id"
        ] = document_id

        document.metadata[
            "source"
        ] = pdf_path.name

        document.metadata[
            "file_path"
        ] = str(pdf_path)

    return documents
