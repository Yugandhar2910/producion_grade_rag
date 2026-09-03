
import json

from rank_bm25 import BM25Okapi


def tokenize_documents(
    documents
):
    """
    Convert documents into BM25 tokens.
    """

    return [
        document.page_content
        .lower()
        .split()
        for document in documents
    ]


def build_bm25_index(
    tokenized_documents
):
    """
    Build BM25 index.
    """

    return BM25Okapi(
        tokenized_documents
    )


def save_bm25_corpus(
    tokenized_documents,
    corpus_file
):
    """
    Persist tokenized BM25 corpus.
    """

    corpus_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        corpus_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            tokenized_documents,
            file,
            ensure_ascii=False
        )


def load_bm25_corpus(
    corpus_file
):
    """
    Load persisted BM25 corpus.
    """

    with open(
        corpus_file,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)
