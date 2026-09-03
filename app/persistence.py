
import json

from langchain_core.documents import Document


def save_parent_documents(
    parents,
    output_file
):
    """
    Persist parent Documents as JSONL.
    """

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        for parent in parents:

            record = {
                "page_content":
                    parent.page_content,

                "metadata":
                    parent.metadata
            }

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                )
                + "\n"
            )

    print(
        f"Saved parent documents: {len(parents)}"
    )


def load_parent_documents(
    input_file
):
    """
    Load parent Documents from JSONL.
    """

    documents = []

    with open(
        input_file,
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

    print(
        f"Loaded parent documents: {len(documents)}"
    )

    return documents
