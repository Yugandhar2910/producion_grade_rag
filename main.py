
from app.config import (
    CANDIDATE_K,
    TOP_K
)

from app.runtime import (
    load_runtime
)


def main():

    # Load persisted RAG system
    pipeline = load_runtime()

    print("\nRAG system is ready.")
    print("Type 'exit' to quit.\n")

    while True:

        question = input(
            "Question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        result = pipeline.answer_question(
            question,
            candidate_k=CANDIDATE_K,
            top_k=TOP_K
        )

        print("\nAnswer:")
        print(result["answer"])

        print("\nSources:")

        for source in result["sources"]:

            print(
                f"- {source['source']} | "
                f"Pages "
                f"{source['start_page']}-"
                f"{source['end_page']}"
            )

        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
