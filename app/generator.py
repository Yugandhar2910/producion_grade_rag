
from langchain_core.documents import (
    Document
)

from langchain_core.prompts import (
    ChatPromptTemplate
)

from langchain_core.stores import (
    InMemoryStore
)

from langchain_google_genai import (
    ChatGoogleGenerativeAI
)


class ParentStore:

    def __init__(self):
        self.store = InMemoryStore()

    def add(
        self,
        parents
    ):

        self.store.mset(
            [
                (
                    parent.metadata[
                        "parent_id"
                    ],
                    parent
                )
                for parent in parents
            ]
        )

    def get(
        self,
        parent_ids
    ):

        parents = self.store.mget(
            parent_ids
        )

        return [
            parent
            for parent in parents
            if parent is not None
        ]


class RAGGenerator:

    def __init__(
        self,
        model_name: str
    ):

        self.llm = (
            ChatGoogleGenerativeAI(
                model=model_name,
                temperature=0
            )
        )

        self.prompt = (
            ChatPromptTemplate.from_template(
                """
You are a helpful question-answering assistant.

Answer the user's question using ONLY
the provided context.

Rules:

1. Do not use outside knowledge.
2. If the answer cannot be found in the
   context, say:

"I don't have enough information in the
provided documents."

3. Give a clear and concise answer.
4. Do not invent facts.
5. Cite relevant source pages as
   [Pages X-Y].

Context:
{context}

Question:
{question}

Answer:
"""
            )
        )

        self.chain = (
            self.prompt | self.llm
        )

    def build_context(
        self,
        parents
    ):

        parts = []

        for parent in parents:

            metadata = (
                parent.metadata
            )

            source = metadata.get(
                "source",
                "Unknown source"
            )

            start_page = metadata.get(
                "start_page",
                "?"
            )

            end_page = metadata.get(
                "end_page",
                "?"
            )

            parts.append(
                f"""
SOURCE: {source}
PAGES: {start_page}-{end_page}

{parent.page_content}
"""
            )

        return "\n\n".join(parts)

    def generate(
        self,
        question,
        parents
    ):

        context = self.build_context(
            parents
        )

        response = self.chain.invoke(
            {
                "context": context,
                "question": question
            }
        )

        return response.content
