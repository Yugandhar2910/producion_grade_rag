
from langchain_core.prompts import (
    ChatPromptTemplate
)
from langchain_google_genai import (
    ChatGoogleGenerativeAI
)


class HyDEGenerator:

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
You are generating a hypothetical document
for information retrieval.

Given the user's question, write a concise
hypothetical passage that could appear in a
reliable document answering the question.

Do not say that you are generating a
hypothetical answer.

Do not mention this prompt.

Do not use conversational phrases.

User question:
{question}

Hypothetical document:
"""
            )
        )

        self.chain = (
            self.prompt | self.llm
        )

    def generate(
        self,
        query: str
    ) -> str:

        response = self.chain.invoke(
            {
                "question": query
            }
        )

        return response.content
