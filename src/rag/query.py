# src/rag/query.py
"""
Answering module: dynamically builds a QA chain for a given dataset.
"""

import os
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from src.rag.retriever import get_retriever
from dotenv import load_dotenv



BASE_DIR = Path(__file__).resolve().parents[2]

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))


def make_answerer(dataset: str):
    """
    Build a retriever + LLM answerer chain for the given dataset.
    """

    # Get dataset-specific retriever
    retriever = get_retriever(dataset, k=4)
    load_dotenv()
    # Load LLM
    llm = ChatOpenAI(
        temperature=LLM_TEMPERATURE, model=LLM_MODEL, api_key=os.getenv("OPENAI_API_KEY")  # ✅ ensure key loaded from env
    )

    # Prompt template
    PROMPT = ChatPromptTemplate.from_template(
        "You are a business assistant for dataset '{dataset}'. "
        "Use the provided context to answer questions about churn, retention, or customer feedback.\n\n"
        "Context:\n{context}\n\n"
        "Question:\n{question}\n\n"
        "Answer as a clear and concise business insight."
    )

    def answer_question(question: str):
        """Retrieve context and run LLM."""
        docs = retriever.get_relevant_documents(question)
        context = "\n\n".join(d.page_content for d in docs[:4])
        chain = PROMPT | llm
        response = chain.invoke({"context": context, "question": question, "dataset": dataset})
        return response.content

    return answer_question


if __name__ == "__main__":
    # Quick test
    dataset = "sample"
    answerer = make_answerer(dataset)
    print(answerer("What are the top churn reasons?"))
