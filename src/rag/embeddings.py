# src/rag/embeddings.py
"""
Shared helper to configure embeddings for both ingestion and retrieval.
Change the model name here to apply everywhere.
"""

from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embeddings(model_name: str = DEFAULT_MODEL):
    """Return a HuggingFace embeddings instance."""
    return HuggingFaceEmbeddings(model_name=model_name)
