# src/rag/retriever.py
import os
from pathlib import Path
from langchain_chroma import Chroma

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings


ROOT_DIR = Path(__file__).resolve().parents[2]
CHROMA_ROOT = ROOT_DIR / "chroma"


def get_embeddings():
    model_name = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=model_name)


def get_retriever(dataset: str, k: int = 4):
    """
    Load a retriever for the given dataset.
    If the Chroma collection does not exist, return None instead of crashing.
    """
    persist_dir = CHROMA_ROOT / f"churn_docs_{dataset}"
    collection_name = f"churn_docs_{dataset}"

    if not persist_dir.exists() or not any(persist_dir.iterdir()):
        print(f"⚠️ No Chroma collection found at {persist_dir}. Run ingest.py for dataset '{dataset}' first.")
        return None

    embeddings = get_embeddings()

    try:
        db = Chroma(
            persist_directory=str(persist_dir),
            embedding=embeddings,
            collection_name=collection_name,
        )
        return db.as_retriever(search_kwargs={"k": k})
    except Exception as e:
        print(f"❌ Failed to load retriever for {dataset}: {e}")
        return None
