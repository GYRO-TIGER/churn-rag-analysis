# src/rag/ingest.py
import os
import argparse
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

try:
    from src.sample_data_generator import generate_docs as _generate_docs
except Exception:
    _generate_docs = None


ROOT_DIR = Path(__file__).resolve().parents[2]
DOCS_ROOT = ROOT_DIR / "docs"
CHROMA_ROOT = ROOT_DIR / "chroma"


def get_embeddings():
    model_name = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=model_name)


def _fallback_docs(dataset: str, docs_dir: Path):
    docs_dir.mkdir(parents=True, exist_ok=True)
    templates = {
        "banking": {"faq.txt": "Bank churn FAQ…"},
        "streaming": {"faq.txt": "Streaming churn FAQ…"},
        "default": {"faq.txt": "Generic churn FAQ…"},
    }
    block = templates.get(dataset, templates["default"])
    for fname, text in block.items():
        (docs_dir / fname).write_text(text, encoding="utf-8")


def ensure_docs(dataset: str, docs_dir: Path):
    if docs_dir.exists() and any(docs_dir.glob("*.txt")):
        return
    print(f"⚠️ Docs not found for {dataset}, generating…")
    if _generate_docs:
        _generate_docs(dataset, docs_dir)
    else:
        _fallback_docs(dataset, docs_dir)


def build_index(dataset: str):
    docs_dir = DOCS_ROOT / dataset
    persist_dir = CHROMA_ROOT / f"churn_docs_{dataset}"
    collection_name = f"churn_docs_{dataset}"

    ensure_docs(dataset, docs_dir)

    print(f"📂 Loading documents from {docs_dir}...")
    loader = DirectoryLoader(str(docs_dir), glob="*.txt", loader_cls=TextLoader, show_progress=True)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    splits = splitter.split_documents(documents)
    print(f"✂️ Split {len(documents)} docs into {len(splits)} chunks")

    embeddings = get_embeddings()
    print(f"💾 Saving Chroma collection to {persist_dir}")

    # ✅ NEW API: persistence happens automatically with persist_directory
    Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name=collection_name,
    )

    print(f"✅ Indexed {len(splits)} chunks into collection '{collection_name}'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="sample")
    args = parser.parse_args()
    build_index(args.dataset)


if __name__ == "__main__":
    main()
