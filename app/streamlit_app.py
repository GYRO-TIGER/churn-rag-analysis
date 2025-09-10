# app/streamlit_app.py
import os
import sys
import argparse
import streamlit as st
from pathlib import Path

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_prep import load_dataset, build_label_dataframe
from src.sample_data_generator import main as generate_sample_data
from src.rag.chains import get_router

BASE_DIR = Path(__file__).resolve().parents[1]

# ----------------------------
# Parse dataset from CLI args
# ----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="sample", help="Dataset name to load")
args, _ = parser.parse_known_args()
DATASET_NAME = args.dataset

# ----------------------------
# Streamlit Config
# ----------------------------
st.set_page_config(page_title="Churn Prediction + RAG Assistant", layout="wide")
st.title("📊 Customer Churn Prediction + RAG Assistant")

# ----------------------------
# Sidebar Dataset Selector
# ----------------------------
st.sidebar.header("🔗 Data Source")
dataset_choice = st.sidebar.selectbox(
    "Choose dataset",
    ["sample",
    "banking",
    "cloud",
    "ecommerce",
    "fitness",
    "insurance",
    "learning",
    "ridesharing",
    "saas",
    "streaming",
    "telecom",
    "custom"],
    index=["sample",
    "banking",
    "cloud",
    "ecommerce",
    "fitness",
    "insurance",
    "learning",
    "ridesharing",
    "saas",
    "streaming",
    "telecom",
    "custom"].index(DATASET_NAME)
    if DATASET_NAME in ["sample",
    "banking",
    "cloud",
    "ecommerce",
    "fitness",
    "insurance",
    "learning",
    "ridesharing",
    "saas",
    "streaming",
    "telecom",
    "custom"] else 0
)

# ----------------------------
# Load Dataset
# ----------------------------
try:
    if dataset_choice == "sample":
        st.info("📊 Generating synthetic sample data...")
        generate_sample_data()  # creates data/sample + docs/sample
        dfs = load_dataset("sample")
    else:
        st.info(f"📊 Loading dataset: {dataset_choice}")
        dfs = load_dataset(dataset_choice)
except Exception as e:
    st.error(f"❌ Failed to load dataset '{dataset_choice}': {e}")
    dfs = None

if dfs:
    customers = dfs.get("customers")
    usage = dfs.get("usage")
    billing = dfs.get("billing")
    tickets = dfs.get("tickets")

    df = build_label_dataframe(customers, usage, billing)

    st.subheader("🔍 Data Preview")
    st.dataframe(df.head())

    # ----------------------------
    # Business Q&A Assistant
    # ----------------------------
    st.sidebar.subheader("🤖 Ask Business Questions")
    query = st.sidebar.text_input("Ask about churn, customer segments, or feedback")

    router = get_router(dataset_choice)  # ✅ dataset-aware router

    if query:
        answer = router(query)
        st.subheader("Assistant Answer")
        st.write(answer)
else:
    st.warning("⚠️ No dataset available. Please generate or provide data under data/{dataset}/.")
