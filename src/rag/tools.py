# src/rag/tools.py
"""
Analytic tools for churn datasets.
These are called by the router for structured queries.
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


def top_segments_by_churn(dataset: str):
    """
    Show churn risk bands by customer segments for the given dataset.
    Uses predictions in outputs/{dataset}_predictions.csv and merges with customers.
    """
    preds_path = BASE_DIR / "outputs" / f"{dataset}_predictions.csv"
    cust_path = BASE_DIR / "data" / dataset / "customers.csv"

    if not preds_path.exists() or not cust_path.exists():
        return f"❌ Predictions or customers file missing for dataset '{dataset}'. Run the pipeline first."

    preds = pd.read_csv(preds_path)
    customers = pd.read_csv(cust_path)

    if "customer_id" not in preds.columns or "customer_id" not in customers.columns:
        return f"❌ Missing 'customer_id' in required files for dataset '{dataset}'."

    df = preds.merge(customers, on="customer_id", how="left")

    if "region" in df.columns:
        group_col = "region"
    elif "gender" in df.columns:
        group_col = "gender"
    else:
        group_col = None

    if not group_col:
        return "ℹ️ No segment column found (e.g., region, gender)."

    grouped = df.groupby([group_col, "risk_band"]).size().unstack(fill_value=0)
    return grouped.to_string()


def trend_topic_among_high_risk(dataset: str):
    """
    Show most common support issues among very high-risk customers.
    Uses predictions + tickets_feedback.csv.
    """
    preds_path = BASE_DIR / "outputs" / f"{dataset}_predictions.csv"
    tickets_path = BASE_DIR / "data" / dataset / "tickets_feedback.csv"

    if not preds_path.exists() or not tickets_path.exists():
        return f"❌ Predictions or tickets file missing for dataset '{dataset}'. Run the pipeline first."

    preds = pd.read_csv(preds_path)
    tickets = pd.read_csv(tickets_path)

    if "customer_id" not in preds.columns or "customer_id" not in tickets.columns:
        return f"❌ Missing 'customer_id' in predictions or tickets for dataset '{dataset}'."

    high_risk = preds[preds["risk_band"] == "Very High"]
    merged = high_risk.merge(tickets, on="customer_id", how="inner")

    if merged.empty:
        return "ℹ️ No support tickets found for very high-risk customers."

    top_issues = merged["issue"].value_counts().head(5)
    return top_issues.to_string()


if __name__ == "__main__":
    # Quick test
    dataset = "sample"
    print("=== Top Segments ===")
    print(top_segments_by_churn(dataset))
    print("\n=== Trending Topics ===")
    print(trend_topic_among_high_risk(dataset))
