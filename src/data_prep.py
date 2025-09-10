# src/data_prep.py
"""
Data preparation: load raw dataset (customers, usage, billing, tickets)
and generate features + churn labels.
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"


def load_dataset(dataset_name: str):
    """Load dataset CSVs into DataFrames."""
    dataset_dir = DATA_DIR / dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset {dataset_name} not found under {DATA_DIR}")

    dfs = {}
    for fname in ["customers.csv", "usage.csv", "billing.csv", "tickets_feedback.csv"]:
        fpath = dataset_dir / fname
        if fpath.exists():
            dfs[fname.replace(".csv", "")] = pd.read_csv(fpath)
        else:
            print(f"⚠️ Missing {fname} for dataset {dataset_name}, skipping.")
            dfs[fname.replace(".csv", "")] = pd.DataFrame()

    return dfs


def build_label_dataframe(customers: pd.DataFrame, usage: pd.DataFrame, billing: pd.DataFrame, dataset="sample"):
    """
    Join customers + usage + billing, and add churn label.
    """
    if customers.empty:
        raise ValueError("❌ Customers file is required to build features.")

    df = customers.copy()

    # Merge optional data
    if not usage.empty:
        df = df.merge(usage, on="customer_id", how="left")
    if not billing.empty:
        df = df.merge(billing, on="customer_id", how="left")

    # ----------------------------
    # Inject churn labels
    # ----------------------------
    if dataset in ["sample", "telecom", "streaming"]:
        # Low usage → churn
        df["churned"] = np.where(
            (df.get("monthly_minutes", 100) < 50) |
            (df.get("monthly_hours_watched", 10) < 5),
            1, 0
        )
    elif dataset == "banking":
        # Low transactions and low logins → churn
        df["churned"] = np.where(
            (df.get("transactions_per_month", 30) < 5) &
            (df.get("online_banking_logins", 15) < 3),
            1, 0
        )
    else:
        # Fallback: randomly assign ~20% churn
        rng = np.random.default_rng(42)
        df["churned"] = (rng.random(len(df)) < 0.2).astype(int)

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="sample")
    args = parser.parse_args()

    dataset = args.dataset
    dfs = load_dataset(dataset)

    # Build labels
    df = build_label_dataframe(
        dfs.get("customers", pd.DataFrame()),
        dfs.get("usage", pd.DataFrame()),
        dfs.get("billing", pd.DataFrame()),
        dataset=dataset
    )

    # Save features
    out_path = BASE_DIR / f"features_{dataset}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"✅ Saved feature table with churn labels to {out_path}")


if __name__ == "__main__":
    main()
