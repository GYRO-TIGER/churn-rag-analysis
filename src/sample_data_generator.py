# src/sample_data_generator.py
import os
import argparse
import pandas as pd
import numpy as np
from faker import Faker
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
fake = Faker()

# ----------------------------
# DATA GENERATORS (shared)
# ----------------------------
def generate_customers(n=3000):
    df = pd.DataFrame({
        "customer_id": range(1, n + 1),
        "name": [fake.name() for _ in range(n)],
        "age": np.random.randint(18, 70, size=n),
        "gender": np.random.choice(["Male", "Female"], size=n),
        "region": np.random.choice(["North", "South", "East", "West"], size=n),
        "signup_date": [fake.date_between(start_date="-2y", end_date="today") for _ in range(n)]
    })
    # Inject churn labels randomly (10–20% churn rate)
    df["churned"] = np.random.choice([0, 1], size=n, p=[0.85, 0.15])
    return df


def generate_usage(n=3000, dataset="sample"):
    if dataset == "streaming":
        return pd.DataFrame({
            "customer_id": range(1, n + 1),
            "monthly_hours_watched": np.random.gamma(3, 2, n).round(1),
            "devices": np.random.choice(["Mobile", "TV", "Laptop", "Tablet"], size=n),
            "concurrent_streams": np.random.randint(1, 4, size=n)
        })
    elif dataset == "banking":
        return pd.DataFrame({
            "customer_id": range(1, n + 1),
            "transactions_per_month": np.random.poisson(30, n),
            "avg_transaction_amount": np.random.normal(5000, 2000, n).round(2),
            "online_banking_logins": np.random.poisson(15, n)
        })
    else:  # default = telecom/sample
        return pd.DataFrame({
            "customer_id": range(1, n + 1),
            "monthly_minutes": np.random.poisson(200, n),
            "monthly_data_gb": np.random.gamma(2, 2, n).round(2),
            "monthly_calls": np.random.poisson(80, n)
        })

def generate_billing(n=3000):
    return pd.DataFrame({
        "customer_id": range(1, n + 1),
        "monthly_bill": np.random.normal(50, 15, n).round(2),
        "last_payment_date": [fake.date_between(start_date="-1m", end_date="today") for _ in range(n)],
        "payment_method": np.random.choice(["Credit Card", "Debit Card", "UPI", "NetBanking"], size=n)
    })

def generate_tickets_feedback(n=3000, dataset="sample"):
    issues_map = {
        "sample": ["Network Issue", "Billing Error", "Service Downtime", "Other"],
        "banking": ["Transaction Delay", "Card Blocked", "Loan Query", "Other"],
        "streaming": ["App Crash", "Playback Issue", "Login Error", "Other"]
    }
    issues = issues_map.get(dataset, issues_map["sample"])

    tickets = []
    for cid in range(1, n + 1):
        if np.random.rand() < 0.3:  # 30% of customers raise tickets
            tickets.append({
                "customer_id": cid,
                "issue": np.random.choice(issues),
                "feedback": fake.sentence()
            })
    return pd.DataFrame(tickets)

# ----------------------------
# DOCS GENERATOR (for RAG)
# ----------------------------
def generate_docs(dataset: str, docs_dir: Path):
    docs_dir.mkdir(parents=True, exist_ok=True)

    if dataset == "banking":
        docs = {
            "churn_drivers.txt": "Banking churn drivers include high fees, poor mobile app experience, and unresolved fraud cases.",
            "retention_strategies.txt": "Retention in banking: lower fees, personalized financial advice, faster loan approvals.",
            "faq.txt": "Q: Why do banking customers churn?\nA: High fees or poor service.\nQ: How to reduce churn?\nA: Better digital banking and loyalty programs."
        }
    elif dataset == "streaming":
        docs = {
            "churn_drivers.txt": "Streaming churn is driven by lack of new content, frequent price hikes, and poor streaming quality.",
            "retention_strategies.txt": "Retention in streaming: exclusive shows, family plans, better recommendation algorithms.",
            "faq.txt": "Q: Why do streaming users churn?\nA: Boring content or too expensive.\nQ: How to reduce churn?\nA: More localized content, flexible plans."
        }
    else:  # default = telecom/sample
        docs = {
            "churn_drivers.txt": "Telecom churn drivers include high bills, poor network, and unresolved customer support issues.",
            "retention_strategies.txt": "Retention in telecom: loyalty programs, better network coverage, proactive support.",
            "faq.txt": "Q: Why do telecom customers churn?\nA: Cost and poor service.\nQ: How to reduce churn?\nA: Personalized offers and better support."
        }

    for fname, content in docs.items():
        with open(docs_dir / fname, "w", encoding="utf-8") as f:
            f.write(content)

# ----------------------------
# MAIN
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--dataset", type=str, default="sample", help="Dataset name (sample, banking, streaming, telecom, etc.)")
    args = parser.parse_args()

    n = args.rows
    dataset = args.dataset.lower()

    data_dir = BASE_DIR / "data" / dataset
    docs_dir = BASE_DIR / "docs" / dataset
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"📊 Generating {n} rows of {dataset} churn dataset...")
    generate_customers(n).to_csv(data_dir / "customers.csv", index=False)
    generate_usage(n, dataset).to_csv(data_dir / "usage.csv", index=False)
    generate_billing(n).to_csv(data_dir / "billing.csv", index=False)
    generate_tickets_feedback(n, dataset).to_csv(data_dir / "tickets_feedback.csv", index=False)

    print(f"📑 Generating RAG docs for {dataset} in {docs_dir}...")
    generate_docs(dataset, docs_dir)

    print(f"✅ Dataset + docs for '{dataset}' generated successfully.")

if __name__ == "__main__":
    main()
