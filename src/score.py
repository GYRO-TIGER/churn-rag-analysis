# src/score.py
import argparse
import pandas as pd
from pathlib import Path
from joblib import load

BASE_DIR = Path(__file__).resolve().parents[1]


def score(dataset_name: str):
    """Score customers for the given dataset using a trained model."""

    # Model path
    model_path = BASE_DIR / "models" / f"{dataset_name}_churn_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"❌ Model not found: {model_path}. Run train.py first.")

    # Features path
    features_score_path = BASE_DIR / f"features_{dataset_name}_score.parquet"
    features_path = BASE_DIR / f"features_{dataset_name}.parquet"

    if features_score_path.exists():
        features_file = features_score_path
    elif features_path.exists():
        features_file = features_path
    else:
        raise FileNotFoundError(
            f"❌ Neither {features_score_path} nor {features_path} found. Run data_prep.py first."
        )

    print(f"📂 Loading features from {features_file}")
    df = pd.read_parquet(features_file)

    if "customer_id" not in df.columns:
        raise ValueError("features file must contain 'customer_id' column")

    cust_ids = df["customer_id"]
    X = df.drop(columns=["customer_id", "churned"], errors="ignore")

    print(f"📂 Loading model from {model_path}")
    model = load(model_path)

    print("🚀 Scoring customers...")

    # Handle binary vs single-class models
    if hasattr(model, "classes_") and len(model.classes_) == 2:
        proba = model.predict_proba(X)[:, 1]
    else:
        proba = pd.Series(0.0, index=range(len(X)))

    results = pd.DataFrame({
        "customer_id": cust_ids,
        "churn_prob": proba
    })

    # Handle constant probs → avoid qcut error
    if results["churn_prob"].nunique() == 1:
        results["risk_band"] = "Low"
    else:
        results["risk_band"] = pd.qcut(
            results["churn_prob"],
            q=[0, 0.8, 0.95, 1.0],
            labels=["Low", "High", "Very High"],
            duplicates="drop"  # ✅ in case of near-constant probs
        )

    outputs_dir = BASE_DIR / "outputs"
    outputs_dir.mkdir(exist_ok=True)
    out_path = outputs_dir / f"{dataset_name}_predictions.csv"
    results.to_csv(out_path, index=False)

    print(f"✅ Predictions saved to {out_path}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="sample", help="Dataset name")
    args = parser.parse_args()
    score(args.dataset)


if __name__ == "__main__":
    main()
