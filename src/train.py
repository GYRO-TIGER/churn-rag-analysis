# src/train.py
import argparse
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from joblib import dump

BASE_DIR = Path(__file__).resolve().parents[1]


def train_basic(dataset_name: str):
    """Train churn prediction model for the given dataset."""
    features_path = BASE_DIR / f"features_{dataset_name}.parquet"
    if not features_path.exists():
        raise FileNotFoundError(f"Features file not found: {features_path}. Run data_prep first.")

    print(f"📂 Loading features from {features_path}")
    df = pd.read_parquet(features_path)

    if "churned" not in df.columns:
        print("⚠️ No 'churned' column found. Adding all 0s (non-churn).")
        df["churned"] = 0

    y = df["churned"]
    X = df.drop(columns=["churned", "customer_id"], errors="ignore")

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preproc = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    # Use RandomForest for robustness
    clf = Pipeline(
        steps=[
            ("preproc", preproc),
            ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("🚀 Training model...")
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print("📊 Classification Report:")
    print(classification_report(y_test, preds))

    models_dir = BASE_DIR / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / f"{dataset_name}_churn_model.joblib"
    dump(clf, model_path)
    print(f"✅ Model saved to {model_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="sample", help="Dataset name")
    args = parser.parse_args()

    train_basic(args.dataset)


if __name__ == "__main__":
    main()
