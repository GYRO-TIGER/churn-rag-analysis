import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

for d in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
    os.makedirs(d, exist_ok=True)


def load_parquet(name: str) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_parquet(path)


def save_predictions(df, name: str = "predictions.csv"):
    path = OUTPUTS_DIR / name
    df.to_csv(path, index=False)
    return path