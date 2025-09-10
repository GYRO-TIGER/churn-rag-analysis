import shap
import numpy as np
import pandas as pd
from joblib import load
from src.utils import load_parquet


def compute_shap_top_features(model_path: str = 'models/churn_model.joblib', sample_n: int = 1000):
    clf = load(model_path)
    # Access pipeline internals
    X = load_parquet('features.parquet')
    if 'customer_id' in X.columns:
        X = X.drop(columns=['customer_id'])
    if 'churned' in X.columns:
        X = X.drop(columns=['churned'])

    sample = X.sample(min(sample_n, len(X)), random_state=42)
    # shap works with tree models or linear models; adapt accordingly
    explainer = shap.Explainer(clf.named_steps['model'], clf.named_steps['pre'].transform(sample))
    shap_values = explainer(clf.named_steps['pre'].transform(sample))

    # Compute mean absolute shap value per feature
    feature_names = clf.named_steps['pre'].get_feature_names_out()
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    df = pd.DataFrame({'feature': feature_names, 'mean_abs_shap': mean_abs})
    df = df.sort_values('mean_abs_shap', ascending=False)
    return df


if __name__ == '__main__':
    df = compute_shap_top_features()
    print(df.head(20).to_string(index=False))