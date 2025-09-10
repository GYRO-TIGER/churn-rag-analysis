import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder


def create_aggregated_features(df_customers: pd.DataFrame, df_usage: pd.DataFrame, df_billing: pd.DataFrame, df_tickets: pd.DataFrame) -> pd.DataFrame:
    """Return single-row-per-customer feature table.
    Implement rolling aggregates, deltas, and simple NLP features.
    """
    # Example numeric aggregations
    usage_agg = (
        df_usage.groupby('customer_id')
        .agg(active_days_30d=('active_days_30d', 'sum'),
             sessions_30d=('sessions_30d', 'sum'))
        .reset_index()
    )

    billing_agg = (
        df_billing.groupby('customer_id')
        .agg(failed_payments=('payment_status', lambda s: (s=='failed').sum()),
             avg_amount=('amount', 'mean'))
        .reset_index()
    )

    tickets_agg = (
        df_tickets.groupby('customer_id')
        .agg(ticket_count=('ticket_id', 'count'),
             avg_resolution_time=('resolution_time', 'mean'))
        .reset_index()
    )

    df = df_customers.merge(usage_agg, on='customer_id', how='left')
    df = df.merge(billing_agg, on='customer_id', how='left')
    df = df.merge(tickets_agg, on='customer_id', how='left')

    # Fillna
    df = df.fillna(0)

    # Example text feature: ticket sentiments or TF-IDF (simple)
    if 'comment_text' in df_tickets.columns:
        sample = df_tickets.groupby('customer_id')['comment_text'].apply(lambda x: " ".join(x.astype(str))).reset_index()
        vect = TfidfVectorizer(max_features=50)
        X_text = vect.fit_transform(sample['comment_text'])
        text_cols = [f"tfidf_{i}" for i in range(X_text.shape[1])]
        df_text = pd.DataFrame(X_text.toarray(), columns=text_cols)
        df_text['customer_id'] = sample['customer_id'].values
        df = df.merge(df_text, on='customer_id', how='left')
        df = df.fillna(0)

    return df


if __name__ == '__main__':
    print('Features module: import functions in training pipeline')