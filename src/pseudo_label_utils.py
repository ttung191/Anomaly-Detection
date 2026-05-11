# Pseudo-labeling & Rule Mining utils
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

def pseudo_label_top_anomalies(df, score_col='anomaly_score', top_pct=0.01):
    """
    Gán nhãn 1 cho top pct anomaly_score, 0 cho phần còn lại.
    """
    threshold = np.percentile(df[score_col], 100 * (1 - top_pct))
    labels = (df[score_col] >= threshold).astype(int)
    return labels

def train_rule_mining_tree(df, label_col, feature_cols=None):
    """
    Huấn luyện LightGBM để tìm rules phân biệt anomaly.
    """
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in [label_col]]
    X = df[feature_cols]
    y = df[label_col]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LGBMClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=10, verbose=False)
    return model
