# Metrics & XAI utils
import numpy as np
from sklearn.metrics import silhouette_score
import shap

def compute_silhouette(X, labels):
    """
    Tính Silhouette Score giữa anomaly và inlier.
    labels: -1 (anomaly), 1 (inlier)
    """
    # Chỉ tính nếu có cả 2 nhóm
    if len(np.unique(labels)) < 2:
        return np.nan
    return silhouette_score(X, labels)

def explain_shap(model, X, feature_names=None, nsamples=100):
    """
    Trả về giá trị SHAP cho X (tabular model, tree hoặc sklearn)
    """
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X[:nsamples])
    return shap_values
