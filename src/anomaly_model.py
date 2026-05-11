import joblib
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class AnomalyDetector:
        def pseudo_label_and_rule_mining(self, df, score_col='anomaly_score', top_pct=0.01):
                """
                Gán nhãn pseudo-label cho top anomaly và huấn luyện LightGBM để tìm rules.
                """
                from src.pseudo_label_utils import pseudo_label_top_anomalies, train_rule_mining_tree
                labels = pseudo_label_top_anomalies(df, score_col=score_col, top_pct=top_pct)
                feature_cols = [c for c in df.columns if c not in ['customer_id', score_col]]
                model = train_rule_mining_tree(df.assign(label=labels), label_col='label', feature_cols=feature_cols)
                return model, labels
        def compute_silhouette_score(self, df):
            """
            Tính Silhouette Score giữa anomaly và inlier trên tập features đã scale.
            """
            from src.metrics_xai_utils import compute_silhouette
            X_scaled, _ = self._preprocess_features(df, fit=False)
            labels = df['is_anomaly'] if 'is_anomaly' in df.columns else None
            if labels is None:
                raise ValueError('Thiếu nhãn is_anomaly để tính Silhouette Score')
            return compute_silhouette(X_scaled, labels.values)

        def explain_with_shap(self, df, model='iforest', nsamples=100):
            """
            Giải thích anomaly score bằng SHAP cho model đã huấn luyện.
            model: 'iforest', 'lof', 'ocsvm'
            """
            from src.metrics_xai_utils import explain_shap
            X_scaled, _ = self._preprocess_features(df, fit=False)
            if model == 'iforest':
                return explain_shap(self.iforest, X_scaled, nsamples=nsamples)
            elif model == 'ocsvm':
                return explain_shap(self.ocsvm, X_scaled, nsamples=nsamples)
            else:
                raise NotImplementedError('SHAP chỉ hỗ trợ Isolation Forest và OneClassSVM')
    
def __init__(self, contamination=0.05, random_state=42, ensemble=True):
        """
        Parameters:
        -----------
        contamination : float, default=0.05
            Tỉ lệ dự kiến anomalies trong dataset (0.0 - 1.0)
        random_state : int
            Seed cho reproducibility
        ensemble : bool, default=True
            Sử dụng ensemble model hay chỉ Isolation Forest
        """
        self.contamination = contamination
        self.random_state = random_state
        self.ensemble = ensemble
        
        # Danh sách các cột feature dùng để train
        self.feature_cols = [
            'AGE', 'INCOME', 
            'total_tx_amount', 'avg_tx_amount', 'median_tx_amount', 'std_tx_amount',
            'min_tx_amount', 'max_tx_amount', 'p75_tx_amount', 'tx_count',
            'avg_monthly_app_access', 'max_monthly_app_access', 'std_monthly_app_access',
            'avg_total_balance', 'avg_total_casa', 'max_active_products', 'std_total_balance',
            'tx_to_balance_ratio', 'casa_to_income_ratio', 'app_engagement'
        ]
        
        # Initialize models
        self.iforest = IsolationForest(
            n_estimators=200, 
            contamination=contamination, 
            random_state=random_state,
            n_jobs=-1
        )
        
        self.lof = LocalOutlierFactor(
            n_neighbors=20,
            contamination=contamination,
            novelty=True,  # Changed to True for prediction on new data
            n_jobs=-1
        )
        
        self.ocsvm = OneClassSVM(kernel='rbf', gamma='scale', nu=contamination)
        
        self.scaler = RobustScaler()  # Tốt hơn StandardScaler với outliers
        self.fitted = False
        
def _preprocess_features(self, df: pd.DataFrame, fit=True):
        """Chuẩn hóa dữ liệu"""
        X = df[self.feature_cols].copy()
        
        # Xử lý các cột có thể thiếu
        available_cols = [col for col in self.feature_cols if col in X.columns]
        X = X[available_cols]
        
        # Xử lý NaN và infinite values
        X = X.fillna(X.median())
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, available_cols

def train_and_evaluate(self, df: pd.DataFrame, model_dir: str) -> pd.DataFrame:
        """
        Huấn luyện mô hình anomaly detection
        
        Parameters:
        -----------
        df : pd.DataFrame
            Dataframe chứa features
        model_dir : str
            Thư mục để lưu models
            
        Returns:
        --------
        pd.DataFrame
            Dataframe kết quả với columns: anomaly_score, is_anomaly, anomaly_score_ensemble
        """
        print(">>> Chuẩn hóa dữ liệu (Scaling)...")
        X_scaled, used_cols = self._preprocess_features(df, fit=True)

        print(">>> Huấn luyện Isolation Forest...")
        self.iforest.fit(X_scaled)
        iforest_scores = self.iforest.decision_function(X_scaled)
        iforest_preds = self.iforest.predict(X_scaled)

        print(">>> Huấn luyện Local Outlier Factor...")
        self.lof.fit(X_scaled)
        lof_scores = self.lof.negative_outlier_factor_
        lof_preds = self.lof.predict(X_scaled)

        print(">>> Huấn luyện One-Class SVM...")
        self.ocsvm.fit(X_scaled)
        ocsvm_scores = self.ocsvm.decision_function(X_scaled)
        ocsvm_preds = self.ocsvm.predict(X_scaled)

        # Kết hợp kết quả (Ensemble Voting)
        # Soft voting: chuẩn hóa anomaly_score và tính trung bình có trọng số
        iforest_scores_norm = (iforest_scores - iforest_scores.mean()) / (iforest_scores.std() + 1e-8)
        lof_scores_norm = (lof_scores - lof_scores.mean()) / (lof_scores.std() + 1e-8)
        ocsvm_scores_norm = (ocsvm_scores - ocsvm_scores.mean()) / (ocsvm_scores.std() + 1e-8)
        # Trọng số có thể điều chỉnh, mặc định đều
        ensemble_scores = (iforest_scores_norm + lof_scores_norm + ocsvm_scores_norm) / 3
        # Quyết định anomaly dựa trên ngưỡng động (dynamic contamination)
        threshold = np.percentile(ensemble_scores, 100 * self.contamination)
        ensemble_preds = np.where(ensemble_scores <= threshold, -1, 1)

        # Gắn kết quả vào DataFrame
        df_result = df.copy()
        df_result['anomaly_score_iforest'] = iforest_scores
        df_result['anomaly_score_lof'] = lof_scores
        df_result['anomaly_score_ocsvm'] = ocsvm_scores
        df_result['anomaly_score'] = ensemble_scores  # Score chính
        
        df_result['is_anomaly_iforest'] = iforest_preds
        df_result['is_anomaly_lof'] = lof_preds
        df_result['is_anomaly_ocsvm'] = ocsvm_preds
        df_result['is_anomaly'] = ensemble_preds  # Kết quả chính

        # In thống kê
        anomalies_count = len(df_result[df_result['is_anomaly'] == -1])
        anomalies_pct = (anomalies_count / len(df_result)) * 100
        print(f">>> Huấn luyện xong. Phát hiện {anomalies_count} hành vi dị biệt ({anomalies_pct:.2f}%)")
        print(f"    - IForest: {len(df_result[df_result['is_anomaly_iforest'] == -1])}")
        print(f"    - LOF: {len(df_result[df_result['is_anomaly_lof'] == -1])}")
        print(f"    - OneClassSVM: {len(df_result[df_result['is_anomaly_ocsvm'] == -1])}")
        print(f"    - Ensemble: {anomalies_count} (soft voting)")

        # Lưu models
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(self.iforest, os.path.join(model_dir, 'isolation_forest.pkl'))
        joblib.dump(self.lof, os.path.join(model_dir, 'lof.pkl'))
        joblib.dump(self.ocsvm, os.path.join(model_dir, 'oneclass_svm.pkl'))
        joblib.dump(self.scaler, os.path.join(model_dir, 'robust_scaler.pkl'))
        joblib.dump(used_cols, os.path.join(model_dir, 'feature_cols.pkl'))
        
        print(f">>> Đã lưu models vào: {model_dir}")
        self.fitted = True
        
        return df_result

def predict_new_data(self, df_new: pd.DataFrame, model_dir: str) -> pd.DataFrame:
        """
        Dự đoán trên dữ liệu mới (Inference)
        
        Parameters:
        -----------
        df_new : pd.DataFrame
            Dataframe chứa features mới
        model_dir : str
            Thư mục chứa các models đã train
            
        Returns:
        --------
        pd.DataFrame
            Dataframe kết quả
        """
        print(">>> Đang load models đã lưu...")
        iforest = joblib.load(os.path.join(model_dir, 'isolation_forest.pkl'))
        lof = joblib.load(os.path.join(model_dir, 'lof.pkl'))
        elliptic = joblib.load(os.path.join(model_dir, 'elliptic_envelope.pkl'))
        scaler = joblib.load(os.path.join(model_dir, 'robust_scaler.pkl'))
        feature_cols = joblib.load(os.path.join(model_dir, 'feature_cols.pkl'))

        print(">>> Chuẩn hóa dữ liệu mới...")
        X_new = df_new[feature_cols].copy()
        X_new = X_new.fillna(X_new.median())
        X_new = X_new.replace([np.inf, -np.inf], np.nan)
        X_new = X_new.fillna(X_new.median())
        X_new_scaled = scaler.transform(X_new)

        print(">>> Chạy dự đoán...")
        iforest_scores = iforest.decision_function(X_new_scaled)
        lof_scores = lof.decision_function(X_new_scaled)  # Use decision_function for novelty=True
        
        iforest_preds = iforest.predict(X_new_scaled)
        lof_preds = lof.predict(X_new_scaled)
        ocsvm_scores = ocsvm.decision_function(X_new_scaled)
        ocsvm_preds = ocsvm.predict(X_new_scaled)

        voting_matrix = np.column_stack([iforest_preds, lof_preds, elliptic_preds])
        voting_matrix_binary = (voting_matrix == -1).astype(int)
        ensemble_votes = voting_matrix_binary.sum(axis=1)
        ensemble_preds = np.where(ensemble_votes >= 2, -1, 1)

        df_result = df_new.copy()
        df_result['anomaly_score_iforest'] = iforest_scores
        df_result['anomaly_score_lof'] = lof_scores
        df_result['anomaly_score_ocsvm'] = ocsvm_scores
        
        iforest_scores_norm = (iforest_scores - iforest_scores.mean()) / (iforest_scores.std() + 1e-8)
        lof_scores_norm = (lof_scores - lof_scores.mean()) / (lof_scores.std() + 1e-8)
        ocsvm_scores_norm = (ocsvm_scores - ocsvm_scores.mean()) / (ocsvm_scores.std() + 1e-8)
        ensemble_scores = (iforest_scores_norm + lof_scores_norm + elliptic_scores_norm) / 3
        
        df_result['anomaly_score'] = ensemble_scores
        df_result['is_anomaly_iforest'] = iforest_preds
        df_result['is_anomaly_lof'] = lof_preds
        df_result['is_anomaly_ocsvm'] = ocsvm_preds
        df_result['is_anomaly'] = ensemble_preds

        return df_result