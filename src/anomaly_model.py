import joblib
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
import warnings

# Bỏ qua các cảnh báo không quan trọng của sklearn
warnings.filterwarnings('ignore')

class AnomalyDetector:
    """
    Bộ phát hiện bất thường sử dụng Ensemble của nhiều mô hình.
    Đã được tối ưu để tự động nhận diện Features và xử lý Outliers mạnh.
    """
    
    def __init__(self, feature_cols=None, contamination=0.05, random_state=42, ensemble=True):
        """
        Parameters:
        -----------
        feature_cols: list
            Danh sách các cột đưa vào train. Nếu để None, mô hình sẽ tự detect.
        contamination : float, default=0.05
            Tỉ lệ dự kiến anomalies trong dataset (0.0 - 1.0)
        """
        self.contamination = contamination
        self.random_state = random_state
        self.ensemble = ensemble
        
        # Nếu không truyền vào list tính năng, mô hình sẽ mặc định là list trống để tự tìm
        self.feature_cols = feature_cols if feature_cols is not None else []
        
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
            novelty=True,
            n_jobs=-1
        )
        
        self.elliptic = EllipticEnvelope(
            contamination=contamination,
            random_state=random_state
        )
        
        self.scaler = RobustScaler() 
        self.fitted = False
        
    def _preprocess_features(self, df: pd.DataFrame, fit=True):
        """Chuẩn hóa dữ liệu và ép kiểu an toàn"""
        X = df[self.feature_cols].copy()
        
        available_cols = [col for col in self.feature_cols if col in X.columns]
        X = X[available_cols]
        
        # FIX: Ép kiểu toàn bộ về Numeric, ép chuỗi lỗi thành NaN (rất quan trọng cho các cột Ratio)
        X = X.apply(pd.to_numeric, errors='coerce')
        
        # FIX: Xử lý giá trị Infinity và NaN
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, available_cols

    def train_and_evaluate(self, df: pd.DataFrame, model_dir: str) -> pd.DataFrame:
        """Huấn luyện mô hình anomaly detection"""
        
        # Tự động chọn các cột là số, loại trừ ID và Category
        if not self.feature_cols:
            drop_cols = ['CUSTOMER_ID', 'SNAPSHOT_DATE_KEY', 'CITY', 'SEGMENT_TIER', 'PRIORITY_TIER', 'MAX_DEBT_GROUP']
            self.feature_cols = [col for col in df.columns if col not in drop_cols and pd.api.types.is_numeric_dtype(df[col])]
            print(f">>> Tự động nhận diện {len(self.feature_cols)} features dạng số.")

        print(">>> Chuẩn hóa dữ liệu (Scaling)...")
        X_scaled, used_cols = self._preprocess_features(df, fit=True)

        print(">>> Huấn luyện Isolation Forest...")
        self.iforest.fit(X_scaled)
        iforest_scores = self.iforest.decision_function(X_scaled)
        iforest_preds = self.iforest.predict(X_scaled)

        print(">>> Huấn luyện Local Outlier Factor...")
        self.lof.fit(X_scaled)
        lof_scores = self.lof.negative_outlier_factor_
        # FIX LOF logic: Tính trực tiếp trên score thay vì dùng hàm predict() để tránh lỗi novelty=True
        lof_preds = np.where(lof_scores < self.lof.offset_, -1, 1)

        print(">>> Huấn luyện Elliptic Envelope...")
        self.elliptic.fit(X_scaled)
        elliptic_scores = self.elliptic.decision_function(X_scaled)
        elliptic_preds = self.elliptic.predict(X_scaled)

        # Kết hợp kết quả (Ensemble Voting)
        voting_matrix = np.column_stack([iforest_preds, lof_preds, elliptic_preds])
        voting_matrix_binary = (voting_matrix == -1).astype(int)
        ensemble_votes = voting_matrix_binary.sum(axis=1)
        ensemble_preds = np.where(ensemble_votes >= 2, -1, 1)

        # Normalize scores về [-1, 1]
        iforest_scores_norm = (iforest_scores - iforest_scores.mean()) / (iforest_scores.std() + 1e-8)
        lof_scores_norm = (lof_scores - lof_scores.mean()) / (lof_scores.std() + 1e-8)
        elliptic_scores_norm = (elliptic_scores - elliptic_scores.mean()) / (elliptic_scores.std() + 1e-8)
        
        # Ensemble score = average
        ensemble_scores = (iforest_scores_norm + lof_scores_norm + elliptic_scores_norm) / 3

        # Gắn kết quả vào DataFrame
        df_result = df.copy()
        df_result['anomaly_score_iforest'] = iforest_scores
        df_result['anomaly_score_lof'] = lof_scores
        df_result['anomaly_score_elliptic'] = elliptic_scores
        df_result['anomaly_score'] = ensemble_scores 
        
        df_result['is_anomaly_iforest'] = iforest_preds
        df_result['is_anomaly_lof'] = lof_preds
        df_result['is_anomaly_elliptic'] = elliptic_preds
        df_result['is_anomaly'] = ensemble_preds

        # In thống kê
        anomalies_count = len(df_result[df_result['is_anomaly'] == -1])
        anomalies_pct = (anomalies_count / len(df_result)) * 100 if len(df_result) > 0 else 0
        print(f">>> Huấn luyện xong. Phát hiện {anomalies_count} hành vi dị biệt ({anomalies_pct:.2f}%)")

        # Lưu models
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(self.iforest, os.path.join(model_dir, 'isolation_forest.pkl'))
        joblib.dump(self.lof, os.path.join(model_dir, 'lof.pkl'))
        joblib.dump(self.elliptic, os.path.join(model_dir, 'elliptic_envelope.pkl'))
        joblib.dump(self.scaler, os.path.join(model_dir, 'robust_scaler.pkl'))
        joblib.dump(used_cols, os.path.join(model_dir, 'feature_cols.pkl'))
        
        print(f">>> Đã lưu models vào: {model_dir}")
        self.fitted = True
        
        return df_result

    def predict_new_data(self, df_new: pd.DataFrame, model_dir: str) -> pd.DataFrame:
        """Dự đoán trên dữ liệu mới (Inference)"""
        print(">>> Đang load models đã lưu...")
        iforest = joblib.load(os.path.join(model_dir, 'isolation_forest.pkl'))
        lof = joblib.load(os.path.join(model_dir, 'lof.pkl'))
        elliptic = joblib.load(os.path.join(model_dir, 'elliptic_envelope.pkl'))
        scaler = joblib.load(os.path.join(model_dir, 'robust_scaler.pkl'))
        feature_cols = joblib.load(os.path.join(model_dir, 'feature_cols.pkl'))

        print(">>> Chuẩn hóa dữ liệu mới...")
        X_new = df_new[feature_cols].copy()
        
        # Ép kiểu an toàn trên dữ liệu mới
        X_new = X_new.apply(pd.to_numeric, errors='coerce')
        X_new = X_new.replace([np.inf, -np.inf], np.nan)
        X_new = X_new.fillna(X_new.median())
        X_new_scaled = scaler.transform(X_new)

        print(">>> Chạy dự đoán...")
        iforest_scores = iforest.decision_function(X_new_scaled)
        lof_scores = lof.decision_function(X_new_scaled)  
        elliptic_scores = elliptic.decision_function(X_new_scaled)
        
        iforest_preds = iforest.predict(X_new_scaled)
        lof_preds = lof.predict(X_new_scaled)
        elliptic_preds = elliptic.predict(X_new_scaled)

        voting_matrix = np.column_stack([iforest_preds, lof_preds, elliptic_preds])
        voting_matrix_binary = (voting_matrix == -1).astype(int)
        ensemble_votes = voting_matrix_binary.sum(axis=1)
        ensemble_preds = np.where(ensemble_votes >= 2, -1, 1)

        df_result = df_new.copy()
        df_result['anomaly_score_iforest'] = iforest_scores
        df_result['anomaly_score_lof'] = lof_scores
        df_result['anomaly_score_elliptic'] = elliptic_scores
        
        iforest_scores_norm = (iforest_scores - iforest_scores.mean()) / (iforest_scores.std() + 1e-8)
        lof_scores_norm = (lof_scores - lof_scores.mean()) / (lof_scores.std() + 1e-8)
        elliptic_scores_norm = (elliptic_scores - elliptic_scores.mean()) / (elliptic_scores.std() + 1e-8)
        ensemble_scores = (iforest_scores_norm + lof_scores_norm + elliptic_scores_norm) / 3
        
        df_result['anomaly_score'] = ensemble_scores
        df_result['is_anomaly_iforest'] = iforest_preds
        df_result['is_anomaly_lof'] = lof_preds
        df_result['is_anomaly_elliptic'] = elliptic_preds
        df_result['is_anomaly'] = ensemble_preds

        return df_result