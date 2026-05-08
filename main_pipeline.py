import os
import pandas as pd
from src.data_processing import build_customer_features
from src.anomaly_model import AnomalyDetector

def main():
    # 1. Cấu hình đường dẫn
    RAW_DATA_DIR = 'data/raw/'
    PROCESSED_DATA_DIR = 'data/processed'
    MODEL_DIR = 'models'

    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    # 2. Xử lý dữ liệu
    print("=" * 60)
    print("GIAI ĐOẠN 1: DATA PROCESSING & FEATURE ENGINEERING")
    print("=" * 60)
    df_features = build_customer_features(RAW_DATA_DIR, handle_missing='median')
    
    # Lưu file processed
    processed_path = os.path.join(PROCESSED_DATA_DIR, 'customer_features_ml.csv')
    df_features.to_csv(processed_path, index=False)
    print(f"✓ Đã lưu dữ liệu sạch vào: {processed_path}")
    print(f"  Shape: {df_features.shape} (rows, cols)")
    print()

    # 3. Huấn luyện mô hình phát hiện bất thường
    print("=" * 60)
    print("GIAI ĐOẠN 2: ANOMALY DETECTION (ENSEMBLE MODELS)")
    print("=" * 60)
    
    # Tạo detector với ensemble mode
    detector = AnomalyDetector(contamination=0.05, ensemble=True)
    df_result = detector.train_and_evaluate(df_features, MODEL_DIR)
    print()

    # 4. Hiển thị kết quả
    print("=" * 60)
    print("KẾT QUẢ: TOP 10 KHÁCH HÀNG BẤT THƯỜNG NHẤT")
    print("=" * 60)
    anomalies = df_result[df_result['is_anomaly'] == -1].copy()
    anomalies = anomalies.sort_values('anomaly_score')
    
    display_cols = ['customer_id', 'anomaly_score', 'total_tx_amount', 'tx_count', 'avg_total_balance']
    print(anomalies[display_cols].head(10).to_string(index=False))
    print()
    
    # 5. Thống kê so sánh các mô hình
    print("=" * 60)
    print("THỐNG KÊ CHI TIẾT")
    print("=" * 60)
    print(f"Tổng khách hàng: {len(df_result)}")
    print(f"Anomalies (Ensemble): {len(anomalies)} ({len(anomalies)/len(df_result)*100:.2f}%)")
    print(f"Anomalies (IForest): {len(df_result[df_result['is_anomaly_iforest'] == -1])}")
    print(f"Anomalies (LOF): {len(df_result[df_result['is_anomaly_lof'] == -1])}")
    print(f"Anomalies (Elliptic): {len(df_result[df_result['is_anomaly_elliptic'] == -1])}")
    print()
    
    # Lưu kết quả chi tiết
    result_path = os.path.join(PROCESSED_DATA_DIR, 'anomaly_detection_results.csv')
    df_result.to_csv(result_path, index=False)
    print(f"✓ Đã lưu kết quả chi tiết vào: {result_path}")
    
    print("\n✅ Pipeline hoàn thành!")

if __name__ == "__main__":
    main()