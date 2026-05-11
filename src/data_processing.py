import pandas as pd
import numpy as np
import os
from datetime import datetime

def clean_currency(x):
    """Hàm loại bỏ dấu phẩy trong chuỗi tiền tệ và chuyển về float"""
    if isinstance(x, str):
        return float(x.replace(',', ''))
    return x

def build_customer_features(raw_data_dir: str, handle_missing='forward_fill') -> pd.DataFrame:
    """
    Đọc dữ liệu thô, làm sạch và gộp thành bảng Customer 360 Features
    
    Parameters:
    -----------
    raw_data_dir : str
        Đường dẫn đến thư mục chứa dữ liệu thô
    handle_missing : str
        Cách xử lý missing values: 'forward_fill', 'median', 'zero'
    
    Returns:
    --------
    pd.DataFrame
        Dataframe chứa features cho ML model
    """
    print(">>> Đang đọc dữ liệu thô...")
    df_cust = pd.read_csv(os.path.join(raw_data_dir, 'Dim_Customer.csv'))
    df_trans = pd.read_csv(os.path.join(raw_data_dir, 'FACT_TRANSACTION.csv'))
    df_app = pd.read_csv(os.path.join(raw_data_dir, 'FACT_APP_USAGE_v3.csv'))
    df_snap = pd.read_csv(os.path.join(raw_data_dir, 'FACT_CUSTOMER_SNAPSHOT.csv'))

    # Import các hàm đặc trưng nâng cao
    from src.benford_utils import benford_deviation
    from src.temporal_utils import compute_night_tx_count, compute_avg_time_between_tx, compute_personal_zscore

    print(">>> Đang làm sạch dữ liệu tiền tệ...")
    for col in ['amount', 'balance_after']:
        if col in df_trans.columns:
            df_trans[col] = df_trans[col].apply(clean_currency)
    
    for col in ['total_balance', 'total_casa']:
        if col in df_snap.columns:
            df_snap[col] = df_snap[col].apply(clean_currency)

    # Chuẩn hóa tên cột ID
    df_cust = df_cust.rename(columns={'D_CST_SK': 'customer_id'})

    print(">>> Đang tổng hợp đặc trưng hành vi (Feature Engineering)...")
    
    # 1. Giao dịch - Thêm percentile features
    trans_features = df_trans.groupby('customer_id').agg(
        total_tx_amount=('amount', 'sum'),
        avg_tx_amount=('amount', 'mean'),
        median_tx_amount=('amount', 'median'),
        std_tx_amount=('amount', 'std'),
        min_tx_amount=('amount', 'min'),
        max_tx_amount=('amount', 'max'),
        tx_count=('transaction_id', 'count')
    ).reset_index()
    
    # Tính percentile 75
    trans_features['p75_tx_amount'] = df_trans.groupby('customer_id')['amount'].apply(
        lambda x: x.quantile(0.75)
    ).reset_index(drop=True)

    # Đặc trưng Benford: Độ lệch chuẩn phân phối chữ số đầu tiên
    benford_dev = df_trans.groupby('customer_id')['amount'].apply(benford_deviation)
    trans_features = trans_features.merge(benford_dev.rename('benford_deviation'), left_on='customer_id', right_index=True, how='left')

    # Đặc trưng vận tốc: Số giao dịch ban đêm và thời gian giữa 2 giao dịch
    night_tx_count = compute_night_tx_count(df_trans)
    trans_features = trans_features.merge(night_tx_count.rename('night_tx_count'), left_on='customer_id', right_index=True, how='left')

    avg_time_between_tx = compute_avg_time_between_tx(df_trans)
    trans_features = trans_features.merge(avg_time_between_tx.rename('avg_time_between_tx'), left_on='customer_id', right_index=True, how='left')

    # Đặc trưng Z-score cá nhân: Trung bình Z-score 90 ngày gần nhất
    zscore_df = compute_personal_zscore(df_trans, window_days=90)
    mean_zscore = zscore_df.groupby('customer_id')['zscore_amount'].mean()
    trans_features = trans_features.merge(mean_zscore.rename('mean_zscore_90d'), left_on='customer_id', right_index=True, how='left')

    # 2. App usage - Thêm stats
    app_features = df_app.groupby('customer_id').agg(
        avg_monthly_app_access=('num_app_access', 'mean'),
        max_monthly_app_access=('num_app_access', 'max'),
        min_monthly_app_access=('num_app_access', 'min'),
        std_monthly_app_access=('num_app_access', 'std')
    ).reset_index()

    # 3. Snapshot - Thêm stats
    snap_features = df_snap.groupby('customer_id').agg(
        avg_total_balance=('total_balance', 'mean'),
        avg_total_casa=('total_casa', 'mean'),
        max_active_products=('num_active_products', 'max'),
        std_total_balance=('total_balance', 'std')
    ).reset_index()

    print(">>> Đang tính toán ratios và engagement metrics...")
    df_features = df_cust[['customer_id', 'AGE', 'INCOME']].copy()
    df_features = df_features.merge(trans_features, on='customer_id', how='left')
    df_features = df_features.merge(app_features, on='customer_id', how='left')
    df_features = df_features.merge(snap_features, on='customer_id', how='left')

    # Thêm derived features
    df_features['tx_to_balance_ratio'] = df_features['total_tx_amount'] / (df_features['avg_total_balance'] + 1)
    df_features['casa_to_income_ratio'] = df_features['avg_total_casa'] / (df_features['INCOME'] + 1)
    df_features['app_engagement'] = df_features['avg_monthly_app_access'] / (df_features['tx_count'] + 1)

    # Xử lý missing values - Phương pháp thông minh
    print(f">>> Xử lý Missing Values (phương pháp: {handle_missing})...")
    missing_before = df_features.isnull().sum().sum()
    
    if handle_missing == 'forward_fill':
        # Thay NaN bằng median của cột (hợp lý hơn 0)
        df_features = df_features.fillna(df_features.median())
    elif handle_missing == 'median':
        df_features = df_features.fillna(df_features.median())
    elif handle_missing == 'zero':
        df_features = df_features.fillna(0)
    
    missing_after = df_features.isnull().sum().sum()
    print(f"    Missing values: {missing_before} → {missing_after}")
    
    # Xử lý infinite values
    df_features = df_features.replace([np.inf, -np.inf], np.nan)
    df_features = df_features.fillna(df_features.median())
    
    print(f">>> Hoàn thành! Kích thước dữ liệu: {df_features.shape}")
    print(f">>> Số cột features: {len(df_features.columns) - 1} (excluding customer_id)")
    
    return df_features