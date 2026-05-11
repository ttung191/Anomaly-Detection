import numpy as np
import pandas as pd

def compute_night_tx_count(df_trans, night_hours=(0, 5)):
    """
    Đếm số lượng giao dịch trong khung giờ bất thường (ví dụ: 0h-5h) cho từng khách hàng.
    """
    df_trans['hour'] = pd.to_datetime(df_trans['transaction_time']).dt.hour
    mask = (df_trans['hour'] >= night_hours[0]) & (df_trans['hour'] <= night_hours[1])
    return df_trans[mask].groupby('customer_id').size()

def compute_avg_time_between_tx(df_trans):
    """
    Tính thời gian trung bình giữa 2 giao dịch liên tiếp cho từng khách hàng (tính bằng phút).
    """
    df_trans['transaction_time'] = pd.to_datetime(df_trans['transaction_time'])
    def avg_time(group):
        times = group.sort_values().values
        if len(times) < 2:
            return np.nan
        diffs = np.diff(times) / np.timedelta64(1, 'm')
        return np.mean(diffs)
    return df_trans.groupby('customer_id')['transaction_time'].apply(avg_time)

def compute_personal_zscore(df_trans, window_days=90):
    """
    Tính Z-score của mỗi giao dịch so với lịch sử 90 ngày của chính khách hàng đó.
    Trả về DataFrame với các cột: customer_id, transaction_id, zscore_amount
    """
    df_trans['transaction_time'] = pd.to_datetime(df_trans['transaction_time'])
    df_trans = df_trans.sort_values(['customer_id', 'transaction_time'])
    zscore_list = []
    for cust, group in df_trans.groupby('customer_id'):
        amounts = group['amount'].values
        times = group['transaction_time'].values
        for i in range(len(group)):
            start_time = times[i] - np.timedelta64(window_days, 'D')
            mask = (times < times[i]) & (times >= start_time)
            hist = amounts[mask]
            if len(hist) > 1:
                mean = np.mean(hist)
                std = np.std(hist)
                z = (amounts[i] - mean) / (std + 1e-8)
            else:
                z = 0
            zscore_list.append({'customer_id': cust, 'transaction_id': group.iloc[i]['transaction_id'], 'zscore_amount': z})
    return pd.DataFrame(zscore_list)
