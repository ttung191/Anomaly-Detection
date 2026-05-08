# 📊 ANOMALY DETECTION PROJECT - COMPREHENSIVE GUIDE

## I. TỔNG QUAN DỰ ÁN

### Mục tiêu
Phát hiện các khách hàng có hành vi bất thường trong hệ thống banking sử dụng Ensemble của các ML models.

### Kiến trúc Hiện tại
```
main_pipeline.py (Orchestration)
├── data_processing.py (Data ETL & Feature Engineering)
└── anomaly_model.py (ML Models)
    ├── Isolation Forest
    ├── Local Outlier Factor (LOF)
    ├── Elliptic Envelope
    └── Ensemble Voting
```

---

## II. NHỮNG CẢI THIỆN ĐÃ THỰC HIỆN

### 1. **Data Processing** (data_processing.py)

#### Vấn đề cũ:
- ❌ Xử lý missing values bằng 0 (sai logic)
- ❌ Chỉ 3 metrics cho giao dịch (sum, mean, count)
- ❌ Không có statistical features (std, percentiles)

#### Cải thiện:
- ✅ Missing values được xử lý bằng **median** (hợp lý hơn)
- ✅ Thêm **statistical features**:
  - `median_tx_amount` - giao dịch trung vị
  - `std_tx_amount` - độ biến động giao dịch
  - `min/max_tx_amount` - cực trị giao dịch
  - `p75_tx_amount` - phân vị 75%
- ✅ **Derived features** mới:
  - `tx_to_balance_ratio` - tỉ lệ giao dịch/tài sản
  - `casa_to_income_ratio` - tỉ lệ CASA/thu nhập
  - `app_engagement` - độ tương tác app
- ✅ Xử lý **infinite values** (chia cho 0)
- ✅ Flexible missing value handling (`forward_fill`, `median`, `zero`)

#### Code Example:
```python
df_features = build_customer_features(
    'data/raw/',
    handle_missing='median'  # Thay vì 0
)
```

---

### 2. **Anomaly Models** (anomaly_model.py)

#### Vấn đề cũ:
- ❌ Chỉ dùng Isolation Forest duy nhất
- ❌ Không có evaluation metrics
- ❌ Contamination cố định (khó tune)
- ❌ StandardScaler không tốt với outliers

#### Cải thiện:
- ✅ **Ensemble Model** (3 mô hình):
  1. **Isolation Forest** - high-dimensional anomalies
  2. **Local Outlier Factor (LOF)** - local density anomalies
  3. **Elliptic Envelope** - global anomalies

- ✅ **Voting Mechanism**: Anomaly khi >= 2/3 mô hình đồng ý
- ✅ **RobustScaler** thay StandardScaler (tốt hơn với outliers)
- ✅ **Score Normalization** & Averaging
- ✅ **Confidence Score** (agreement_score 0-3)
- ✅ **Parallel processing** với `n_jobs=-1`

#### Ưu điểm Ensemble:
- Giảm false positives
- Tăng tin cậy quyết định
- Dễ giải thích (voting mechanism)
- Cung cấp mức độ tin cậy

---

### 3. **Main Pipeline** (main_pipeline.py)

#### Cải thiện:
- ✅ Output chi tiết hơn
- ✅ Thống kê so sánh các mô hình
- ✅ Lưu kết quả chi tiết vào CSV
- ✅ Formatting output đẹp hơn

---

## III. PHƯƠNG PHÁP ML - PHÂN TÍCH CHI TIẾT

### 1. Isolation Forest ⭐⭐⭐⭐

**Nguyên lý:**
- Tìm anomalies bằng cách "isolate" chúng (cần ít splits hơn)
- Dựa trên xác suất tách điểm từ phần còn lại

**Ưu điểm:**
- ✅ Nhanh, scalable lớn
- ✅ Không cần fit distribution
- ✅ Tốt cho high-dimensional data
- ✅ Ít hyperparameter

**Nhược điểm:**
- ❌ Yếu với local density anomalies
- ❌ Có thể phát hiện nhiều false positives

**Khi nào dùng:**
- Early warning systems (recall cao)
- Screening ban đầu
- Real-time detection

---

### 2. Local Outlier Factor (LOF) ⭐⭐⭐⭐⭐

**Nguyên lý:**
- So sánh mật độ của 1 điểm với mật độ của hàng xóm
- Điểm có mật độ thấp = outlier trong local region

**Ưu điểm:**
- ✅ Tốt cho **local density anomalies** (chính xác nhất cho customer behavior)
- ✅ Nhạy cảm với local patterns
- ✅ Không cần giả định distribution
- ✅ Phù hợp với dữ liệu clustering

**Nhược điểm:**
- ❌ Phức tạp hơn, cần tune `n_neighbors`
- ❌ O(n²) complexity, chậm với data lớn
- ❌ Cần storage neighbors

**Khi nào dùng:**
- Detecting behavioral anomalies
- Fraud detection (tốt nhất)
- Community-based detection

---

### 3. Elliptic Envelope ⭐⭐⭐

**Nguyên lý:**
- Fit robust covariance matrix (MCD - Minimum Covariance Determinant)
- Điểm ngoài ellipsoid = outlier

**Ưu điểm:**
- ✅ Đơn giản, nhanh
- ✅ Tốt nếu data có Gaussian distribution
- ✅ Dễ interpret (ellipsoid boundary)

**Nhược điểm:**
- ❌ Giả định Gaussian (có thể không đúng)
- ❌ Yếu với categorical data
- ❌ Độ lệch cao nếu nhiều outliers trong training

**Khi nào dùng:**
- Nếu data có distribution rõ ràng
- Benchmark baseline
- Nhanh cần thử nghiệm

---

### 4. Ensemble (Recommended) ⭐⭐⭐⭐⭐

**Nguyên lý:**
- Kết hợp kết quả từ 3 mô hình (voting >= 2/3)
- Giảm bias từ mỗi mô hình riêng lẻ

**Công thức:**
```
anomaly_vote = (iforest == -1) + (lof == -1) + (elliptic == -1)
is_anomaly = -1 if anomaly_vote >= 2 else 1
```

**Ưu điểm:**
- ✅ **Precision cao** (giảm false positives)
- ✅ Cân bằng giữa recall & precision
- ✅ Phù hợp production banking
- ✅ Confidence score (trust level)
- ✅ Dễ explain (voting mechanism)

**Nhược điểm:**
- ❌ Recall thấp hơn (có thể bỏ sót anomalies)
- ❌ Chậm hơn (3 mô hình cùng lúc)
- ❌ Cần tune 3 mô hình

**Khuyến nghị:**
- **Production environment**: Dùng Ensemble
- **Early warning**: Dùng IForest (recall cao)
- **Fraud investigation**: Dùng LOF (local patterns)

---

## IV. FEATURE ENGINEERING

### Features Hiện tại (19 cột)

#### A. Demographics
- `AGE` - Tuổi khách hàng
- `INCOME` - Thu nhập

#### B. Transaction Features
- `total_tx_amount` - Tổng giao dịch
- `avg_tx_amount` - Giao dịch trung bình
- `median_tx_amount` - Trung vị giao dịch
- `std_tx_amount` - Độ lệch chuẩn giao dịch
- `min_tx_amount`, `max_tx_amount` - Cực trị
- `p75_tx_amount` - Phân vị 75%
- `tx_count` - Số lần giao dịch

#### C. App Usage
- `avg_monthly_app_access` - Trung bình access/tháng
- `max_monthly_app_access` - Max access
- `std_monthly_app_access` - Độ lệch access

#### D. Balance/Assets
- `avg_total_balance` - Số dư trung bình
- `avg_total_casa` - CASA trung bình
- `std_total_balance` - Độ lệch số dư
- `max_active_products` - Max sản phẩm aktif

#### E. Derived (Tỉ lệ)
- `tx_to_balance_ratio` = total_tx_amount / avg_total_balance
- `casa_to_income_ratio` = avg_total_casa / INCOME
- `app_engagement` = avg_monthly_app_access / tx_count

### Gợi ý thêm Features (Advanced):

```python
# Time-series features (nếu có timestamp)
- days_since_last_transaction
- tx_frequency_trend (increasing/decreasing)
- seasonal_pattern

# Risk features
- transaction_velocity (tx/day)
- amount_volatility (std/mean)
- new_beneficiary_ratio

# Behavioral features
- device_diversity (số device used)
- geographic_spread (số địa điểm)
- account_age
```

---

## V. CÁCH CHẠY PIPELINE

### 1. Setup Environment
```bash
# Tạo virtual environment
python -m venv .venv

# Activate
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

# Cài packages
pip install -r requirements.txt
```

### 2. Chạy Main Pipeline
```bash
python main_pipeline.py
```

**Output:**
- `data/processed/customer_features_ml.csv` - Features
- `data/processed/anomaly_detection_results.csv` - Kết quả đầy đủ
- `models/isolation_forest.pkl` - Trained models
- `models/lof.pkl`
- `models/elliptic_envelope.pkl`
- `models/robust_scaler.pkl`

### 3. Chạy Model Comparison Notebook
```bash
jupyter notebook notebooks/04_model_comparison.ipynb
```

**Kết quả:**
- So sánh 3 mô hình
- Phân tích Agreement score
- Visualizations
- Khuyến nghị mô hình tốt nhất

---

## VI. EVALUATION METRICS

### Không có labeled data (Unsupervised)

#### Silhouette Score
- Đo mức độ cohesion/separation của clusters
- Range: [-1, 1], cao hơn tốt hơn

#### Davies-Bouldin Index
- Đo chất lượng clustering
- Thấp hơn tốt hơn

#### Calinski-Harabasz Index
- Ratio của between-cluster variance
- Cao hơn tốt hơn

### Nếu có labeled data (Semi-supervised)

```python
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Precision: TP / (TP + FP) - Bao nhiêu anomalies detect là đúng
# Recall: TP / (TP + FN) - Phát hiện được bao nhiêu anomalies thực sự
# F1: Trung bình hòa điều hòa
# ROC-AUC: Area under curve
```

---

## VII. HYPERPARAMETER TUNING

### Isolation Forest
```python
IsolationForest(
    n_estimators=200,      # Số trees (100-300)
    contamination=0.05,    # Tỉ lệ anomalies (0.01-0.1)
    random_state=42,       # Seed
    n_jobs=-1              # Parallel
)
```

### Local Outlier Factor
```python
LocalOutlierFactor(
    n_neighbors=20,        # Số hàng xóm (5-50)
    contamination=0.05,    # Tỉ lệ anomalies
    n_jobs=-1
)
```

### Elliptic Envelope
```python
EllipticEnvelope(
    contamination=0.05,    # Tỉ lệ anomalies
    robust=True,           # Robust MCD estimation
    support_fraction=None  # Auto
)
```

### Tuning Strategy
```python
# Grid Search
param_grid = {
    'n_neighbors': [5, 10, 20, 30],
    'contamination': [0.01, 0.05, 0.1]
}

best_model = GridSearchCV(
    LOF(),
    param_grid,
    cv=5,
    scoring='silhouette'
)
```

---

## VIII. PRODUCTION DEPLOYMENT

### 1. Model Inference
```python
from src.anomaly_model import AnomalyDetector

detector = AnomalyDetector()
df_new = pd.read_csv('new_data.csv')
results = detector.predict_new_data(df_new, 'models')
```

### 2. Real-time Detection
```python
# Bước 1: Load models
detector = AnomalyDetector()
detector.fitted = True
detector.iforest = joblib.load('models/isolation_forest.pkl')
# ... load other models

# Bước 2: Thêm batch processing
def detect_batch(df_batch):
    return detector.predict_new_data(df_batch, 'models')

# Bước 3: API wrapper
from flask import Flask, request
app = Flask(__name__)

@app.route('/detect', methods=['POST'])
def detect():
    df = pd.DataFrame(request.json)
    result = detect_batch(df)
    return result.to_json()
```

### 3. Monitoring
```python
# Track model drift
- Monitor anomaly rate over time
- Check if distribution changes
- Re-train periodically (monthly/quarterly)

# A/B Testing
- Compare Ensemble vs Single model
- Monitor precision/recall in production
```

---

## IX. TÓMLÀM KHUYẾN NGHỊ

| Yêu cầu | Mô hình | Lý do |
|---------|--------|------|
| **Production** | Ensemble | Conservative, high precision, easy to explain |
| **Early Warning** | Isolation Forest | High recall, fast, wide net |
| **Fraud Investigation** | LOF | Local patterns, behavioral |
| **Benchmarking** | Elliptic Envelope | Simple, baseline |
| **Research** | Ensemble + Autoencoder | Best of both, complex patterns |

---

## X. TROUBLESHOOTING

### Problem: Quá nhiều anomalies phát hiện
**Solution:**
- Giảm contamination (0.05 → 0.03)
- Sử dụng Ensemble thay IForest (vote >= 2)
- Tăng n_neighbors trong LOF

### Problem: Quá ít anomalies phát hiện
**Solution:**
- Tăng contamination (0.05 → 0.1)
- Sử dụng IForest đơn lẻ (recall cao)
- Giảm n_neighbors trong LOF

### Problem: Model training chậm
**Solution:**
- Giảm n_estimators (200 → 100)
- Sử dụng sampling (subset dataset)
- Parallel processing (`n_jobs=-1`)

### Problem: Quên feature scaling
**Solution:**
- ✅ Đã tích hợp RobustScaler trong code
- Luôn scale trước train/predict

---

## XI. REFERENCES

### Scikit-learn Docs
- [Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)
- [Local Outlier Factor](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html)
- [Elliptic Envelope](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.EllipticEnvelope.html)

### Papers
- Liu et al. (2008) - Isolation Forest
- Breunig et al. (2000) - LOF Algorithm
- Rousseeuw & Driessen (1999) - MCD

---

**Created:** 2026-05-07  
**Last Updated:** 2026-05-07  
**Status:** Production Ready ✅
