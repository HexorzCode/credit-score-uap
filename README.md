# Klasifikasi Kategori Skor Kredit Nasabah Menggunakan MLP, TabNet, dan XGBoost

Aplikasi Web AI berbasis **Next.js** dan **FastAPI** untuk memprediksi kategori skor kredit nasabah (`Poor`, `Standard`, `Good`) menggunakan tiga pendekatan pemodelan berbeda (**MLP PyTorch**, **TabNet**, dan **XGBoost**), lengkap dengan **Explainable AI (SHAP & TabNet Attention)**, perbandingan model interaktif, serta fitur prediksi batch CSV.

Proyek ini disusun untuk memenuhi **Ujian Akhir Praktikum (UAP) Machine Learning — Laboratorium Informatika, Universitas Muhammadiyah Malang (UMM)**.

| Identitas | Keterangan |
| :--- | :--- |
| **Nama** | Muhammad Daffa Maulana |
| **NIM** | `202310370311258` |
| **Jenis Data** | Tabular Data |
| **Dataset** | [Kaggle — Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification/data) |

---

## 1. Project Description

### Latar Belakang & Tujuan
Penilaian skor kredit adalah proses krusial di industri perbankan dan fintech untuk mengukur tingkat risiko gagal bayar seorang nasabah. Keputusan yang hanya mengandalkan angka *black-box* sulit dipertanggungjawabkan kepada tim analis maupun nasabah.

Tujuan proyek ini adalah:
1. Membersihkan dan melakukan *feature engineering* pada dataset tabular berskala besar yang kaya *noise* secara bebas *data leakage*.
2. Membandingkan tiga arsitektur model yang merepresentasikan paradigma berbeda: **Deep Learning standar (MLP)**, **Deep Learning khusus tabular dengan attention (TabNet)**, dan **Gradient Boosted Decision Trees (XGBoost)**.
3. Menyajikan hasil prediksi beserta penjelasan **Explainable AI (XAI)** lokal dan global melalui dashboard web interaktif berbasis **Next.js** yang siap di-deploy.

### Ringkasan Dataset & Preprocessing
- **Sumber:** `parisrohan/credit-score-classification` (Kaggle)
- **Ukuran Data:** **100.000 baris × 28 kolom** (`12.500` nasabah unik, masing-masing diamati selama 8 bulan)
- **Distribusi Kelas Target (`Credit_Score`):**
  - `Standard`: 53.174 baris (53,17%)
  - `Poor`: 28.998 baris (29,00%)
  - `Good`: 17.828 baris (17,83%)
- **Pembersihan Noise & Validasi Data (`training/preprocess.py`):**
  - Menghapus simbol korup (`_`, `_______`, `!@9#%8`, `__10000__`, `__-333333333333333333333333333__`).
  - Mem-parsing teks `Credit_History_Age` (mis. `"22 Years and 1 Months"`) menjadi fitur numerik `Credit_History_Months`.
  - Menerapkan filter rentang nilai valid untuk mencegah outlier ekstrem.
  - Melakukan imputasi median/modus **ketat di dalam `Customer_ID` yang sama** untuk memperbaiki entri korup antar bulan.
- **Feature Engineering (6 Fitur Rasio Domain → Total 48 Fitur Setelah Encoding):**
  - `Debt_to_Income_Ratio` = `Outstanding_Debt / (Annual_Income + 1)`
  - `EMI_to_Salary_Ratio` = `Total_EMI_per_month / (Monthly_Inhand_Salary + 1)`
  - `Investment_to_Salary_Ratio` = `Amount_invested_monthly / (Monthly_Inhand_Salary + 1)`
  - `Balance_to_Salary_Ratio` = `Monthly_Balance / (Monthly_Inhand_Salary + 1)`
  - `Credit_Burden_Score` = `Interest_Rate × Num_of_Loan`
  - `Delay_Severity` = `Delay_from_due_date × (Num_of_Delayed_Payment + 1)`
- **Strategi Split Anti-Leakage:**
  Menggunakan **`GroupShuffleSplit` berdasarkan `Customer_ID`** (70% train: 70.000 baris / 8.750 nasabah | 15% validation: 15.000 baris / 1.875 nasabah | 15% test: 15.000 baris / 1.875 nasabah). Tidak ada nasabah yang muncul bersamaan di train dan test.

![Distribusi Kelas Target](artifacts/plots/target_distribution.png)

---

## 2. Installation Steps

### Prasyarat
- Python `3.12` (atau `3.11+`) & **PDM**
- Node.js `20+` & npm
- (Opsional) Docker untuk deploy container backend

### A. Setup & Training Model (Opsional — Artefak Sudah Tersedia di `artifacts/`)
```bash
# 1. Install seluruh dependency Python menggunakan PDM
pdm install --no-self --no-editable

# 2. Download dataset Kaggle ke data/train.csv
.\.venv\Scripts\python.exe training\download_data.py

# 3. Jalankan pipeline training, evaluasi, XAI, dan pembuatan plot
.\.venv\Scripts\python.exe training\train_all.py

# 4. Verifikasi seluruh artefak model dan uji inferensi + XAI
.\.venv\Scripts\python.exe training\verify_artifacts.py
```

### B. Menjalankan Backend FastAPI secara Lokal
```bash
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```
Dokumentasi Swagger API otomatis tersedia di `http://127.0.0.1:8000/docs`.

### C. Menjalankan Dashboard Next.js secara Lokal
```bash
cd frontend
npm install
# Salin .env.example ke .env.local lalu pastikan ML_API_URL=http://127.0.0.1:8000
npm run dev
```
Buka dashboard di `http://localhost:3000`.

### D. Panduan Deploy (Arsitektur Terpisah)
1. **Backend ML (FastAPI + Docker → Hugging Face Spaces):**
   - Buat Space baru dengan SDK **Docker**.
   - Upload/sync folder `backend/`, `training/`, dan `artifacts/`, lalu gunakan `backend/Dockerfile` sebagai `Dockerfile` di root Space (port default `7860`).
   - Tambahkan secret `ML_API_KEY` (opsional) dan `CORS_ORIGINS` (URL Vercel).
2. **Frontend Dashboard (Next.js → Vercel):**
   - Import repository GitHub ke Vercel dengan **Root Directory = `frontend`**.
   - Tambahkan Environment Variables:
     - `ML_API_URL` = URL Hugging Face Space backend Anda
     - `ML_API_KEY` = secret yang sama dengan backend (jika diaktifkan)
   - Klik **Deploy**.

---

## 3. Model Description

1. **MLP — Multi-Layer Perceptron (`PyTorch`)**
   - Arsitektur *Feedforward Neural Network* ter-regularisasi: `Input(48) → Linear(128) + BatchNorm + SiLU + Dropout(0.35) → Linear(64) + BatchNorm + SiLU + Dropout(0.30) → Linear(32) + BatchNorm + SiLU + Dropout(0.20) → Output(3)`.
   - Anti-overfitting: *Gaussian input noise* (`0.03`), *label smoothing* (`0.04`), `AdamW(lr=8e-4, weight_decay=2e-2)`, *mild inverse-frequency class weighting*, `ReduceLROnPlateau`, gradient clipping, dan *early stopping* (`patience=5`).

2. **TabNet (`pytorch-tabnet`)**
   - Arsitektur Deep Learning khusus data tabular dengan mekanisme **sequential sparse attention (`entmax`)** untuk memilih fitur terpenting di setiap langkah keputusan (*decision step*).
   - Konfigurasi ter-regularisasi: `n_d=16, n_a=16, n_steps=3, gamma=1.3, n_independent=1, n_shared=2, lambda_sparse=1e-3, weight_decay=1e-3`, `CosineAnnealingLR`, dan *early stopping* pada **`val_logloss`**.
   - Keunggulan utama: mendukung **interpretabilitas lokal langsung** melalui `tabnet.explain(X)`.

3. **XGBoost (`XGBClassifier`)**
   - Metode *Gradient Boosted Decision Trees* dengan `tree_method="hist"` untuk efisiensi tinggi pada dataset besar.
   - Konfigurasi anti-overfitting: `max_depth=4, min_child_weight=35, gamma=0.4, learning_rate=0.03, subsample=0.70, colsample_bytree=0.65, colsample_bylevel=0.75, reg_alpha=2.0, reg_lambda=10.0, early_stopping_rounds=25`.
   - Dipadukan dengan **`SHAP TreeExplainer`** untuk menghasilkan atribusi fitur eksak pada setiap prediksi maupun secara global.

---

## 4. Results and Analysis

### Tabel Perbandingan Performa & Anti-Overfitting (Test Set — 15.000 Baris / 1.875 Nasabah Baru)

| Model | Train Acc | Test Acc | Acc Gap | Loss Gap | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Training Time | Inference / Sampel |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP (PyTorch)** | `0.6918` | `0.6863` | `+0.0056` | **`-0.0138`** | `0.6804` | `0.6890` | `0.8504` | `15.2 s` | **`0.013 ms`** |
| **TabNet** | `0.7083` | `0.7061` | **`+0.0022`** | `+0.0086` | `0.6794` | `0.7043` | `0.8533` | `43.5 s` | `0.051 ms` |
| **XGBoost** | `0.7374` | **`0.7079`** | `+0.0296` | `+0.0389` | **`0.6908`** | **`0.7091`** | **`0.8540`** | **`4.8 s`** | `0.023 ms` |

### Analisis Utama & Bukti Bebas Overfitting
- **XGBoost unggul di seluruh metrik utama (Accuracy `70,79%`, Macro F1 `0,6908`, Weighted F1 `0,7091`, ROC-AUC `0,8540`)** dengan waktu training tercepat (`4,8 detik`). Setelah regularisasi (`max_depth=4`, `min_child_weight=35`, L1/L2 kuat), **loss gap turun 72%** dari `+0.1417` menjadi **`+0.0389`**.
- **TabNet memiliki generalisasi paling rapat (selisih akurasi train vs test hanya `+0,22%` dan loss gap `+0,0086`)**, serta ROC-AUC naik dari `0,8484` menjadi **`0,8533`**.
- **MLP menghasilkan Macro Recall tertinggi (`0,7213`) dan inferensi tercepat (`0,013 ms/sampel`)** dengan selisih akurasi train vs test hanya **`+0,56%`** (loss gap `-0,0138` karena dropout & Gaussian input noise aktif saat training dan nonaktif saat evaluasi).
- **Mengapa akurasi berada di ~69–71%?** Dataset ini dievaluasi menggunakan **`GroupShuffleSplit` per `Customer_ID`**. Banyak eksperimen lain yang memakai *random split* mendapatkan akurasi semu tinggi (80%+) karena rekaman bulan berbeda dari nasabah yang sama bocor ke data uji. Evaluasi bebas kebocoran ini merepresentasikan performa sebenarnya pada nasabah baru.
- **Fitur Paling Berpengaruh (XAI):** Baik **Global SHAP (XGBoost)** maupun **TabNet Attention** secara konsisten menempatkan `Credit_Mix`, `Outstanding_Debt`, `Interest_Rate`, `Payment_of_Min_Amount`, dan `Delay_from_due_date` sebagai penentu utama kategori skor kredit.

### Visualisasi Evaluasi

![Perbandingan Performa Model](artifacts/plots/model_comparison.png)

![Confusion Matrix 3 Model](artifacts/plots/confusion_matrices.png)

![Learning Curves](artifacts/plots/learning_curves.png)

![Global SHAP Importance XGBoost](artifacts/plots/shap_summary_xgboost.png)

![TabNet Attention Feature Importance](artifacts/plots/tabnet_feature_importance.png)

---

## 5. Live Demo Link

- **Frontend Dashboard (Vercel):** https://credit-score-uap.vercel.app
- **Backend ML API (Vercel Container + Swagger Docs):** https://credit-score-uap-api.vercel.app/docs
- **GitHub Repository:** https://github.com/HexorzCode/credit-score-uap
