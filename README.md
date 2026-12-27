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
   - Arsitektur *Feedforward Neural Network*: `Input(48) → Linear(256) + BatchNorm + SiLU + Dropout(0.25) → Linear(128) + BatchNorm + SiLU + Dropout(0.20) → Linear(64) + BatchNorm + SiLU + Dropout(0.15) → Output(3)`.
   - Dilatih dengan optimizer `AdamW`, *mild inverse-frequency class weighting* (meredam ketimpangan kelas minoritas `Good`), `ReduceLROnPlateau`, gradient clipping, dan *early stopping*.

2. **TabNet (`pytorch-tabnet`)**
   - Arsitektur Deep Learning khusus data tabular yang menggunakan mekanisme **sequential sparse attention (`entmax`)** untuk memilih fitur terpenting di setiap langkah keputusan (*decision step*).
   - Konfigurasi utama: `n_d=24, n_a=24, n_steps=4, gamma=1.5, lambda_sparse=1e-4`, `StepLR`, dan *early stopping*.
   - Keunggulan utama: mendukung **interpretabilitas lokal langsung** melalui `tabnet.explain(X)`.

3. **XGBoost (`XGBClassifier`)**
   - Metode *Gradient Boosted Decision Trees* dengan `tree_method="hist"` untuk efisiensi tinggi pada dataset besar.
   - Konfigurasi utama: `max_depth=7, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.5, early_stopping_rounds=30`.
   - Dipadukan dengan **`SHAP TreeExplainer`** untuk menghasilkan atribusi fitur eksak pada setiap prediksi maupun secara global.

---

## 4. Results and Analysis

### Tabel Perbandingan Performa (Test Set — 15.000 Baris / 1.875 Nasabah Baru)

| Model | Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall | ROC-AUC (OvR) | Training Time | Inference / Sampel |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP (PyTorch)** | `0.6903` | `0.6847` | `0.6928` | `0.6733` | **`0.7243`** | `0.8492` | `17.5 s` | **`0.009 ms`** |
| **TabNet** | **`0.7078`** | **`0.6905`** | **`0.7092`** | **`0.6879`** | `0.6999` | `0.8484` | `45.3 s` | `0.084 ms` |
| **XGBoost** | `0.7049` | `0.6865` | `0.7061` | `0.6826` | `0.6925` | **`0.8534`** | **`2.5 s`** | `0.016 ms` |

### Analisis Utama
- **TabNet unggul pada Accuracy (`70,78%`) dan Macro F1 (`0,6905`)**, menunjukkan bahwa seleksi fitur berbasis *sparse attention* efektif menangkap pola interaksi finansial pada nasabah baru.
- **XGBoost memiliki ROC-AUC (OvR) tertinggi (`0,8534`) dan waktu training tercepat (`2,5 detik` — ~18× lebih cepat dari TabNet)**, menjadikannya pilihan sangat kuat untuk pemeringkatan probabilitas risiko dan retraining berkala.
- **MLP menghasilkan Macro Recall tertinggi (`0,7243`) dan latensi inferensi tercepat (`0,009 ms/sampel`)** berkat pembobotan kelas ringan, sehingga lebih sensitif menangkap kelas minoritas (`Good`), walau presisinya pada kelas `Good` lebih rendah dibanding TabNet dan XGBoost.
- **Mengapa akurasi berada di ~70–71%?** Dataset ini dievaluasi menggunakan **`GroupShuffleSplit` per `Customer_ID`**. Banyak eksperimen lain yang memakai *random split* mendapatkan akurasi semu tinggi (80%+) karena rekaman bulan berbeda dari nasabah yang sama bocor ke data uji. Evaluasi bebas kebocoran ini merepresentasikan performa sebenarnya pada nasabah baru.
- **Fitur Paling Berpengaruh (XAI):** Baik **Global SHAP (XGBoost)** maupun **TabNet Attention** secara konsisten menempatkan `Credit_Mix`, `Outstanding_Debt`, `Interest_Rate`, `Payment_of_Min_Amount`, dan `Delay_from_due_date` sebagai penentu utama kategori skor kredit.

### Visualisasi Evaluasi

![Perbandingan Performa Model](artifacts/plots/model_comparison.png)

![Confusion Matrix 3 Model](artifacts/plots/confusion_matrices.png)

![Learning Curves](artifacts/plots/learning_curves.png)

![Global SHAP Importance XGBoost](artifacts/plots/shap_summary_xgboost.png)

![TabNet Attention Feature Importance](artifacts/plots/tabnet_feature_importance.png)

---

## 5. Live Demo Link

- **Frontend Dashboard (Vercel):** _Belum di-deploy — jalankan lokal di `http://localhost:3000` atau isi URL Vercel setelah deploy._
- **Backend ML API (Hugging Face Spaces / Docker):** _Belum di-deploy — jalankan lokal di `http://127.0.0.1:8000` atau isi URL backend setelah deploy._
- **GitHub Repository:** _Tambahkan URL repository GitHub Anda di sini._
