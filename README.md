# 🧬 QSAR DPP4 Classification — Machine Learning Pipeline

> **Proyek Tugas Akhir / Penelitian**
> Membangun model QSAR (*Quantitative Structure-Activity Relationship*) berbasis *Machine Learning* untuk mengidentifikasi inhibitor aktif terhadap target **DPP4 (Dipeptidyl Peptidase-4)** manusia — enzim yang berperan penting dalam pengelolaan diabetes tipe 2.

---

## 📌 Latar Belakang

**DPP4** adalah enzim yang mendegradasi hormon inkretin (GLP-1 dan GIP) yang merangsang sekresi insulin. Menghambat DPP4 adalah strategi terapi yang telah terbukti efektif untuk diabetes tipe 2 (contoh obat: Sitagliptin, Saxagliptin). Proyek ini membangun model prediktif untuk membedakan senyawa kimia yang aktif maupun tidak aktif sebagai inhibitor DPP4 berdasarkan struktur molekulnya.

Data bioaktivitas diunduh langsung dari database **ChEMBL** (Target ID: **CHEMBL284**).

---

## ✨ Fitur Utama

| Fitur | Keterangan |
|:---|:---|
| 📥 **Pengunduhan Data Otomatis** | Mengambil data dari API REST ChEMBL secara langsung |
| 🧪 **Preprocessing Kimiawi** | Standardisasi SMILES, penghapusan garam, kanonikalisasi via RDKit |
| 🔢 **Ekstraksi Fitur** | Morgan Fingerprints (ECFP4, 2048-bit, radius 2) |
| ✂️ **Scaffold Split** | Pembagian data berbasis Bemis-Murcko Scaffold (80% Train / 20% Test) |
| 🤖 **Multi-Model ML** | Random Forest, SVM, dan **Ensemble Model (Soft Voting Classifier)** |
| 🔄 **Cross-Validation** | 5-Fold Stratified Cross-Validation pada data latih |
| 📊 **Laporan Otomatis** | Kurva ROC, Confusion Matrix, Feature Importance, tabel metrik CSV |
| 📝 **Logging Otomatis** | Seluruh proses terekam di `logs/pipeline.log` |

---

## 🏗️ Struktur Proyek

```
QSAR/
├── run_pipeline.py          # 🚀 Script utama — jalankan seluruh pipeline
├── requirements.txt         # 📦 Daftar dependensi Python
├── README.md                # 📖 Dokumentasi proyek ini
├── .gitignore               # 🙈 File yang dikecualikan dari Git
│
├── src/                     # 📂 Kode sumber modul
│   ├── download_data.py     #   → Mengunduh data dari ChEMBL API
│   ├── preprocess.py        #   → Pembersihan & standardisasi data molekul
│   ├── features.py          #   → Ekstraksi Morgan Fingerprints
│   ├── train.py             #   → Pelatihan model & cross-validation
│   └── evaluate.py          #   → Evaluasi & visualisasi hasil model
│
├── data/                    # 📂 Dataset (mentah & yang sudah diproses)
├── models/                  # 📂 Model terlatih (.pkl)
├── reports/                 # 📂 Hasil visualisasi & tabel metrik
└── logs/                    # 📂 File log pipeline
```

---

## 🚀 Cara Menjalankan Proyek

### 1. Prasyarat
Pastikan menggunakan **Python 3.10+**. Buat *virtual environment* dan instal dependensi:

```bash
# Buat virtual environment
python3 -m venv venv

# Aktifkan virtual environment (macOS/Linux)
source venv/bin/activate

# Install dependensi
pip install -r requirements.txt
```

### 2. Jalankan Pipeline Lengkap

```bash
python3 run_pipeline.py --split scaffold
```

### 3. Opsi Argumen

| Argumen | Keterangan | Default |
|:---|:---|:---:|
| `--split` | Metode pembagian data: `scaffold` atau `random` | `scaffold` |
| `--threshold` | Batas IC₅₀ (nM) untuk label aktif/inaktif | `1000.0` |
| `--force-download` | Paksa unduh ulang data dari ChEMBL | `False` |

**Contoh dengan opsi khusus:**
```bash
python3 run_pipeline.py --split scaffold --threshold 500 --force-download
```

---

## 🤖 Penjelasan Model

### Model yang Dilatih

#### 1. 🌲 Random Forest (RF)
- Algoritma *ensemble* berbasis pohon keputusan (*decision tree*).
- Memiliki kemampuan bawaan untuk menghitung **Feature Importance** (kontribusi tiap bit fingerprint).
- Parameter: `n_estimators=100`, `random_state=42`.

#### 2. ⚙️ Support Vector Machine (SVM)
- Algoritma berbasis pencarian *hyperplane* pemisah optimal di ruang fitur dimensi tinggi.
- Menggunakan kernel RBF (*Radial Basis Function*) dengan probabilitas aktif.
- Parameter: `C=1.0`, `kernel='rbf'`, `probability=True`.

#### 3. 🌿 XGBoost *(eXtreme Gradient Boosting)*
- Algoritma *gradient boosting* yang sangat efisien dan populer di kompetisi data science.
- Membangun pohon keputusan secara berurutan, di mana tiap pohon baru memperbaiki kesalahan pohon sebelumnya.
- Parameter: `eval_metric='logloss'`, `random_state=42`.

### 4. 🏆 Ensemble — Soft Voting Classifier *(3 Model)*
- Menggabungkan prediksi **RF + SVM + XGBoost** menggunakan *soft voting*.
- **Soft Voting:** Merata-ratakan nilai probabilitas kelas dari ketiga model, lalu memilih kelas dengan probabilitas rata-rata tertinggi.
- Strategi ini meningkatkan robustness dan stabilitas prediksi secara keseluruhan.

> **Mengapa Ensemble?** Setiap model individu memiliki kelebihan dan kekurangan masing-masing. Dengan menggabungkan RF + SVM + XGBoost, kesalahan prediksi satu model dapat dikompensasi oleh model lainnya, sehingga prediksi akhir menjadi lebih akurat dan andal.

---

## 📊 Hasil Evaluasi Model

### Pembagian Data
- **Metode:** Bemis-Murcko Scaffold Split (ketat — senyawa dengan inti yang sama tidak tersebar di Train & Test)
- **Train Set:** 3.149 senyawa | **Test Set:** 788 senyawa
- **Distribusi Kelas:** 3.174 Aktif (80.6%) | 763 Inaktif (19.4%) dari total 3.937 senyawa

### Perbandingan Metrik pada Data Uji Independen (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | MCC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 🏆 **Ensemble** (RF+SVM+XGB) | 89.21% | 90.16% | 97.15% | 93.53% | **90.09%** | **0.6305** |
| ⚙️ **SVM** | **88.96%** | 89.21% | **98.10%** | **93.44%** | 88.71% | 0.6178 |
| 🌿 **XGBoost** | 88.07% | 89.91% | 95.89% | 92.80% | 88.82% | 0.5924 |
| 🌲 **Random Forest** | 87.94% | 89.08% | 96.84% | 92.80% | 89.12% | 0.5812 |

> **Catatan:** Recall yang sangat tinggi (>96%) menunjukkan model sangat sensitif — hanya sedikit senyawa aktif yang salah diprediksi sebagai inaktif (sangat penting dalam *virtual drug screening*).

### Interpretasi Metrik

| Metrik | Penjelasan |
|:---|:---|
| **Accuracy** | Persentase prediksi total yang benar |
| **Precision** | Dari semua prediksi "Aktif", berapa % yang benar-benar Aktif |
| **Recall** | Dari semua senyawa Aktif, berapa % yang berhasil terdeteksi |
| **F1-Score** | Rata-rata harmonik Precision & Recall |
| **ROC-AUC** | Kemampuan model membedakan kelas Aktif vs Inaktif (1.0 = sempurna) |
| **MCC** | Matthews Correlation Coefficient — metrik seimbang untuk data tidak seimbang |

---

## 🛠️ Teknologi & Library

| Library | Kegunaan |
|:---|:---|
| `chembl_webresource_client` | Mengakses API database ChEMBL |
| `RDKit` | Cheminformatics — manipulasi & analisis struktur molekul |
| `scikit-learn` | Algoritma ML, validasi silang, & metrik evaluasi |
| `pandas` / `numpy` | Manipulasi data & komputasi numerik |
| `matplotlib` / `seaborn` | Visualisasi grafik hasil evaluasi |

---

## 👩‍🔬 Tentang Proyek

- **Target Biologis:** DPP4 (Dipeptidyl Peptidase-4) — `CHEMBL284`
- **Jenis Model:** Klasifikasi Biner (Aktif / Tidak Aktif)
- **Threshold Aktivitas:** IC₅₀ ≤ 1000 nM → Aktif
- **Representasi Molekul:** Morgan Fingerprint (ECFP4, 2048-bit)
- **Pembagian Data:** Bemis-Murcko Scaffold Split 80:20

---

*Dikembangkan sebagai bagian dari proyek penelitian komputasional bidang kimia medisinal & drug discovery.*
