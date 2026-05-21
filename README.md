# QSAR DPP4 Classification Project

Proyek ini bertujuan untuk membangun model QSAR (Quantitative Structure-Activity Relationship) klasifikasi untuk mengidentifikasi inhibitor aktif terhadap target **DPP4 (Dipeptidyl peptidase-4)** manusia. Data bioaktivitas diunduh langsung dari database **ChEMBL** (Target ID: **CHEMBL284**).

## Fitur Utama
- **Pengunduhan Data Otomatis:** Mengambil data bioaktivitas dari API REST ChEMBL.
- **Preprocessing Kimiawi:** Menggunakan **RDKit** untuk standardisasi struktur, penghapusan garam (salt stripping), kanonikalisasi SMILES, dan penanganan senyawa duplikat.
- **Ekstraksi Fitur:** Menghitung Morgan Fingerprints (ECFP4, 2048 bit, radius 2).
- **Pembagian Data Scaffold:** Menggunakan **Bemis-Murcko Scaffold Split** (80% Train, 20% Test) untuk pengujian generalisasi yang lebih ketat.
- **Pemodelan Machine Learning:** Melatih model **Random Forest** dan **Support Vector Machine (SVM)** lengkap dengan 5-fold cross-validation.
- **Laporan Evaluasi:** Menghasilkan metrik akurasi, presisi, recall, F1-score, ROC-AUC, MCC, serta plot visualisasi (Kurva ROC, Confusion Matrix, Feature Importance).

---

## Struktur Proyek
```text
QSAR/
├── requirements.txt         # Dependensi Python
├── run_pipeline.py          # Script utama menjalankan pipeline
├── .gitignore               # File pengecualian Git
├── README.md                # Dokumentasi proyek
├── data/                    # Dataset (mentah dan bersih)
├── models/                  # Model tersimpan (.pkl)
├── reports/                 # Hasil visualisasi evaluasi
└── src/                     # Kode sumber modul
    ├── download_data.py
    ├── preprocess.py
    ├── features.py
    ├── train.py
    └── evaluate.py
```

---

## Cara Menjalankan Proyek

### 1. Prasyarat
Pastikan Anda menggunakan Python 3.10 ke atas. Buat virtual environment dan instal pustaka yang diperlukan:

```bash
# Membuat virtual environment
python3 -m venv venv

# Mengaktifkan virtual environment
source venv/bin/activate

# Menginstal dependensi
pip install -r requirements.txt
```

### 2. Menjalankan Pipeline
Untuk mengunduh data, melakukan preprocessing, mengekstrak fitur, melatih model, dan mengevaluasi dalam satu perintah:

```bash
python3 run_pipeline.py --split scaffold
```

Opsi argumen yang tersedia:
- `--force-download`: Paksa mengunduh ulang data dari ChEMBL.
- `--split`: Pilihan pembagian data (`scaffold` atau `random`).
- `--threshold`: Batas $IC_{50}$ (nM) senyawa aktif (default: `1000.0` nM).

---

## Hasil Evaluasi Model (Scaffold Split)

Performa model pada data uji independen:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 87.94% | 89.08% | 96.84% | 92.80% | **89.12%** | 0.5812 |
| **SVM** | **88.96%** | **89.21%** | **98.10%** | **93.44%** | **88.71%** | **0.6178** |

*Visualisasi grafik hasil evaluasi dapat dilihat pada folder `reports/`.*
