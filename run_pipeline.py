import os
import argparse
import logging
from src.download_data import download_dpp4_data
from src.preprocess import preprocess_data
from src.features import extract_features
from src.train import train_and_validate
from src.evaluate import evaluate_models

def setup_logging():
    """
    Mengonfigurasi sistem logging global agar mencetak ke layar (Terminal)
    dan menyimpan seluruh catatan ke dalam file log 'logs/pipeline.log'.
    """
    os.makedirs('logs', exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler("logs/pipeline.log", mode='w', encoding='utf-8'),
            logging.StreamHandler()
        ],
        force=True
    )

def main():
    parser = argparse.ArgumentParser(description="Pipeline Riset QSAR DPP4 dengan Machine Learning Klasifikasi")
    parser.add_argument('--force-download', action='store_true', help='Paksa unduh data dari ChEMBL meskipun data mentah sudah ada')
    parser.add_argument('--split', type=str, default='scaffold', choices=['scaffold', 'random'], 
                        help='Metode pembagian data untuk latih/uji (default: scaffold)')
    parser.add_argument('--threshold', type=float, default=1000.0, 
                        help='Ambang batas IC50 (nM) untuk menentukan aktif/inaktif (default: 1000.0 nM)')
    
    args = parser.parse_args()
    
    # Inisialisasi logging
    setup_logging()
    
    raw_data_path = 'data/raw_dpp4_data.csv'
    cleaned_data_path = 'data/cleaned_dpp4_data.csv'
    x_path = 'data/features_x.npy'
    y_path = 'data/features_y.npy'
    metadata_path = 'data/features_smiles.csv'
    
    logging.info("======================================================================")
    logging.info("           PIPELINE RISET QSAR TARGET DPP4 (CHEMBL284)                ")
    logging.info("======================================================================")
    
    # Langkah 1: Pengunduhan Data
    if not os.path.exists(raw_data_path) or args.force_download:
        logging.info("Langkah 1: Mengunduh data bioaktivitas DPP4 dari ChEMBL...")
        success = download_dpp4_data(output_path=raw_data_path)
        if not success:
            logging.error("Gagal di Langkah 1: Pengunduhan data. Pipeline dihentikan.")
            return
    else:
        logging.info(f"Langkah 1: Menggunakan data mentah yang sudah ada di: {raw_data_path}")
        
    # Langkah 2: Preprocessing
    logging.info("----------------------------------------------------------------------")
    logging.info("Langkah 2: Memulai Preprocessing & Kurasi Data...")
    success = preprocess_data(
        input_path=raw_data_path, 
        output_path=cleaned_data_path, 
        threshold_ic50=args.threshold
    )
    if not success:
        logging.error("Gagal di Langkah 2: Preprocessing. Pipeline dihentikan.")
        return
        
    # Langkah 3: Ekstraksi Fitur (Morgan Fingerprints / ECFP4)
    logging.info("----------------------------------------------------------------------")
    logging.info("Langkah 3: Memulai Ekstraksi Fitur (Morgan Fingerprint)...")
    success = extract_features(
        input_path=cleaned_data_path,
        output_x_path=x_path,
        output_y_path=y_path,
        output_smiles_path=metadata_path,
        radius=2,
        n_bits=2048
    )
    if not success:
        logging.error("Gagal di Langkah 3: Ekstraksi fitur. Pipeline dihentikan.")
        return
        
    # Langkah 4: Pelatihan Model & Validasi Silang (termasuk Ensemble Model)
    logging.info("----------------------------------------------------------------------")
    logging.info("Langkah 4: Memulai Pelatihan Model (RF, SVM, XGBoost, & Ensemble) & Cross-Validation...")
    success = train_and_validate(
        x_path=x_path,
        y_path=y_path,
        metadata_path=metadata_path,
        split_method=args.split,
        seed=42
    )
    if not success:
        logging.error("Gagal di Langkah 4: Pelatihan model. Pipeline dihentikan.")
        return
        
    # Langkah 5: Evaluasi Model pada Data Uji Independen
    logging.info("----------------------------------------------------------------------")
    logging.info("Langkah 5: Memulai Evaluasi Model pada Data Uji & Pembuatan Laporan...")
    success = evaluate_models(
        x_path=x_path,
        y_path=y_path,
        metadata_path=metadata_path,
        reports_dir='reports'
    )
    if not success:
        logging.error("Gagal di Langkah 5: Evaluasi model. Pipeline dihentikan.")
        return
        
    logging.info("======================================================================")
    logging.info("   PIPELINE SELESAI DIJALANKAN! SILAKAN PERIKSA FOLDER 'reports/'     ")
    logging.info("======================================================================")

if __name__ == "__main__":
    main()
