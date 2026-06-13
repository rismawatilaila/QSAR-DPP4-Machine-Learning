import pandas as pd
import numpy as np
import os
import pickle
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, confusion_matrix, roc_curve, auc
)

def evaluate_models(x_path='data/features_x.npy', 
                    y_path='data/features_y.npy', 
                    metadata_path='data/features_smiles.csv',
                    model_dir='models',
                    reports_dir='reports'):
    """
    Mengevaluasi semua model yang telah dilatih pada set data uji independen (Scaffold Split),
    menyusun laporan perbandingan metrik, dan menggambar visualisasi kurva ROC serta confusion matrix.
    
    Parameter:
    x_path (str): Path file npy fitur.
    y_path (str): Path file npy label.
    metadata_path (str): Path CSV metadata SMILES.
    model_dir (str): Folder penyimpanan model terlatih (.pkl).
    reports_dir (str): Folder untuk menyimpan hasil visualisasi grafik dan tabel metrik.
    
    Return:
    bool: True jika berhasil, False jika gagal.
    """
    logging.info("Memulai evaluasi model pada data uji independen...")
    
    # Validasi ketersediaan file
    test_idx_path = os.path.join(model_dir, 'test_idx.npy')
    best_info_path = os.path.join(model_dir, 'best_model_info.txt')
    
    if not (os.path.exists(x_path) and os.path.exists(y_path) and os.path.exists(test_idx_path)):
        logging.error("Data uji atau model tidak ditemukan! Pastikan modul pelatihan telah dijalankan.")
        return False
        
    # Memuat data uji berdasarkan indeks split
    X = np.load(x_path)
    y = np.load(y_path)
    test_idx = np.load(test_idx_path)
    
    X_test = X[test_idx]
    y_test = y[test_idx]
    
    # Dapatkan nama file model yang berakhiran '_model.pkl'
    model_files = [f for f in os.listdir(model_dir) if f.endswith('_model.pkl')]
    if not model_files:
        logging.error("Tidak ada file model .pkl ditemukan di folder models!")
        return False
        
    os.makedirs(reports_dir, exist_ok=True)
    
    results = []
    plt.figure(figsize=(10, 8))
    
    best_roc_auc = -1
    best_model_name = ""
    best_model = None
    
    # Evaluasi setiap model secara bergantian
    for model_file in model_files:
        model_name = model_file.replace('_model.pkl', '').replace('_', ' ').title()
        model_path = os.path.join(model_dir, model_file)
        
        logging.info(f"Mengevaluasi model: {model_name}...")
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            
        # Lakukan prediksi kelas dan probabilitas
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Perhitungan metrik evaluasi
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_test, y_pred)
        
        roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else 0.5
        
        # Simpan hasil metrik untuk model ini
        results.append({
            'Model': model_name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': roc_auc,
            'MCC': mcc
        })
        
        # Cari model terbaik berdasarkan nilai ROC-AUC pada data uji
        if roc_auc > best_roc_auc:
            best_roc_auc = roc_auc
            best_model_name = model_name
            best_model = model
            
        # Tambahkan kurva ROC model ini ke plot
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc_val = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc_val:.3f})')
            
    # Selesaikan penggambaran kurva ROC perbandingan
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    roc_plot_path = os.path.join(reports_dir, 'roc_curve.png')
    plt.savefig(roc_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Buat tabel ringkasan metrik evaluasi
    df_results = pd.DataFrame(results)
    # Urutkan berdasarkan ROC-AUC tertinggi
    df_results = df_results.sort_values(by='ROC-AUC', ascending=False).reset_index(drop=True)
    
    logging.info("\n--- Hasil Evaluasi Akhir pada Data Uji Independen (Scaffold Split) ---")
    logging.info("\n" + df_results.to_string(index=False))
    
    # Simpan metrik ke format CSV
    results_csv_path = os.path.join(reports_dir, 'model_evaluation_metrics.csv')
    df_results.to_csv(results_csv_path, index=False)
    
    # 3. Plot Confusion Matrix untuk Model Terbaik
    if best_model is not None:
        y_pred_best = best_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred_best)
        
        plt.figure(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Inaktif (0)', 'Aktif (1)'], 
                    yticklabels=['Inaktif (0)', 'Aktif (1)'])
        plt.ylabel('Aktual (Data Riil)', fontsize=12)
        plt.xlabel('Prediksi Model', fontsize=12)
        plt.title(f'Confusion Matrix - {best_model_name} (Model Terbaik)', fontsize=14)
        cm_plot_path = os.path.join(reports_dir, 'confusion_matrix.png')
        plt.savefig(cm_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logging.info(f"Grafik Confusion Matrix disimpan di: {cm_plot_path}")
        
        # 4. Plot Feature Importance
        # Model Ensemble (VotingClassifier) tidak memiliki tingkat kepentingan fitur secara langsung.
        # Jika model terbaik adalah Ensemble, kita gunakan sub-model Random Forest sebagai referensi feature importance.
        importance_model = best_model
        importance_title_suffix = f" - {best_model_name}"
        
        if best_model_name == "Ensemble":
            # Cari model Random Forest di folder model untuk dijadikan acuan kepentingan fitur
            rf_path = os.path.join(model_dir, 'random_forest_model.pkl')
            if os.path.exists(rf_path):
                with open(rf_path, 'rb') as f:
                    importance_model = pickle.load(f)
                importance_title_suffix = " - Random Forest (Reference Component)"
                logging.info("Model terbaik adalah Ensemble. Menggunakan komponen Random Forest untuk visualisasi Feature Importance.")
            else:
                importance_model = None
                
        if importance_model is not None and hasattr(importance_model, 'feature_importances_'):
            importances = importance_model.feature_importances_
            # Ambil indeks 20 fitur (Morgan Fingerprint Bits) terpenting
            indices = np.argsort(importances)[::-1][:20]
            
            plt.figure(figsize=(10, 6))
            sns.barplot(x=importances[indices], y=[f"Bit {i}" for i in indices], palette='viridis')
            plt.xlabel('Tingkat Kepentingan Fitur (Feature Importance)', fontsize=12)
            plt.title(f'Top 20 Fitur Terpenting (Morgan FP Bits){importance_title_suffix}', fontsize=14)
            fi_plot_path = os.path.join(reports_dir, 'feature_importance.png')
            plt.savefig(fi_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            logging.info(f"Grafik Feature Importance disimpan di: {fi_plot_path}")
            
    logging.info("Semua grafik evaluasi selesai diperbarui di folder: " + reports_dir)
    logging.info(f"  - Kurva ROC: {roc_plot_path}")
    logging.info(f"  - Tabel Metrik CSV: {results_csv_path}")
    
    return True

if __name__ == "__main__":
    # Inisialisasi logging lokal
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    evaluate_models()
