import pandas as pd
import numpy as np
import os
import pickle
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
    Evaluates all trained models on the test set, generates a comparison report,
    and plots ROC curves and confusion matrices.
    """
    print("Memulai evaluasi model pada data uji independen...")
    
    # Periksa ketersediaan file
    test_idx_path = os.path.join(model_dir, 'test_idx.npy')
    best_info_path = os.path.join(model_dir, 'best_model_info.txt')
    
    if not (os.path.exists(x_path) and os.path.exists(y_path) and os.path.exists(test_idx_path)):
        print("Data uji atau model tidak ditemukan!")
        return False
        
    # Load data
    X = np.load(x_path)
    y = np.load(y_path)
    test_idx = np.load(test_idx_path)
    
    X_test = X[test_idx]
    y_test = y[test_idx]
    
    # Dapatkan nama-nama file model yang ada di folder models
    model_files = [f for f in os.listdir(model_dir) if f.endswith('_model.pkl')]
    if not model_files:
        print("Tidak ada file model .pkl ditemukan di folder models!")
        return False
        
    os.makedirs(reports_dir, exist_ok=True)
    
    results = []
    plt.figure(figsize=(10, 8))
    
    best_roc_auc = -1
    best_model_name = ""
    best_model = None
    
    # Evaluasi setiap model
    for model_file in model_files:
        model_name = model_file.replace('_model.pkl', '').replace('_', ' ').title()
        model_path = os.path.join(model_dir, model_file)
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            
        # Prediksi kelas dan probabilitas
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Metrik
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_test, y_pred)
        
        roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else 0.5
        
        # Simpan hasil untuk model ini
        results.append({
            'Model': model_name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': roc_auc,
            'MCC': mcc
        })
        
        # Simpan model terbaik untuk plotting confusion matrix & feature importance
        if roc_auc > best_roc_auc:
            best_roc_auc = roc_auc
            best_model_name = model_name
            best_model = model
            
        # Plot ROC Curve
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc_val = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc_val:.3f})')
            
    # Selesaikan plot ROC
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
    
    # 2. Buat tabel ringkasan
    df_results = pd.DataFrame(results)
    # Urutkan berdasarkan ROC-AUC
    df_results = df_results.sort_values(by='ROC-AUC', ascending=False).reset_index(drop=True)
    
    print("\n--- Hasil Evaluasi pada Data Uji Independen ---")
    print(df_results.to_string(index=False))
    
    # Simpan hasil ke CSV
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
        plt.ylabel('Aktual', fontsize=12)
        plt.xlabel('Prediksi', fontsize=12)
        plt.title(f'Confusion Matrix - {best_model_name} (Model Terbaik)', fontsize=14)
        cm_plot_path = os.path.join(reports_dir, 'confusion_matrix.png')
        plt.savefig(cm_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Plot Feature Importance jika didukung (misal Random Forest / XGBoost)
        has_importance = hasattr(best_model, 'feature_importances_')
        if has_importance:
            importances = best_model.feature_importances_
            # Ambil indeks 20 fitur (bits) terpenting
            indices = np.argsort(importances)[::-1][:20]
            
            plt.figure(figsize=(10, 6))
            sns.barplot(x=importances[indices], y=[f"Bit {i}" for i in indices], palette='viridis')
            plt.xlabel('Tingkat Kepentingan Fitur (Feature Importance)', fontsize=12)
            plt.title(f'Top 20 Fitur Terpenting (Morgan FP Bits) - {best_model_name}', fontsize=14)
            fi_plot_path = os.path.join(reports_dir, 'feature_importance.png')
            plt.savefig(fi_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Grafik Feature Importance disimpan di: {fi_plot_path}")
            
    print(f"Semua grafik evaluasi telah disimpan ke folder: {reports_dir}")
    print(f"  - Kurva ROC: {roc_plot_path}")
    print(f"  - Confusion Matrix: {cm_plot_path if best_model is not None else 'N/A'}")
    print(f"  - Metrik CSV: {results_csv_path}")
    
    return True

if __name__ == "__main__":
    evaluate_models()
