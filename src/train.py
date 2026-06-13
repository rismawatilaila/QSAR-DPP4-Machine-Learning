import pandas as pd
import numpy as np
import os
import pickle
import logging
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except (ImportError, Exception) as e:
    XGBOOST_AVAILABLE = False
    logging.warning("XGBoost tidak dapat dimuat (OpenMP runtime mungkin belum diinstal). Model akan berjalan tanpa XGBoost.")
from sklearn.metrics import make_scorer, roc_auc_score, accuracy_score, f1_score


def get_bemis_murcko_scaffold(smiles):
    """
    Menghitung Bemis-Murcko scaffold SMILES untuk SMILES senyawa masukan.
    Scaffold mewakili cincin inti molekul tanpa rantai samping.
    Jika molekul tidak memiliki cincin, fungsi mengembalikan string kosong.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ''
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold, canonical=True)
    except Exception as e:
        logging.warning(f"Gagal mengekstrak scaffold untuk SMILES {smiles}: {e}")
        return ''

def generate_scaffold_split(smiles_list, train_frac=0.8, seed=42):
    """
    Membagi indeks data menjadi train set dan test set berdasarkan struktur Bemis-Murcko scaffold.
    Metode ini memastikan senyawa dengan struktur inti yang sama tidak tersebar di kedua set,
    sehingga menguji kemampuan generalisasi model pada struktur kimia baru.
    """
    scaffolds = defaultdict(list)
    for idx, smiles in enumerate(smiles_list):
        scaffold = get_bemis_murcko_scaffold(smiles)
        scaffolds[scaffold].append(idx)
    
    # Pengacakan scaffold secara acak terkontrol (reproducible)
    scaffold_keys = list(scaffolds.keys())
    np.random.seed(seed)
    np.random.shuffle(scaffold_keys)
    
    train_indices = []
    test_indices = []
    total_samples = len(smiles_list)
    target_train_size = int(total_samples * train_frac)
    
    for key in scaffold_keys:
        indices = scaffolds[key]
        if len(train_indices) + len(indices) <= target_train_size:
            train_indices.extend(indices)
        else:
            test_indices.extend(indices)
            
    # Antisipasi jika ukuran scaffold terlalu besar dan test set kosong
    if not test_indices:
        test_indices = train_indices[target_train_size:]
        train_indices = train_indices[:target_train_size]
        
    return train_indices, test_indices

def train_and_validate(x_path='data/features_x.npy', 
                       y_path='data/features_y.npy', 
                       metadata_path='data/features_smiles.csv',
                       model_dir='models',
                       split_method='scaffold', 
                       seed=42):
    """
    Memuat fitur sidik jari, membagi data (Train-Test), melakukan 5-fold cross-validation,
    melatih pengklasifikasi (RF, SVM, XGBoost, & Ensemble), dan menyimpan semua model.
    
    Parameter:
    x_path (str): Path file npy fitur.
    y_path (str): Path file npy label.
    metadata_path (str): Path CSV metadata SMILES.
    model_dir (str): Folder penyimpanan model terlatih (.pkl).
    split_method (str): Metode pembagian data ('scaffold' atau 'random').
    seed (int): Nilai random seed untuk konsistensi hasil.
    
    Return:
    bool: True jika berhasil, False jika gagal.
    """
    logging.info(f"Memulai pelatihan model dengan pembagian data: {split_method.upper()}...")
    
    if not os.path.exists(x_path) or not os.path.exists(y_path) or not os.path.exists(metadata_path):
        logging.error("Data fitur atau metadata tidak ditemukan! Pastikan modul ekstraksi fitur sudah dijalankan.")
        return False
        
    # Memuat data fitur dan label
    X = np.load(x_path)
    y = np.load(y_path)
    df_meta = pd.read_csv(metadata_path)
    
    # 1. Pembagian Data (Train-Test Split 80:20)
    if split_method == 'scaffold':
        train_idx, test_idx = generate_scaffold_split(df_meta['standardized_smiles'].values, train_frac=0.8, seed=seed)
    else:  # Random Split
        from sklearn.model_selection import train_test_split
        indices = np.arange(len(y))
        train_idx, test_idx, _, _ = train_test_split(indices, y, test_size=0.2, random_state=seed, stratify=y)
        
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # Simpan indeks pembagian data untuk digunakan saat evaluasi model pada test set
    os.makedirs(model_dir, exist_ok=True)
    np.save(os.path.join(model_dir, 'train_idx.npy'), train_idx)
    np.save(os.path.join(model_dir, 'test_idx.npy'), test_idx)
    
    logging.info(f"Ukuran Data Latih (Train Set): {len(train_idx)} (Aktif: {sum(y_train)}, Inaktif: {len(y_train)-sum(y_train)})")
    logging.info(f"Ukuran Data Uji (Test Set): {len(test_idx)} (Aktif: {sum(y_test)}, Inaktif: {len(y_test)-sum(y_test)})")
    
    # 2. Inisialisasi Model Dasar (Base Classifiers)
    rf_estimator = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    svm_estimator = SVC(probability=True, random_state=seed, C=1.0, kernel='rbf')
    
    ensemble_estimators = [
        ('Random_Forest', rf_estimator),
        ('SVM', svm_estimator)
    ]
    
    models = {
        'Random_Forest': rf_estimator,
        'SVM': svm_estimator
    }
    
    if XGBOOST_AVAILABLE:
        xgb_estimator = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=seed, n_jobs=-1)
        models['XGBoost'] = xgb_estimator
        ensemble_estimators.append(('XGBoost', xgb_estimator))
    
    # Tambahkan Ensemble Model (Voting Classifier dengan Soft Voting)
    logging.info("Menambahkan Ensemble Model (Soft Voting Classifier) ke dalam daftar model...")
    # Soft voting merata-ratakan nilai probabilitas kelas dari tiap model untuk menentukan kelas prediksi
    ensemble_model = VotingClassifier(estimators=ensemble_estimators, voting='soft', n_jobs=-1)
    models['Ensemble'] = ensemble_model
    
    # 3. K-Fold Cross Validation pada Data Latih
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    
    scoring = {
        'roc_auc': 'roc_auc',
        'accuracy': 'accuracy',
        'f1': 'f1'
    }
    
    cv_results = {}
    
    logging.info("\n--- Evaluasi Menggunakan 5-Fold Cross-Validation pada Data Latih ---")
    for name, model in models.items():
        logging.info(f"Menjalankan CV untuk {name}...")
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        
        mean_auc = np.mean(scores['test_roc_auc'])
        mean_acc = np.mean(scores['test_accuracy'])
        mean_f1 = np.mean(scores['test_f1'])
        
        cv_results[name] = {
            'ROC-AUC': mean_auc,
            'Accuracy': mean_acc,
            'F1-Score': mean_f1
        }
        logging.info(f"  > CV Mean ROC-AUC: {mean_auc:.4f} | Accuracy: {mean_acc:.4f} | F1-Score: {mean_f1:.4f}")
        
    # 4. Latih Model Akhir pada Seluruh Data Latih dan Simpan ke File PKL
    logging.info("\n--- Melatih Model Akhir pada Seluruh Data Latih ---")
    best_model_name = max(cv_results, key=lambda k: cv_results[k]['ROC-AUC'])
    logging.info(f"Model terbaik berdasarkan CV ROC-AUC: {best_model_name}")
    
    for name, model in models.items():
        logging.info(f"Melatih model {name}...")
        model.fit(X_train, y_train)
        model_path = os.path.join(model_dir, f"{name.lower()}_model.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logging.info(f"Model {name} disimpan di: {model_path}")
        
    # Catat informasi model terbaik ke file teks ringkas untuk referensi pipeline
    with open(os.path.join(model_dir, 'best_model_info.txt'), 'w') as f:
        f.write(f"best_model:{best_model_name.lower()}_model.pkl\n")
        f.write(f"split_method:{split_method}\n")
        
    return True

if __name__ == "__main__":
    # Inisialisasi logging lokal
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    train_and_validate()
