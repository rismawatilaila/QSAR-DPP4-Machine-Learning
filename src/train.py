import pandas as pd
import numpy as np
import os
import pickle
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except (ImportError, Exception) as e:
    XGBOOST_AVAILABLE = False
    print(f"Peringatan: XGBoost tidak dapat dimuat (OpenMP runtime mungkin belum diinstal). Model akan berjalan tanpa XGBoost.")
from sklearn.metrics import make_scorer, roc_auc_score, accuracy_score, f1_score


def get_bemis_murcko_scaffold(smiles):
    """
    Computes the Bemis-Murcko scaffold SMILES for a given SMILES.
    If the molecule has no ring, returns an empty string.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ''
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold, canonical=True)
    except:
        return ''

def generate_scaffold_split(smiles_list, train_frac=0.8, seed=42):
    """
    Splits indices into train and test sets based on Bemis-Murcko scaffolds.
    This ensures that molecules with the same scaffold do not span both sets.
    """
    scaffolds = defaultdict(list)
    for idx, smiles in enumerate(smiles_list):
        scaffold = get_bemis_murcko_scaffold(smiles)
        scaffolds[scaffold].append(idx)
    
    # Acak scaffold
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
            
    # Jika karena ukuran scaffold yang besar test_indices masih kosong, bagi sisa secara manual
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
    Loads features, performs split, runs cross-validation, trains classifiers,
    and saves the best model.
    """
    print(f"Memulai pelatihan model dengan pembagian data: {split_method.upper()}...")
    
    if not os.path.exists(x_path) or not os.path.exists(y_path) or not os.path.exists(metadata_path):
        print("Data fitur atau metadata tidak ditemukan! Pastikan modul ekstraksi fitur sudah dijalankan.")
        return False
        
    # Load data
    X = np.load(x_path)
    y = np.load(y_path)
    df_meta = pd.read_csv(metadata_path)
    
    # 1. Pembagian Data (Train-Test Split)
    if split_method == 'scaffold':
        train_idx, test_idx = generate_scaffold_split(df_meta['standardized_smiles'].values, train_frac=0.8, seed=seed)
    else:  # Random Split
        from sklearn.model_selection import train_test_split
        indices = np.arange(len(y))
        train_idx, test_idx, _, _ = train_test_split(indices, y, test_size=0.2, random_state=seed, stratify=y)
        
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # Simpan indeks pembagian data untuk digunakan oleh modul evaluasi
    os.makedirs(model_dir, exist_ok=True)
    np.save(os.path.join(model_dir, 'train_idx.npy'), train_idx)
    np.save(os.path.join(model_dir, 'test_idx.npy'), test_idx)
    
    print(f"Ukuran Data Latih (Train Set): {len(train_idx)} (Aktif: {sum(y_train)}, Inaktif: {len(y_train)-sum(y_train)})")
    print(f"Ukuran Data Uji (Test Set): {len(test_idx)} (Aktif: {sum(y_test)}, Inaktif: {len(y_test)-sum(y_test)})")
    
    # 2. Inisialisasi Model
    models = {
        'Random_Forest': RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
        'SVM': SVC(probability=True, random_state=seed, C=1.0, kernel='rbf')
    }
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=seed, n_jobs=-1)
    
    # K-Fold Cross Validation untuk Data Latih
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    
    scoring = {
        'roc_auc': 'roc_auc',
        'accuracy': 'accuracy',
        'f1': 'f1'
    }
    
    cv_results = {}
    
    print("\n--- Evaluasi Menggunakan 5-Fold Cross-Validation pada Data Latih ---")
    for name, model in models.items():
        print(f"Menjalankan CV untuk {name}...")
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        
        mean_auc = np.mean(scores['test_roc_auc'])
        mean_acc = np.mean(scores['test_accuracy'])
        mean_f1 = np.mean(scores['test_f1'])
        
        cv_results[name] = {
            'ROC-AUC': mean_auc,
            'Accuracy': mean_acc,
            'F1-Score': mean_f1
        }
        print(f"  > CV Mean ROC-AUC: {mean_auc:.4f} | Accuracy: {mean_acc:.4f} | F1-Score: {mean_f1:.4f}")
        
    # 3. Latih model pada seluruh data latih dan simpan
    print("\n--- Melatih Model Akhir pada Seluruh Data Latih ---")
    best_model_name = max(cv_results, key=lambda k: cv_results[k]['ROC-AUC'])
    print(f"Model terbaik berdasarkan CV ROC-AUC: {best_model_name}")
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        model_path = os.path.join(model_dir, f"{name.lower()}_model.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"Model {name} disimpan di: {model_path}")
        
    # Catat model terbaik ke file teks kecil
    with open(os.path.join(model_dir, 'best_model_info.txt'), 'w') as f:
        f.write(f"best_model:{best_model_name.lower()}_model.pkl\n")
        f.write(f"split_method:{split_method}\n")
        
    return True

if __name__ == "__main__":
    train_and_validate()
