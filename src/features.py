import pandas as pd
import numpy as np
import os
import logging
from rdkit import Chem
from rdkit.Chem import AllChem

def smiles_to_morgan_fp(smiles, radius=2, n_bits=2048):
    """
    Mengubah representasi string SMILES menjadi sidik jari molekuler Morgan Fingerprint (ECFP4)
    dan mengembalikannya sebagai array numpy satu dimensi.
    
    Parameter:
    smiles (str): String SMILES senyawa kimia.
    radius (int): Radius sirkuler pencarian sub-struktur (radius=2 setara dengan ECFP4).
    n_bits (int): Jumlah bit panjang sidik jari (default: 2048).
    
    Return:
    np.array: Array numpy bertipe int8 berisi bit sidik jari molekul, atau None jika gagal.
    """
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # Hitung Morgan fingerprint (Radius 2 setara dengan ECFP4)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        # Konversi objek bit vector RDKit ke numpy array
        arr = np.zeros((n_bits,), dtype=np.int8)
        Chem.DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    except Exception as e:
        logging.error(f"Error memproses SMILES {smiles}: {e}")
        return None

def extract_features(input_path='data/cleaned_dpp4_data.csv', 
                      output_x_path='data/features_x.npy', 
                      output_y_path='data/features_y.npy',
                      output_smiles_path='data/features_smiles.csv',
                      radius=2, n_bits=2048):
    """
    Membaca data bersih, menghitung Morgan Fingerprint untuk setiap senyawa,
    dan menyimpan hasilnya (fitur X, label y, dan file metadata SMILES).
    
    Parameter:
    input_path (str): File CSV berisi data bersih hasil preprocessing.
    output_x_path (str): Path file output npy untuk menyimpan array fitur X.
    output_y_path (str): Path file output npy untuk menyimpan array label y.
    output_smiles_path (str): Path file output CSV untuk menyimpan metadata smiles.
    radius (int): Radius Morgan FP (default: 2).
    n_bits (int): Panjang bit Morgan FP (default: 2048).
    
    Return:
    bool: True jika berhasil, False jika gagal.
    """
    logging.info(f"Mulai ekstraksi fitur (Morgan Fingerprint, nBits={n_bits}, radius={radius}) dari: {input_path}...")
    
    if not os.path.exists(input_path):
        logging.error(f"File input {input_path} tidak ditemukan!")
        return False
        
    df = pd.read_csv(input_path)
    logging.info(f"Jumlah senyawa untuk diproses: {len(df)}")
    
    fps = []
    valid_indices = []
    
    for idx, smiles in enumerate(df['standardized_smiles']):
        fp = smiles_to_morgan_fp(smiles, radius=radius, n_bits=n_bits)
        if fp is not None:
            fps.append(fp)
            valid_indices.append(idx)
            
    if not fps:
        logging.error("Gagal mengekstrak fitur untuk semua senyawa.")
        return False
        
    # Konversi kumpulan sidik jari ke matriks numpy 2D (jumlah_sampel, n_bits)
    X = np.array(fps, dtype=np.int8)
    
    # Filter DataFrame hanya untuk baris senyawa yang sidik jarinya berhasil dihitung
    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    y = df_valid['active'].values
    
    # Buat direktori penyimpanan jika belum ada
    os.makedirs(os.path.dirname(output_x_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_y_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_smiles_path), exist_ok=True)
    
    # Simpan fitur (X) dan label (y) dalam format biner numpy (.npy) agar hemat ruang dan cepat dimuat
    np.save(output_x_path, X)
    np.save(output_y_path, y)
    
    # Simpan metadata untuk referensi pelacakan senyawa saat Scaffold Split dan visualisasi
    df_valid[['standardized_smiles', 'molecule_chembl_id', 'pIC50', 'active']].to_csv(output_smiles_path, index=False)
    
    logging.info("Fitur berhasil diekstrak!")
    logging.info(f"Dimensi X (Fitur): {X.shape}")
    logging.info(f"Dimensi y (Label): {y.shape}")
    logging.info("File fitur disimpan di:")
    logging.info(f"  - X: {output_x_path}")
    logging.info(f"  - y: {output_y_path}")
    logging.info(f"  - Metadata: {output_smiles_path}")
    
    return True

if __name__ == "__main__":
    # Inisialisasi logging lokal
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    extract_features()
