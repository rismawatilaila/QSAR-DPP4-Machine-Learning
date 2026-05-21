import pandas as pd
import numpy as np
import os
from rdkit import Chem
from rdkit.Chem import AllChem

def smiles_to_morgan_fp(smiles, radius=2, n_bits=2048):
    """
    Converts a SMILES string into a Morgan Fingerprint (ECFP4) bit vector
    and returns it as a numpy array.
    """
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # Hitung Morgan fingerprint (Radius 2 setara dengan ECFP4)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        # Konversi bit vector ke numpy array
        arr = np.zeros((n_bits,), dtype=np.int8)
        Chem.DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    except Exception as e:
        print(f"Error memproses SMILES {smiles}: {e}")
        return None

def extract_features(input_path='data/cleaned_dpp4_data.csv', 
                     output_x_path='data/features_x.npy', 
                     output_y_path='data/features_y.npy',
                     output_smiles_path='data/features_smiles.csv',
                     radius=2, n_bits=2048):
    """
    Loads preprocessed data, computes Morgan Fingerprints for each compound,
    and saves the features (X), labels (y), and corresponding SMILES/IDs to files.
    """
    print(f"Mulai ekstraksi fitur (Morgan Fingerprint, nBits={n_bits}, radius={radius}) dari: {input_path}...")
    
    if not os.path.exists(input_path):
        print(f"File input {input_path} tidak ditemukan!")
        return False
        
    df = pd.read_csv(input_path)
    print(f"Jumlah senyawa untuk diproses: {len(df)}")
    
    fps = []
    valid_indices = []
    
    for idx, smiles in enumerate(df['standardized_smiles']):
        fp = smiles_to_morgan_fp(smiles, radius=radius, n_bits=n_bits)
        if fp is not None:
            fps.append(fp)
            valid_indices.append(idx)
            
    if not fps:
        print("Gagal mengekstrak fitur untuk semua senyawa.")
        return False
        
    X = np.array(fps, dtype=np.int8)
    
    # Filter DataFrame hanya untuk indeks yang valid
    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    y = df_valid['active'].values
    
    # Buat folder data jika belum ada
    os.makedirs(os.path.dirname(output_x_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_y_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_smiles_path), exist_ok=True)
    
    # Simpan array numpy
    np.save(output_x_path, X)
    np.save(output_y_path, y)
    
    # Simpan metadata SMILES dan ID senyawa untuk keperluan pelacakan dan Scaffold Split
    df_valid[['standardized_smiles', 'molecule_chembl_id', 'pIC50', 'active']].to_csv(output_smiles_path, index=False)
    
    print(f"Fitur berhasil diekstrak!")
    print(f"Dimensi X (Fitur): {X.shape}")
    print(f"Dimensi y (Label): {y.shape}")
    print(f"File fitur disimpan di:")
    print(f"  - X: {output_x_path}")
    print(f"  - y: {output_y_path}")
    print(f"  - Metadata: {output_smiles_path}")
    
    return True

if __name__ == "__main__":
    extract_features()
