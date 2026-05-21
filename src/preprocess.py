import pandas as pd
import numpy as np
import os
from rdkit import Chem
from rdkit.Chem.SaltRemover import SaltRemover

def standardize_smiles(smiles):
    """
    Standardizes a SMILES string:
    - Parses SMILES to RDKit Mol object.
    - Removes salts/solvents by keeping only the largest fragment.
    - Returns canonical SMILES.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Hapus garam dengan mengambil fragmen terbesar
        if '.' in smiles:
            fragments = Chem.GetMolFrags(mol, asMols=True)
            if fragments:
                # Pilih fragmen dengan jumlah atom berat terbanyak
                largest_fragment = max(fragments, key=lambda x: x.GetNumHeavyAtoms())
                mol = largest_fragment
        
        # Konversi kembali ke canonical SMILES (menjaga stereokimia)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None

def preprocess_data(input_path='data/raw_dpp4_data.csv', output_path='data/cleaned_dpp4_data.csv', threshold_ic50=1000.0):
    """
    Cleans the raw ChEMBL data, standardizes SMILES, groups duplicates,
    calculates pIC50, and labels compounds as active (1) or inactive (0).
    """
    print(f"Mulai pemrosesan data dari: {input_path}...")
    
    if not os.path.exists(input_path):
        print(f"File input {input_path} tidak ditemukan!")
        return False
        
    df = pd.read_csv(input_path)
    print(f"Jumlah baris awal: {len(df)}")
    
    # 1. Filter awal: hapus baris tanpa SMILES atau nilai aktivitas
    df = df.dropna(subset=['canonical_smiles'])
    print(f"Setelah menghapus baris tanpa SMILES: {len(df)}")
    
    # 2. Filter tipe pengujian dan relasi standard
    # Kita fokus pada standard_type = IC50 dan relation '=' untuk mendapatkan nilai pasti
    df = df[df['standard_type'] == 'IC50']
    df = df[df['standard_relation'] == '=']
    print(f"Setelah memfilter standard_type='IC50' dan standard_relation='=': {len(df)}")
    
    # 3. Filter unit
    # Standarkan unit ke nM. Jika ada unit 'ug/ml', kita bisa abaikan untuk menyederhanakan,
    # karena sebagian besar data ChEMBL menggunakan nM. Let's filter only 'nM'.
    df = df[df['standard_units'] == 'nM']
    print(f"Setelah memfilter standard_units='nM': {len(df)}")
    
    # Konversi nilai ke float
    df['standard_value'] = pd.to_numeric(df['standard_value'], errors='coerce')
    df = df.dropna(subset=['standard_value'])
    df = df[df['standard_value'] > 0]
    
    # 4. Hitung pIC50
    # pIC50 = 9 - log10(IC50_nM)
    # Jika pchembl_value sudah ada, kita bisa menggunakannya atau menghitung ulang untuk konsistensi.
    # Lebih aman menghitung ulang dari standard_value (dalam nM).
    df['pIC50'] = 9.0 - np.log10(df['standard_value'])
    
    # 5. Standardisasi SMILES menggunakan RDKit
    print("Menstandarkan struktur kimia SMILES (penghapusan garam dan kanonikalisasi)...")
    df['standardized_smiles'] = df['canonical_smiles'].apply(standardize_smiles)
    df = df.dropna(subset=['standardized_smiles'])
    print(f"Setelah standardisasi SMILES: {len(df)}")
    
    # 6. Menangani senyawa duplikat
    # Jika ada beberapa pengujian untuk senyawa yang sama (berdasarkan standardized_smiles),
    # kita ambil median nilai pIC50.
    print("Menggabungkan data duplikat (menggunakan median pIC50)...")
    grouped = df.groupby('standardized_smiles').agg({
        'molecule_chembl_id': 'first',
        'pIC50': 'median'
    }).reset_index()
    
    # Hitung kembali standard_value (IC50 nM) dari median pIC50 untuk referensi
    grouped['IC50_nM'] = 10 ** (9.0 - grouped['pIC50'])
    
    # 7. Pelabelan Biner (Klasifikasi)
    # Label 1 (Aktif) jika IC50 <= threshold_ic50 (atau pIC50 >= -log10(threshold*10^-9))
    # Untuk threshold = 1000 nM, pIC50 >= 6.0
    threshold_pic50 = 9.0 - np.log10(threshold_ic50)
    grouped['active'] = (grouped['pIC50'] >= threshold_pic50).astype(int)
    
    print(f"Jumlah senyawa unik setelah penggabungan duplikat: {len(grouped)}")
    print(f"Jumlah senyawa Aktif (1): {sum(grouped['active'] == 1)}")
    print(f"Jumlah senyawa Tidak Aktif (0): {sum(grouped['active'] == 0)}")
    
    # Simpan ke CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    grouped.to_csv(output_path, index=False)
    print(f"Selesai! Data bersih disimpan di: {output_path}")
    return True

if __name__ == "__main__":
    preprocess_data()
