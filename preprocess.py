import pandas as pd
import numpy as np
import os
import logging
from rdkit import Chem

def standardize_smiles(smiles):
    """
    Menstandarkan representasi string SMILES dari struktur kimia:
    - Melakukan parsing SMILES ke objek RDKit Molecule.
    - Menghilangkan garam/pelarut (salt removal) dengan hanya menyisakan fragmen molekul terbesar.
    - Mengembalikan string SMILES kanonik RDKit.
    
    Parameter:
    smiles (str): String SMILES masukan.
    
    Return:
    str: SMILES kanonik standar atau None jika parsing gagal.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Penanganan struktur campuran (misal: garam/pelarut) dengan mengambil fragmen dengan atom berat terbanyak
        if '.' in smiles:
            fragments = Chem.GetMolFrags(mol, asMols=True)
            if fragments:
                largest_fragment = max(fragments, key=lambda x: x.GetNumHeavyAtoms())
                mol = largest_fragment
        
        # Konversi kembali ke canonical SMILES untuk konsistensi struktur kimia
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception as e:
        logging.warning(f"Gagal menstandarkan SMILES '{smiles}': {e}")
        return None

def preprocess_data(input_path='data/raw_dpp4_data.csv', output_path='data/cleaned_dpp4_data.csv', threshold_ic50=1000.0):
    """
    Melakukan kurasi dan pembersihan data bioaktivitas mentah:
    1. Membuang baris tanpa SMILES atau nilai aktivitas.
    2. Memfilter data agar hanya memuat tipe pengujian IC50 dengan relasi pasti ('=') dan unit 'nM'.
    3. Menghitung nilai pIC50 dari nilai IC50 (pIC50 = 9 - log10(IC50)).
    4. Menstandarkan struktur kimia SMILES.
    5. Menyatukan senyawa duplikat dengan mengambil nilai median pIC50.
    6. Memberikan label biner (1 untuk aktif, 0 untuk inaktif) berdasarkan ambang batas.
    
    Parameter:
    input_path (str): Lokasi file CSV data mentah.
    output_path (str): Lokasi file CSV data bersih keluaran.
    threshold_ic50 (float): Ambang batas IC50 dalam nM (default: 1000 nM).
    
    Return:
    bool: True jika berhasil, False jika gagal.
    """
    logging.info(f"Mulai pemrosesan data dari: {input_path}...")
    
    if not os.path.exists(input_path):
        logging.error(f"File input {input_path} tidak ditemukan!")
        return False
        
    df = pd.read_csv(input_path)
    logging.info(f"Jumlah baris awal data mentah: {len(df)}")
    
    # 1. Hapus baris yang tidak memiliki canonical SMILES
    df = df.dropna(subset=['canonical_smiles'])
    logging.info(f"Setelah menghapus baris tanpa SMILES: {len(df)}")
    
    # 2. Filter tipe pengujian (fokus pada IC50 dengan relasi pasti '=')
    df = df[df['standard_type'] == 'IC50']
    df = df[df['standard_relation'] == '=']
    logging.info(f"Setelah memfilter standard_type='IC50' dan standard_relation='=': {len(df)}")
    
    # 3. Filter unit satuan (fokus pada nM)
    df = df[df['standard_units'] == 'nM']
    logging.info(f"Setelah memfilter standard_units='nM': {len(df)}")
    
    # Konversi nilai IC50 ke tipe data numerik
    df['standard_value'] = pd.to_numeric(df['standard_value'], errors='coerce')
    df = df.dropna(subset=['standard_value'])
    df = df[df['standard_value'] > 0]
    
    # 4. Perhitungan pIC50
    # pIC50 didefinisikan sebagai -log10(IC50 dalam Molar). Karena unit kita adalah nM (10^-9 M):
    # pIC50 = -log10(IC50 * 10^-9) = 9 - log10(IC50_nM)
    df['pIC50'] = 9.0 - np.log10(df['standard_value'])
    
    # 5. Standardisasi Struktur Kimia SMILES menggunakan RDKit
    logging.info("Menstandarkan struktur kimia SMILES (penghapusan garam dan kanonikalisasi)...")
    df['standardized_smiles'] = df['canonical_smiles'].apply(standardize_smiles)
    df = df.dropna(subset=['standardized_smiles'])
    logging.info(f"Setelah standardisasi struktur kimia: {len(df)}")
    
    # 6. Menangani Senyawa Duplikat
    # Beberapa pengujian terpisah mungkin menguji senyawa yang sama.
    # Kita mengelompokkan senyawa berdasarkan standardized_smiles dan mengambil MEDIAN nilai pIC50.
    logging.info("Menggabungkan data duplikat (menggunakan median pIC50)...")
    grouped = df.groupby('standardized_smiles').agg({
        'molecule_chembl_id': 'first',
        'pIC50': 'median'
    }).reset_index()
    
    # Hitung kembali perkiraan nilai IC50 (nM) dari median pIC50 sebagai referensi
    grouped['IC50_nM'] = 10 ** (9.0 - grouped['pIC50'])
    
    # 7. Pelabelan Biner untuk Klasifikasi
    # Senyawa dikategorikan Aktif (1) jika IC50 <= threshold (atau pIC50 >= threshold_pic50)
    # Untuk threshold = 1000 nM, maka threshold pIC50 = 6.0
    threshold_pic50 = 9.0 - np.log10(threshold_ic50)
    grouped['active'] = (grouped['pIC50'] >= threshold_pic50).astype(int)
    
    logging.info(f"Jumlah senyawa unik setelah penggabungan duplikat: {len(grouped)}")
    logging.info(f"Jumlah senyawa Aktif (1, IC50 <= {threshold_ic50} nM): {sum(grouped['active'] == 1)}")
    logging.info(f"Jumlah senyawa Inaktif (0, IC50 > {threshold_ic50} nM): {sum(grouped['active'] == 0)}")
    
    # Simpan hasil pemrosesan
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    grouped.to_csv(output_path, index=False)
    logging.info(f"Selesai! Data bersih berhasil disimpan di: {output_path}")
    return True

if __name__ == "__main__":
    # Inisialisasi logging lokal
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    preprocess_data()
