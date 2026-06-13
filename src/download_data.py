import os
import requests
import pandas as pd
from tqdm import tqdm
import time
import logging

def download_dpp4_data(output_path='data/raw_dpp4_data.csv'):
    """
    Mengunduh data bioaktivitas untuk target manusia DPP4 (ChEMBL ID: CHEMBL284)
    dari REST API ChEMBL dan menyimpannya ke file CSV.
    
    Parameter:
    output_path (str): Path lokasi penyimpanan file CSV keluaran.
    
    Return:
    bool: True jika berhasil, False jika gagal.
    """
    logging.info("Mulai mengunduh data bioaktivitas DPP4 (CHEMBL284) dari ChEMBL API...")
    
    # Buat direktori data jika belum ada di dalam workspace
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # URL dasar REST API ChEMBL untuk data aktivitas bioaktif
    base_url = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    
    # Parameter query API: mencari target DPP4, tipe bioaktivitas IC50, dan limit 1000 data per halaman
    params = {
        "target_chembl_id": "CHEMBL284",
        "standard_type": "IC50",
        "limit": 1000
    }
    
    # Header user agent untuk mengidentifikasi request ke server ChEMBL
    headers = {
        "User-Agent": "QSAR_DPP4_Research_Agent/1.0"
    }
    
    all_activities = []
    next_url = base_url
    
    # Lakukan request pertama ke server untuk menginisialisasi unduhan dan mendapatkan total jumlah data
    try:
        response = requests.get(next_url, params=params, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        logging.error(f"Gagal melakukan request pertama ke ChEMBL API: {e}")
        return False
        
    page_meta = data.get("page_meta", {})
    total_count = page_meta.get("total_count", 0)
    logging.info(f"Total data bioaktivitas IC50 yang ditemukan di database: {total_count}")
    
    # Setup progress bar visual di terminal
    pbar = tqdm(total=total_count, desc="Mengunduh data")
    
    # Tambahkan data dari halaman pertama ke dalam list
    activities = data.get("activities", [])
    all_activities.extend(activities)
    pbar.update(len(activities))
    
    # Dapatkan URL endpoint untuk halaman berikutnya (pagination)
    next_endpoint = page_meta.get("next")
    
    # Looping terus sampai semua halaman data terunduh (next_endpoint bernilai None)
    while next_endpoint:
        next_url = f"https://www.ebi.ac.uk{next_endpoint}"
        retries = 3
        success = False
        
        # Penanganan error koneksi dengan mekanisme coba kembali (retry) hingga 3 kali
        while retries > 0:
            try:
                # Parameter halaman berikutnya sudah ada di next_url dari API, jadi params=None
                response = requests.get(next_url, headers=headers, timeout=30)
                response.raise_for_status()
                data = response.json()
                success = True
                break
            except Exception as e:
                retries -= 1
                logging.warning(f"Error koneksi: {e}. Mencoba kembali ({3-retries}/3) dalam 2 detik...")
                time.sleep(2)
                
        if not success:
            logging.error("Gagal mengunduh sisa data karena masalah koneksi internet.")
            break
            
        activities = data.get("activities", [])
        if not activities:
            break
            
        all_activities.extend(activities)
        pbar.update(len(activities))
        
        # Dapatkan endpoint untuk halaman selanjutnya
        page_meta = data.get("page_meta", {})
        next_endpoint = page_meta.get("next")
        
        # Jeda 0.5 detik untuk mematuhi etika API agar tidak membebani server ChEMBL (rate limiting)
        time.sleep(0.5)
        
    pbar.close()
    
    # Konversi data mentah JSON ke DataFrame pandas dan pilih kolom penting
    if all_activities:
        df = pd.DataFrame(all_activities)
        
        # Kolom penting untuk analisis QSAR dan pemodelan machine learning
        columns_to_keep = [
            'molecule_chembl_id',
            'canonical_smiles',
            'standard_type',
            'standard_relation',
            'standard_value',
            'standard_units',
            'pchembl_value',
            'activity_id',
            'assay_chembl_id',
            'target_chembl_id'
        ]
        
        # Pastikan kolom-kolom tersebut benar-benar ada di data terunduh sebelum difilter
        existing_cols = [col for col in columns_to_keep if col in df.columns]
        df_filtered = df[existing_cols]
        
        # Simpan DataFrame ke CSV
        df_filtered.to_csv(output_path, index=False)
        logging.info(f"Selesai! Data mentah berhasil disimpan di: {output_path} ({len(df_filtered)} baris)")
        return True
    else:
        logging.error("Tidak ada data yang berhasil diunduh.")
        return False

if __name__ == "__main__":
    # Inisialisasi logging lokal jika skrip ini dijalankan secara mandiri
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    download_dpp4_data()
