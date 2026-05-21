import os
import requests
import pandas as pd
from tqdm import tqdm
import time

def download_dpp4_data(output_path='data/raw_dpp4_data.csv'):
    """
    Downloads bioactivity data for human DPP4 (target ChEMBL ID: CHEMBL284)
    from ChEMBL REST API and saves it to a CSV file.
    """
    print("Mulai mengunduh data bioaktivitas DPP4 (CHEMBL284) dari ChEMBL API...")
    
    # Buat direktori data jika belum ada
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # URL awal API ChEMBL
    base_url = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    
    # Parameter pencarian
    params = {
        "target_chembl_id": "CHEMBL284",
        "standard_type": "IC50",
        "limit": 1000
    }
    
    headers = {
        "User-Agent": "QSAR_DPP4_Research_Agent/1.0"
    }
    
    all_activities = []
    next_url = base_url
    
    # Lakukan request pertama untuk mengetahui jumlah total data
    try:
        response = requests.get(next_url, params=params, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"Gagal melakukan request pertama ke ChEMBL API: {e}")
        return False
        
    page_meta = data.get("page_meta", {})
    total_count = page_meta.get("total_count", 0)
    print(f"Total data bioaktivitas IC50 yang ditemukan: {total_count}")
    
    # Setup progress bar
    pbar = tqdm(total=total_count, desc="Mengunduh data")
    
    # Tambahkan data halaman pertama
    activities = data.get("activities", [])
    all_activities.extend(activities)
    pbar.update(len(activities))
    
    # Dapatkan URL halaman berikutnya
    next_endpoint = page_meta.get("next")
    
    # Looping untuk mengunduh halaman selanjutnya
    while next_endpoint:
        next_url = f"https://www.ebi.ac.uk{next_endpoint}"
        retries = 3
        success = False
        
        while retries > 0:
            try:
                # Parameter sudah ada di next_url, jadi params=None
                response = requests.get(next_url, headers=headers, timeout=30)
                response.raise_for_status()
                data = response.json()
                success = True
                break
            except Exception as e:
                retries -= 1
                print(f"\nError koneksi: {e}. Mencoba kembali ({3-retries}/3)...")
                time.sleep(2)
                
        if not success:
            print("\nGagal mengunduh sisa data karena masalah koneksi.")
            break
            
        activities = data.get("activities", [])
        if not activities:
            break
            
        all_activities.extend(activities)
        pbar.update(len(activities))
        
        # Dapatkan endpoint selanjutnya
        page_meta = data.get("page_meta", {})
        next_endpoint = page_meta.get("next")
        
        # Tambahkan jeda kecil untuk mencegah overload pada server ChEMBL API
        time.sleep(0.5)
        
    pbar.close()
    
    # Konversi ke DataFrame pandas dan filter kolom yang relevan
    if all_activities:
        df = pd.DataFrame(all_activities)
        
        # Daftar kolom yang ingin disimpan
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
        
        # Hanya simpan kolom yang ada di DataFrame
        existing_cols = [col for col in columns_to_keep if col in df.columns]
        df_filtered = df[existing_cols]
        
        # Simpan ke CSV
        df_filtered.to_csv(output_path, index=False)
        print(f"Selesai! Data mentah disimpan di: {output_path} ({len(df_filtered)} baris)")
        return True
    else:
        print("Tidak ada data yang berhasil diunduh.")
        return False

if __name__ == "__main__":
    download_dpp4_data()
