from pathlib import Path
import pandas as pd

# URL dataset contoh (misal: Digunakan dataset regresi harga mobil dari repository publik)
DATA_URL = "https://raw.githubusercontent.com/Arogithab/my-datasets/refs/heads/main/used_car_dataset.csv"


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT_PATH = DATA / "data_asli.csv"

DATA.mkdir(exist_ok=True)

def load_data():
    # Pastikan folder data/ ada
    DATA.mkdir(exist_ok=True)
    
    print(f"Mengunduh dataset dari {DATA_URL}...")
    df = pd.read_csv(DATA_URL)
    
    # Simpan dataset mentah ke data/
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Dataset berhasil disimpan ke: {OUTPUT_PATH}\n")
    
    # Ringkasan Dataset sesuai instruksi
    print("=" * 40)
    print("RINGKASAN DATASET MENTAH")
    print("=" * 40)
    print(f"Jumlah Baris  : {df.shape[0]}")
    print(f"Jumlah Kolom : {df.shape[1]}")
    print("\nTipe Tiap Kolom:")
    print(df.dtypes)
    print("\nJumlah Nilai Hilang (Missing Values) Per Kolom:")
    print(df.isnull().sum())
    print("=" * 40)

if __name__ == "__main__":
    load_data()