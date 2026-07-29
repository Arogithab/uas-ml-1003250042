from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

def main():
   # =========================================================================
   # TAHAP 1: LOAD DATA MENTAH & SETUP FOLDER
   # =========================================================================
   REPORTS.mkdir(exist_ok=True)
   df_raw = pd.read_csv(ROOT / "data" / "data_asli.csv")

   print("\n" + "=" * 70)
   print(" 📌 1. PEMERIKSAAN WAJIB (SEBELUM PREPROCESSING / DATA MENTAH)")
   print("=" * 70)


   # Pemeriksaan Missing Values (df.isna().sum())
   print("\n[D] Jumlah Nilai Hilang (Missing Values) Per Kolom:")
   print(df_raw.isna().sum())

   # Pemeriksaan Baris Duplikat (df.duplicated().sum())
   print("\n[E] Pemeriksaan Duplikat:")
   print(f"    - Total Baris Duplikat Identik: {df_raw.duplicated().sum()} baris")

   # Ringkasan Statistik Deskriptif (df.describe())
   print("\n[F] Ringkasan Statistik Deskriptif (Seluruh Kolom):")
   print(df_raw.describe(include='all'))

 # Ekstraksi sementara khusus untuk visualisasi fitur numerik
   df_vis = df_raw.copy()
   df_vis['AskPrice_clean'] = pd.to_numeric(
        df_vis['AskPrice'].astype(str).str.replace('₹', '', regex=False).str.replace(',', '', regex=False).str.strip(),
        errors='coerce'
    )
   df_vis['kmDriven_clean'] = pd.to_numeric(
        df_vis['kmDriven'].astype(str).str.replace('km', '', regex=False).str.replace(',', '', regex=False).str.strip(),
        errors='coerce'
    )

   print("\n=== Korelasi fitur numerik dengan harga ===")
   print(df_vis.select_dtypes("number").corr()["AskPrice_clean"].sort_values(ascending=False).round(3))

   # =========================================================================
   # TAHAP 4: GENERASI 4 GRAFIK MANDATORY KE FOLDER REPORTS/
   # =========================================================================
   print("=" * 70)
   print(" 📌 4. MEMBUAT DAN MENYIMPAN 4 GRAFIK MANDATORY KE reports/")
   print("=" * 70)

  #  # Ekstraksi sementara khusus untuk visualisasi fitur numerik
  #  df_vis = df_raw.copy()
  #  df_vis['AskPrice_clean'] = pd.to_numeric(
  #       df_vis['AskPrice'].astype(str).str.replace('₹', '', regex=False).str.replace(',', '', regex=False).str.strip(),
  #       errors='coerce'
  #   )
  #  df_vis['kmDriven_clean'] = pd.to_numeric(
  #       df_vis['kmDriven'].astype(str).str.replace('km', '', regex=False).str.replace(',', '', regex=False).str.strip(),
  #       errors='coerce'
  #   )

   sns.set_theme(style="whitegrid")

   # Grafik 1: Distribusi Target (Histogram + KDE)
   plt.figure(figsize=(8, 5))
   sns.histplot(df_vis['AskPrice_clean'], kde=True, bins=50, color='#2b5c8f')
   plt.title("Grafik 1: Distribusi Target (Harga Mobil / AskPrice)")
   plt.xlabel("Harga Mobil (Rupee)")
   plt.ylabel("Frekuensi")
   plt.tight_layout()
   plt.savefig("reports/1_target_distribution.png", dpi=300)
   plt.close()
   print(" [✓] Grafik 1 disimpan: reports/1_target_distribution.png")

   # Grafik 2: Jumlah Nilai Hilang per Kolom
   plt.figure(figsize=(9, 5))
   df_raw.isna().sum().plot(kind='bar', color='#e74c3c')
   plt.title("Grafik 2: Jumlah Nilai Hilang (Missing Values) per Kolom (Data Mentah)")
   plt.xlabel("Nama Kolom")
   plt.ylabel("Jumlah Nilai Hilang")
   plt.xticks(rotation=45)
   plt.tight_layout()
   plt.savefig("reports/2_missing_values.png", dpi=300)
   plt.close()
   print(" [✓] Grafik 2 disimpan: reports/2_missing_values.png")

   # Grafik 3: Scatter Plot Age vs AskPrice
   plt.figure(figsize=(8, 5))
   sns.scatterplot(data=df_vis, x='Age', y='AskPrice_clean', alpha=0.5, color='#16a085')
   plt.title("Grafik 3: Hubungan Usia Mobil (Age) vs Harga Jual (AskPrice)")
   plt.xlabel("Usia Mobil (Tahun)")
   plt.ylabel("Harga Mobil (Rupee)")
   plt.tight_layout()
   plt.savefig("reports/3_age_vs_price.png", dpi=300)
   plt.close()
   print(" [✓] Grafik 3 disimpan: reports/3_age_vs_price.png")

   # Grafik 4: Heatmap Korelasi Fitur Numerik
   plt.figure(figsize=(7, 5))
   corr = df_vis[['Year', 'Age', 'kmDriven_clean', 'AskPrice_clean']].corr()
   sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
   plt.title("Grafik 4: Heatmap Korelasi Fitur Numerik")
   plt.tight_layout()
   plt.savefig("reports/4_correlation_heatmap.png", dpi=300)
   plt.close()
   print(" [✓] Grafik 4 disimpan: reports/4_correlation_heatmap.png")

   print("\n✅ Prosedur EDA Tahap 2 Selesai! Semua grafik dan keluaran telah siap.")

if __name__ == "__main__":
    main()