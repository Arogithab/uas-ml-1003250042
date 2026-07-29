# UAS Machine Learning - Prediksi Harga Mobil

Proyek ini bertujuan untuk membangun model Machine Learning (Regresi) untuk memprediksi harga mobil bekas berdasarkan fitur-fitur kendaraan seperti spesifikasi mesin, jarak tempuh, tahun pembuatan, dan kondisi mobil.

## Lingkungan Pengembangan (Versi Package)

* **Python:** 3.14.2
* **scikit-learn:** 1.9.0
* **pandas:** 3.0.5
* **FastAPI:** 0.140.0

## Sumber & Lisensi Data

* **Sumber Data:** [https://www.kaggle.com/datasets/mohitkumar282/used-car-dataset]
* **Lisensi Data:** CC0: Public Domain

## Mengapa Artefak (`data/` & `models/`) Tidak Dikomit?

Artefak data mentah dan model terkompresi (`.joblib`) tidak dimasukkan ke dalam repository (*gitignored*) untuk menjaga ukuran repository tetap ringan, menghindari pembatasan batas ukuran file di Git, serta menerapkan praktik *MLOps* yang baik di mana artefak dipisahkan dari kode sumber.

Penguji dapat memproduksi ulang (*reproduce*) seluruh isi folder `data/` dan `models/` secara mandiri hanya dengan menjalankan script otomatisasi yang telah disediakan (`python src/load_data.py` untuk mengunduh data dan script training untuk menghasilkan model).

---

## Panduan Menjalankan Proyek dari Nol

Ikuti langkah-langkah di bawah ini untuk menyiapkan lingkungan dan menjalankan proyek:

1. Clone Repository
```bash
git clone https://github.com/Arogithab/uas-ml-1003250042.git
cd uas-ml-1003250042

2. Membuat & Mengaktifkan Virtual Environment
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate

3. Install Dependensi
pip install -r requirements.txt

4. Download dan Mneyiapkan Data
python src/load_data.py






## Dokumentasi REST API (Serving)

Aplikasi ini dilengkapi dengan REST API menggunakan FastAPI yang dapat dijalankan secara lokal.

### A. Cara Menjalankan API
```bash
uvicorn app.main:app --reload --port 8000