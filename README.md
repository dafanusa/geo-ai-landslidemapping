# Deteksi Longsor U-Net

Aplikasi web berbasis **Streamlit** untuk mendeteksi indikasi area longsor dari citra satelit atau udara RGB menggunakan model segmentasi semantik **U-Net** (`UNet_Landslide`, TensorFlow/Keras 3) yang dilatih pada dataset CAS wilayah Lombok dan Palu.

## Fitur Utama

1. **Beranda:** Ringkasan sistem, alur penggunaan 4 langkah, metrik evaluasi data uji (dibaca langsung dari CSV), serta disclaimer penggunaan.
2. **Deteksi** menerima 1–30 citra JPG, PNG, atau TIFF sekaligus (maksimal 20 MB per citra). Unggah berkas koordinat dengan nama dasar yang sama di area unggah yang sama. Berkas pendamping tidak dihitung sebagai citra. Pengaturan ambang probabilitas, resolusi piksel, dan wilayah berlaku untuk seluruh pilihan.
   - Satu citra menampilkan pratinjau. Klik **Proses Citra** untuk melihat citra asli, mask, overlay, heatmap, statistik, dan unduhan hasil.
   - Beberapa citra menampilkan daftar berkas. Klik **Proses N Citra** untuk melihat progres, status masing-masing berkas, grafik perbandingan, galeri hasil, dan unduhan CSV, ZIP, serta PDF gabungan.
   - Perubahan daftar unggahan mengosongkan hasil sebelumnya di halaman Deteksi dan Peta Interaktif.
3. **Peta Interaktif & Analisis Terrain:** Peta Folium (`650 px`) dengan basemap citra satelit (`Esri World Imagery`), layer terrain DEM opsional (Elevasi, Hillshade, Kemiringan Lereng 5 kelas, Zona Kerawanan indikatif berbasis lereng, Kontur elevasi), batas wilayah studi (`Lombokt.shp` dan `Palu.shp`), klik titik & profil elevasi 2 titik (Plotly), statistik zonal per wilayah (`km²` di UTM), overlay spasial hasil deteksi bergeoreferensi terhadap kelas lereng, tabel koordinat manual batch + CSV, dan marker cluster.
4. **Galeri Sampel:** Eksplorasi sampel dataset (`Dataset Longsor/` lokal atau fallback otomatis `sample_data/` di cloud) beserta ground truth, prediksi model, overlay, Dice, IoU, peta kesalahan TP/FP/FN/TN, dan penanda `Data Test` bila `test_split.csv` tersedia.
5. **Evaluasi Model:** Menampilkan metrik evaluasi dari `unet_aug_metrics.csv`, grafik pelatihan (`training_history_aug.csv`), dan penjelasan ringkas tiap metrik.
6. **Tentang:** Dokumentasi arsitektur U-Net, fungsi loss (`BCE + Dice`), dataset CAS, split data `70/15/15`, dan keterbatasan model.

## Struktur Proyek

```text
website_machinelearning/
├── app.py                        # Entry point & navigasi st.navigation / st.Page
├── .streamlit/
│   └── config.toml               # Tema light minimalis & maxUploadSize
├── core/
│   ├── config.py                 # Konstanta, palet warna, path toleran huruf/spasi
│   ├── detection_views.py        # Hasil deteksi tunggal dan gabungan beserta ekspor
│   ├── inference.py              # Load model, validasi citra, inferensi, visualisasi
│   ├── metrics.py                # Parser fleksibel CSV metrik & riwayat training
│   ├── geo_utils.py              # Shapefile, GeoTIFF bounds, koordinat manual, Folium
│   ├── report.py                 # Pembuat laporan PDF (fpdf2) di memori (BytesIO)
│   └── ui.py                     # CSS minimalis, kartu metrik, disclaimer, helper Plotly
├── pages/
│   ├── 1_beranda.py
│   ├── 2_deteksi.py
│   ├── 4_peta_interaktif.py
│   ├── 5_galeri_sampel.py
│   ├── 6_evaluasi_model.py
│   └── 7_tentang.py
├── models/                       # Atau Models/ (pencarian folder bersifat case-insensitive)
│   ├── unet_aug_best.keras
│   ├── unet_aug_metrics.csv
│   └── training_history_aug.csv
├── sample_data/                  # Subset kecil dataset + shapefile untuk deployment cloud
├── scripts/
│   └── make_sample_data.py       # Menyalin ~10 pasang sampel per wilayah + shapefile
├── tests/
│   └── test_inference.py         # Pengujian pytest unit & integrasi
├── requirements.txt
├── .gitignore
└── README.md
```

## Menyiapkan `models/` dan `sample_data/`

1. Pastikan folder `models/` (atau `Models/`) berisi:
   - `unet_aug_best.keras`
   - `unet_aug_metrics.csv`
   - `training_history_aug.csv`
2. Jika menjalankan dari repositori lokal dengan folder penuh `Dataset Longsor/`, buat subset `sample_data/` untuk deployment dengan perintah:

```bash
python scripts/make_sample_data.py
```

Skrip ini mengambil ~10 pasang `img/`, `label/`, dan `mask/` per wilayah (`Lombok` dan `palu`) dari partisi *test* (`test_split.csv`) beserta berkas shapefile `study areas shp/` ke dalam `sample_data/`. Folder penuh `Dataset Longsor/` sudah dikecualikan di `.gitignore` agar tidak ter-commit ke GitHub.

Galeri memakai probabilitas U-Net dari `sample_data/predictions.npz` jika model dan input sampel cocok. Setelah mengganti model atau sampel, jalankan `python scripts/make_gallery_cache.py` untuk memperbarui berkas ini. Sampel yang belum tersimpan tetap diproses langsung oleh model. Perubahan threshold memakai probabilitas yang sama.

### Menyiapkan Layer Terrain DEM (Opsional)

Layer terrain pada **Peta Interaktif** berdiri sendiri sebagai konteks spasial (model U-Net tidak memakai DEM sebagai input):

1. Unduh data **DEMNAS** (format GeoTIFF `.tif`, umumnya `EPSG:4326`, satuan meter; ukuran berkas mentah biasanya puluhan hingga ratusan MB per lembar peta) dari portal **Badan Informasi Geospasial (BIG)**.
2. Letakkan satu atau beberapa lembar `.tif` ke folder `Dataset Longsor/DEMNAS/` (atau `sample_data/dem/`). Pemetaan wilayah dilakukan otomatis berdasarkan tumpang-tindih poligon shapefile (`Lombokt.shp` / `Palu.shp`), bukan dari nama file.
3. Jangan meng-commit GeoTIFF DEM mentah ke GitHub (sudah diblokir di `.gitignore`). Untuk deployment ke Streamlit Cloud, jalankan perintah berikut untuk membuat cache turunan ringan (PNG RGBA, kontur/metadata JSON, dan grid terkompresi sekitar 1–4 MB per wilayah):

```bash
python scripts/make_dem_cache.py
```

Jika data DEM maupun cache-nya belum tersedia, halaman Peta Interaktif tetap berfungsi normal dengan menampilkan kartu petunjuk penyiapan DEM.

### Deteksi Otomatis Georeferensi & Arti Status

Setiap citra yang diunggah di halaman **Deteksi** diperiksa metadata lokasinya oleh `core/geo_check.py` (mendukung GeoTIFF, world file `.tfw/.tifw/.wld + .prj`, GCP/RPC, dan EXIF GPS):

| Status | Lencana UI | Arti & Perilaku di Peta / Ekspor |
| :--- | :--- | :--- |
| `georeferenced` | **Bergeoreferensi** (hijau) | Memiliki CRS dan *transform* valid (atau world file + `.prj`). Overlay mask, poligon vektor `EPSG:4326` (GeoJSON, Shapefile ZIP, KML, CSV), dan luas (ha) dihitung otomatis di lokasi aslinya. |
| `gcps` / `rpc` | **Perlu pemrosesan** (kuning) | Hanya menyimpan titik kontrol (GCP) atau koefisien RPC sehingga perlu orthorektifikasi/*warp* sebelum di-overlay ke peta; ekspor poligon memakai koordinat piksel. |
| `exif_gps` | **Hanya titik kamera (EXIF)** (biru) | Hanya memiliki titik posisi kamera dari EXIF JPEG/TIFF. Ditampilkan sebagai penanda titik tunggal di peta, bukan overlay piksel. |
| `none` | **Tanpa koordinat** (abu-abu) | Citra tidak memiliki informasi lokasi (mis. tile CAS mentah). Deteksi dan ekspor poligon koordinat piksel tetap berjalan; lokasi tidak ditebak dan tidak tampil di peta kecuali pengguna menandainya manual lewat CSV atau klik peta (`posisi perkiraan`). |
| `invalid` | **Tidak valid** (merah) | Berkas rusak atau bukan citra yang dapat dibuka. |
| Tag `GEOREFERENCE=SIMULATED_FOR_DEMO` | **SIMULASI** (oranye) | Ditampilkan bersama lencana status dan label `KOORDINAT SIMULASI (demo)` di UI, popup peta, ekspor vektor, serta laporan PDF. |

## Menjalankan Secara Lokal

Disarankan menggunakan **Python 3.11**:

```bash
# 1. Buat dan aktifkan virtual environment (opsional, disarankan)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Instal dependensi
pip install -r requirements.txt

# 3. Jalankan pengujian (opsional)
pytest -v

# 4. Jalankan aplikasi Streamlit
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Pastikan berkas `models/unet_aug_best.keras` (atau `Models/unet_aug_best.keras`, ~93 MB), `unet_aug_metrics.csv`, `training_history_aug.csv`, dan folder `sample_data/` ikut terdorong ke repositori GitHub Anda (sementara `Dataset Longsor/` tetap diabaikan oleh `.gitignore`).
   - *Catatan:* Apabila ukuran berkas `.keras` Anda melebihi 100 MB di proyek lain, gunakan Git LFS; untuk `unet_aug_best.keras` (~93,5 MB), berkas masih berada di bawah batas 100 MB GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan pilih **Create app**.
3. Hubungkan repositori GitHub, pilih cabang (*branch*), dan setel **Main file path** ke `app.py`.
4. Klik **Advanced settings**, lalu pilih versi **Python 3.11**.
5. Klik **Deploy** dan tunggu proses instalasi `requirements.txt` selesai.

## Peringatan Penggunaan

> Model dilatih hanya pada data Lombok dan Palu (citra CAS, RGB). Hasil pada wilayah lain, sumber citra, resolusi, atau kondisi awan/bayangan yang berbeda bersifat indikatif dan belum divalidasi. Bukan untuk keputusan mitigasi bencana tanpa verifikasi lapangan.
