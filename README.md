# Deteksi Cacat Kain Menggunakan YOLO11n, CBAM, dan Tiling

Repository penelitian deteksi objek untuk mengidentifikasi cacat pada citra kain menggunakan YOLO11n. Penelitian membandingkan model baseline dengan model yang ditambahkan Convolutional Block Attention Module (CBAM), serta menguji pengaruh tiling pada tahap inferensi.

## Dataset

Dataset terdiri dari 300 citra asli dengan tiga kategori utama:

| ID kelas | Kelas | Citra train awal | Citra test |
| --- | --- | ---: | ---: |
| 0 | Hole (lubang) | 70 | 30 |
| 1 | Knot (simpul) | 70 | 30 |
| 2 | Stain (noda) | 70 | 30 |
| | Total | 210 | 90 |

Pada notebook training, 210 citra train dibagi menjadi 168 citra training dan 42 citra validation menggunakan seed 42. Augmentasi rotasi (45°, 90°, 135°, 180°, 225°, 270°, dan 315°) diterapkan hanya pada data training sehingga jumlahnya menjadi 1.344 citra, termasuk citra asli. Data test tetap berjumlah 90 citra dengan 107 objek ground truth (32 hole, 32 knot, dan 43 stain).

## Metode dan skenario pengujian

| Skenario | Model | Tiling |
| --- | --- | --- |
| `baseline_notile` | YOLO11n baseline | Tidak |
| `baseline_tile` | YOLO11n baseline | Ya |
| `cbam_notile` | YOLO11n + CBAM | Tidak |
| `cbam_tile` | YOLO11n + CBAM | Ya |

CBAM ditambahkan setelah blok C2PSA pada backbone. Tiling dilakukan saat inferensi menggunakan potongan 640 × 640 piksel dengan overlap 20%. Prediksi dikembalikan ke koordinat citra asli dan prediksi tumpang tindih disaring menggunakan Non-Maximum Suppression (NMS) per kelas.

## Struktur repository

```text
REPO/
├── README.md
├── Dataset/
│   ├── data.yaml
│   ├── split_summary.txt
│   ├── images/
│   │   ├── train/
│   │   └── test/
│   └── labels/
│       ├── train/
│       └── test/
├── best.pt/
│   ├── Yolov11n_baseline_best.pt
│   └── CBAM_best.pt
├── project-01-yolov11n-baseline.ipynb
├── project-02-yolov11n-cbam.ipynb
├── evaluasi_yolo11_cbam_tiling_final.py
├── gambar_evaluasi_yolov11n/
│   └── preview_evaluasi.jpg
└── hasil_evaluasi_final/
    ├── konfigurasi_evaluasi.json
    ├── ringkasan_empat_skenario.csv
    ├── baseline_notile/
    ├── baseline_tile/
    ├── cbam_notile/
    └── cbam_tile/
```

## Training model

Training dilakukan melalui Kaggle Notebook dengan GPU. Buka notebook baseline atau CBAM, tambahkan dataset sebagai input Kaggle, sesuaikan `SOURCE` dan `DATASET_ROOT` dengan lokasi dataset, lalu jalankan cell secara berurutan. Notebook melakukan pembagian train/validation dan augmentasi sebelum training.

Konfigurasi training kedua model:

| Parameter | Nilai |
| --- | --- |
| Epoch maksimum | 100 |
| Image size | 640 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate awal | 0.001 |
| Patience | 20 |
| Seed | 42 |

Notebook CBAM menggunakan Ultralytics 8.4.174; notebook baseline tidak mengunci versi pada perintah instalasinya.

## Cara menjalankan evaluasi

Buka terminal di root repository. Lingkungan evaluasi yang tercatat menggunakan Python 3.12.6, Ultralytics 8.4.164, NumPy 2.2.0, dan OpenCV 4.10.0.

```bash
python -m venv .venv
```

Aktifkan virtual environment (Windows PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Instal dependensi:

```bash
python -m pip install ultralytics==8.4.164 numpy==2.2.0 opencv-python==4.10.0.84
```

Versi paket OpenCV di atas merupakan pilihan instalasi yang sesuai dengan versi OpenCV 4.10.0 yang tercatat; build paket aslinya tidak tercatat.

Ubah bagian `UBAH PATH DI SINI` dalam `evaluasi_yolo11_cbam_tiling_final.py`, karena path bawaan masih mengarah ke komputer asal:

```python
MODELS = {
    "baseline": "best.pt/Yolov11n_baseline_best.pt",
    "cbam": "best.pt/CBAM_best.pt",
}
TEST_IMAGES = "Dataset/images/test"
TEST_LABELS = "Dataset/labels/test"
DATA_YAML = "Dataset/data.yaml"
```

Sesuaikan juga `path:` dalam `Dataset/data.yaml` dengan path absolut folder `Dataset` pada komputer masing-masing. Folder validation dibuat oleh notebook training, bukan disertakan dalam dataset asli repository ini. Jika menggunakan validasi Ultralytics, pastikan YAML dan seluruh split yang diperlukan tersedia.

Pengaturan `SKENARIO_AKTIF = None` menjalankan empat skenario; `INTERAKTIF = False` menjalankan evaluasi tanpa jeda interaktif. Jalankan:

```bash
python evaluasi_yolo11_cbam_tiling_final.py
```

Script saat ini menggunakan `OUTPUT_DIR = "hasil_evaluasi_final2"`, sehingga hasil baru terpisah dari hasil evaluasi yang disertakan.

## Konfigurasi evaluasi

| Parameter | Nilai |
| --- | --- |
| Ukuran input | 640 |
| Confidence untuk AP | 0.001 |
| Confidence operasional | 0.25 |
| IoU pencocokan | 0.50 |
| IoU NMS model | 0.70 |
| Ukuran tile | 640 × 640 |
| Overlap tile | 20% |
| IoU NMS antar-tile | 0.50 |
| Maksimum deteksi | 300 |

## Hasil evaluasi

Hasil berikut diambil dari [ringkasan empat skenario](hasil_evaluasi_final/ringkasan_empat_skenario.csv), dalam persen.

| Skenario | Precision (macro) | Recall (macro) | F1 (macro) | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline tanpa tiling | 68.94 | 75.34 | 71.46 | **74.41** | 31.59 |
| Baseline dengan tiling | 56.04 | 69.86 | 61.48 | 59.57 | 24.59 |
| CBAM tanpa tiling | **70.79** | **77.16** | **73.47** | 73.59 | **33.40** |
| CBAM dengan tiling | 51.65 | 69.86 | 58.82 | 61.56 | 27.32 |

Precision, recall, dan F1 dihitung pada confidence 0.25. AP dihitung secara manual oleh program evaluasi dan tidak otomatis identik dengan hasil `model.val()` Ultralytics.

Pada konfigurasi yang diuji, CBAM tanpa tiling menghasilkan precision, recall, F1, dan mAP50–95 tertinggi, sedangkan baseline tanpa tiling menghasilkan mAP50 tertinggi. Tiling tidak meningkatkan metrik agregat tersebut dibandingkan masing-masing model tanpa tiling. Temuan ini terbatas pada dataset dan konfigurasi pengujian yang digunakan.

Setiap folder skenario memuat `per_gambar.csv`, `per_objek.csv`, `rekap_per_kelas.csv`, serta folder `preview/` berisi visualisasi hasil deteksi. Konfigurasi pengujian tersimpan dalam [konfigurasi_evaluasi.json](hasil_evaluasi_final/konfigurasi_evaluasi.json).

## Contoh visualisasi

![Preview evaluasi deteksi cacat kain](gambar_evaluasi_yolov11n/preview_evaluasi.jpg)

## Catatan reproduksibilitas dan penggunaan

- Bobot model tersedia untuk evaluasi tanpa mengulang training.
- Path lokal dan Kaggle perlu disesuaikan sebelum menjalankan program.
- Hasil yang ditampilkan merupakan hasil CSV yang disertakan, bukan hasil eksekusi ulang script. Versi script saat ini mungkin berbeda dari versi yang menghasilkan CSV tersebut.
- Hak distribusi dataset dan lisensi repository belum dinyatakan dalam berkas yang disertakan. Pastikan izin penggunaan dan distribusi sebelum mempublikasikan dataset atau bobot model.
