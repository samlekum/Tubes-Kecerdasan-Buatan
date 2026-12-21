# Klasifikasi Gangguan Saluran Listrik Tiga Fasa dengan k-NN

Input: arus (Ia, Ib, Ic) dan tegangan (Va, Vb, Vc) satu cuplikan. Output: jenis gangguan.

## Dataset
`Data/classData.csv`, 7861 baris, label biner G C B A (6 kelas).
Sumber: https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification

## Cara menjalankan (Python 3.12 atau 3.13, dari folder utama)
    py -m pip install -r requirements.txt
    py model\01_cek_data.py
    py model\02_latih_evaluasi.py
    py model\03_eksperimen.py
    py model\04_uji_manual.py           # tampilkan sampel, lalu hitung manual
    py model\04_uji_manual.py --hasil   # setelah hitungan manual selesai
    py predict.py                       # opsional, input manual

Semua keluaran ada di `output/` (ditimpa setiap dijalankan ulang). Seed utama 42; uji stabilitas 42, 0, 1, 2, 3.

## Struktur
| File | Fungsi |
|---|---|
| model/common.py | data, fitur, split, pipeline, grid, metrik, penyimpanan |
| model/augment.py | rotasi fasa |
| model/01_cek_data.py | kualitas data, statistik, distribusi kelas |
| model/02_latih_evaluasi.py | pemilihan k, evaluasi uji, kesalahan, kepentingan fitur, simpan model |
| model/03_eksperimen.py | 5 seed, ablasi, split per blok, lintas fasa, kemiripan train-test |
| model/04_uji_manual.py | kasus uji untuk verifikasi manual |
| predict.py | prediksi satu sampel |
| manual/ | lembar dan hasil hitung manual |

## Implementasi
Memakai library: StandardScaler, KNeighborsClassifier, GridSearchCV, metrik (scikit-learn).
Ditulis sendiri: rotasi fasa, fitur logI0, split per blok, pembagian fold per baris asli/potongan.

## Metode
Split 80:20 berstratifikasi dilakukan sebelum augmentasi. Scaler ada di dalam pipeline (fit hanya pada data latih).
k, bobot, dan metrik dipilih dengan 5-fold CV pada data latih.

## Batasan
- Data simulasi; kombinasi fasa lain hanya hasil rotasi, bukan data ukur.
- Sampel berurutan sangat mirip, sehingga split acak cenderung optimistis. Lihat hasil split per blok.
- Fitur logI0 dipilih setelah melihat distribusi seluruh data. Secara teori arus urutan nol gangguan tiga fasa
  seimbang mendekati nol dengan atau tanpa ground, jadi pemisahan LLL/LLLG bisa bergantung pada simulator.
