# Peta template ke hasil program

| Bagian template | Ambil dari |
|---|---|
| Deskripsi Masalah | tulis sendiri; referensi awal di bawah |
| Dataset | README, `data_kualitas.csv`, `data_statistik.csv`, `data_distribusi_kelas.csv/.png` |
| Preprocessing | urutan: baca data, bentuk label, split 80:20, augmentasi data latih, logI0, standardisasi |
| Klasifikasi | `common.py`, `cv_semua_kombinasi.csv`, `cv_pemilihan_k.png` |
| Kriteria dan baseline | baseline kelas mayoritas; metrik utama F1 macro. Kriteria gagal ditentukan kelompok |
| Kasus uji manual | `manual/LEMBAR_HITUNG_MANUAL.md` |
| Verifikasi (Tabel 2) | hitungan manual vs `uji_manual_program.csv` dan `uji_manual_skala.csv` |
| Checklist (Tabel 3) | tabel di bawah |
| Hasil (Tabel 4) | `hasil_test.csv`, `seed_ringkasan.csv`, `report_test.csv`, `confusion_test.png` |
| Validasi terhadap masalah | `prediksi_salah.csv`, `kepentingan_fitur.png`, `hasil_blok.csv`, `confusion_blok.png`, `lintas_fasa.csv` |
| Temuan dan perbaikan | `ablasi.csv`, `kemiripan_train_test.csv`, log di bawah |

Semua file hasil ada di `output/`.

## Bukti checklist (cek sendiri sebelum diisi)
| Butir | Status | Bukti |
|---|---|---|
| Split sebelum preprocessing, stratified 80:20 | Ya | `common.split_random` |
| Fit normalisasi hanya pada data latih | Ya | `common.pipeline` |
| Tidak ada duplikat di train dan test | Ya | `data_kualitas.csv` (hampir kembar tetap ada, lihat `kemiripan_train_test.csv`) |
| Hyperparameter tanpa data uji | Ya | `common.tune` |
| Dibandingkan baseline | Ya | `hasil_test.csv` |
| Metrik sesuai sebaran kelas | Ya | F1, precision, recall macro |
| Diulang beberapa seed | Ya | `seed_ringkasan.csv` |
| Klastering | Tidak relevan | tugas klasifikasi |

## Perubahan yang disarankan AI (Claude), bahan Log Keputusan AI
Isi keputusan dan alasan kelompok sendiri. Tambahkan juga pemakaian AI sebelumnya.

| No | Perubahan | Bukti | Keputusan kelompok |
|---|---|---|---|
| 1 | Uji generalisasi lama (akurasi 0 karena label uji tidak ada di data latih) diganti penilaian per tipe gangguan | `lintas_fasa.csv` | |
| 2 | k untuk uji blok dipilih dari data latih blok dengan fold per potongan (sebelumnya memakai k dari split acak) | `ablasi.csv` | |
| 3 | Grid search diulang per seed (sebelumnya k=1 dipatok) | `seed_detail.csv` | |
| 4 | Output ditetapkan ke satu folder supaya model lama tidak terpakai | `predict.py` | |

Kode juga disusun ulang oleh Claude; deklarasikan di bagian Referensi dan Tools.

## Referensi awal (buka dan baca sendiri sebelum dikutip)
- Using Machine Learning Algorithms For Classifying Transmission Line Faults, DUJE 13(2), 2022: https://dergipark.org.tr/en/download/article-file/2345662
- Anwar dkk., Robust fault detection and classification in power transmission lines via ensemble machine learning models, Scientific Reports 15, 2025: https://www.nature.com/articles/s41598-025-86554-2
- Application of Machine Learning in Fault Detection and Classification in Power Transmission Lines, JINITA 6(2), 2024: https://ejournal.pnc.ac.id/index.php/jinita/article/view/2424

## Masih harus diisi kelompok
Nama/NIM, kontribusi, hitungan manual, tautan repo dan commit, keputusan log AI, analisis, kesimpulan.
