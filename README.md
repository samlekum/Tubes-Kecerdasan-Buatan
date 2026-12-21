# Klasifikasi Gangguan Jaringan Listrik Tiga Fasa (KNN)

## Cara menjalankan
    pip install -r requirements.txt
    py model\main.py                  # latih + evaluasi
    py predict.py                     # prediksi input manual
    py model\compare_features.py      # perbandingan set fitur (F1 CV)
    py model\check_generalization.py  # tanpa augmentasi, diuji di fasa lain

## Metode
- Fitur: Ia, Ib, Ic, Va, Vb, Vc, dan log10|Ia+Ib+Ic|.
- Split 80:20 dulu, baru augmentasi rotasi fasa. Fold CV dikelompokkan per baris asli.
- Skor utama = test data asli. Test rotasi dan split per blok dilaporkan terpisah.

## Keterbatasan
- Data simulasi; fasa lain hanya hasil rotasi, bukan data ukur.
- Pada split per blok berurutan, skor turun (terutama LLL dan LLLG).
- Fitur log|I0| dipilih setelah melihat distribusi seluruh data.
