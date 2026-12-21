# Lembar hitung manual k-NN (k = 1, Euclidean)

Kerjakan dengan tulisan tangan atau spreadsheet buatan sendiri, **sebelum** menjalankan `--hasil`.
Simpan hasil pindaiannya di folder ini (mis. `hitung_manual.pdf`).

## Data latih
| ID | Baris CSV | Ia | Ib | Ic | Va | Vb | Vc | Kelas |
|---|---|---|---|---|---|---|---|---|
| L1 | 1100 | 476.950844 | -11.498459 | 42.850375 | 0.285472 | -0.591154 | 0.305682 | LG (A-G) |
| L2 | 2468 | -58.453816 | -64.599357 | 125.484804 | -0.494852 | -0.041912 | 0.536764 | LL (B-C) |
| L3 | 2235 | 415.606132 | -10.697694 | 36.243191 | 0.297141 | -0.586940 | 0.289799 | LLG (A-B-G) |
| L4 | 3875 | 795.571580 | -731.110000 | -62.394752 | 0.001272 | -0.037280 | 0.036008 | LLL (A-B-C) |
| L5 | 4956 | 682.828798 | -827.306973 | 144.475912 | -0.008654 | -0.031554 | 0.040208 | LLLG (A-B-C-G) |
| L6 | 6780 | 35.656374 | -28.129157 | -10.708374 | 0.501942 | 0.038008 | -0.539950 | No Fault |

## Data uji
| ID | Baris CSV | Ia | Ib | Ic | Va | Vb | Vc | Kelas |
|---|---|---|---|---|---|---|---|---|
| U1 | 619 | 844.614225 | 63.380475 | -11.895811 | -0.159746 | -0.046765 | 0.206510 | LG (A-G) |
| U2 | 4204 | 3.823825 | -766.253481 | 764.432159 | -0.037470 | 0.001620 | 0.035850 | LLL (A-B-C) |
| U3 | 5280 | -270.038104 | -593.782838 | 863.818679 | -0.041758 | 0.014636 | 0.027122 | LLLG (A-B-C-G) |

## Persamaan
1. Fitur tambahan: logI0 = log10(|Ia + Ib + Ic| + 1e-9)
2. Rata-rata per fitur dari 6 data latih: mean = (1/6) Σ x
3. Simpangan baku **populasi** (dibagi 6, bukan 5): std = sqrt((1/6) Σ (x − mean)²)
4. Standardisasi (latih dan uji memakai mean/std data latih): z = (x − mean) / std
5. Jarak: d = sqrt(Σ (z_uji − z_latih)²), atas 7 fitur
6. Prediksi = kelas data latih dengan d terkecil

Pakai minimal 6 angka desimal selama menghitung; bulatkan 4 desimal hanya di hasil akhir.

## Langkah 1: logI0, mean, std
| ID | logI0 |
|---|---|
| L1 | |
| L2 | |
| L3 | |
| L4 | |
| L5 | |
| L6 | |
| U1 | |
| U2 | |
| U3 | |

| Statistik | Ia | Ib | Ic | Va | Vb | Vc | logI0 |
|---|---|---|---|---|---|---|---|
| mean | | | | | | | |
| std | | | | | | | |

## Langkah 2: hasil standardisasi
| ID | zIa | zIb | zIc | zVa | zVb | zVc | zlogI0 |
|---|---|---|---|---|---|---|---|
| L1 | | | | | | | |
| L2 | | | | | | | |
| L3 | | | | | | | |
| L4 | | | | | | | |
| L5 | | | | | | | |
| L6 | | | | | | | |
| U1 | | | | | | | |
| U2 | | | | | | | |
| U3 | | | | | | | |

## Langkah 3: jarak dan prediksi
| Uji | L1 | L2 | L3 | L4 | L5 | L6 | Prediksi |
|---|---|---|---|---|---|---|---|
| U1 | | | | | | | |
| U2 | | | | | | | |
| U3 | | | | | | | |
