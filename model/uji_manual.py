"""
Sampel untuk perhitungan manual k-NN (k=1, Euclidean): 6 latih (1 per kelas asli), 3 uji.
  py model\\uji_manual.py          -> hanya menampilkan sampel (kerjakan manual dari sini)
  py model\\uji_manual.py --hasil  -> keluaran program; jalankan SETELAH hitungan manual selesai
"""
import sys

import pandas as pd

import config
from data_loader import build_target, load_data, split_random, to_xy
from train_knn import build_pipeline

SEED = 7


def pick(df, classes):
    y = build_target(df)
    return pd.concat([df[y == c].sample(1, random_state=SEED) for c in classes])


def main():
    train_df, test_df = split_random(load_data())
    train = pick(train_df, sorted(set(build_target(train_df))))
    test = pick(test_df, ["LG (A-G)", "LLL (A-B-C)", "LLLG (A-B-C-G)"])
    for title, d in (("LATIH", train), ("UJI", test)):
        print(f"\n=== DATA {title} (indeks = nomor baris data CSV, mulai 0) ===")
        print(d[config.FEATURE_COLS].assign(kelas=build_target(d)).to_string())
    if "--hasil" not in sys.argv:
        return
    X, y = to_xy(train)
    model = build_pipeline().set_params(knn__n_neighbors=1).fit(X, y)
    Xt, _ = to_xy(test)
    dist, idx = model.named_steps["knn"].kneighbors(model.named_steps["scaler"].transform(Xt))
    for row, d, i, p in zip(test.index, dist, idx, model.predict(Xt)):
        print(f"uji {row}: tetangga = baris {train.index[i[0]]}, jarak = {d[0]:.4f}, prediksi = {p}")


if __name__ == "__main__":
    main()
