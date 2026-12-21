"""Prediksi satu sampel dari input manual. Jalankan setelah model\\02_latih_evaluasi.py."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))

import joblib
import pandas as pd

from common import OUT, RAW, features


def main():
    path = os.path.join(OUT, "knn_model.joblib")
    if not os.path.exists(path):
        sys.exit("Model belum ada. Jalankan: py model\\02_latih_evaluasi.py")
    model = joblib.load(path)
    print("Masukkan satu sampel (q untuk keluar).")
    while True:
        values = []
        while len(values) < len(RAW):
            text = input(f"  {RAW[len(values)]} = ").strip().replace(",", ".")
            if text.lower() == "q":
                return
            try:
                values.append(float(text))
            except ValueError:
                print("    Masukkan angka.")
        X = features(pd.DataFrame([values], columns=RAW))
        dist, _ = model["knn"].kneighbors(model["scaler"].transform(X), n_neighbors=1)
        print(f"  Prediksi: {model.predict(X)[0]} (jarak tetangga terdekat {dist[0][0]:.3f})\n")


if __name__ == "__main__":
    main()
