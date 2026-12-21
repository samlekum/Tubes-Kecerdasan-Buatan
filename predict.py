"""
Prediksi jenis gangguan dari input manual.

Jalankan SETELAH model\\main.py minimal sekali (supaya sudah ada model di output/):
    py predict.py                          -> pakai run terbaru
    py predict.py --run 2026-12-13_13-52-07 -> pakai run tertentu

Masukkan nilai Ia, Ib, Ic, Va, Vb, Vc satu per satu (ketik q untuk keluar).
"""
import argparse
import os
import sys

# Semua kode pipeline ada di folder model/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))

import joblib
import pandas as pd

import config
from features import build_features

# Urutan input; satuan mengikuti dataset (arus ~ ratusan, tegangan ~ per-unit)
PROMPTS = ["Ia", "Ib", "Ic", "Va", "Vb", "Vc"]


def find_run(run_name=None):
    base = config.OUTPUT_DIR
    if run_name:
        path = os.path.join(base, run_name)
        if not os.path.exists(os.path.join(path, "knn_model.joblib")):
            sys.exit(f"Model tidak ditemukan di {path}")
        return path
    runs = sorted(d for d in os.listdir(base)
                  if os.path.exists(os.path.join(base, d, "knn_model.joblib"))) \
        if os.path.isdir(base) else []
    if not runs:
        sys.exit("Belum ada model. Jalankan 'py model\\main.py' dulu.")
    return os.path.join(base, runs[-1])


def feature_set_of(run_dir):
    """Baca FEATURE_SET yang dipakai saat model itu dilatih (dari summary.csv)."""
    path = os.path.join(run_dir, "summary.csv")
    if os.path.exists(path):
        return pd.read_csv(path)["feature_set"].iloc[0]
    return config.FEATURE_SET


def ask_float(name):
    while True:
        text = input(f"  {name} = ").strip().replace(",", ".")
        if text.lower() in ("q", "quit", "keluar"):
            return None
        try:
            return float(text)
        except ValueError:
            print("    Masukkan angka (contoh: -650.5 atau 0.12), atau q untuk keluar.")


def predict_one(model, feature_set, values):
    raw = pd.DataFrame([values], columns=config.FEATURE_COLS)
    X = build_features(raw, feature_set)
    label = model.predict(X)[0]
    print(f"\n  >> Prediksi: {label}")

    # Jarak ke tetangga terdekat (setelah scaling): makin kecil, makin mirip data latih.
    # Ini lebih jujur daripada persentase suara, yang selalu 100% kalau k=1.
    scaled = model.named_steps["scaler"].transform(X)
    dist, _ = model.named_steps["knn"].kneighbors(scaled, n_neighbors=1)
    print(f"  Jarak ke data latih terdekat: {dist[0][0]:.3f}")

    # Peringatan: input jauh di luar rentang data latih
    scaler = model.named_steps["scaler"]
    z = (X.to_numpy()[0] - scaler.mean_) / scaler.scale_
    far = [c for c, zi in zip(X.columns, z) if abs(zi) > 4]
    if far:
        print(f"  ! Peringatan: {', '.join(far)} jauh di luar rentang data latih, "
              "hasil kurang bisa dipercaya.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="nama folder run, mis. 2026-12-13_13-52-07")
    args = parser.parse_args()

    run_dir = find_run(args.run)
    model = joblib.load(os.path.join(run_dir, "knn_model.joblib"))
    fs = feature_set_of(run_dir)
    print(f"Model dimuat dari: {run_dir}  (fitur: {fs})")
    print("Masukkan nilai satu sampel (ketik q kapan saja untuk keluar).\n")

    while True:
        values = []
        for name in PROMPTS:
            v = ask_float(name)
            if v is None:
                print("Selesai.")
                return
            values.append(v)
        predict_one(model, fs, values)

        again = input("\nPrediksi lagi? (y/n): ").strip().lower()
        if again not in ("y", "ya", ""):
            print("Selesai.")
            return
        print()


if __name__ == "__main__":
    main()
