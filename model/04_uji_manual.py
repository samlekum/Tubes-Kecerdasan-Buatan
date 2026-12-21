"""Kasus uji k-NN (k=1, Euclidean): 6 latih, 3 uji.
  py model\\04_uji_manual.py          -> tampilkan sampel saja
  py model\\04_uji_manual.py --hasil  -> keluaran program (SETELAH hitungan manual selesai)
"""
from common import *

PICK_SEED = 7


def pick(df, classes):
    y = target(df)
    return pd.concat([df[y == c].sample(1, random_state=PICK_SEED) for c in classes])


def main():
    tr_all, te_all = split_random(load_data())
    tr = pick(tr_all, sorted(set(target(tr_all))))
    te = pick(te_all, ["LG (A-G)", "LLL (A-B-C)", "LLLG (A-B-C-G)"])
    for title, d in (("LATIH", tr), ("UJI", te)):
        print(f"\n=== DATA {title} (indeks = baris data CSV, mulai 0) ===")
        print(d[RAW].assign(kelas=target(d)).to_string())
    if "--hasil" not in sys.argv:
        return
    model = pipeline().set_params(knn__n_neighbors=1).fit(features(tr), target(tr))
    pred = model.predict(features(te))
    full = model["scaler"].transform(features(te))
    base = model["scaler"].transform(features(tr))
    d = np.linalg.norm(full[:, None, :] - base[None, :, :], axis=2)
    table = pd.DataFrame(d, index=te.index, columns=[f"jarak_ke_{i}" for i in tr.index])
    table["prediksi"] = pred
    save_csv(table.rename_axis("baris_uji"), "uji_manual_program.csv", index=True)
    scaler = model["scaler"]
    save_csv(pd.DataFrame({"fitur": features(tr).columns, "mean": scaler.mean_,
                           "std": scaler.scale_}), "uji_manual_skala.csv")
    print("\n" + table.round(4).to_string())


if __name__ == "__main__":
    run_logged("04_uji_manual", main)
