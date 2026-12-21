"""Angka pendukung laporan. Jalankan: py model\\validasi_laporan.py -> output/validasi_laporan.txt"""
import os

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import config
from data_loader import build_target, load_data, make_train_set, split_block, split_random, to_xy
from train_knn import build_pipeline

BEST = dict(knn__n_neighbors=1, knn__weights="uniform", knn__metric="euclidean")


def scores(model, X, y):
    p = model.predict(X)
    kw = dict(labels=sorted(set(y)), average="macro", zero_division=0)
    return [accuracy_score(y, p), precision_score(y, p, **kw),
            recall_score(y, p, **kw), f1_score(y, p, **kw)]


def main():
    lines = []
    df = load_data()
    lines.append(f"kosong={int(df.isna().sum().sum())} duplikat_baris={int(df.duplicated().sum())} "
                 f"duplikat_fitur={int(df[config.FEATURE_COLS].duplicated().sum())}")
    lines.append(df[config.FEATURE_COLS].describe().loc[["min", "max", "mean", "std"]].round(4).to_string())

    result = {"baseline": [], "knn": []}
    for seed in [42, 0, 1, 2, 3]:
        config.RANDOM_STATE = seed
        train_df, test_df = split_random(df)
        X, y, _ = make_train_set(train_df)
        Xt, yt = to_xy(test_df)
        for name, m in [("baseline", DummyClassifier(strategy="most_frequent")),
                        ("knn", build_pipeline().set_params(**BEST))]:
            s = scores(m.fit(X, y), Xt, yt)
            result[name].append(s)
            lines.append(f"seed={seed} {name}: " + " ".join(f"{v:.4f}" for v in s))
    for name, rows in result.items():
        a = np.array(rows)
        lines.append(f"{name} mean={a.mean(0).round(4)} std={a.std(0, ddof=1).round(4)}")

    config.RANDOM_STATE = 42
    train_df, test_df = split_random(df)
    X, y, _ = make_train_set(train_df)
    Xt, yt = to_xy(test_df)
    model = build_pipeline().set_params(**BEST).fit(X, y)
    imp = permutation_importance(model, Xt, yt, scoring="f1_macro", n_repeats=5, random_state=42)
    for col, v in zip(Xt.columns, imp.importances_mean):
        lines.append(f"importance {col}: {v:.4f}")
    pred = model.predict(Xt)
    wrong = test_df[pred != yt.to_numpy()].copy()
    wrong["asli"], wrong["prediksi"] = build_target(wrong), pred[pred != yt.to_numpy()]
    wrong["absI0"] = (wrong.Ia + wrong.Ib + wrong.Ic).abs()
    lines.append(f"salah={len(wrong)}")
    lines.append(wrong[config.FEATURE_COLS + ["absI0", "asli", "prediksi"]].round(4).to_string())

    # Pembanding sebelum perbaikan: fitur mentah saja, test asli
    config.FEATURE_SET = "raw"
    Xr, yr, _ = make_train_set(train_df)
    s = scores(build_pipeline().set_params(**BEST).fit(Xr, yr), *to_xy(test_df))
    lines.append("raw_test_asli " + str(np.round(s, 4)))
    config.FEATURE_SET = "logi0"

    btr, bte = split_block(df)
    Xb, yb, _ = make_train_set(btr)
    Xbt, ybt = to_xy(bte)
    for name, m in [("blok_baseline", DummyClassifier(strategy="most_frequent")),
                    ("blok_knn", build_pipeline().set_params(**BEST))]:
        lines.append(name + " " + str(np.round(scores(m.fit(Xb, yb), Xbt, ybt), 4)))

    text = "\n".join(lines)
    print(text)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(config.OUTPUT_DIR, "validasi_laporan.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
