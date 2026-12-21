"""Validasi tambahan: 5 seed, ablasi, split per blok, uji lintas fasa."""
from augment import rotate
from common import *


def run(tr, te, use_augment=True, use_logi0=True, by_block=False, seed=SEED):
    X, y, folds = train_set(tr, use_augment, use_logi0, by_block, seed)
    grid = tune(X, y, folds)
    Xt, yt = features(te, use_logi0), target(te)
    return grid, Xt, yt, grid.predict(Xt), baseline(X, y).predict(Xt)


def row(name, grid, yt, pred):
    p = grid.best_params_
    return {"skenario": name, "k": p["knn__n_neighbors"], "weights": p["knn__weights"],
            "metric": p["knn__metric"], "f1_cv": grid.best_score_, **metrics(yt, pred)}


def main():
    df = load_data()

    print("1) Lima random seed (hyperparameter dipilih ulang di tiap seed)")
    rows = []
    for s in SEEDS:
        grid, _, yt, pred, base = run(*split_random(df, s), seed=s)
        rows.append({"seed": s, "model": "baseline", **metrics(yt, base)})
        rows.append({"seed": s, "model": "knn", **metrics(yt, pred)})
    seeds = pd.DataFrame(rows)
    agg = seeds.drop(columns="seed").groupby("model").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    save_csv(seeds, "seed_detail.csv")
    save_csv(agg, "seed_ringkasan.csv", index=True)
    print(agg.round(4).T.to_string())

    print("\n2) Ablasi fitur dan augmentasi, serta split per blok")
    tr, te = split_random(df)
    btr, bte = split_block(df)
    rows = []
    for name, a, b, kw in [
            ("acak: fitur mentah + augmentasi", tr, te, dict(use_logi0=False)),
            ("acak: logI0 + augmentasi (model utama)", tr, te, {}),
            ("acak: logI0 tanpa augmentasi", tr, te, dict(use_augment=False)),
            ("blok: logI0 + augmentasi", btr, bte, dict(by_block=True))]:
        grid, _, yt, pred, base = run(a, b, **kw)
        rows.append(row(name, grid, yt, pred))
    save_csv(pd.DataFrame(rows), "ablasi.csv")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    report(yt, pred, "blok")          # skenario terakhir = split per blok
    save_csv(pd.DataFrame([{"model": "baseline", **metrics(yt, base)},
                           {"model": "k-NN", **metrics(yt, pred)}]), "hasil_blok.csv")

    print("\n3) Lintas fasa: latih TANPA augmentasi, uji hasil rotasi, dinilai per TIPE gangguan")
    X, y, folds = train_set(tr, use_augment=False)
    grid = tune(X, y, folds)
    asym = te[~((te.A == te.B) & (te.B == te.C))]
    rot = pd.concat([rotate(asym, 1), rotate(asym, 2)])
    tipe = lambda s: pd.Series(np.asarray(s)).str.split(" (", regex=False).str[0]
    yt, pred = tipe(target(rot)), tipe(grid.predict(features(rot)))
    res = pd.DataFrame([metrics(yt, pred)])
    save_csv(res, "lintas_fasa.csv")
    report(yt, pred, "lintas_fasa")
    print(res.round(4).to_string(index=False))

    print("\n4) Kemiripan data uji dengan data latih (split acak, data asli)")
    X, y, _ = train_set(tr, use_augment=False)
    model = pipeline().set_params(knn__n_neighbors=1).fit(X, y)
    _, idx = model["knn"].kneighbors(model["scaler"].transform(features(te)))
    near = np.mean(np.abs(tr.index.to_numpy()[idx[:, 0]] - te.index.to_numpy()) <= 2)
    save_csv(pd.DataFrame([{"proporsi_tetangga_terdekat_berjarak_maks_2_baris": near}]),
             "kemiripan_train_test.csv")
    print(f"{near:.1%} sampel uji punya tetangga terdekat yang berjarak <= 2 baris di CSV")


if __name__ == "__main__":
    run_logged("03_eksperimen", main)
