"""Latih, pilih hyperparameter (CV pada data latih), evaluasi di data uji (Bagian V)."""
import joblib
from sklearn.inspection import permutation_importance

from common import *


def main():
    df = load_data()
    tr, te = split_random(df)
    X, y, folds = train_set(tr)
    Xt, yt = features(te), target(te)
    grid = tune(X, y, folds)
    model = grid.best_estimator_
    print("Latih (setelah augmentasi):", len(X), "| Uji (asli):", len(Xt), "| seed:", SEED)
    print("Parameter terbaik:", grid.best_params_)
    print(f"F1 macro CV: {grid.best_score_:.4f}")
    pred = model.predict(Xt)

    res = pd.DataFrame([{"model": "Baseline (kelas mayoritas)", **metrics(yt, baseline(X, y).predict(Xt))},
                        {"model": "k-NN", **metrics(yt, pred)}])
    save_csv(res, "hasil_test.csv")
    print(res.round(4).to_string(index=False))
    report(yt, pred, "test")

    cv = pd.DataFrame(grid.cv_results_)[["param_knn__n_neighbors", "param_knn__weights",
                                          "param_knn__metric", "mean_test_score", "std_test_score"]]
    cv.columns = ["k", "weights", "metric", "f1_cv_mean", "f1_cv_std"]
    save_csv(cv, "cv_semua_kombinasi.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for (w, m), g in cv.groupby(["weights", "metric"]):
        ax.plot(g["k"].astype(int), g["f1_cv_mean"], marker="o", label=f"{w}, {m}")
    ax.set_xlabel("k")
    ax.set_ylabel("F1 macro (cross-validation)")
    ax.legend()
    save_fig(fig, "cv_pemilihan_k.png")

    wrong = te.assign(baris_csv=te.index, asli=yt, prediksi=pred,
                      abs_I0=(te.Ia + te.Ib + te.Ic).abs())
    wrong = wrong[wrong.asli != wrong.prediksi][["baris_csv", *RAW, "abs_I0", "asli", "prediksi"]]
    save_csv(wrong, "prediksi_salah.csv")
    print("Jumlah salah prediksi:", len(wrong))

    imp = permutation_importance(model, Xt, yt, scoring="f1_macro", n_repeats=10, random_state=SEED)
    table = pd.DataFrame({"fitur": Xt.columns, "penurunan_f1": imp.importances_mean,
                          "std": imp.importances_std}).sort_values("penurunan_f1", ascending=False)
    save_csv(table, "kepentingan_fitur.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(table.fitur, table.penurunan_f1, xerr=table["std"])
    ax.invert_yaxis()
    ax.set_xlabel("Penurunan F1 macro saat fitur diacak")
    save_fig(fig, "kepentingan_fitur.png")

    joblib.dump(model, os.path.join(OUT, "knn_model.joblib"))
    print("Model disimpan: output/knn_model.joblib")


if __name__ == "__main__":
    run_logged("02_latih_evaluasi", main)
