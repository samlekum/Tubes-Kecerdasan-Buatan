"""
Bandingkan set fitur. Pemilihan berdasarkan F1 CV (data latih), BUKAN data test.
Jalankan: py model\\compare_features.py   -> output/compare_features.csv
"""
import os

import pandas as pd

import config
from data_loader import load_data, make_train_set, split_random
from train_knn import train


def main():
    train_df, _ = split_random(load_data())
    rows = []
    for fs in ["raw", "logi0", "residual", "extended"]:
        config.FEATURE_SET = fs
        X, y, folds = make_train_set(train_df)
        grid = train(X, y, folds)
        rows.append({"fitur": fs, "n_fitur": X.shape[1],
                     "k": grid.best_params_["knn__n_neighbors"],
                     "metric": grid.best_params_["knn__metric"],
                     "f1_macro_cv": grid.best_score_})

    res = pd.DataFrame(rows).round(4)
    print("\n=== PERBANDINGAN SET FITUR ===")
    print(res.to_string(index=False))
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    res.to_csv(os.path.join(config.OUTPUT_DIR, "compare_features.csv"), index=False)


if __name__ == "__main__":
    main()
