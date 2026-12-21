"""Konfigurasi dan fungsi bersama (data, fitur, split, pipeline, metrik)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold, StratifiedKFold,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from augment import augment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "Data", "classData.csv")
OUT = os.path.join(ROOT, "output")

SEED = 42
SEEDS = [42, 0, 1, 2, 3]
TEST_SIZE = 0.2
FOLDS = 5
RAW = ["Ia", "Ib", "Ic", "Va", "Vb", "Vc"]
LABELS = ["G", "C", "B", "A"]
NAMES = {
    "0000": "No Fault",
    "1001": "LG (A-G)", "1010": "LG (B-G)", "1100": "LG (C-G)",
    "0011": "LL (A-B)", "0110": "LL (B-C)", "0101": "LL (A-C)",
    "1011": "LLG (A-B-G)", "1110": "LLG (B-C-G)", "1101": "LLG (A-C-G)",
    "0111": "LLL (A-B-C)", "1111": "LLLG (A-B-C-G)",
}
GRID = {
    "knn__n_neighbors": [1, 3, 5, 7, 9, 11, 15],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df.loc[:, ~df.columns.str.startswith("Unnamed")]


def target(df):
    code = df[LABELS].astype(int).astype(str).agg("".join, axis=1)
    return code.map(NAMES).rename("kelas")


def features(df, use_logi0=True):
    x = df[RAW].copy()
    if use_logi0:
        x["logI0"] = np.log10((df["Ia"] + df["Ib"] + df["Ic"]).abs() + 1e-9)
    return x


def split_random(df, seed=SEED):
    return train_test_split(df, test_size=TEST_SIZE, random_state=seed, stratify=target(df))


def block_ids(df):
    y = target(df)
    return (y != y.shift()).cumsum()


def split_block(df):
    """20% baris TERAKHIR dari tiap blok berurutan berkelas sama menjadi data uji."""
    b = block_ids(df)
    pos = df.groupby(b).cumcount()
    is_test = pos >= b.map(b.value_counts()) * (1 - TEST_SIZE)
    return df[~is_test], df[is_test]


def train_set(train_df, use_augment=True, use_logi0=True, by_block=False, seed=SEED):
    """Data latih + fold CV. Baris asli dan hasil rotasinya selalu satu fold.
    by_block=True: potongan baris berurutan juga selalu satu fold."""
    d = train_df.assign(origin=range(len(train_df)))
    y = target(d)
    if by_block:
        b = block_ids(d)
        part = d.groupby(b).cumcount() * FOLDS // b.map(b.value_counts())
        cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        split = cv.split(d, y, (b * 10 + part).to_numpy())
    else:
        split = StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(d, y)
    full = augment(d) if use_augment else d
    o = full["origin"].to_numpy()
    folds = [(np.flatnonzero(np.isin(o, tr)), np.flatnonzero(np.isin(o, va))) for tr, va in split]
    return features(full, use_logi0), target(full), folds


def pipeline():
    return Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])


def tune(X, y, folds):
    g = GridSearchCV(pipeline(), GRID, cv=folds, scoring="f1_macro", n_jobs=-1)
    return g.fit(X, y)


def baseline(X, y):
    return DummyClassifier(strategy="most_frequent").fit(X, y)


def metrics(y_true, y_pred):
    """Rata-rata macro hanya atas kelas yang ada di data uji."""
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0)
    return {"akurasi": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f}


def save_csv(df, name, index=False):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=index, encoding="utf-8-sig", float_format="%.4f")


def save_fig(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def report(y_true, y_pred, tag):
    """Simpan classification report dan confusion matrix (CSV + PNG)."""
    rep = classification_report(y_true, y_pred, labels=sorted(set(y_true)),
                                output_dict=True, zero_division=0)
    save_csv(pd.DataFrame(rep).T.rename_axis("kelas"), f"report_{tag}.csv", index=True)
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    save_csv(pd.DataFrame(cm, index=labels, columns=labels).rename_axis("asli \\ prediksi"),
             f"confusion_{tag}.csv", index=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=45, cmap="Blues")
    ax.set_title(f"Confusion Matrix ({tag})")
    save_fig(fig, f"confusion_{tag}.png")


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def run_logged(name, func):
    """Jalankan func sambil menyalin keluaran terminal ke output/<name>.log."""
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.log"), "w", encoding="utf-8") as log:
        old = sys.stdout
        sys.stdout = Tee(old, log)
        try:
            func()
        finally:
            sys.stdout = old
