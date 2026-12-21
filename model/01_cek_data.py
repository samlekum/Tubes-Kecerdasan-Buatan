"""Kualitas data dan distribusi kelas (Bagian II.A laporan)."""
from common import *


def main():
    df = load_data()
    y = target(df)
    tr, te = split_random(df)
    q1, q3 = df[RAW].quantile(0.25), df[RAW].quantile(0.75)
    iqr = q3 - q1
    outlier = ((df[RAW] < q1 - 1.5 * iqr) | (df[RAW] > q3 + 1.5 * iqr)).sum()
    checks = pd.DataFrame({
        "pemeriksaan": ["jumlah baris", "jumlah fitur mentah", "nilai kosong", "baris duplikat",
                        "fitur duplikat", "fitur identik di train dan test", "label tidak dikenal"],
        "hasil": [len(df), len(RAW), int(df[RAW + LABELS].isna().sum().sum()),
                  int(df.duplicated().sum()), int(df[RAW].duplicated().sum()),
                  len(tr[RAW].merge(te[RAW], on=RAW)), int(y.isna().sum())],
    })
    stats = df[RAW].describe().T
    stats["outlier_IQR"] = outlier
    dist = pd.concat({"asli": y.value_counts(), "train": target(tr).value_counts(),
                      "test": target(te).value_counts()}, axis=1)
    save_csv(checks, "data_kualitas.csv")
    save_csv(stats.rename_axis("fitur"), "data_statistik.csv", index=True)
    save_csv(dist.rename_axis("kelas"), "data_distribusi_kelas.csv", index=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    y.value_counts().plot.barh(ax=ax)
    ax.set_xlabel("Jumlah sampel")
    ax.set_ylabel("")
    save_fig(fig, "data_distribusi_kelas.png")
    for t in (checks, stats.round(4), dist):
        print(t.to_string(), "\n")


if __name__ == "__main__":
    run_logged("01_cek_data", main)
