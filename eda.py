# eda.py
import os
import json
import numpy as np
import pandas as pd

# Siguran matplotlib backend bez GUI-a (bitno za Windows/CLI)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import load_data, basic_clean

# --------------------------------------------
# PODEŠAVANJA
# --------------------------------------------
N_HIST = 8           # koliko histograma crtamo (top po varijansi)
N_CORR = 20          # koliko feature-a ulazi u korelacionu matricu
HIST_BINS = 30       # broj binova po histogramu

# --------------------------------------------
# GLAVNA FUNKCIJA: poziva je main.py -> do_eda(...)
# --------------------------------------------
def do_eda(csv_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    # Učitaj i očisti
    df = load_data(csv_path)
    df = basic_clean(df)  # detektuje/kreira target & diagnosis, uklanja ID i sl.

    # Sačuvaj deskriptivnu statistiku
    desc_path = os.path.join(out_dir, "eda_describe.csv")
    df.describe(include="all").to_csv(desc_path, index=True)

    # Crtanje histograma i korelacione matrice
    _plot_histograms(df, out_dir, top_n=N_HIST, bins=HIST_BINS)
    _plot_corr_matrix(df, out_dir, top_n=N_CORR)

    # Kratki meta-izveštaj (opciono)
    meta = {
        "n_samples": int(df.shape[0]),
        "n_features_total": int(df.drop(columns=["target", "diagnosis"], errors="ignore").shape[1]),
        "hist_top_n": N_HIST,
        "corr_top_n": N_CORR,
        "bins": HIST_BINS,
        "note": "EDA bez boxplotova (samo histogrami i korelaciona matrica)."
    }
    with open(os.path.join(out_dir, "eda_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"EDA završena. Fajlovi su u: {out_dir}")


# --------------------------------------------
# POMOĆNE FUNKCIJE (bez boxplotova)
# --------------------------------------------
def _numeric_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Vraća samo numeričke feature kolone (bez target/diagnosis)."""
    drop_cols = [c for c in ["target", "diagnosis"] if c in df.columns]
    X = df.drop(columns=drop_cols, errors="ignore")
    X = X.select_dtypes(include=[np.number])  # samo numeričke
    return X


def _top_by_variance(X: pd.DataFrame, top_n: int) -> list:
    """Vraća imena top_n kolona po varijansi (najinformativnije za raspodele/korelacije)."""
    var = X.var(numeric_only=True).sort_values(ascending=False)
    return list(var.head(top_n).index)


def _plot_histograms(df: pd.DataFrame, out_dir: str, top_n: int, bins: int):
    """Crta histograme za top_n kolona po varijansi (globalno, ne po klasama)."""
    X = _numeric_feature_frame(df)
    if X.empty:
        return

    cols = _top_by_variance(X, top_n=min(top_n, X.shape[1]))

    for col in cols:
        plt.figure(figsize=(8, 6))
        plt.hist(X[col].dropna(), bins=bins, edgecolor="black")
        plt.title(f"Histogram: {col}")
        plt.xlabel(col)
        plt.ylabel("Frekvencija")
        plt.grid(True, alpha=0.3)
        out_path = os.path.join(out_dir, f"hist_{col}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=120)
        plt.close()


def _plot_corr_matrix(df: pd.DataFrame, out_dir: str, top_n: int):
    """Crta korelacionu matricu za top_n kolona po varijansi."""
    X = _numeric_feature_frame(df)
    if X.empty:
        return

    cols = _top_by_variance(X, top_n=min(top_n, X.shape[1]))
    corr = X[cols].corr()  # Pearson

    plt.figure(figsize=(10, 7.5))
    im = plt.imshow(corr, cmap="viridis", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title("Korelaciona matrica (top varijansa)")

    # tick-ovi
    plt.xticks(ticks=np.arange(len(cols)), labels=cols, rotation=90)
    plt.yticks(ticks=np.arange(len(cols)), labels=cols)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "corr_matrix.png")
    plt.savefig(out_path, dpi=130)
    plt.close()
