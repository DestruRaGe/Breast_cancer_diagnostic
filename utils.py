# utils.py (robust target detection)
import os
import re
import numpy as np
import pandas as pd

RANDOM_STATE = 42

def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Nisam pronašao CSV na putanji: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    return df

def _detect_target_column(df: pd.DataFrame) -> str:
    """Pokušaj da pronađe kolonu cilja po nazivu ili po vrednostima."""
    cols_lower = {c.lower(): c for c in df.columns}

    # 1) Najčešći naziv
    for key in ("diagnosis", "diagnosis_result"):
        if key in cols_lower:
            return cols_lower[key]

    # 2) Kandidati po nazivu
    import re
    name_candidates = [c for c in df.columns if re.search(r"(diag|class|target|label|outcome|result)", c, re.I)]
    for c in name_candidates:
        if _is_binary_series(df[c]):
            return c

    # 3) Kandidati po vrednostima (B/M, benign/malignant, 0/1, '0'/'1')
    for c in df.columns:
        if _is_binary_series(df[c]):
            return c

    raise ValueError(
        "Nisam uspeo da pronađem ciljnu kolonu. "
        "Proveri da postoji kolona tipa 'diagnosis'/'class'/'target' sa vrednostima B/M ili 0/1."
    )

def _is_binary_series(s: pd.Series) -> bool:
    vals = pd.unique(s.dropna())
    if len(vals) == 2:
        return True
    if set(map(str, vals)) <= {"0","1"}:
        return True
    return False

def _map_target(series: pd.Series) -> pd.Series:
    """Mapiraj razne formate cilja u {0,1}: 0=Benign, 1=Malign."""
    s = series.copy()

    def norm(v):
        if pd.isna(v):
            return v
        vs = str(v).strip().lower()
        return vs

    uniq = set(series.dropna().map(norm).unique())

    mapping_cases = [
        ({"b", "m"}, {"b":0, "m":1}),
        ({"benign", "malignant"}, {"benign":0, "malignant":1}),
        ({"0", "1"}, {"0":0, "1":1}),
        ({0,1}, {0:0, 1:1}),
        ({"benigna", "maligna"}, {"benigna":0, "maligna":1}),
    ]
    for keys, mp in mapping_cases:
        if uniq <= set(keys):
            return series.map(lambda v: mp.get(norm(v), np.nan)).astype(float)

    if pd.api.types.is_numeric_dtype(series) and set(series.dropna().unique()) <= {0,1}:
        return series.astype(float)

    raise ValueError(
        "Ne mogu da mapiram cilj u {0,1}. Očekujem vrednosti B/M, Benign/Malignant ili 0/1."
    )

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()

    target_col = _detect_target_column(df)
    df['target'] = _map_target(df[target_col])

    if df['target'].isna().any():
        bad = df.loc[df['target'].isna(), target_col].unique()[:5]
        raise ValueError(f"Neki target vrednosti se ne mogu mapirati: {bad}")

    cols_to_drop = [c for c in df.columns if c.lower() in ('id',)]

    # Obezbedi da postoji 'diagnosis' zbog grafika po klasama
    if 'diagnosis' not in df.columns:
        df['diagnosis'] = df[target_col]

    if target_col != 'diagnosis':
        cols_to_drop.append(target_col)

    df = df.drop(columns=cols_to_drop, errors='ignore')
    return df

def split_xy(df: pd.DataFrame):
    X = df.drop(columns=['diagnosis', 'target'])
    y = df['target'].astype(int)
    if not all(np.issubdtype(t, np.number) for t in X.dtypes):
        raise ValueError("Sve osobine moraju biti numeričke. Proveri CSV.")
    return X, y
