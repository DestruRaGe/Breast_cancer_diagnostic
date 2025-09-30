# models.py
from typing import Dict, List, Any
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

def build_pipelines() -> Dict[str, Pipeline]:
    common_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    models = {
        "logreg": Pipeline(common_steps + [
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))
        ]),
        "rf": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))
        ]),
        "knn": Pipeline(common_steps + [
            ("clf", KNeighborsClassifier())
        ]),
    }
    return models

def get_param_grids() -> Dict[str, Dict[str, List[Any]]]:
    grids = {
        "logreg": {
            "clf__C": [0.01, 0.1, 1.0, 3.0, 10.0],
            "clf__penalty": ["l2"],
            "clf__solver": ["lbfgs"],
        },
        "rf": {
            "clf__n_estimators": [200, 300, 500],
            "clf__max_depth": [None, 5, 8, 12],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__max_features": ["sqrt", "log2", None],
        },
        "knn": {
            "clf__n_neighbors": [3, 5, 7, 9, 15],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2],
        },
    }
    return grids

def select_top_k_features(X_train: pd.DataFrame, y_train: pd.Series, k: int, random_state: int = 42) -> list:
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=400, random_state=random_state, n_jobs=-1)
    rf.fit(X_train, y_train)
    importances = rf.feature_importances_
    idx = np.argsort(importances)[::-1]
    k = max(1, min(k, X_train.shape[1]))
    top_idx = idx[:k]
    return [X_train.columns[i] for i in top_idx]
