# train.py
import os, json, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from typing import Any, Dict, List, Tuple

from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, auc, precision_recall_curve,
                             classification_report)

from utils import RANDOM_STATE, load_data, basic_clean, split_xy
from models import build_pipelines, get_param_grids, select_top_k_features

def evaluate_model(clf, X_test, y_test, out_dir: str, model_name: str, feature_names: List[str]):
    os.makedirs(out_dir, exist_ok=True)
    y_prob = None
    if hasattr(clf, "predict_proba"):
        y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    report_path = os.path.join(out_dir, f"report_{model_name}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== Rezime metrika ===\n")
        f.write(f"Accuracy: {acc:.4f}\nPrecision: {prec:.4f}\nRecall: {rec:.4f}\nF1: {f1:.4f}\n\n")
        f.write("=== Classification report ===\n")
        f.write(classification_report(y_test, y_pred, target_names=["Benign","Malign"]))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    plt.imshow(cm, cmap=None, interpolation="nearest")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xticks([0,1], ["Pred B","Pred M"])
    plt.yticks([0,1], ["True B","True M"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"cm_{model_name}.png"))
    plt.close()

    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
        plt.plot([0,1],[0,1], linestyle="--")
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC - {model_name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"roc_{model_name}.png"))
        plt.close()

        pr, re, _ = precision_recall_curve(y_test, y_prob)
        plt.figure()
        plt.plot(re, pr)
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR Curve - {model_name}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"pr_{model_name}.png"))
        plt.close()

    try:
        fig_path = os.path.join(out_dir, f"feature_importance_{model_name}.png")
        plt.figure(figsize=(8, 6))
        if hasattr(clf, "named_steps"):
            final_est = clf.named_steps.get("clf", clf)
        else:
            final_est = clf

        importances = None
        if hasattr(final_est, "feature_importances_"):
            importances = np.array(final_est.feature_importances_)
        elif hasattr(final_est, "coef_"):
            coefs = np.ravel(final_est.coef_)
            importances = np.abs(coefs)

        if importances is not None and feature_names is not None:
            idx = np.argsort(importances)[::-1][:20]
            names = [feature_names[i] for i in idx]
            vals = importances[idx]
            plt.barh(range(len(vals)), vals[::-1])
            plt.yticks(range(len(vals)), names[::-1])
            plt.title(f"Najznačajnije osobine - {model_name}")
            plt.tight_layout()
            plt.savefig(fig_path)
            plt.close()
    except Exception as e:
        print(f"[UPOZORENJE] Nisam uspeo da nacrtam feature importance: {e}", file=sys.stderr)

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

def train_best_model(X, y, out_dir: str) -> Tuple[Any, Dict[str, float], List[str]]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_pipelines()
    grids = get_param_grids()

    best_clf = None
    best_score = -np.inf
    best_name = None
    best_cv_result = None

    for name, pipe in models.items():
        param_grid = grids.get(name, {})
        grid = GridSearchCV(estimator=pipe, param_grid=param_grid, scoring="f1", cv=skf, n_jobs=-1, verbose=0)
        grid.fit(X, y)
        mean_f1 = grid.best_score_
        print(f"[{name}] najbolji F1 (CV): {mean_f1:.4f} -> {grid.best_params_}")
        if mean_f1 > best_score:
            best_score = mean_f1
            best_clf = grid.best_estimator_
            best_name = name
            best_cv_result = {"cv_f1": mean_f1, "best_params": grid.best_params_}

    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "model.joblib")
    import joblib as _joblib
    _joblib.dump(best_clf, model_path)

    meta = {
        "model_name": best_name,
        "cv_f1": best_cv_result["cv_f1"],
        "best_params": best_cv_result["best_params"],
        "feature_names": list(X.columns),
    }
    with open(os.path.join(out_dir, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Sačuvan najbolji model: {best_name} u {model_path}")
    return best_clf, {"best_name": best_name, **best_cv_result}, list(X.columns)

def do_train(csv_path: str, out_dir: str, test_size: float=0.2, topk: int=None):
    df = load_data(csv_path)
    df = basic_clean(df)
    X, y = split_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    # Full
    clf_full, cv_info_full, feat_names_full = train_best_model(X_train, y_train, out_dir=out_dir)
    test_metrics_full = evaluate_model(clf_full, X_test, y_test, out_dir=out_dir, model_name=cv_info_full["best_name"]+"_full", feature_names=feat_names_full)

    comparison_rows = [{
        "variant": "all_features",
        "model": cv_info_full["best_name"],
        **{f"test_{k}": v for k, v in test_metrics_full.items()},
        "cv_f1": cv_info_full["cv_f1"]
    }]

    # Top-K
    if topk is not None:
        top_cols = select_top_k_features(X_train, y_train, k=topk, random_state=RANDOM_STATE)
        X_train_red = X_train[top_cols]
        X_test_red = X_test[top_cols]

        out_dir_red = os.path.join(out_dir, f"TOP{topk}")
        os.makedirs(out_dir_red, exist_ok=True)

        clf_red, cv_info_red, feat_names_red = train_best_model(X_train_red, y_train, out_dir=out_dir_red)
        test_metrics_red = evaluate_model(clf_red, X_test_red, y_test, out_dir=out_dir_red, model_name=cv_info_red["best_name"]+f"_top{topk}", feature_names=feat_names_red)

        with open(os.path.join(out_dir_red, f"top{topk}_features.txt"), "w", encoding="utf-8") as f:
            for c in top_cols:
                f.write(c + "\n")

        comparison_rows.append({
            "variant": f"top{topk}",
            "model": cv_info_red["best_name"],
            **{f"test_{k}": v for k, v in test_metrics_red.items()},
            "cv_f1": cv_info_red["cv_f1"]
        })

    # Summary i poređenje
    with open(os.path.join(out_dir, "SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write("=== Model rezime (ALL FEATURES) ===\n")
        f.write(json.dumps(cv_info_full, ensure_ascii=False, indent=2))
        f.write("\n\n=== Test metrike (ALL FEATURES) ===\n")
        for k, v in test_metrics_full.items():
            f.write(f"{k}: {v:.4f}\n")

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(os.path.join(out_dir, "comparison_full_vs_topk.csv"), index=False)

    print("Treniranje završeno. Rezultati i grafici se nalaze u OUT folderu.")

def do_evaluate(csv_path: str, out_dir: str, model_path: str=None):
    if model_path is None:
        model_path = os.path.join(out_dir, "model.joblib")
    from joblib import load
    df = load_data(csv_path)
    df = basic_clean(df)
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    clf = load(model_path)
    evaluate_model(clf, X_test, y_test, out_dir=out_dir, model_name="best", feature_names=list(X.columns))
    print("Evaluacija završena.")
