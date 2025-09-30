# predict.py
import json
import pandas as pd
from joblib import load

def do_predict(model_path: str, row_json: str):
    clf = load(model_path)
    sample = json.loads(row_json)
    X = pd.DataFrame([sample])
    pred = clf.predict(X)[0]
    prob = clf.predict_proba(X)[0, 1] if hasattr(clf, "predict_proba") else None
    label = "Malign" if int(pred) == 1 else "Benign"
    out = {"prediction": int(pred), "label": label}
    if prob is not None:
        out["prob_malign"] = float(prob)
        out["prob_benign"] = float(1.0 - prob)
    print(json.dumps(out, ensure_ascii=False))
