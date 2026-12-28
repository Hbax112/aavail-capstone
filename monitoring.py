import argparse
import ast
import glob
import json
import os
import pandas as pd
import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.ensemble import IsolationForest

from logger import LOG_DIR
from model import model_load


def _load_predict_logs(test=False):
    pattern = "predict-test.log" if test else "predict-*.log"
    files = sorted(glob.glob(os.path.join(LOG_DIR, pattern)))
    if not test:
        files = [f for f in files if not f.endswith("-test.log")]

    if not files:
        return pd.DataFrame()

    frames = [pd.read_csv(path) for path in files]
    return pd.concat(frames, ignore_index=True)


def _parse_pred(value):
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, (list, tuple)) and parsed:
            return float(parsed[0])
        return float(parsed)
    except (ValueError, SyntaxError, TypeError):
        return np.nan


def run_monitoring(test=False, drift_threshold=1.5):
    """Analizează logurile de predicție și compară distribuțiile cu baseline-ul de antrenare."""
    logs_df = _load_predict_logs(test=test)
    if logs_df.empty:
        return {"status": "NO_DATA", "message": "Nu există loguri de predicție de analizat."}

    _, all_models = model_load(test=test)
    logs_df["pred_value"] = logs_df["y_pred"].apply(_parse_pred)
    logs_df["runtime_sec"] = pd.to_numeric(logs_df["runtime"], errors="coerce")
    logs_df = logs_df.dropna(subset=["pred_value"])

    report = {
        "status": "OK",
        "total_predictions": int(len(logs_df)),
        "avg_runtime_sec": round(float(logs_df["runtime_sec"].mean()), 5),
        "max_runtime_sec": round(float(logs_df["runtime_sec"].max()), 5),
        "drift_threshold_ratio": drift_threshold,
        "countries": {},
    }

    for country, group in logs_df.groupby("country"):
        preds = group["pred_value"].to_numpy(dtype=float)
        if country not in all_models:
            report["countries"][country] = {"count": int(len(preds)), "status": "MODEL_NOT_FOUND"}
            continue

        bundle = all_models[country]
        ref_sample = np.array(bundle["train_y_sample"], dtype=float)
        ref_std = max(float(bundle["train_target_std"]), 1.0)
        w_dist = float(wasserstein_distance(ref_sample, preds))
        ratio = w_dist / ref_std

        outliers = None
        if len(preds) >= 10:
            iso = IsolationForest(random_state=42, contamination=0.05)
            flags = iso.fit_predict(preds.reshape(-1, 1))
            outliers = int(np.sum(flags == -1))

        country_status = "DRIFT_WARNING" if ratio > drift_threshold else "OK"
        if country_status != "OK":
            report["status"] = "DRIFT_WARNING"

        report["countries"][country] = {
            "count": int(len(preds)),
            "pred_mean": round(float(np.mean(preds)), 2),
            "train_mean": round(float(bundle["train_target_mean"]), 2),
            "wasserstein_distance": round(w_dist, 2),
            "drift_ratio": round(ratio, 3),
            "isolation_forest_outliers": outliers,
            "status": country_status,
        }

    os.makedirs(LOG_DIR, exist_ok=True)
    out_file = os.path.join(LOG_DIR, "monitoring-report-test.json" if test else "monitoring-report.json")
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitorizare performanță și drift pentru API-ul AAVAIL.")
    parser.add_argument("--test", action="store_true", help="Analizează logurile și modelele de test.")
    args = parser.parse_args()
    print(json.dumps(run_monitoring(test=args.test), indent=2))
