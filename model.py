import datetime
import glob
import os
import time
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cslib import engineer_features, fetch_ts, normalize_country
from logger import update_predict_log, update_train_log

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data", "cs-train")
MODEL_VERSION = 1.0
MODEL_VERSION_NOTE = "Ridge vs RandomForest vs GradientBoosting (30-day revenue)"


def _candidate_models(test=False):
    n_est = 20 if test else 100
    return {
        "ridge": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]),
        "random_forest": Pipeline(
            [("scaler", StandardScaler()), ("reg", RandomForestRegressor(n_estimators=n_est, random_state=42))]
        ),
        "gradient_boosting": Pipeline(
            [("scaler", StandardScaler()), ("reg", GradientBoostingRegressor(n_estimators=n_est, random_state=42))]
        ),
    }


def _model_path(country_key, test=False, model_dir=None):
    target_dir = model_dir or MODEL_DIR
    prefix = "test" if test else "sl"
    return os.path.join(target_dir, f"{prefix}-{country_key}-{MODEL_VERSION}.joblib")


def _train_single_country(country_key, ts_df, test=False, model_dir=None):
    start = time.time()
    X, y, dates = engineer_features(ts_df, training=True)

    split_idx = max(1, int(len(X) * 0.75))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Baseline simplu: venitul din ultimele 28 zile scalat la 30 de zile
    baseline_pred = X_test["previous_28"].to_numpy(dtype=float) * (30.0 / 28.0)
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_pred)))
    baseline_mae = float(mean_absolute_error(y_test, baseline_pred))

    results = {}
    best_name = None
    best_rmse = float("inf")
    best_mae = float("inf")

    for name, pipe in _candidate_models(test=test).items():
        pipe.fit(X_train, y_train)
        preds = np.maximum(0.0, pipe.predict(X_test))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        results[name] = {"rmse": round(rmse, 2), "mae": round(mae, 2)}
        if rmse < best_rmse:
            best_rmse = rmse
            best_mae = mae
            best_name = name

    # Reantrenează modelul câștigător pe toate datele disponibile
    final_pipe = _candidate_models(test=test)[best_name]
    final_pipe.fit(X, y)

    bundle = {
        "country": country_key,
        "model": final_pipe,
        "model_name": best_name,
        "version": MODEL_VERSION,
        "eval_rmse": round(best_rmse, 2),
        "eval_mae": round(best_mae, 2),
        "baseline_rmse": round(baseline_rmse, 2),
        "baseline_mae": round(baseline_mae, 2),
        "all_model_scores": results,
        "train_target_mean": float(np.mean(y)),
        "train_target_std": float(np.std(y)) if float(np.std(y)) > 0 else 1.0,
        "train_y_sample": np.quantile(y, np.linspace(0.05, 0.95, 25)).tolist(),
    }

    target_dir = model_dir or MODEL_DIR
    os.makedirs(target_dir, exist_ok=True)
    saved_path = _model_path(country_key, test=test, model_dir=target_dir)
    joblib.dump(bundle, saved_path)

    runtime = f"{time.time() - start:.4f}"
    eval_summary = {
        "best_model": best_name,
        "rmse": round(best_rmse, 2),
        "mae": round(best_mae, 2),
        "baseline_rmse": round(baseline_rmse, 2),
    }
    update_train_log(
        country=country_key,
        date_range=f"{dates[0]}:{dates[-1]}",
        eval_test=eval_summary,
        runtime=runtime,
        model_version=MODEL_VERSION,
        model_version_note=MODEL_VERSION_NOTE,
        test=test,
    )
    return saved_path, eval_summary


def model_train(data_dir=DATA_DIR, test=False, model_dir=None):
    """Antrenează modelele pentru 'all' și top 10 țări (sau doar 2 țări când test=True)."""
    ts_data = fetch_ts(data_dir, clean=False, save_cache=not test)
    keys = sorted(ts_data.keys())

    if test:
        selected = ["all"] if "all" in keys else []
        other = [k for k in keys if k != "all"]
        if other:
            selected.append(other[0])
        keys = selected

    summary = {}
    for country_key in keys:
        _, eval_info = _train_single_country(country_key, ts_data[country_key], test=test, model_dir=model_dir)
        summary[country_key] = eval_info
    return summary


def model_load(data_dir=DATA_DIR, test=False, model_dir=None):
    """Încarcă modelele salvate și seriile temporale."""
    target_dir = model_dir or MODEL_DIR
    prefix = "test" if test else "sl"
    pattern = os.path.join(target_dir, f"{prefix}-*-{MODEL_VERSION}.joblib")

    all_models = {}
    for path in sorted(glob.glob(pattern)):
        bundle = joblib.load(path)
        all_models[bundle["country"]] = bundle

    all_data = fetch_ts(data_dir, clean=False, save_cache=not test) if os.path.isdir(data_dir) else {}
    return all_data, all_models


def model_predict(country, year, month, day, all_models=None, all_data=None, test=False):
    """Prezice venitul total pe următoarele 30 de zile pentru o țară sau 'all'."""
    start = time.time()

    try:
        parsed_date = datetime.date(int(year), int(month), int(day))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Dată invalidă: year={year}, month={month}, day={day}") from exc
    target_date = parsed_date.strftime("%Y-%m-%d")

    if all_models is None or all_data is None:
        all_data, all_models = model_load(test=test)

    if not all_models:
        raise RuntimeError("Nu există modele antrenate. Rulează mai întâi model_train().")

    country_key = normalize_country(country)
    if country_key not in all_models or country_key not in all_data:
        raise ValueError(
            f"Țară nesuportată: '{country}'. Opțiuni valide: {sorted(all_models.keys())}"
        )

    X, _, dates = engineer_features(all_data[country_key], training=False)
    matches = np.where(dates == target_date)[0]
    note = "exact_date"

    if len(matches) > 0:
        idx = int(matches[0])
    elif target_date > dates[-1]:
        idx = len(dates) - 1
        note = f"extrapolated_from_latest:{dates[-1]}"
    else:
        raise ValueError(f"Data {target_date} este anterioară începutului datelor ({dates[0]}).")

    bundle = all_models[country_key]
    query = X.iloc[[idx]]
    y_pred = float(max(0.0, bundle["model"].predict(query)[0]))
    rmse = float(bundle["eval_rmse"])
    confidence = {
        "rmse_uncertainty": round(rmse, 2),
        "ci_lower": round(max(0.0, y_pred - rmse), 2),
        "ci_upper": round(y_pred + rmse, 2),
    }

    runtime = f"{time.time() - start:.4f}"
    update_predict_log(
        country=country_key,
        y_pred=[round(y_pred, 2)],
        y_proba=confidence,
        target_date=target_date,
        runtime=runtime,
        model_version=bundle["version"],
        test=test,
    )

    return {
        "country": country_key,
        "target_date": target_date,
        "y_pred": [round(y_pred, 2)],
        "y_proba": confidence,
        "model_name": bundle["model_name"],
        "model_version": bundle["version"],
        "note": note,
    }


if __name__ == "__main__":
    print("Antrenare modele de producție...")
    train_summary = model_train(test=False)
    for k, info in train_summary.items():
        print(f"  {k}: {info}")
