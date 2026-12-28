# AAVAIL 30-Day Revenue Forecasting Pipeline

End-to-end AI workflow for forecasting AAVAIL's next 30-day revenue (combined across all countries and for each of the top 10 revenue-generating countries), with automated data ingestion, model comparison, Flask API, isolated unit tests, drift monitoring, and Docker deployment.

## Peer-Review Criteria Mapping

| # | Criterion | Artifact |
| --- | --- | --- |
| 1 | Unit tests for the API | `unittests/ApiTests.py` |
| 2 | Unit tests for the model | `unittests/ModelTests.py` |
| 3 | Unit tests for logging | `unittests/LoggerTests.py` |
| 4 | Single script runs all tests & passes | `run-tests.py` |
| 5 | Performance monitoring mechanism | `monitoring.py` (Wasserstein distance + IsolationForest + latency stats) |
| 6 | Read/write test isolation from prod | `test=True` flag (`models/test-*.joblib`, `logs/*-test.log`) + `app.config["TEST_MODE"]` |
| 7 | API works for one country & `all` | `app.py` (`/predict`, `/train`, `/logs`) |
| 8 | Data ingestion as function/script | `cslib.py` (`fetch_data`, `convert_to_ts`, `fetch_ts`) |
| 9 | Multiple models compared | `model.py`, `generate_visuals.py` |
| 10 | EDA uses visualizations | `images/eda_*.png` |
| 11 | Working Docker image | `Dockerfile`, `requirements.txt` |
| 12 | Model vs. baseline visualization | `images/model_comparison_metrics.png`, `images/model_vs_baseline.png` |

## EDA Visualizations
![Top 10 Countries](images/eda_top_countries.png)
![Missing Values](images/eda_missing_values.png)
![Daily Time Series](images/eda_revenue_timeseries.png)


## Models vs baseline

Using a chronological train/test split (75% / 25%) for all countries combined, I compared a simple baseline (previous 28 days scaled up to 30 days) against Ridge, Random Forest, and Gradient Boosting:

| Model | RMSE | MAE |
| --- | ---: | ---: |
| `baseline_prev28` | 28,553.63 | 24,289.97 |
| `gradient_boosting` | 43,133.37 | 38,747.82 |
| `random_forest` | 59,745.22 | 52,366.60 |
| `ridge` | 247,003.58 | 234,903.85 |

Among the ML models, Gradient Boosting clearly performed best (and is the model `model.py` selects and retrains on all data before saving), while Ridge struggled badly—probably due to correlated lag features and distribution shift in the hold-out window. Interestingly, the simple trailing 28-day baseline still beat all three ML regressors on this split, which makes sense given the relatively short time series and noisy revenue spikes; a solid next iteration would be comparing against Prophet/SARIMA or incorporating calendar/seasonality features.

*(Small note: these table numbers come from running `generate_visuals.py` locally with `scikit-learn 1.6.1`. In the Docker `/predict` response below, `gradient_boosting` reports `rmse_uncertainty: 43187.93`—a ~54.56 difference caused by `scikit-learn 1.9.1` running inside the container.)*

![Model Comparison Metrics](images/model_comparison_metrics.png)
![Actual vs Baseline vs Best Model](images/model_vs_baseline.png)


![Model Comparison Metrics](images/model_comparison_metrics.png)
![Actual vs Baseline vs Best Model](images/model_vs_baseline.png)

## How to Run
```bash
pip install -r requirements.txt
python cslib.py
python model.py
python run-tests.py
python monitoring.py
```

### Unit Test Output (Docker)
```text
test_01_home (ApiTests.ApiTests.test_01_home) ... ok
test_02_predict_all (ApiTests.ApiTests.test_02_predict_all) ... ok
test_03_predict_single_country_flat_json (ApiTests.ApiTests.test_03_predict_single_country_flat_json) ... ok
test_04_predict_invalid_input (ApiTests.ApiTests.test_04_predict_invalid_input) ... ok
test_05_logs_endpoints (ApiTests.ApiTests.test_05_logs_endpoints) ... ok
test_06_train_endpoint (ApiTests.ApiTests.test_06_train_endpoint) ... ok
test_01_train_log_create_and_fill (LoggerTests.LoggerTests.test_01_train_log_create_and_fill) ... ok
test_02_predict_log_create_and_fill (LoggerTests.LoggerTests.test_02_predict_log_create_and_fill) ... ok
test_01_train_creates_isolated_test_models (ModelTests.ModelTests.test_01_train_creates_isolated_test_models) ... ok
test_02_load_returns_models_and_data (ModelTests.ModelTests.test_02_load_returns_models_and_data) ... ok
test_03_predict_all_and_single_country (ModelTests.ModelTests.test_03_predict_all_and_single_country) ... ok
test_04_predict_rejects_invalid_inputs (ModelTests.ModelTests.test_04_predict_rejects_invalid_inputs) ... ok

----------------------------------------------------------------------
Ran 12 tests in 0.337s

OK
```

### Docker Build & Run
```bash
docker build -t aavail-capstone .
docker run --rm -p 8080:8080 --name aavail-api aavail-capstone
docker run --rm aavail-capstone python run-tests.py
```

### Example API Calls (`all` and `united_kingdom`)
```bash
curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" \
  -d '{"query": {"country": "all", "year": "2019", "month": "06", "day": "01"}}'
```
```json
{"country":"all","model_name":"gradient_boosting","model_version":1.0,"note":"exact_date","target_date":"2019-06-01","y_pred":[197033.19],"y_proba":{"ci_lower":153845.26,"ci_upper":240221.12,"rmse_uncertainty":43187.93}}
```

```bash
curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" \
  -d '{"query": {"country": "united_kingdom", "year": "2019", "month": "06", "day": "01"}}'
```
```json
{"country":"united_kingdom","model_name":"gradient_boosting","model_version":1.0,"note":"exact_date","target_date":"2019-06-01","y_pred":[173029.27],"y_proba":{"ci_lower":139210.3,"ci_upper":206848.24,"rmse_uncertainty":33818.97}}
```

### Monitoring Output
```json
{
  "status": "OK",
  "total_predictions": 2,
  "avg_runtime_sec": 0.03125,
  "max_runtime_sec": 0.0364,
  "drift_threshold_ratio": 1.5,
  "countries": {
    "all": {
      "count": 1,
      "pred_mean": 197033.19,
      "train_mean": 194242.84,
      "wasserstein_distance": 49840.17,
      "drift_ratio": 0.576,
      "isolation_forest_outliers": null,
      "status": "OK"
    },
    "united_kingdom": {
      "count": 1,
      "pred_mean": 173029.27,
      "train_mean": 174320.33,
      "wasserstein_distance": 45207.54,
      "drift_ratio": 0.534,
      "isolation_forest_outliers": null,
      "status": "OK"
    }
  }
}
```
