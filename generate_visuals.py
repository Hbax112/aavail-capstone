import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error

from cslib import engineer_features, fetch_data, fetch_ts
from model import _candidate_models

os.makedirs("images", exist_ok=True)
sns.set_theme(style="whitegrid")

df = fetch_data("data/cs-train")
ts_all = fetch_ts("data/cs-train")["all"]

# 1. Top 10 țări după venit
top_rev = df.groupby("country")["price"].sum().sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(x=top_rev.values, y=top_rev.index, ax=ax)
ax.set_title("Top 10 Countries by Total Revenue")
ax.set_xlabel("Total Revenue")
fig.tight_layout()
fig.savefig("images/eda_top_countries.png", dpi=150)
plt.close(fig)

# 2. Valori lipsă (customer_id etc.)
missing = df.drop(columns=["country_key", "invoice_date"]).isna().sum()
fig, ax = plt.subplots(figsize=(9, 4))
sns.barplot(x=missing.index, y=missing.values, ax=ax)
ax.set_title("Missing Values per Column (cs-train)")
ax.set_ylabel("Missing Count")
plt.xticks(rotation=30, ha="right")
fig.tight_layout()
fig.savefig("images/eda_missing_values.png", dpi=150)
plt.close(fig)

# 3. Serii temporale zilnice (revenue, purchases, views)
fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
axes[0].plot(ts_all["date"], ts_all["revenue"], color="tab:blue")
axes[0].set_title("Daily Revenue (All Countries)")
axes[1].plot(ts_all["date"], ts_all["purchases"], color="tab:green")
axes[1].set_title("Daily Purchases (All Countries)")
axes[2].plot(ts_all["date"], ts_all["total_views"], color="tab:orange")
axes[2].set_title("Daily Total Stream Views (All Countries)")
fig.tight_layout()
fig.savefig("images/eda_revenue_timeseries.png", dpi=150)
plt.close(fig)

# 4. Comparare modele vs baseline (cronologic 75/25)
X, y, dates = engineer_features(ts_all, training=True)
split_idx = int(len(X) * 0.75)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]
test_dates = pd.to_datetime(dates[split_idx:])

baseline_pred = X_test["previous_28"].to_numpy(dtype=float) * (30.0 / 28.0)
scores = [
    {
        "model": "baseline_prev28",
        "rmse": float(np.sqrt(mean_squared_error(y_test, baseline_pred))),
        "mae": float(mean_absolute_error(y_test, baseline_pred)),
    }
]
preds_map = {"baseline_prev28": baseline_pred}

for name, pipe in _candidate_models(test=False).items():
    pipe.fit(X_train, y_train)
    preds = np.maximum(0.0, pipe.predict(X_test))
    preds_map[name] = preds
    scores.append(
        {
            "model": name,
            "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "mae": float(mean_absolute_error(y_test, preds)),
        }
    )

scores_df = pd.DataFrame(scores).sort_values("rmse")
print("\nMetrici comparare modele (All Countries, hold-out cronologic):")
print(scores_df.to_string(index=False))
best_name = scores_df.iloc[0]["model"]

# Bar chart RMSE & MAE
melted = scores_df.melt(id_vars="model", value_vars=["rmse", "mae"], var_name="metric", value_name="error")
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.barplot(data=melted, x="model", y="error", hue="metric", ax=ax)
ax.set_title("Model Comparison vs Baseline (30-Day Revenue Error)")
fig.tight_layout()
fig.savefig("images/model_comparison_metrics.png", dpi=150)
plt.close(fig)

# Time-series overlay: Actual vs Baseline vs Best Model
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(test_dates, y_test, label="Actual 30-day revenue", linewidth=2, color="black")
ax.plot(test_dates, preds_map["baseline_prev28"], label="Baseline (prev 28d scaled)", linestyle="--", color="tab:red")
ax.plot(test_dates, preds_map[best_name], label=f"Best model ({best_name})", linewidth=2, color="tab:blue")
ax.set_title("Actual vs Baseline vs Best Model (Test Period)")
ax.set_ylabel("30-Day Revenue")
ax.legend()
fig.tight_layout()
fig.savefig("images/model_vs_baseline.png", dpi=150)
plt.close(fig)
print(f"\nGrafice salvate în images/. Cel mai bun model pe split-ul de test: {best_name}")
