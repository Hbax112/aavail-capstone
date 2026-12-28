import os
import re
import glob
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "previous_7",
    "previous_14",
    "previous_28",
    "previous_70",
    "previous_year",
    "recent_invoices",
    "recent_views",
]

COLUMN_MAP = {
    "StreamID": "stream_id",
    "TimesViewed": "times_viewed",
    "total_price": "price",
}


def normalize_country(country):
    """Normalizează numele țării pentru chei și nume de fișiere consistente."""
    return re.sub(r"[^a-z0-9]+", "_", str(country).strip().lower()).strip("_")


def fetch_data(data_dir):
    """Citește și combină toate fișierele JSON din data_dir într-un singur DataFrame."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Directorul de date nu există: {data_dir}")

    json_files = sorted(glob.glob(os.path.join(data_dir, "*.json")))
    if not json_files:
        raise FileNotFoundError(f"Nu există fișiere JSON în: {data_dir}")

    frames = []
    for path in json_files:
        temp = pd.read_json(path)
        temp.columns = [col.strip() for col in temp.columns]
        temp = temp.rename(columns=COLUMN_MAP)
        frames.append(temp)

    df = pd.concat(frames, ignore_index=True)

    required = {"country", "invoice", "price", "stream_id", "times_viewed", "year", "month", "day"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Lipsesc coloane obligatorii în date: {sorted(missing)}")

    df["country"] = df["country"].astype(str).str.strip()
    df["country_key"] = df["country"].apply(normalize_country)
    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stream_id"] = df["stream_id"].astype(str).str.strip()
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
    df["times_viewed"] = pd.to_numeric(df["times_viewed"], errors="coerce").fillna(0).astype(int)
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df["day"] = df["day"].astype(int)
    df["invoice_date"] = pd.to_datetime(df[["year", "month", "day"]])

    df = df.sort_values("invoice_date").reset_index(drop=True)
    return df


def convert_to_ts(df_orig, country=None, start_date=None, end_date=None):
    """Agregă tranzacțiile în serie temporală zilnică continuă."""
    if country is not None and normalize_country(country) != "all":
        target_key = normalize_country(country)
        sub = df_orig[df_orig["country_key"] == target_key]
        if sub.empty:
            raise ValueError(f"Țara nu a fost găsită în date: {country}")
    else:
        sub = df_orig

    min_d = start_date if start_date is not None else df_orig["invoice_date"].min()
    max_d = end_date if end_date is not None else df_orig["invoice_date"].max()
    all_dates = pd.date_range(start=min_d, end=max_d, freq="D")

    grouped = sub.groupby("invoice_date").agg(
        purchases=("price", "size"),
        unique_invoices=("invoice", "nunique"),
        unique_streams=("stream_id", "nunique"),
        total_views=("times_viewed", "sum"),
        revenue=("price", "sum"),
    )

    ts = (
        pd.DataFrame({"date": all_dates})
        .merge(grouped, left_on="date", right_index=True, how="left")
        .fillna(0)
    )

    for col in ["purchases", "unique_invoices", "unique_streams", "total_views"]:
        ts[col] = ts[col].astype(int)
    ts["revenue"] = ts["revenue"].astype(float)
    ts["year_month"] = ts["date"].dt.strftime("%Y-%m")
    return ts


def fetch_ts(data_dir, clean=False, top_n=10, save_cache=True):
    """Returnează dicționar {country_key: ts_df} pentru 'all' și top N țări după venit."""
    ts_dir = os.path.join(data_dir, "ts-data")

    if not clean and os.path.isdir(ts_dir):
        cached_files = sorted(glob.glob(os.path.join(ts_dir, "ts-*.csv")))
        if cached_files:
            result = {}
            for path in cached_files:
                key = os.path.basename(path)[len("ts-") : -len(".csv")]
                result[key] = pd.read_csv(path, parse_dates=["date"])
            return result

    df = fetch_data(data_dir)
    min_d = df["invoice_date"].min()
    max_d = df["invoice_date"].max()

    top_countries = (
        df.groupby("country_key")["price"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )

    ts_data = {"all": convert_to_ts(df, country="all", start_date=min_d, end_date=max_d)}
    for key in top_countries:
        ts_data[key] = convert_to_ts(df, country=key, start_date=min_d, end_date=max_d)

    if save_cache:
        os.makedirs(ts_dir, exist_ok=True)
        for key, ts_df in ts_data.items():
            ts_df.to_csv(os.path.join(ts_dir, f"ts-{key}.csv"), index=False)

    return ts_data


def engineer_features(ts_df, training=True):
    """Construiește trăsăturile de lag și ținta = venitul cumulat în următoarele 30 de zile."""
    df = ts_df.sort_values("date").reset_index(drop=True)
    rev = df["revenue"].astype(float)

    X = pd.DataFrame(
        {
            "previous_7": rev.shift(1).rolling(7, min_periods=1).sum().fillna(0.0),
            "previous_14": rev.shift(1).rolling(14, min_periods=1).sum().fillna(0.0),
            "previous_28": rev.shift(1).rolling(28, min_periods=1).sum().fillna(0.0),
            "previous_70": rev.shift(1).rolling(70, min_periods=1).sum().fillna(0.0),
            "previous_year": rev.shift(335).rolling(30, min_periods=1).sum().fillna(0.0),
            "recent_invoices": df["unique_invoices"].astype(float).shift(1).rolling(30, min_periods=1).mean().fillna(0.0),
            "recent_views": df["total_views"].astype(float).shift(1).rolling(30, min_periods=1).mean().fillna(0.0),
        }
    )

    # Suma veniturilor pe fereastra [t, t+29] (30 de zile)
    y = rev.iloc[::-1].rolling(30, min_periods=30).sum().iloc[::-1].to_numpy(dtype=float)
    dates = df["date"].dt.strftime("%Y-%m-%d").to_numpy()

    if training:
        valid = ~np.isnan(y)
        if len(df) > 60:
            valid = valid & (np.arange(len(df)) >= 28)
        X = X.loc[valid].reset_index(drop=True)
        y = y[valid]
        dates = dates[valid]

    return X[FEATURE_COLS], y, dates


if __name__ == "__main__":
    default_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cs-train")
    raw_df = fetch_data(default_dir)
    span_days = (raw_df["invoice_date"].max() - raw_df["invoice_date"].min()).days
    print(f"Rânduri totale: {len(raw_df)}")
    print(f"Interval date: {raw_df['invoice_date'].min().date()} -> {raw_df['invoice_date'].max().date()} ({span_days} zile)")
    print(f"Date unice: {raw_df['invoice_date'].nunique()}")
    print("\nTop 10 țări după venit total:")
    print(raw_df.groupby("country")["price"].sum().sort_values(ascending=False).head(10).round(2))

    series_map = fetch_ts(default_dir, clean=True, top_n=10, save_cache=True)
    print(f"\nSerii temporale generate și salvate: {list(series_map.keys())}")
