"""Feature engineering for AirWise Colombo."""
import numpy as np
import pandas as pd

WEATHER_COLS = ["temperature_2m", "relative_humidity_2m", "precipitation",
                "wind_speed_10m", "surface_pressure", "cloud_cover"]
HORIZONS = [1, 2, 3]
CLASS_BINS = [-np.inf, 15, 25, np.inf]   # Good / Moderate / Unhealthy (sensitive)
CLASS_NAMES = ["Good", "Moderate", "Unhealthy for sensitive groups"]

FEATURE_COLS = (
    ["pm2_5", "pm10"] + WEATHER_COLS
    + [f"pm25_lag{l}" for l in [1, 2, 3, 7]] + ["pm10_lag1"]
    + [f"pm25_roll{w}" for w in [3, 7, 14]] + ["pm25_std7"]
    + ["month_sin", "month_cos", "dayofweek"]
)


def make_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly data (with a 'time' column or index) -> one row per day."""
    df = hourly.copy()
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time")
    agg = {"pm2_5": "mean", "pm10": "mean", "precipitation": "sum"}
    agg.update({c: "mean" for c in WEATHER_COLS if c != "precipitation"})
    return df.resample("D").agg(agg).dropna(subset=["pm2_5"])


def add_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Add inputs that only use day t or earlier (no leakage)."""
    d = daily.copy()
    for lag in [1, 2, 3, 7]:
        d[f"pm25_lag{lag}"] = d["pm2_5"].shift(lag)
    d["pm10_lag1"] = d["pm10"].shift(1)
    for w in [3, 7, 14]:
        d[f"pm25_roll{w}"] = d["pm2_5"].rolling(w).mean()
    d["pm25_std7"] = d["pm2_5"].rolling(7).std()
    month = d.index.month
    d["month_sin"] = np.sin(2 * np.pi * month / 12)
    d["month_cos"] = np.cos(2 * np.pi * month / 12)
    d["dayofweek"] = d.index.day_of_week
    return d


def add_targets(d: pd.DataFrame) -> pd.DataFrame:
    """Add future PM2.5 values and class labels (training only)."""
    d = d.copy()
    for h in HORIZONS:
        d[f"target_d{h}"] = d["pm2_5"].shift(-h)
        d[f"class_d{h}"] = pd.cut(d[f"target_d{h}"], bins=CLASS_BINS, labels=[0, 1, 2])
    return d


def build_training_table(hourly: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline for training: daily -> features -> targets -> drop NaN rows."""
    return add_targets(add_features(make_daily(hourly))).dropna()
