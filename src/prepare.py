"""Turn raw AEMO and weather files into one hourly table and a day-ahead feature table.

Forecast setting: at midnight before day D, forecast the 24 hourly demand values of day D.
Demand known up to the end of D-1. Models are trained with weather for day D taken from the reanalysis archive.
For the test period a second table, features_fc.parquet, swaps in the weather forecasts
issued the day before, which is what a live system would have had at midnight.
"""
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
REGIONS = ["NSW1", "QLD1", "VIC1", "SA1", "TAS1"]
STATE = {"NSW1": "NSW", "QLD1": "QLD", "VIC1": "VIC", "SA1": "SA", "TAS1": "TAS"}
WEATHER = ["temperature_2m", "apparent_temperature", "relative_humidity_2m",
           "shortwave_radiation", "cloud_cover", "wind_speed_10m", "precipitation"]

SPLITS = {
    "train": ("2020-01-08", "2024-06-30"),
    "val": ("2024-07-01", "2025-06-30"),
    "test": ("2025-07-01", "2026-10-31"),
}


def load_demand(region: str) -> pd.Series:
    frames = []
    for f in sorted((RAW / "aemo").glob(f"{region}_*.csv")):
        d = pd.read_csv(f, usecols=["SETTLEMENTDATE", "TOTALDEMAND"])
        frames.append(d)
    d = pd.concat(frames)
    t = pd.to_datetime(d["SETTLEMENTDATE"], format="%Y/%m/%d %H:%M:%S")
    # SETTLEMENTDATE marks the end of the interval: 5 min from Oct 2021, 30 min before.
    step = np.where(t >= "2021-10-01 00:05", 5, 30)
    start = t - pd.to_timedelta(step, unit="min")
    s = pd.Series(d["TOTALDEMAND"].to_numpy(), index=start).sort_index()
    s = s[~s.index.duplicated()]
    return s.resample("1h").mean()


def load_weather(region: str, forecast: bool = False) -> pd.DataFrame:
    w = pd.read_csv(RAW / "weather" / f"{region}.csv", parse_dates=["time"]).set_index("time")[WEATHER]
    if forecast:
        fc = pd.read_csv(RAW / "weather_fc" / f"{region}.csv", parse_dates=["time"]).set_index("time")[WEATHER]
        w = w.copy()
        idx = fc.index.intersection(w.index)
        w.loc[idx] = fc.loc[idx]
    return w


def hourly_table(forecast: bool = False) -> pd.DataFrame:
    rows = []
    for r in REGIONS:
        d = load_demand(r).rename("demand").to_frame().join(load_weather(r, forecast), how="inner")
        d["demand"] = d["demand"].interpolate(limit=3)
        d["region"] = r
        rows.append(d)
    h = pd.concat(rows)
    h.index.name = "time"
    return h.reset_index()


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    t = df["time"]
    df["hour"] = t.dt.hour
    df["dow"] = t.dt.day_of_week
    df["month"] = t.dt.month
    doy = t.dt.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    years = range(2019, 2028)
    hol = {r: holidays.Australia(subdiv=STATE[r], years=years) for r in REGIONS}
    df["holiday"] = [int(d in hol[r]) for d, r in zip(t.dt.date, df["region"])]
    df["offday"] = ((df["dow"] >= 5) | (df["holiday"] == 1)).astype(int)
    return df


def day_ahead_features(h: pd.DataFrame) -> pd.DataFrame:
    """One row per (region, target hour). Lags only use data up to the end of the previous day."""
    out = []
    for r, g in h.groupby("region"):
        g = g.set_index("time").asfreq("1h")
        g["region"] = r
        y = g["demand"]
        f = pd.DataFrame(index=g.index)
        f["region"] = r
        f["demand"] = y
        f["lag_24"] = y.shift(24)    # same hour yesterday
        f["lag_48"] = y.shift(48)
        f["lag_168"] = y.shift(168)  # same hour last week
        day = y.index.normalize()
        daily = y.groupby(day).agg(["mean", "max", "min"])
        prev = daily.shift(1).reindex(day)
        f["prev_mean"] = prev["mean"].to_numpy()
        f["prev_max"] = prev["max"].to_numpy()
        f["prev_min"] = prev["min"].to_numpy()
        last = y[y.index.hour == 23].shift(1, freq="1h")  # value at 23:00 of D-1, stamped 00:00 of D
        f["last_obs"] = last.reindex(day).to_numpy()
        for c in WEATHER:
            f[c] = g[c]
        temp = g["temperature_2m"]
        tday = temp.groupby(day).agg(["max", "min", "mean"]).reindex(day)
        f["tmax_day"] = tday["max"].to_numpy()
        f["tmin_day"] = tday["min"].to_numpy()
        f["tmean_day"] = tday["mean"].to_numpy()
        f["tmean_prev"] = temp.groupby(day).mean().shift(1).reindex(day).to_numpy()
        f["cdd"] = np.clip(temp - 22, 0, None)
        f["hdd"] = np.clip(16 - temp, 0, None)
        f["temp_lag_24"] = temp.shift(24)
        out.append(f.reset_index())
    df = pd.concat(out, ignore_index=True)
    df = add_calendar(df)
    df["split"] = None
    for name, (a, b) in SPLITS.items():
        m = (df["time"] >= a) & (df["time"] < pd.Timestamp(b) + pd.Timedelta(days=1))
        df.loc[m, "split"] = name
    return df.dropna(subset=["split"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    h = hourly_table()
    h.to_parquet(OUT / "hourly.parquet")
    df = day_ahead_features(h)
    # keep only complete days so every forecast covers 24 hours
    full = df.dropna().groupby(["region", df["time"].dt.date])["time"].transform("size") == 24
    df = df.dropna()[full]
    df.to_parquet(OUT / "features.parquet")

    # same rows, but target-day weather from the forecast issued the day before
    fc = day_ahead_features(hourly_table(forecast=True))
    fc = fc[fc.split == "test"].set_index(["time", "region"])
    obs = df.set_index(["time", "region"])
    fc = fc.reindex(obs.index[obs.split == "test"])
    for c in ["tmean_prev", "temp_lag_24"]:  # yesterday's weather is observed by then
        fc[c] = obs.loc[fc.index, c]
    fc.reset_index().to_parquet(OUT / "features_fc.parquet")
    t_obs = obs.loc[fc.index, "temperature_2m"]
    print("forecast vs reanalysis temperature MAE by region:",
          (fc["temperature_2m"] - t_obs).abs().groupby(level="region").mean().round(2).to_dict())
    print(df.groupby(["split", "region"]).size().unstack())
    print(df.groupby("region")["demand"].describe()[["mean", "min", "max"]].round(0))
