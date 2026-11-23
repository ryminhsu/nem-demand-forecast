"""Live day-ahead forecasts with the Transformer.

  python src/live.py train      refit on all data to date, save weights and scaling to models/
  python src/live.py forecast   forecast today from the latest AEMO demand and Open-Meteo weather,
                                update docs/live.json and docs/live_history.csv

The forecast is meant to run shortly after midnight (AEST), when AEMO has published the
previous day's demand: the same setting as the backtest.
"""
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nets import CAL, FUT, LOOKBACK, PAST, REGIONS, PatchTransformer, build_windows  # noqa: E402
from prepare import add_calendar, load_demand  # noqa: E402
from fetch_data import HEADERS, POINTS, WEATHER_VARS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DOCS = ROOT / "docs"
RAW = ROOT / "data" / "raw" / "aemo"
TZ = ZoneInfo("Australia/Brisbane")  # AEMO market time, no daylight saving
SEEDS = [0, 1, 2]
EPOCHS = 60  # fitted on the training years only, this schedule matches the early-stopped runs on validation


def train(epochs=EPOCHS, seeds=SEEDS):
    """Fit on every complete day in features.parquet. No validation split is left, so the epoch
    count is fixed from the backtest instead of early stopping."""
    df = pd.read_parquet(ROOT / "data/processed/features.parquet").assign(split="train")
    W = build_windows(df)["train"]
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    MODELS.mkdir(exist_ok=True)
    n = len(W["y"])
    print("windows", n, "device", device, flush=True)
    for seed in seeds:
        torch.manual_seed(seed)
        m = PatchTransformer(W["past"].shape[-1], W["fut"].shape[-1], len(REGIONS)).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(n)
            total = 0.0
            for b in range(0, n, 128):
                idx = perm[b:b + 128]
                p = m(W["past"][idx].to(device), W["fut"][idx].to(device), W["reg"][idx].to(device))
                loss = torch.nn.functional.l1_loss(p, W["y"][idx].to(device))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                total += float(loss) * len(idx)
            sched.step()
            print(f"seed {seed} epoch {ep + 1} loss {total / n:.4f}", flush=True)
        torch.save(m.to("cpu").state_dict(), MODELS / f"tf_s{seed}.pt")

    scale = {}
    for r in REGIONS:
        d = df[df.region == r]
        scale[r] = {"mu": d[PAST].mean().round(6).to_dict(), "sd": d[PAST].std().round(6).to_dict()}
    meta = {
        "trained": datetime.now(TZ).strftime("%Y-%m-%d"),
        "data_end": str(df.time.max().date()),
        "seeds": seeds, "epochs": epochs,
        "n_past": int(W["past"].shape[-1]), "n_fut": int(W["fut"].shape[-1]),
        "scale": scale,
        "band": interval_band(),
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=1))


def interval_band():
    """80% band per region and hour from the backtest errors with forecast weather (test period),
    the closest match to live conditions. The validation-year band proved too narrow."""
    f = ROOT / "results/predictions.parquet"
    if not f.exists():  # keep the band from the previous fit
        return json.loads((MODELS / "meta.json").read_text())["band"]
    p = pd.read_parquet(f)
    t = p[p.split == "test"].dropna(subset=["tf_fc"])
    e = (t["demand"] - t["tf_fc"]).groupby([t.region, t.time.dt.hour])
    q = e.quantile([0.1, 0.9]).unstack()
    return {r: {"lo": q.loc[r][0.1].round(1).tolist(), "hi": q.loc[r][0.9].round(1).tolist()} for r in REGIONS}


def get(url, **kw):
    """GET with a few retries; both services time out now and then."""
    for attempt in range(4):
        try:
            res = requests.get(url, headers=HEADERS, timeout=90, **kw)
            res.raise_for_status()
            return res
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))


def fetch_recent_demand(day):
    """Download the AEMO monthly files covering the week before `day` (current month is overwritten)."""
    RAW.mkdir(parents=True, exist_ok=True)
    months = sorted({(day - timedelta(days=k)).strftime("%Y%m") for k in (0, 8)})
    for r in REGIONS:
        for mth in months:
            url = f"https://www.aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{mth}_{r}.csv"
            res = get(url)
            (RAW / f"{r}_{mth}.csv").write_bytes(res.content)


def fetch_weather(region):
    lat, lon = POINTS[region]
    res = get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": lat, "longitude": lon, "hourly": ",".join(WEATHER_VARS),
        "past_days": 8, "forecast_days": 2, "timezone": "Australia/Brisbane",
    })
    w = pd.DataFrame(res.json()["hourly"])
    w["time"] = pd.to_datetime(w["time"])
    return w.set_index("time")


def load_models(meta):
    nets = []
    for s in meta["seeds"]:
        m = PatchTransformer(meta["n_past"], meta["n_fut"], len(REGIONS))
        m.load_state_dict(torch.load(MODELS / f"tf_s{s}.pt", map_location="cpu"))
        nets.append(m.eval())
    return nets


@torch.no_grad()
def forecast(day=None):
    """Forecast the 24 hours of `day` (default: today in AEST). Returns one dict per region."""
    meta = json.loads((MODELS / "meta.json").read_text())
    nets = load_models(meta)
    day = pd.Timestamp(day or datetime.now(TZ).date())
    t0 = day.normalize()
    fetch_recent_demand(day)
    out = {}
    for ri, r in enumerate(REGIONS):
        demand = load_demand(r)
        past_idx = pd.date_range(t0 - pd.Timedelta(hours=LOOKBACK), periods=LOOKBACK, freq="1h")
        last = demand.dropna().index.max()
        if last < past_idx[-1]:
            raise RuntimeError(f"{r}: demand published up to {last}, need {past_idx[-1]}")
        w = fetch_weather(r)
        fut_idx = pd.date_range(t0, periods=24, freq="1h")
        past = w.reindex(past_idx).assign(demand=demand.reindex(past_idx).interpolate(limit=3))
        cal = add_calendar(pd.DataFrame({"time": fut_idx, "region": r}))
        cal["hour_sin"] = np.sin(2 * np.pi * cal.hour / 24)
        cal["hour_cos"] = np.cos(2 * np.pi * cal.hour / 24)
        cal["dow_sin"] = np.sin(2 * np.pi * cal.dow / 7)
        cal["dow_cos"] = np.cos(2 * np.pi * cal.dow / 7)
        mu = pd.Series(meta["scale"][r]["mu"]); sd = pd.Series(meta["scale"][r]["sd"])
        z_past = ((past[PAST] - mu[PAST]) / sd[PAST]).to_numpy()
        z_fut = np.concatenate([((w.reindex(fut_idx)[FUT] - mu[FUT]) / sd[FUT]).to_numpy(),
                                cal[CAL].to_numpy()], 1)
        if np.isnan(z_past).any() or np.isnan(z_fut).any():
            raise RuntimeError(f"{r}: missing inputs")
        x_past = torch.tensor(z_past[None], dtype=torch.float32)
        x_fut = torch.tensor(z_fut[None], dtype=torch.float32)
        reg = torch.tensor([ri])
        z = np.mean([m(x_past, x_fut, reg).numpy()[0] for m in nets], axis=0)
        mw = z * sd["demand"] + mu["demand"]
        band = meta["band"][r]
        out[r] = {
            "forecast": [round(float(v)) for v in mw],
            "lo": [round(float(v + a)) for v, a in zip(mw, band["lo"])],
            "hi": [round(float(v + b)) for v, b in zip(mw, band["hi"])],
            "temperature": [round(float(v), 1) for v in w.reindex(fut_idx)["temperature_2m"]],
            "recent": [None if pd.isna(v) else round(float(v)) for v in past["demand"].iloc[-48:]],
        }
    return str(t0.date()), out


def update_history(day, fc):
    """Append today's forecast and fill in actuals for earlier days now that AEMO has them."""
    f = DOCS / "live_history.csv"
    t0 = pd.Timestamp(day)
    new = pd.concat([pd.DataFrame({"time": pd.date_range(t0, periods=24, freq="1h"), "region": r,
                                   "forecast": v["forecast"], "actual": np.nan}) for r, v in fc.items()])
    if f.exists():
        h = pd.read_csv(f, parse_dates=["time"])
        new = pd.concat([h[h.time.dt.normalize() != t0], new], ignore_index=True)
    h = new
    for r in REGIONS:
        d = load_demand(r)
        m = (h.region == r) & h.actual.isna()
        h.loc[m, "actual"] = d.reindex(h.loc[m, "time"]).round().to_numpy()
    h = h.sort_values(["time", "region"])
    h.to_csv(f, index=False, date_format="%Y-%m-%d %H:%M")
    return h


def track_record(h, days=14):
    """Daily WAPE of the live forecasts for days whose actuals are complete."""
    done = h.dropna(subset=["actual"])
    done = done[done.groupby([done.region, done.time.dt.date])["actual"].transform("size") == 24]
    if done.empty:
        return {}
    done = done[done.time >= done.time.max().normalize() - pd.Timedelta(days=days - 1)]
    rec = {}
    for r, g in done.groupby("region"):
        rec[r] = {
            "time": g.time.dt.strftime("%Y-%m-%dT%H:%M").tolist(),
            "forecast": g["forecast"].astype(int).tolist(),
            "actual": g["actual"].astype(int).tolist(),
            "wape": round(float((g.forecast - g.actual).abs().sum() / g.actual.abs().sum() * 100), 2),
        }
    return rec


def main_forecast():
    day, fc = forecast()
    h = update_history(day, fc)
    meta = json.loads((MODELS / "meta.json").read_text())
    live = {
        "day": day,
        "issued": datetime.now(TZ).strftime("%Y-%m-%d %H:%M"),
        "model": {"trained": meta["trained"], "data_end": meta["data_end"], "seeds": len(meta["seeds"])},
        "regions": fc,
        "record": track_record(h),
        "first_day": str(h.time.min().date()),
    }
    DOCS.mkdir(exist_ok=True)
    (DOCS / "live.json").write_text(json.dumps(live, separators=(",", ":")))
    print(day, {r: max(v["forecast"]) for r, v in fc.items()})


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "forecast"
    if cmd == "train":
        train(*(int(a) for a in sys.argv[2:3]))
    else:
        main_forecast()
