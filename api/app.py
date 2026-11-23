"""HTTP API for the live forecast.

  GET /health                      model version and data dates
  GET /forecast?region=NSW1        today's 24 hourly forecasts (MW) with an 80% interval
  GET /forecast                    all five regions

The forecast is computed on the first request of each day and cached.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import live  # noqa: E402

app = FastAPI(title="NEM day-ahead demand forecast", version="1.0")
_cache = {}


def today_forecast():
    day = datetime.now(live.TZ).date().isoformat()
    if day not in _cache:
        _cache.clear()
        _cache[day] = live.forecast(day)[1]
    return day, _cache[day]


@app.get("/health")
def health():
    meta = json.loads((live.MODELS / "meta.json").read_text())
    return {"status": "ok", "model_trained": meta["trained"], "training_data_end": meta["data_end"]}


@app.get("/forecast")
def forecast(region: str | None = None):
    try:
        day, fc = today_forecast()
    except RuntimeError as e:  # demand for yesterday not yet published
        raise HTTPException(status_code=503, detail=str(e))
    if region is None:
        return {"day": day, "unit": "MW", "regions": fc}
    region = region.upper()
    if region not in fc:
        raise HTTPException(status_code=404, detail=f"unknown region {region}; use one of {list(fc)}")
    return {"day": day, "region": region, "unit": "MW",
            "hours": [f"{h:02d}:00" for h in range(24)], **{k: fc[region][k] for k in ("forecast", "lo", "hi")}}
