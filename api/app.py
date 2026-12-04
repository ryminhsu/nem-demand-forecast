"""HTTP API for the live forecast.

  GET /health                      model version and data dates
  GET /forecast?region=NSW1        today's 24 hourly forecasts (MW) with an 80% interval
  GET /forecast                    all five regions
  POST /ask {"question": "..."}    question answering over the forecasts (needs ANTHROPIC_API_KEY)

The forecast is computed on the first request of each day and cached.
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import live  # noqa: E402

app = FastAPI(title="NEM day-ahead demand forecast", version="1.1")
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


def _assistant_store():
    """Files baked into the image, with today's forecast swapped in when it can be computed."""
    from assistant import Store

    s = Store()
    try:
        day, fc = today_forecast()
        s.live = {**s.live, "day": day, "regions": fc,
                  "issued": datetime.now(live.TZ).strftime("%Y-%m-%d %H:%M")}
    except Exception:  # noqa: BLE001 - fall back to the last committed forecast
        pass
    return s


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.post("/ask")
def ask_question(q: Question):
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise HTTPException(status_code=503, detail="assistant not configured: set ANTHROPIC_API_KEY")
    import anthropic
    from assistant import ask

    try:
        r = ask(q.question, store=_assistant_store())
    except anthropic.RateLimitError:
        raise HTTPException(status_code=429, detail="rate limited, try again shortly")
    except anthropic.APIStatusError as e:
        raise HTTPException(status_code=502, detail=f"model API error {e.status_code}")
    except anthropic.APIConnectionError:
        raise HTTPException(status_code=502, detail="could not reach the model API")
    return {k: r[k] for k in ("answer", "tool_calls", "unverified_numbers", "model")}
