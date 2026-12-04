"""Tools the assistant can call. Each one reads files that are committed to the repository
(docs/live.json, docs/live_history.csv, results/metrics.json, README.md), so the assistant works
in CI and in the Docker image without the raw data.

Every tool returns a plain dict. Numbers are rounded the way they should be quoted.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REGIONS = {"NSW1": "New South Wales", "QLD1": "Queensland", "VIC1": "Victoria",
           "SA1": "South Australia", "TAS1": "Tasmania"}
MODELS = {"naive": "Same hour last week", "xgb": "XGBoost", "gru": "GRU",
          "tf": "Transformer", "blend": "Average of XGBoost, GRU and Transformer"}


class ToolError(ValueError):
    """Bad input from the model. The message is sent back so it can correct the call."""


def _region(code):
    if code is None:
        return None
    c = str(code).strip().upper()
    if not c.endswith("1"):
        c += "1"
    if c not in REGIONS:
        raise ToolError(f"unknown region {code!r}; the NEM regions are {', '.join(REGIONS)}. "
                        "Western Australia and the Northern Territory are not part of the NEM.")
    return c


def _hour(i):
    return f"{i:02d}:00"


class Store:
    """Loads the files once. Pass another root in tests."""

    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.live = json.loads((self.root / "docs/live.json").read_text())
        self.metrics = json.loads((self.root / "results/metrics.json").read_text())
        self.history = pd.read_csv(self.root / "docs/live_history.csv", parse_dates=["time"])
        self.sections = _split_sections((self.root / "README.md").read_text())

    # ---- today's forecast -------------------------------------------------

    def today_forecast(self, region=None):
        region = _region(region)
        out = {"day": self.live["day"], "issued": self.live["issued"] + " AEST", "unit": "MW",
               "model": "Transformer, mean of %d runs, trained %s" % (
                   self.live["model"]["seeds"], self.live["model"]["trained"]),
               "interval": "80% prediction interval"}
        regs = [region] if region else list(REGIONS)
        out["regions"] = {r: self._region_day(r, hourly=region is not None) for r in regs}
        return out

    def _region_day(self, r, hourly):
        d = self.live["regions"][r]
        fc, lo, hi, temp = d["forecast"], d["lo"], d["hi"], d["temperature"]
        k = max(range(24), key=fc.__getitem__)
        j = min(range(24), key=fc.__getitem__)
        yday = [v for v in d["recent"][-24:] if v is not None]  # actual demand of the previous day
        res = {
            "name": REGIONS[r],
            "peak_mw": fc[k], "peak_hour": _hour(k), "peak_interval_mw": [lo[k], hi[k]],
            "min_mw": fc[j], "min_hour": _hour(j),
            "daily_energy_mwh": int(sum(fc)),
            "max_temperature_c": max(temp), "min_temperature_c": min(temp),
        }
        if yday:
            res["yesterday_actual_peak_mw"] = round(max(yday))
            res["peak_change_vs_yesterday_pct"] = round(100 * (fc[k] / max(yday) - 1), 1)
        if hourly:
            res["hourly"] = [{"hour": _hour(h), "forecast": fc[h], "lo": lo[h], "hi": hi[h],
                              "temperature_c": temp[h]} for h in range(24)]
        return res

    # ---- live track record ------------------------------------------------

    def live_track_record(self, region=None, last_days=None):
        region = _region(region)
        h = self.history.dropna(subset=["actual"]).copy()
        if h.empty:
            return {"note": "no scored live days yet"}
        h["day"] = h["time"].dt.date.astype(str)
        if last_days is not None:
            last_days = int(last_days)
            if last_days < 1:
                raise ToolError("last_days must be at least 1")
            keep = sorted(h["day"].unique())[-last_days:]
            h = h[h["day"].isin(keep)]
        if region:
            h = h[h["region"] == region]
        h["err"] = h["forecast"] - h["actual"]

        def score(g):
            return {"wape_pct": round(100 * g["err"].abs().sum() / g["actual"].abs().sum(), 2),
                    "bias_mw": round(g["err"].mean(), 1),
                    "hours": int(len(g))}

        per_region = {r: score(g) for r, g in h.groupby("region")}
        daily = []
        for (day, r), g in h.groupby(["day", "region"]):
            a, f = g["actual"].max(), g.loc[g["actual"].idxmax(), "forecast"]
            daily.append({"day": day, "region": r, **score(g),
                          "peak_actual_mw": round(a), "forecast_at_peak_hour_mw": round(f)})
        worst = sorted(daily, key=lambda x: -x["wape_pct"])[:3]
        out = {"first_day": h["day"].min(), "last_day": h["day"].max(),
               "scored_days": int(h["day"].nunique()),
               "wape_by_region": per_region,
               "worst_region_days": worst,
               "backtest_reference": "test-period WAPE of the same model with forecast weather: "
                                     + ", ".join(f"{r} {self.metrics['test_fc'][r]['tf']['wape']}"
                                                 for r in REGIONS)}
        if not region:
            out["all_regions"] = score(h)
        if region:
            out["daily"] = [d for d in daily if d["region"] == region]
        return out

    # ---- backtest ---------------------------------------------------------

    def backtest_metrics(self, region=None, weather="reanalysis"):
        region = _region(region)
        if weather not in ("reanalysis", "forecast"):
            raise ToolError("weather must be 'reanalysis' or 'forecast'")
        m = self.metrics
        key = "test" if weather == "reanalysis" else "test_fc"
        table = m[key][region] if region else m[key + "_all"]
        out = {"period": m["period"], "weather": weather,
               "metric_notes": "wape_pct = total absolute error / total demand; peak_pct = error "
                               "of the daily peak in % of the peak; bias_mw = mean(forecast - actual)",
               "models": {MODELS[k]: {"wape_pct": v["wape"], "mae_mw": v["mae"], "bias_mw": v["bias"],
                                      "peak_error_pct": v["peak_pct"]} for k, v in table.items()},
               "headline_model": "Transformer (lowest validation error)"}
        if region:
            out["validation_wape_pct"] = {MODELS[k]: v["wape"] for k, v in m["val"][region].items()}
            out["seed_spread"] = {MODELS[k]: m["seeds"][k][region] for k in ("gru", "tf")}
        cov = m["intervals"][weather]
        out["interval_coverage_pct"] = {
            lvl: {"target": int(lvl), "achieved": cov[lvl][region or "all"],
                  **({"width_mw": cov[lvl]["width_mw"][region]} if region else {})}
            for lvl in ("80", "90")}
        return out

    # ---- documentation search --------------------------------------------

    def search_docs(self, query, k=3):
        q = _tokens(query)
        if not q:
            raise ToolError("empty query")
        n = len(self.sections)
        df = Counter(t for _, body in self.sections for t in set(_tokens(body)))
        avg = sum(len(_tokens(b)) for _, b in self.sections) / n
        scored = []
        for title, body in self.sections:
            toks = _tokens(title + " " + body)
            tf = Counter(toks)
            s = 0.0
            for t in q:  # BM25
                if t not in tf:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(toks) / avg))
            scored.append((s, title, body))
        scored.sort(key=lambda x: -x[0])
        hits = [{"section": t, "text": b} for s, t, b in scored[:k] if s > 0]
        return {"query": query, "results": hits or [], "note": None if hits else "no matching section"}


def _tokens(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 1]


def _split_sections(md):
    """Split README.md into (heading, text) chunks at ## and ### headings and bold paragraph leads."""
    md = re.sub(r"<!--.*?-->", "", md)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)  # images
    chunks, title, buf = [], "Overview", []
    for line in md.splitlines():
        m = re.match(r"#{2,3} (.+)", line)
        b = re.match(r"\*\*(.+?)\.\*\*", line)
        if m or b:
            if "".join(buf).strip():
                chunks.append((title, "\n".join(buf).strip()))
            title = m.group(1) if m else f"{title.split(' / ')[0]} / {b.group(1)}"
            buf = [] if m else [line]
        else:
            buf.append(line)
    if "".join(buf).strip():
        chunks.append((title, "\n".join(buf).strip()))
    return chunks


TOOL_SPECS = [
    {
        "name": "get_today_forecast",
        "description": (
            "Today's day-ahead demand forecast from the live model. Without a region it returns a "
            "summary for all five NEM regions (peak, minimum, daily energy, temperature range, change "
            "against yesterday's actual peak). With a region it adds the 24 hourly values with the "
            "80% interval and the temperature forecast."),
        "input_schema": {
            "type": "object",
            "properties": {"region": {"type": "string", "enum": list(REGIONS),
                                      "description": "NEM region code. Omit for all regions."}},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_live_track_record",
        "description": (
            "How the live forecasts have done against actual demand since the live system started: "
            "WAPE and bias per region, the worst region-days, and the backtest WAPE for comparison. "
            "With a region it also lists each scored day."),
        "input_schema": {
            "type": "object",
            "properties": {
                "region": {"type": "string", "enum": list(REGIONS)},
                "last_days": {"type": "integer", "minimum": 1,
                              "description": "Only the most recent N scored days."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_backtest_metrics",
        "description": (
            "Test-period scores (Jul 2025 to Oct 2026) of every model: WAPE, MAE, bias and daily-peak "
            "error, plus prediction-interval coverage. weather='reanalysis' scores with observed "
            "weather; weather='forecast' with the weather forecasts available the day before, which "
            "is what a live system sees. With a region it adds validation WAPE and seed spread."),
        "input_schema": {
            "type": "object",
            "properties": {
                "region": {"type": "string", "enum": list(REGIONS)},
                "weather": {"type": "string", "enum": ["reanalysis", "forecast"]},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_project_docs",
        "description": (
            "Keyword search over the project write-up: task setup, data, model designs, training, "
            "the live system, API, metrics choice and known limitations. Use it for how and why "
            "questions."),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "A few keywords."}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


def run_tool(store, name, args):
    args = args or {}
    if name == "get_today_forecast":
        return store.today_forecast(args.get("region"))
    if name == "get_live_track_record":
        return store.live_track_record(args.get("region"), args.get("last_days"))
    if name == "get_backtest_metrics":
        return store.backtest_metrics(args.get("region"), args.get("weather", "reanalysis"))
    if name == "search_project_docs":
        return store.search_docs(args.get("query", ""))
    raise ToolError(f"unknown tool {name}")
