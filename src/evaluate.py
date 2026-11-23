"""Score the test period, write metrics, README figures and the dashboard data file."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
WEB = ROOT / "web"
REGIONS = ["NSW1", "QLD1", "VIC1", "SA1", "TAS1"]
NAMES = {"NSW1": "New South Wales", "QLD1": "Queensland", "VIC1": "Victoria",
         "SA1": "South Australia", "TAS1": "Tasmania"}
MODELS = ["naive", "xgb", "gru", "tf", "blend"]
NETS = ["gru", "tf"]
LABEL = {"naive": "Same hour last week", "xgb": "XGBoost", "gru": "GRU", "tf": "Transformer",
         "blend": "Average of the three"}
SHORT = {"naive": "Last week", "xgb": "XGBoost", "gru": "GRU", "tf": "Transformer", "blend": "Average"}
INTERVALS = {"80": (0.10, 0.90), "90": (0.05, 0.95)}

INK, MUTED, GRID = "#17232D", "#6B7780", "#E3E7E6"
COL = {"actual": INK, "naive": "#A3ACB0", "xgb": "#1D6F8C", "gru": "#C2612C", "tf": "#7A4E9C", "blend": "#5B7F3A"}


def wape(y, p):
    return float(np.abs(y - p).sum() / np.abs(y).sum() * 100)


def scores(d, models=MODELS, suffix=""):
    """suffix="_fc" scores the forecasts made with forecast weather (the naive model has none)."""
    out = {}
    day = d["time"].dt.date
    peak_true = d.groupby(day)["demand"].max()
    for m in models:
        col = m + suffix if suffix and m != "naive" else m
        e = d[col] - d["demand"]
        peak_pred = d.groupby(day)[col].max()
        out[m] = {
            "mae": round(float(e.abs().mean()), 1),
            "wape": round(wape(d["demand"].to_numpy(), d[col].to_numpy()), 2),
            "bias": round(float(e.mean()), 1),
            "peak_mae": round(float((peak_pred - peak_true).abs().mean()), 1),
            "peak_pct": round(float(((peak_pred - peak_true).abs() / peak_true).mean() * 100), 2),
        }
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    FIG.mkdir(exist_ok=True)
    p = pd.read_parquet(RES / "predictions.parquet")
    p["blend"] = p[["xgb", "gru", "tf"]].mean(axis=1)
    p["blend_fc"] = p[["xgb_fc", "gru_fc", "tf_fc"]].mean(axis=1)
    info = json.load(open(RES / "training_info.json"))

    val = p[p.split == "val"].dropna(subset=NETS)
    test = p[p.split == "test"].dropna(subset=NETS + ["xgb_fc", "gru_fc", "tf_fc"])

    metrics = {"test": {}, "val": {}, "seeds": {k: {} for k in NETS}, "test_fc": {}}
    for r in REGIONS:
        t = test[test.region == r]
        metrics["test"][r] = scores(t)
        metrics["val"][r] = scores(val[val.region == r])
        metrics["test_fc"][r] = scores(t, suffix="_fc")
        for k in NETS:
            ws = [wape(t["demand"].to_numpy(), t[c].to_numpy()) for c in t.columns if c.startswith(k + "_s")]
            metrics["seeds"][k][r] = {"mean": round(float(np.mean(ws)), 2), "sd": round(float(np.std(ws)), 2),
                                      "n": len(ws)}
    allt = scores(test)
    metrics["test_all"] = allt
    metrics["test_fc_all"] = scores(test, suffix="_fc")
    metrics["gru_seeds"] = metrics["seeds"]["gru"]

    # prediction intervals (split conformal)
    # Residual quantiles of the headline model on the validation year, per region and hour,
    # added to the test forecasts. Coverage is then checked on the test period.
    best = min(["xgb", "gru", "tf", "blend"], key=lambda m: scores(val, [m])[m]["wape"])
    res = val.assign(h=val.time.dt.hour, e=val["demand"] - val[best])
    band = {}
    for lvl, (a, b) in INTERVALS.items():
        q = res.groupby(["region", "h"])["e"].quantile([a, b]).unstack()
        q.columns = ["lo", "hi"]
        band[lvl] = q
    cover = {"model": best}
    for src, col in (("reanalysis", best), ("forecast", best + "_fc")):
        tt = test.assign(h=test.time.dt.hour)
        cover[src] = {}
        for lvl, q in band.items():
            j = tt.join(q, on=["region", "h"])
            lo, hi = j[col] + j["lo"], j[col] + j["hi"]
            inside = (j["demand"] >= lo) & (j["demand"] <= hi)
            cover[src][lvl] = {
                "all": round(float(inside.mean() * 100), 1),
                **{r: round(float(inside[j.region == r].mean() * 100), 1) for r in REGIONS},
                "width_mw": {r: round(float((hi - lo)[j.region == r].mean()), 0) for r in REGIONS},
            }
    metrics["intervals"] = cover
    metrics["period"] = {s: [str(p[p.split == s].time.min().date()), str(p[p.split == s].time.max().date())]
                         for s in ("train", "val", "test")}
    metrics["xgb_params"] = info["xgb"]
    json.dump(metrics, open(RES / "metrics.json", "w"), indent=2)

    # dashboard data
    hourly = pd.read_parquet(ROOT / "data/processed/hourly.parquet")
    dash = {"regions": {}, "period": metrics["period"], "labels": LABEL}
    for r in REGIONS:
        t = test[test.region == r].sort_values("time").set_index("time")
        full = t.reindex(pd.date_range(t.index.min(), t.index.max(), freq="1h"))
        series = {k: [None if pd.isna(v) else int(round(v)) for v in full[k]] for k in ["demand"] + MODELS}
        hrs = full.index.hour
        q = band["80"].loc[r]
        series["lo"] = [None if pd.isna(v) else int(round(v)) for v in full[best] + q["lo"].reindex(hrs).to_numpy()]
        series["hi"] = [None if pd.isna(v) else int(round(v)) for v in full[best] + q["hi"].reindex(hrs).to_numpy()]
        hr = (t.assign(h=t.index.hour).groupby("h")
              .apply(lambda g: {m: round(wape(g["demand"].to_numpy(), g[m].to_numpy()), 2) for m in MODELS},
                     include_groups=False))
        h = hourly[hourly.region == r].set_index("time")
        daily = h.resample("1D").agg({"demand": "mean", "temperature_2m": "mean"}).dropna()
        dash["regions"][r] = {
            "name": NAMES[r],
            "start": str(full.index[0]),
            "series": series,
            "metrics": metrics["test"][r],
            "val": metrics["val"][r],
            "seeds": {k: metrics["seeds"][k][r] for k in NETS},
            "fc": metrics["test_fc"][r],
            "by_hour": {m: [hr[i][m] for i in range(24)] for m in MODELS},
            "scatter": [[round(a, 1), int(round(b))] for a, b in zip(daily["temperature_2m"], daily["demand"])],
            "mean_demand": int(round(t["demand"].mean())),
        }
    dash["test_all"] = allt
    dash["test_fc_all"] = metrics["test_fc_all"]
    val_all = scores(val)
    dash["default_model"] = best
    dash["val_all"] = val_all
    dash["intervals"] = cover
    dash["short"] = SHORT
    (WEB / "data.js").write_text("window.NEM = " + json.dumps(dash, separators=(",", ":")) + ";\n")

    # README figures
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    # 1. map of test WAPE, headline model
    geo = json.load(open(WEB / "australia.geojson"))
    best = dash["default_model"]
    vals = {r: metrics["test"][r][best]["wape"] for r in REGIONS}
    lo, hi = min(vals.values()), max(vals.values())
    cmap = matplotlib.colormaps["YlGnBu_r"]
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for f in geo["features"]:
        reg = f["properties"]["region"]
        fc = cmap(0.15 + 0.6 * (vals[reg] - lo) / max(hi - lo, 1e-9)) if reg in vals else "#EEF0EF"
        for poly in f["geometry"]["coordinates"]:
            ax.add_patch(Polygon(poly[0], closed=True, fc=fc, ec="white", lw=0.8))
    anchors = {"NSW1": (146.5, -32.3), "QLD1": (144.5, -22.5), "VIC1": (144.3, -37.0),
               "SA1": (135.5, -29.5), "TAS1": (146.6, -42.1)}
    for r, (x, y) in anchors.items():
        ax.text(x, y, f"{r[:-1]}\n{vals[r]:.1f}%", ha="center", va="center", fontsize=10,
                color="white" if (vals[r] - lo) / max(hi - lo, 1e-9) < 0.5 else INK, fontweight="bold")
    ax.set_xlim(112, 155); ax.set_ylim(-44.5, -10)
    ax.set_aspect(1.15); ax.axis("off")
    ax.set_title(f"Day-ahead error by NEM region, {LABEL[best]} (WAPE, test period)", fontsize=11, color=INK, loc="left")
    fig.savefig(FIG / "map_wape.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. one week, NSW, hottest week of the test period
    t = test[test.region == "NSW1"].set_index("time")
    w = hourly[(hourly.region == "NSW1")].set_index("time")["temperature_2m"].reindex(t.index)
    start = w.resample("7D").max().idxmax()
    wk = t.loc[start:start + pd.Timedelta(days=7)]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(wk.index, wk["demand"], color=COL["actual"], lw=2, label="Actual")
    q = band["80"].loc["NSW1"]
    hh = wk.index.hour
    ax.fill_between(wk.index, wk[best] + q["lo"].reindex(hh).to_numpy(), wk[best] + q["hi"].reindex(hh).to_numpy(),
                    color=COL[best], alpha=0.13, lw=0, label=f"80% interval ({LABEL[best]})")
    for m in ("naive", "xgb", "gru", "tf"):
        ax.plot(wk.index, wk[m], color=COL[m], lw=1.4, ls="--" if m == "naive" else "-", label=LABEL[m])
    style(ax)
    ax.set_ylabel("MW", color=MUTED)
    ax.set_title(f"NSW demand, week of {start:%d %b %Y} (hottest week in the test period)",
                 fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.savefig(FIG / "nsw_week.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. WAPE by region and model
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    x = np.arange(len(REGIONS)); wdt = 0.16
    for i, m in enumerate(MODELS):
        ax.bar(x + (i - 2) * wdt, [metrics["test"][r][m]["wape"] for r in REGIONS], wdt,
               color=COL[m], label=LABEL[m])
    ax.set_xticks(x, [r[:-1] for r in REGIONS])
    ax.set_ylabel("WAPE (%)", color=MUTED)
    style(ax)
    ax.legend(frameon=False, ncol=5, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.1))
    ax.set_title("Test-period error by region", fontsize=11, color=INK, loc="left")
    fig.savefig(FIG / "wape_by_region.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # README results table
    nseed = metrics["seeds"]["gru"]["NSW1"]["n"]
    rows = ["| Region | " + " | ".join(SHORT[m] for m in MODELS) + " | GRU seed SD | Transformer seed SD |",
            "|---|" + "---:|" * (len(MODELS) + 2)]
    for r in REGIONS + ["all"]:
        M = metrics["test"][r] if r != "all" else allt
        vals = [M[m]["wape"] for m in MODELS]
        cells = [f"**{v:.2f}**" if v == min(vals) else f"{v:.2f}" for v in vals]
        sds = [f"± {metrics['seeds'][k][r]['sd']:.2f}" if r != "all" else "" for k in NETS]
        rows.append(f"| {NAMES.get(r, 'All regions')} | " + " | ".join(cells + sds) + " |")
    vbest = LABEL[best]
    gain = (1 - allt[best]["wape"] / allt["naive"]["wape"]) * 100
    fca = metrics["test_fc_all"]
    rows_fc = ["| Model | Reanalysis weather | Day-before forecast weather | Change |", "|---|---:|---:|---:|"]
    for m in ["xgb", "gru", "tf", "blend"]:
        rows_fc.append(f"| {LABEL[m]} | {allt[m]['wape']:.2f} | {fca[m]['wape']:.2f} | "
                       f"+{fca[m]['wape'] - allt[m]['wape']:.2f} |")
    shift = [f"{NAMES[r]} (WAPE {metrics['val'][r][best]['wape']:.1f}% on validation, {metrics['test'][r][best]['wape']:.1f}% on test)"
             for r in REGIONS if metrics['test'][r][best]['wape'] > 1.15 * metrics['val'][r][best]['wape']]
    rows_iv = ["| Interval | Target coverage | Test coverage, reanalysis weather | Test coverage, forecast weather |",
               "|---|---:|---:|---:|"]
    for lvl in INTERVALS:
        rows_iv.append(f"| {lvl}% | {lvl}% | {cover['reanalysis'][lvl]['all']:.1f}% | {cover['forecast'][lvl]['all']:.1f}% |")
    text = ("WAPE in %, test period, lower is better. Bold marks the best model in each row. "
            f"Seed SD is the standard deviation of single-run scores over {nseed} seeds; "
            "the GRU and Transformer columns are the mean of those runs.\n\n"
            + "\n".join(rows) + "\n\n"
            f"{vbest} had the lowest error on the validation year and is the headline model. "
            f"On the test period it cuts the error of the same-hour-last-week reference by {gain:.0f}% "
            f"and misses the daily peak by {allt[best]['peak_pct']:.1f}% on average.\n\n"
            "**With real weather forecasts.** The models are trained on reanalysis weather. A live system only has "
            "the forecast, so the test period was scored again with the hourly forecasts Open-Meteo archived "
            "one day before each target hour (24 to 48 hours ahead, slightly older than a midnight run would use). "
            "All regions, WAPE %:\n\n" + "\n".join(rows_fc) + "\n\n"
            f"**Prediction intervals.** The {vbest} forecast gets an interval from its own errors on the "
            "validation year (quantiles per region and hour of day, split conformal). Share of test hours "
            "that fall inside:\n\n" + "\n".join(rows_iv) + "\n\n"
            "The intervals are too narrow on the test period. The validation year was easier than the test period "
            "in " + " and ".join(", ".join(shift[:-1]) and [", ".join(shift[:-1]), shift[-1]] or shift)
            + ", so residuals taken from it understate the test errors. Calibrating on a rolling window of recent "
            "errors would track this kind of shift; it is not done here.")
    readme = (ROOT / "README.md").read_text()
    start, end = "<!--RESULTS-->", "<!--/RESULTS-->"
    if end in readme:
        readme = readme[:readme.index(start)] + start + "\n" + text + "\n" + end + readme[readme.index(end) + len(end):]
    else:
        readme = readme.replace(start, start + "\n" + text + "\n" + end)
    (ROOT / "README.md").write_text(readme)

    print(json.dumps({r: {m: metrics["test"][r][m]["wape"] for m in MODELS} for r in REGIONS}, indent=1))
    print("all", {m: allt[m]["wape"] for m in MODELS})
    print("seeds", metrics["seeds"])
    print("fc", {m: metrics["test_fc_all"][m]["wape"] for m in MODELS}, "best", best)
    print("intervals", {k: {l: v[l]["all"] for l in INTERVALS} for k, v in cover.items() if k != "model"})


if __name__ == "__main__":
    main()
