"""Train and score three day-ahead models on every NEM region.

  naive : same hour, one week earlier
  xgb   : gradient-boosted trees, one model per region
  gru   : encoder-decoder GRU shared by all regions (mean of several seeds)
  tf    : Transformer encoder over daily patches of the past week plus the 24 target hours

Each model also scores the test period a second time with target-day weather taken from
forecasts issued the day before (features_fc.parquet) instead of reanalysis.

Training uses the train split, early stopping and model choice use the validation split,
and the test split is scored once at the end.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# XGBoost and PyTorch each bring their own OpenMP runtime; on macOS they crash or hang
# in one process. So each model family runs in its own process: `train.py xgb` / `gru` / `tf`.
MODE = sys.argv[1] if len(sys.argv) > 1 else "xgb"
if MODE == "xgb":
    import xgboost as xgb
else:
    import torch
    import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results"
REGIONS = ["NSW1", "QLD1", "VIC1", "SA1", "TAS1"]

XGB_FEATURES = [
    "hour", "dow", "month", "doy_sin", "doy_cos", "holiday", "offday",
    "lag_24", "lag_48", "lag_168", "prev_mean", "prev_max", "prev_min", "last_obs",
    "temperature_2m", "apparent_temperature", "relative_humidity_2m", "shortwave_radiation",
    "cloud_cover", "wind_speed_10m", "precipitation",
    "tmax_day", "tmin_day", "tmean_day", "tmean_prev", "cdd", "hdd", "temp_lag_24",
]
XGB_GRID = [
    {"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 5},
    {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 10},
    {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 5},
]


def wape(y, p):
    return float(np.abs(y - p).sum() / np.abs(y).sum() * 100)


# XGBoost
def run_xgb(df):
    preds, chosen = [], {}
    for r in REGIONS:
        d = df[df.region == r]
        tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
        best = None
        for params in XGB_GRID:
            m = xgb.XGBRegressor(n_estimators=4000, subsample=0.8, colsample_bytree=0.8,
                                 early_stopping_rounds=100, random_state=0, n_jobs=8, **params)
            m.fit(tr[XGB_FEATURES], tr.demand, eval_set=[(va[XGB_FEATURES], va.demand)], verbose=False)
            score = wape(va.demand.to_numpy(), m.predict(va[XGB_FEATURES]))
            if best is None or score < best[0]:
                best = (score, params, m)
        chosen[r] = {**best[1], "val_wape": round(best[0], 3), "trees": int(best[2].best_iteration) + 1}
        p = d[["time", "region", "split"]].copy()
        p["xgb"] = best[2].predict(d[XGB_FEATURES])
        f = FC[FC.region == r]
        p = p.merge(pd.DataFrame({"time": f.time.to_numpy(), "xgb_fc": best[2].predict(f[XGB_FEATURES])}),
                    on="time", how="left")
        preds.append(p)
        imp = pd.Series(best[2].feature_importances_, index=XGB_FEATURES).sort_values(ascending=False)
        chosen[r]["top_features"] = imp.head(6).round(3).to_dict()
        print("xgb", r, chosen[r]["val_wape"], best[1], flush=True)
    return pd.concat(preds), chosen


if MODE in ("gru", "tf"):
    from nets import CAL, FUT, LOOKBACK, PAST, PatchTransformer, Seq2Seq, build_windows  # noqa: F401

    def train_net(W, seed, device, epochs=60, patience=8):
        torch.manual_seed(seed); np.random.seed(seed)
        tr, va = W["train"], W["val"]
        Net = Seq2Seq if MODE == "gru" else PatchTransformer
        m = Net(tr["past"].shape[-1], tr["fut"].shape[-1], len(REGIONS)).to(device)
        lr = 1e-3 if MODE == "gru" else 5e-4
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        n = len(tr["y"])
        best, best_state, wait = np.inf, None, 0
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(n)
            for b in range(0, n, 128):
                idx = perm[b:b + 128]
                p = m(tr["past"][idx].to(device), tr["fut"][idx].to(device), tr["reg"][idx].to(device))
                loss = nn.functional.l1_loss(p, tr["y"][idx].to(device))
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            v = predict(m, va, device)
            vl = float(np.mean(np.abs(v - va["y"].numpy())))
            sched.step(vl)
            if vl < best - 1e-4:
                best, wait = vl, 0
                best_state = {k: x.detach().clone() for k, x in m.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
        m.load_state_dict(best_state)
        return m, best, ep + 1


    @torch.no_grad()
    def predict(m, S, device):
        m.eval()
        out = []
        for b in range(0, len(S["y"]), 512):
            out.append(m(S["past"][b:b + 512].to(device), S["fut"][b:b + 512].to(device),
                         S["reg"][b:b + 512].to(device)).cpu().numpy())
        return np.concatenate(out)


    def to_frame(S, z, name):
        mu, sd = S["scale"][:, :1], S["scale"][:, 1:]
        mw = z * sd + mu
        rows = []
        for k, t0 in enumerate(S["time"]):
            rows.append(pd.DataFrame({"time": pd.date_range(t0, periods=24, freq="1h"),
                                      "region": REGIONS[int(S["reg"][k])], name: mw[k]}))
        return pd.concat(rows)


def run_net(df, seeds):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    W = build_windows(df)
    Wfc = build_windows(df, FC)["test"]
    print(MODE, "windows", {s: len(W[s]["y"]) for s in W}, device, flush=True)
    per_seed, per_seed_fc, info = [], [], []
    for seed in seeds:
        m, vl, ep = train_net(W, seed, device)
        frames = [to_frame(W[s], predict(m, W[s], device), MODE) for s in ("val", "test")]
        per_seed.append(pd.concat(frames).set_index(["time", "region"])[MODE])
        per_seed_fc.append(to_frame(Wfc, predict(m, Wfc, device), MODE).set_index(["time", "region"])[MODE])
        info.append({"seed": seed, "val_l1_z": round(vl, 4), "epochs": ep})
        print(MODE, "seed", seed, round(vl, 4), ep, flush=True)
    stack = pd.concat(per_seed, axis=1)
    stack.columns = [f"{MODE}_s{s}" for s in seeds]
    stack[MODE] = stack.mean(axis=1)
    stack[MODE + "_fc"] = pd.concat(per_seed_fc, axis=1).mean(axis=1)
    return stack.reset_index(), info


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA / "features.parquet")
    FC = pd.read_parquet(DATA / "features_fc.parquet")
    if MODE == "xgb":
        xp, xinfo = run_xgb(df)
        xp.to_parquet(OUT / "pred_xgb.parquet")
        json.dump(xinfo, open(OUT / "info_xgb.json", "w"), indent=2)
    elif MODE in ("gru", "tf"):
        seeds = list(range(int(sys.argv[2]) if len(sys.argv) > 2 else 5))
        gp, ginfo = run_net(df, seeds)
        gp.to_parquet(OUT / f"pred_{MODE}.parquet")
        json.dump(ginfo, open(OUT / f"info_{MODE}.json", "w"), indent=2)
    else:  # merge
        base = df[["time", "region", "split", "demand", "lag_168"]].rename(columns={"lag_168": "naive"})
        xp = pd.read_parquet(OUT / "pred_xgb.parquet").drop(columns="split")
        res = base.merge(xp, on=["time", "region"])
        for k in ("gru", "tf"):
            res = res.merge(pd.read_parquet(OUT / f"pred_{k}.parquet"), on=["time", "region"], how="left")
        res.to_parquet(OUT / "predictions.parquet")
        info = {k: json.load(open(OUT / f"info_{k}.json")) for k in ("xgb", "gru", "tf")}
        json.dump(info, open(OUT / "training_info.json", "w"), indent=2)
        print("saved", len(res))
