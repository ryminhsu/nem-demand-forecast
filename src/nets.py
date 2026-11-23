"""Network inputs and the two neural models, shared by train.py and live.py."""
import numpy as np
import torch
import torch.nn as nn

REGIONS = ["NSW1", "QLD1", "VIC1", "SA1", "TAS1"]

PAST = ["demand", "temperature_2m", "apparent_temperature", "relative_humidity_2m",
        "shortwave_radiation", "cloud_cover", "wind_speed_10m", "precipitation"]
FUT = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "shortwave_radiation",
       "cloud_cover", "wind_speed_10m", "precipitation"]
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "holiday", "offday"]
LOOKBACK = 168


def build_windows(df, df_fut=None):
    """Per region: past 168 h of demand + weather, next 24 h of weather + calendar, target 24 h.

    df_fut, if given, replaces the target-day weather (used for the forecast-weather test).
    """
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df.dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df.dow / 7)
    sets = {s: {"past": [], "fut": [], "y": [], "reg": [], "time": [], "scale": []} for s in ("train", "val", "test")}
    for ri, r in enumerate(REGIONS):
        d = df[df.region == r].set_index("time").sort_index().asfreq("1h")
        tr = d[d.split == "train"]
        mu = tr[PAST].mean()
        sd = tr[PAST].std()
        z = (d[PAST] - mu) / sd
        w = d[FUT]
        if df_fut is not None:
            alt = df_fut[df_fut.region == r].set_index("time")[FUT]
            w = w.copy()
            w.loc[alt.index] = alt
        fz = (w - mu[FUT]) / sd[FUT]
        cal = d[CAL]
        days = d.index[(d.index.hour == 0)]
        for t0 in days:
            i = d.index.get_loc(t0)
            if i < LOOKBACK or i + 24 > len(d):
                continue
            split = d["split"].iloc[i]
            y = d["demand"].iloc[i:i + 24]
            past = z.iloc[i - LOOKBACK:i].to_numpy()
            fut = np.concatenate([fz.iloc[i:i + 24].to_numpy(), cal.iloc[i:i + 24].to_numpy()], 1)
            if not isinstance(split, str) or y.isna().any() or np.isnan(past).any() or np.isnan(fut).any():
                continue
            S = sets[split]
            S["past"].append(past); S["fut"].append(fut)
            S["y"].append(((y - mu["demand"]) / sd["demand"]).to_numpy())
            S["reg"].append(ri); S["time"].append(t0); S["scale"].append((mu["demand"], sd["demand"]))
    out = {}
    for s, S in sets.items():
        out[s] = {
            "past": torch.tensor(np.array(S["past"]), dtype=torch.float32),
            "fut": torch.tensor(np.array(S["fut"]), dtype=torch.float32),
            "y": torch.tensor(np.array(S["y"]), dtype=torch.float32),
            "reg": torch.tensor(S["reg"]),
            "time": S["time"],
            "scale": np.array(S["scale"]),
        }
    return out


class Seq2Seq(nn.Module):
    def __init__(self, n_past, n_fut, n_reg, hidden=128, emb=8, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(n_reg, emb)
        self.enc = nn.GRU(n_past + emb, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.dec = nn.GRU(n_fut + emb, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, past, fut, reg):
        e = self.emb(reg)
        _, h = self.enc(torch.cat([past, e[:, None].expand(-1, past.shape[1], -1)], -1))
        o, _ = self.dec(torch.cat([fut, e[:, None].expand(-1, fut.shape[1], -1)], -1), h)
        return self.head(o).squeeze(-1)


class PatchTransformer(nn.Module):
    """Tokens: 7 daily patches of the past week (24 h x past features each) and the 24 target
    hours (weather + calendar). A Transformer encoder mixes them; the 24 target-hour tokens
    are read out as the forecast."""

    def __init__(self, n_past, n_fut, n_reg, d=96, heads=4, layers=3, dropout=0.1):
        super().__init__()
        self.past_in = nn.Linear(24 * n_past, d)
        self.fut_in = nn.Linear(n_fut, d)
        self.pos = nn.Parameter(torch.zeros(1, 7 + 24, d))
        nn.init.normal_(self.pos, std=0.02)
        self.emb = nn.Embedding(n_reg, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, past, fut, reg):
        b = past.shape[0]
        p = self.past_in(past.reshape(b, 7, -1))
        f = self.fut_in(fut)
        x = torch.cat([p, f], 1) + self.pos + self.emb(reg)[:, None]
        x = self.enc(x)
        return self.head(self.norm(x[:, 7:])).squeeze(-1)
