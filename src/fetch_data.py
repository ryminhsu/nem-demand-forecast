"""Download AEMO price-and-demand files and Open-Meteo hourly weather.

AEMO: monthly CSVs per region (5-minute intervals from Oct 2021, 30-minute before).
Open-Meteo: ERA5-based historical archive, one point per region.
Open-Meteo previous-runs API: archived weather forecasts made one day earlier, for the test period.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REGIONS = ["NSW1", "QLD1", "VIC1", "SA1", "TAS1"]
START, END = "2020-01", "2026-10"

# One weather point per region, at the main load centre.
POINTS = {
    "NSW1": (-33.87, 151.21),  # Sydney
    "QLD1": (-27.47, 153.03),  # Brisbane
    "VIC1": (-37.81, 144.96),  # Melbourne
    "SA1": (-34.93, 138.60),   # Adelaide
    "TAS1": (-42.88, 147.33),  # Hobart
}
WEATHER_VARS = [
    "temperature_2m", "apparent_temperature", "relative_humidity_2m",
    "shortwave_radiation", "cloud_cover", "wind_speed_10m", "precipitation",
]
HEADERS = {"User-Agent": "Mozilla/5.0 (portfolio data download)"}


def fetch_aemo():
    out = RAW / "aemo"
    for month in pd.period_range(START, END, freq="M"):
        for region in REGIONS:
            f = out / f"{region}_{month.strftime('%Y%m')}.csv"
            if f.exists() and f.stat().st_size > 1000:
                continue
            url = ("https://www.aemo.com.au/aemo/data/nem/priceanddemand/"
                   f"PRICE_AND_DEMAND_{month.strftime('%Y%m')}_{region}.csv")
            for attempt in range(3):
                try:
                    r = requests.get(url, headers=HEADERS, timeout=60)
                    r.raise_for_status()
                    f.write_bytes(r.content)
                    break
                except Exception as e:  # noqa: BLE001
                    print("retry", region, month, e, file=sys.stderr)
                    time.sleep(3)
            time.sleep(0.3)
        print("aemo", month, flush=True)


def fetch_weather():
    out = RAW / "weather"
    for region, (lat, lon) in POINTS.items():
        f = out / f"{region}.csv"
        if f.exists():
            continue
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": f"{START}-01", "end_date": "2026-10-31",
            "hourly": ",".join(WEATHER_VARS),
            "timezone": "Australia/Brisbane",  # AEMO market time is AEST, no daylight saving
        }
        r = requests.get("https://archive-api.open-meteo.com/v1/archive",
                         params=params, headers=HEADERS, timeout=300)
        r.raise_for_status()
        pd.DataFrame(r.json()["hourly"]).to_csv(f, index=False)
        print("weather", region, flush=True)
        time.sleep(2)


def fetch_forecast_weather():
    """Forecasts issued the day before (24-48 h lead), as a production system would have had them."""
    out = RAW / "weather_fc"
    out.mkdir(parents=True, exist_ok=True)
    for region, (lat, lon) in POINTS.items():
        f = out / f"{region}.csv"
        if f.exists():
            continue
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": "2025-06-20", "end_date": "2026-10-31",
            "hourly": ",".join(v + "_previous_day1" for v in WEATHER_VARS),
            "timezone": "Australia/Brisbane",
        }
        r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast",
                         params=params, headers=HEADERS, timeout=300)
        r.raise_for_status()
        w = pd.DataFrame(r.json()["hourly"])
        w.columns = [c.replace("_previous_day1", "") for c in w.columns]
        w.to_csv(f, index=False)
        print("forecast weather", region, flush=True)
        time.sleep(2)


if __name__ == "__main__":
    (RAW / "weather").mkdir(parents=True, exist_ok=True)
    fetch_weather()
    fetch_forecast_weather()
    fetch_aemo()
