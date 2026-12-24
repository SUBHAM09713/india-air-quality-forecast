"""CPCB station data → clean city-day PM2.5 series, with weather.

Sources (both on Hugging Face; see README for credits):
  * AtmosIQ/cpcb: CPCB / state-board ground stations, daily, 2009-2025 (compiled + cleaned
    by AtmosIQ). We use 179 stations in 20 cities, 2015-2025.
  * AkshayKarthick/india-weather-air-quality: daily Open-Meteo weather (ERA5 reanalysis)
    for the same cities, 2020 onwards.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STATION_URL = "https://huggingface.co/datasets/AtmosIQ/cpcb/resolve/main/merged_cpcb_clean.csv"
WEATHER_URL = "https://huggingface.co/datasets/AkshayKarthick/india-weather-air-quality/resolve/main/weather_daily.csv"
CITIES = ["Agra", "Ahmedabad", "Bengaluru", "Bhopal", "Chandigarh", "Chennai", "Delhi", "Guwahati", "Hyderabad",
          "Jaipur", "Kanpur", "Kolkata", "Lucknow", "Mumbai", "Nagpur", "Patna", "Pune", "Thiruvananthapuram",
          "Varanasi", "Visakhapatnam"]
# Indian National AQI sub-index bands for 24-h PM2.5 (µg/m³)
AQI_BANDS = [(0, 30, "Good"), (30, 60, "Satisfactory"), (60, 90, "Moderate"), (90, 120, "Poor"),
             (120, 250, "Very Poor"), (250, np.inf, "Severe")]
DIWALI = pd.to_datetime(["2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14",
                         "2021-11-04", "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20"])


def build_station_table():
    """Run once where Hugging Face is reachable: 159 MB CSV → small parquet of our cities."""
    out = DATA / "station_daily.parquet"
    if out.exists():
        return
    df = pd.read_csv(STATION_URL, usecols=["date", "station", "city", "pm25", "pm10", "no2"])
    df["date"] = pd.to_datetime(df["date"])
    df = df[df.city.isin(CITIES) & (df.date >= "2015-01-01")]
    DATA.mkdir(exist_ok=True)
    df.to_parquet(out, index=False)


def load_stations() -> pd.DataFrame:
    build_station_table()
    s = pd.read_parquet(DATA / "station_daily.parquet")
    s["date"] = pd.to_datetime(s["date"])
    return s


def load_weather() -> pd.DataFrame:
    f = DATA / "weather_daily.csv"
    w = pd.read_csv(f if f.exists() else WEATHER_URL, parse_dates=["date"])
    keep = ["date", "city", "temperature_2m_mean", "temperature_2m_min", "precipitation_sum", "relative_humidity_2m_mean",
            "wind_speed_10m_max", "wind_direction_10m_dominant", "shortwave_radiation_sum"]
    return w[w.city.isin(CITIES)][keep]


def aqi_category(pm25):
    pm25 = np.asarray(pm25, float)
    idx = np.zeros(len(pm25), int)
    for k, (lo, hi, _) in enumerate(AQI_BANDS):
        idx[(pm25 > lo) & (pm25 <= hi)] = k
    return idx


# ------------------------------------------------------------------ quality flags

def quality_flags(s: pd.DataFrame) -> pd.DataFrame:
    """Flag station-day PM2.5 values that can't be right. Returns s with boolean flag columns."""
    s = s.sort_values(["station", "date"]).copy()
    s["flag_pm25_gt_pm10"] = (s.pm25 > s.pm10 * 1.05) & s.pm10.notna()           # PM2.5 is part of PM10
    s["flag_nonpositive"] = s.pm25 <= 1
    # a sensor stuck on one value: identical reading ≥ 4 days running
    same = s.groupby("station").pm25.transform(lambda x: x.ne(x.shift()).cumsum())
    run = s.groupby(["station", same]).pm25.transform("size")
    s["flag_stuck"] = (run >= 4) & s.pm25.notna()
    # far from every other station in the same city that day (needs ≥ 3 stations reporting)
    med = s.groupby(["city", "date"]).pm25.transform("median")
    n = s.groupby(["city", "date"]).pm25.transform("count")
    s["flag_outlier"] = (n >= 3) & ((s.pm25 > 4 * med) & (s.pm25 - med > 150) | (s.pm25 < med / 5) & (med > 40))
    s["flag_any"] = s[["flag_pm25_gt_pm10", "flag_nonpositive", "flag_stuck", "flag_outlier"]].any(axis=1)
    return s


# ------------------------------------------------------------------ city series

def station_ratios(s: pd.DataFrame, since: str, until: str) -> pd.Series:
    """Each station's usual ratio to its city's daily mean, learned on [since, until)."""
    t = s[(s.date >= since) & (s.date < until) & s.pm25.notna()].copy()
    t["r"] = t.pm25 / t.groupby(["city", "date"]).pm25.transform("mean")
    return t.groupby("station").r.mean()


def city_series(s: pd.DataFrame) -> pd.DataFrame:
    """City-day PM2.5 = mean of the stations that reported (after quality flags are removed)."""
    s = s[s.pm25.notna()]
    g = s.groupby(["city", "date"]).pm25
    return pd.DataFrame({"pm25": g.mean(), "n_stations": g.size()}).reset_index()


def ratio_city_mean(day: pd.DataFrame, ratios: pd.Series, all_stations: list[str]) -> float:
    """Ratio estimator for the all-station city mean from a subset of stations:
    (sum of readings / sum of those stations' usual ratios) × average ratio of all stations."""
    r_sub = day.station.map(ratios).fillna(1.0).sum()
    r_all = ratios.reindex(all_stations).fillna(1.0).mean()
    return float(day.pm25.sum() / r_sub * r_all)
