import numpy as np
import pandas as pd
import pytest

from aq.data import aqi_category, city_series, quality_flags, ratio_city_mean, station_ratios
from aq.run import make_frame


def stations(days=60):
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.date_range("2023-01-01", periods=days):
        base = 100 + 50 * np.sin(d.dayofyear / 10)
        for st, r in [("A", 0.8), ("B", 1.0), ("C", 1.2), ("D", 1.0)]:
            v = base * r * rng.uniform(0.95, 1.05)
            rows.append({"date": d, "city": "X", "station": st, "pm25": v, "pm10": 1.8 * v, "no2": 30.0})
    return pd.DataFrame(rows)


def test_aqi_bands():
    assert list(aqi_category([10, 45, 75, 100, 200, 400])) == [0, 1, 2, 3, 4, 5]
    assert list(aqi_category([30, 60])) == [0, 1]          # band edges belong to the lower band


def test_quality_flags_catch_impossible_values():
    s = stations()
    s.loc[5, "pm25"] = s.loc[5, "pm10"] * 2                  # PM2.5 > PM10
    s.loc[9, "pm25"] = 0.5                                    # near zero
    for i in range(40, 60, 4):                                # station A stuck on one value
        s.loc[i, "pm25"] = 77.0
    f = quality_flags(s)
    assert f.loc[5, "flag_pm25_gt_pm10"] and f.loc[9, "flag_nonpositive"]
    assert f[f.station == "A"].flag_stuck.sum() >= 4
    assert f.flag_any.mean() < 0.1


def test_ratio_estimator_recovers_missing_high_station():
    s = stations()
    ratios = station_ratios(s, "2023-01-01", "2023-02-15")
    day = s[s.date == s.date.max()]
    truth = day.pm25.mean()
    sub = day[day.station != "C"]                             # the station that usually reads 20% high
    assert abs(sub.pm25.mean() - truth) / truth > 0.04
    assert abs(ratio_city_mean(sub, ratios, ["A", "B", "C", "D"]) - truth) / truth < 0.03


def test_city_series_and_frame_have_no_lookahead():
    c = city_series(stations(90))
    w = pd.DataFrame({"date": c.date, "city": c.city, "temperature_2m_mean": 20.0, "temperature_2m_min": 10.0,
                      "precipitation_sum": 0.0, "relative_humidity_2m_mean": 50.0, "wind_speed_10m_max": 5.0,
                      "wind_direction_10m_dominant": 90.0, "shortwave_radiation_sum": 10.0})
    f = make_frame(c, w).set_index("date")
    s = c.set_index("date").pm25
    d = f.index[40]
    assert f.loc[d, "lag0"] == pytest.approx(s[d])
    assert f.loc[d, "lag1"] == pytest.approx(s[d - pd.Timedelta(days=1)])
    assert f.loc[d, "y1"] == pytest.approx(s[d + pd.Timedelta(days=1)])
    assert f.loc[d, "mean7"] == pytest.approx(s[d - pd.Timedelta(days=6): d].mean())
