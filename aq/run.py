"""All experiments (CPU, a few minutes).

  python -m aq.run
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import (AQI_BANDS, DIWALI, ROOT, aqi_category, city_series, load_stations, load_weather,
                   quality_flags, ratio_city_mean, station_ratios)

TEST_FROM = "2024-01-01"
H = list(range(1, 8))
WX = ["temperature_2m_mean", "temperature_2m_min", "precipitation_sum", "relative_humidity_2m_mean",
      "wind_speed_10m_max", "shortwave_radiation_sum"]


# ------------------------------------------------------------------ A. missing data

def composition_bias(s: pd.DataFrame, rng) -> dict:
    """Days when every station of a city reported: hide some stations, re-estimate the city mean."""
    ratios = station_ratios(s, "2022-01-01", TEST_FROM)
    t = s[(s.date >= TEST_FROM) & s.pm25.notna()]
    out = {}
    for scenario in ["random 30% of stations offline", "most polluted station offline"]:
        err_naive, err_adj, bias_naive = [], [], []
        for city, cd in t.groupby("city"):
            stations = sorted(cd.station.unique())
            if len(stations) < 4:
                continue
            active = cd.groupby("station").date.agg(["min", "max"])
            for date, day in cd.groupby("date"):
                live = [st for st in stations if active.loc[st, "min"] <= date <= active.loc[st, "max"]]
                if len(day) < len(live) or len(live) < 4:
                    continue                     # only fully-reported days have a known truth
                truth = day.pm25.mean()
                if scenario.startswith("random"):
                    drop = rng.choice(len(day), max(1, int(0.3 * len(day))), replace=False)
                    sub = day.drop(day.index[drop])
                else:
                    sub = day.drop(day.pm25.idxmax())
                err_naive.append(abs(sub.pm25.mean() - truth) / truth)
                bias_naive.append((sub.pm25.mean() - truth) / truth)
                err_adj.append(abs(ratio_city_mean(sub, ratios, live) - truth) / truth)
        out[scenario] = {"city_days": len(err_naive), "plain_mean_error_pct": round(100 * float(np.mean(err_naive)), 1),
                         "plain_mean_bias_pct": round(100 * float(np.mean(bias_naive)), 1),
                         "ratio_estimator_error_pct": round(100 * float(np.mean(err_adj)), 1)}
    return out


def climatology(c: pd.DataFrame, until: str) -> pd.DataFrame:
    """City × day-of-year mean PM2.5 from years before `until`, smoothed over ±7 days."""
    t = c[c.date < until].copy()
    t["doy"] = t.date.dt.dayofyear.clip(upper=365)
    m = t.groupby(["city", "doy"]).pm25.mean().unstack()
    m = m.reindex(columns=range(1, 366))
    sm = pd.concat([m.iloc[:, -7:], m, m.iloc[:, :7]], axis=1).T.rolling(15, center=True, min_periods=5).mean().T
    sm = sm.iloc[:, 7:-7]
    sm.columns = range(1, 366)
    return sm


def gap_filling(c: pd.DataFrame, clim: pd.DataFrame, rng) -> dict:
    """Hide blocks of 1-14 days in complete 2024-25 city series and fill them back in."""
    res = {}
    t = c[c.date >= TEST_FROM]
    for L in [1, 3, 7, 14]:
        errs = {"carry last value forward": [], "linear interpolation": [], "seasonal average": [],
                "interpolate the anomaly from seasonal": []}
        for city, cd in t.groupby("city"):
            ser = cd.set_index("date").pm25.asfreq("D")
            if ser.isna().mean() > 0.02:
                continue
            ser = ser.interpolate(limit=2)
            for _ in range(40):
                start = rng.integers(10, len(ser) - L - 10)
                mask = np.zeros(len(ser), bool)
                mask[start:start + L] = True
                hidden = ser.copy()
                hidden[mask] = np.nan
                doy = np.minimum(ser.index.dayofyear, 365)
                cl = pd.Series(clim.loc[city].reindex(doy).to_numpy(), index=ser.index)
                fills = {
                    "carry last value forward": hidden.ffill(),
                    "linear interpolation": hidden.interpolate(),
                    "seasonal average": cl,
                    "interpolate the anomaly from seasonal": cl * (hidden / cl).interpolate(),
                }
                for k, f in fills.items():
                    errs[k].append(float(np.mean(np.abs(f[mask] - ser[mask]))))
        res[L] = {k: round(float(np.mean(v)), 1) for k, v in errs.items()}
    return res


# ------------------------------------------------------------------ B. forecasting

def make_frame(c: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """One row per city and issue day t, with targets pm25(t+h) for h = 1..7."""
    rows = []
    for city, cd in c.groupby("city"):
        d = cd.set_index("date").asfreq("D")
        d["city"] = city
        y = d.pm25
        for k in [1, 2, 3, 7, 14, 28]:
            d[f"lag{k - 1}"] = y.shift(k - 1)                 # lag0 = today's value, known at issue time
        d["mean7"] = y.rolling(7, min_periods=4).mean()
        d["mean30"] = y.rolling(30, min_periods=15).mean()
        d["trend3"] = y - y.shift(3)
        for h in H:
            d[f"y{h}"] = y.shift(-h)
        rows.append(d.reset_index())
    f = pd.concat(rows, ignore_index=True)
    f = f.merge(w, on=["date", "city"], how="left")
    ww = w.copy()
    for h in H:                                               # "perfect forecast" weather for the target day
        x = ww.copy()
        x["date"] = x["date"] - pd.Timedelta(days=h)
        f = f.merge(x.rename(columns={c: f"{c}_t{h}" for c in WX})[["date", "city"] + [f"{c}_t{h}" for c in WX]],
                    on=["date", "city"], how="left")
    f["doy_sin"] = np.sin(2 * np.pi * f.date.dt.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * f.date.dt.dayofyear / 365.25)
    days_to_diwali = np.full(len(f), 999.0)
    for dd in DIWALI:
        delta = (dd - f.date).dt.days.to_numpy().astype(float)
        days_to_diwali = np.where(np.abs(delta) < np.abs(days_to_diwali), delta, days_to_diwali)
    f["days_to_diwali"] = np.clip(days_to_diwali, -30, 30)
    f["city_code"] = f.city.astype("category").cat.codes
    return f[f.date >= "2020-01-01"]


BASE = ["lag0", "lag1", "lag2", "lag6", "lag13", "lag27", "mean7", "mean30", "trend3", "doy_sin", "doy_cos",
        "days_to_diwali", "city_code"] + WX


def forecast(f: pd.DataFrame, clim: pd.DataFrame) -> dict:
    tr, te = f[f.date < TEST_FROM], f[f.date >= TEST_FROM]
    out = {"train_rows": int(len(tr)), "test_rows": int(len(te)), "by_h": {}, "by_city_h1": {}, "by_season_h1": {}}
    preds_h1 = {}
    for h in H:
        tgt = f"y{h}"
        a, b = tr.dropna(subset=[tgt, "lag0"]), te.dropna(subset=[tgt, "lag0"])
        truth = b[tgt].to_numpy()
        doy = (b.date + pd.Timedelta(days=h)).dt.dayofyear.clip(upper=365)
        clim_pred = clim.stack().reindex(list(zip(b.city, doy))).to_numpy()
        P = {"persistence (today's value)": b.lag0.to_numpy(), "seasonal average": clim_pred}
        for name, feats in [("gradient boosting", BASE), ("gradient boosting + perfect weather forecast",
                                                          BASE + [f"{c}_t{h}" for c in WX])]:
            m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=0,
                                              categorical_features=[feats.index("city_code")], loss="absolute_error")
            m.fit(a[feats], a[tgt])
            P[name] = m.predict(b[feats])
        row = {}
        for k, p in P.items():
            ok = ~np.isnan(p)
            row[k] = {"mae": round(float(np.mean(np.abs(p[ok] - truth[ok]))), 1),
                      "aqi_category_acc": round(float(np.mean(aqi_category(p[ok]) == aqi_category(truth[ok]))), 3)}
        out["by_h"][h] = row
        print("h", h, {k: v["mae"] for k, v in row.items()}, flush=True)
        if h == 1:
            preds_h1 = {k: v for k, v in P.items()}
            preds_h1["truth"], preds_h1["city"], preds_h1["date"] = truth, b.city.to_numpy(), b.date.to_numpy()
    # next-day alerts for "Very Poor" or worse (PM2.5 > 120)
    t, alerts = preds_h1["truth"], {}
    bad = t > 120
    for k in ["persistence (today's value)", "seasonal average", "gradient boosting"]:
        p = preds_h1[k]
        hit = p > 120
        alerts[k] = {"recall": round(float((hit & bad).sum() / bad.sum()), 3),
                     "precision": round(float((hit & bad).sum() / max(hit.sum(), 1)), 3)}
    out["very_poor_alerts_h1"] = {"days": int(bad.sum()), **alerts}
    # by season and city, h = 1
    month = pd.to_datetime(preds_h1["date"]).month
    seasons = {"winter (Nov-Feb)": np.isin(month, [11, 12, 1, 2]), "summer (Mar-May)": np.isin(month, [3, 4, 5]),
               "monsoon (Jun-Sep)": np.isin(month, [6, 7, 8, 9]), "October": month == 10}
    for sname, msk in seasons.items():
        out["by_season_h1"][sname] = {k: round(float(np.nanmean(np.abs(preds_h1[k][msk] - t[msk]))), 1)
                                      for k in ["persistence (today's value)", "gradient boosting"]}
        out["by_season_h1"][sname]["mean_pm25"] = round(float(t[msk].mean()), 1)
    for city in sorted(set(preds_h1["city"])):
        msk = preds_h1["city"] == city
        out["by_city_h1"][city] = {"mean_pm25": round(float(t[msk].mean()), 1),
                                   "persistence": round(float(np.mean(np.abs(preds_h1["persistence (today's value)"][msk] - t[msk]))), 1),
                                   "gbm": round(float(np.mean(np.abs(preds_h1["gradient boosting"][msk] - t[msk]))), 1)}
    np.savez(ROOT / "results" / "preds_h1.npz", **{k.split(" ")[0]: v for k, v in preds_h1.items()})
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    s = quality_flags(load_stations())
    flags = {k: int(s[k].sum()) for k in s.columns if k.startswith("flag")}
    clean = s[~s.flag_any]
    out = {"station_days": int(len(s)), "stations": int(s.station.nunique()), "cities": int(s.city.nunique()),
           "quality_flags": flags}
    print(out, flush=True)
    out["composition_bias"] = composition_bias(clean, rng)
    print("composition", out["composition_bias"], flush=True)
    c = city_series(clean)
    clim = climatology(c, TEST_FROM)
    out["gap_filling_mae"] = gap_filling(c, clim, rng)
    print("gaps", out["gap_filling_mae"], flush=True)
    f = make_frame(c, load_weather())
    out["forecast"] = forecast(f, clim)
    out["minutes"] = round((time.time() - t0) / 60, 1)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    c.to_csv(ROOT / "results" / "city_daily_pm25.csv", index=False)
    from .plots import make_all
    make_all(out, c, ROOT / "assets")
    print("done in", out["minutes"], "min")


if __name__ == "__main__":
    main()
