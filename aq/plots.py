"""Charts for the README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import AQI_BANDS, DIWALI, ROOT

COL = {"persistence (today's value)": "#8a8a8a", "seasonal average": "#b39ddb", "gradient boosting": "#2e6fdb",
       "gradient boosting + perfect weather forecast": "#2f9e6e"}
BAND_COL = ["#55a84f", "#a3c853", "#fff833", "#f29c33", "#e93f33", "#af2d24"]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)


def make_all(m, c, out):
    out.mkdir(exist_ok=True)
    # 1) seasonality, three cities
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for city, col in [("Delhi", "#c0392b"), ("Kolkata", "#e67e22"), ("Mumbai", "#2e6fdb"), ("Bengaluru", "#2f9e6e")]:
        d = c[(c.city == city) & (c.date >= "2022-01-01")].set_index("date").pm25.rolling(7, min_periods=3).mean()
        ax.plot(d.index, d.values, color=col, lw=1.3, label=city)
    for dd in DIWALI[DIWALI >= "2022-01-01"]:
        ax.axvline(dd, color="#999", ls=":", lw=1)
    ax.text(DIWALI[-3], ax.get_ylim()[1] * 0.92, " Diwali", fontsize=8, color="#666")
    ax.set_ylabel("PM2.5, 7-day mean (µg/m³)"); ax.legend(frameon=False, fontsize=8, ncol=4); _style(ax)
    ax.set_title("Winter smog in the north, flat air on the coast (CPCB stations)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "seasonality.png", dpi=150); plt.close(fig)

    # 2) error by horizon
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    by = m["forecast"]["by_h"]
    hs = [int(h) for h in by]
    for k, col in COL.items():
        ax.plot(hs, [by[str(h) if str(h) in by else h][k]["mae"] for h in hs], "o-", color=col, label=k,
                lw=2 if k == "gradient boosting" else 1.3, ls="--" if "perfect" in k else "-")
    ax.set_xlabel("days ahead"); ax.set_ylabel("MAE (µg/m³), 2024-25, 20 cities"); ax.legend(frameon=False, fontsize=7.5)
    _style(ax); fig.tight_layout(); fig.savefig(out / "error_by_horizon.png", dpi=150); plt.close(fig)

    # 3) gap filling
    g = m["gap_filling_mae"]
    Ls = list(g)
    methods = list(g[Ls[0]])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(Ls)); w = 0.2
    for i, k in enumerate(methods):
        ax.bar(x + (i - 1.5) * w, [g[L][k] for L in Ls], w, label=k)
    ax.set_xticks(x); ax.set_xticklabels([f"{L}-day gap" for L in Ls])
    ax.set_ylabel("MAE of filled values (µg/m³)"); ax.legend(frameon=False, fontsize=7.5); _style(ax)
    fig.tight_layout(); fig.savefig(out / "gap_filling.png", dpi=150); plt.close(fig)

    # 4) Delhi, winter 2024-25, next-day forecast
    p = np.load(ROOT / "results" / "preds_h1.npz", allow_pickle=True)
    d = pd.DataFrame({"date": pd.to_datetime(p["date"]) + pd.Timedelta(days=1), "city": p["city"], "truth": p["truth"],
                      "gbm": p["gradient"], "persist": p["persistence"]})
    d = d[(d.city == "Delhi") & (d.date >= "2024-10-01") & (d.date <= "2025-02-28")]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for k, (lo, hi, name) in enumerate(AQI_BANDS):
        ax.axhspan(lo, min(hi, 600), color=BAND_COL[k], alpha=0.12, lw=0)
        if k >= 3:                                   # label Poor / Very Poor / Severe only, to avoid clutter
            ax.text(d.date.iloc[0], lo + 6, name, fontsize=7.5, color="#555")
    ax.plot(d.date, d.truth, color="#1f1b16", lw=1.5, label="measured")
    ax.plot(d.date, d.gbm, color="#2e6fdb", lw=1.2, label="forecast the day before (gradient boosting)")
    ax.plot(d.date, d.persist, color="#8a8a8a", lw=1, ls=":", label="yesterday's value")
    ax.set_ylim(0, max(450, d.truth.max() + 20)); ax.set_ylabel("PM2.5 (µg/m³)")
    ax.legend(frameon=False, fontsize=8, loc="upper right"); _style(ax)
    ax.set_title("Delhi, winter 2024-25: next-day PM2.5 forecast vs CPCB measurements", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "delhi_winter.png", dpi=150); plt.close(fig)
