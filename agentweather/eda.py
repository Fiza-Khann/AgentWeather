"""Exploratory data analysis helpers, shared by the EDA notebook and the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

METRICS = {
    "aqi": "AQI (US)",
    "temperature": "Temperature (°C)",
    "precipitation": "Precipitation (mm/h)",
    "humidity": "Humidity (%)",
    "uv_index": "UV index",
    "wind_speed": "Wind speed (km/h)",
}


def load(store=None) -> pd.DataFrame:
    """Feature table with a ``local_time`` column (UTC kept in ``timestamp``)."""
    if store is None:
        from .store import get_store

        store = get_store()
    df = store.read(config.FEATURES_FG)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["local_time"] = df["timestamp"].dt.tz_convert(config.LOCAL_TIMEZONE)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for m, label in METRICS.items():
        s = df[m]
        rows[label] = {
            "mean": s.mean(), "std": s.std(), "min": s.min(), "p50": s.median(), "p95": s.quantile(0.95),
            "max": s.max(), "skew": s.skew(), "% zero": 100 * (s == 0).mean(),
            "% imputed": 100 * df.get(f"imputed_{m}", pd.Series(0, index=df.index)).mean(),
        }
    return pd.DataFrame(rows).T.round(2)


def persistence_table(df: pd.DataFrame, horizon: int = config.HORIZON_HOURS) -> pd.DataFrame:
    """How predictable is each metric 24 h ahead from its current value alone?"""
    g = df.set_index("timestamp").asfreq("h")
    rows = {}
    for m, label in METRICS.items():
        now, fut = g[m], g[m].shift(-horizon)
        ok = now.notna() & fut.notna()
        r = np.corrcoef(now[ok], fut[ok])[0, 1]
        rows[label] = {"corr(t, t+24h)": r, "naive RMSE": np.sqrt(((fut[ok] - now[ok]) ** 2).mean()),
                       "std": fut[ok].std()}
    return pd.DataFrame(rows).T.round(3)


def hazard_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, levels in config.HAZARD_THRESHOLDS.items():
        for level, lo in levels:
            hours = int((df[metric] >= lo).sum())
            rows.append({"metric": metric, "level": level, "threshold": lo, "hours": hours,
                         "% of hours": round(100 * hours / len(df), 3)})
    cold = int((df["temperature"] <= config.COLD_THRESHOLD_C).sum())
    rows.append({"metric": "temperature", "level": "cold", "threshold": config.COLD_THRESHOLD_C, "hours": cold,
                 "% of hours": round(100 * cold / len(df), 3)})
    return pd.DataFrame(rows)


# --- plots (matplotlib; each returns the figure) ------------------------------------------------

def _plt():
    import matplotlib.pyplot as plt

    return plt


def _grid(n=6, cols=2, h=2.6):
    plt = _plt()
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(13, h * np.ceil(n / cols)))
    return fig, np.ravel(axes)


def plot_timeseries(df):
    fig, axes = _grid()
    daily = df.set_index("local_time")[list(METRICS)].resample("D")
    mean, lo, hi = daily.mean(), daily.min(), daily.max()
    for ax, (m, label) in zip(axes, METRICS.items(), strict=False):
        ax.fill_between(mean.index, lo[m], hi[m], alpha=0.25, color="#3b6fb6", lw=0)
        ax.plot(mean.index, mean[m], lw=0.8, color="#1d3f72")
        ax.set_title(f"{label}: daily mean, min-max band", fontsize=10)
    fig.tight_layout()
    return fig


def plot_distributions(df):
    fig, axes = _grid()
    for ax, (m, label) in zip(axes, METRICS.items(), strict=False):
        s = df[m]
        if m == "precipitation":
            s = s[s > 0]
            label += " (rainy hours only, log y)"
            ax.set_yscale("log")
        ax.hist(s, bins=60, color="#3b6fb6")
        ax.axvline(s.median(), color="k", ls="--", lw=1)
        ax.set_title(label, fontsize=10)
    fig.tight_layout()
    return fig


def plot_profiles(df):
    """Diurnal (local hour) and seasonal (month) profiles: median and IQR."""
    plt = _plt()
    fig, axes = plt.subplots(len(METRICS), 2, figsize=(13, 2.3 * len(METRICS)))
    hour, month = df["local_time"].dt.hour, df["local_time"].dt.month
    for i, (m, label) in enumerate(METRICS.items()):
        for ax, key, name in ((axes[i, 0], hour, "local hour"), (axes[i, 1], month, "month")):
            q = df.groupby(key)[m].quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(q.index, q[0.25], q[0.75], alpha=0.3, color="#3b6fb6", lw=0)
            ax.plot(q.index, q[0.5], marker="o", ms=3, color="#1d3f72")
            ax.set_title(f"{label} by {name}", fontsize=10)
    fig.tight_layout()
    return fig


def plot_acf(df, lags=72):
    from statsmodels.tsa.stattools import acf

    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 4))
    g = df.set_index("timestamp").asfreq("h")
    for m, label in METRICS.items():
        ax.plot(range(lags + 1), acf(g[m].interpolate(), nlags=lags), label=label)
    ax.axvline(24, color="k", ls=":", lw=1)
    ax.axvline(48, color="k", ls=":", lw=1)
    ax.set_xlabel("lag (hours)")
    ax.set_ylabel("autocorrelation")
    ax.set_title("Autocorrelation: the 24 h forecast horizon is marked")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    return fig


def plot_correlation(df):
    plt = _plt()
    cols = list(METRICS) + ["pm2_5", "pm10", "no2", "o3", "co", "so2", "pressure", "cloud_cover", "dew_point"]
    c = df[cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{c.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Pearson correlation (hourly)")
    fig.tight_layout()
    return fig


def plot_wind_rose(df, sectors=16):
    plt = _plt()
    fig = plt.figure(figsize=(6.5, 6.5))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    width = 2 * np.pi / sectors
    sector = ((df["wind_direction"] + 180 / sectors) % 360 // (360 / sectors)).astype(int)
    bins = [(0, 10), (10, 20), (20, 30), (30, np.inf)]
    bottom = np.zeros(sectors)
    for lo, hi in bins:
        sel = (df["wind_speed"] >= lo) & (df["wind_speed"] < hi)
        freq = sector[sel].value_counts().reindex(range(sectors), fill_value=0).to_numpy() / len(df) * 100
        ax.bar(np.arange(sectors) * width, freq, width=width * 0.95, bottom=bottom,
               label=f"{lo}-{hi:g} km/h" if np.isfinite(hi) else f">{lo} km/h")
        bottom += freq
    ax.set_title("Wind rose (% of hours, direction wind blows from)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.15, -0.12), fontsize=8)
    return fig


def plot_rain(df):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
    month = df["local_time"].dt.month
    rainy = df["precipitation"] > config.RAIN_THRESHOLD_MM
    (100 * rainy.groupby(month).mean()).plot.bar(ax=axes[0], color="#3b6fb6")
    axes[0].set_title("% of hours with rain, by month")
    years = df["local_time"].dt.year
    df.groupby([years, month])["precipitation"].sum().unstack(0).plot(ax=axes[1], marker="o", ms=3)
    axes[1].set_title("Monthly rainfall total (mm) per year")
    fig.tight_layout()
    return fig


def plot_stl(df, metric="aqi"):
    from statsmodels.tsa.seasonal import STL

    daily = df.set_index("local_time")[metric].resample("D").mean().interpolate()
    res = STL(daily, period=365, robust=True).fit()
    fig = res.plot()
    fig.set_size_inches(13, 7)
    fig.suptitle(f"STL decomposition of daily {METRICS[metric]}", y=1.0)
    fig.tight_layout()
    return fig
