"""Stage 5: figures for the report.

Every function takes a tidy DataFrame, draws one figure, saves it as PNG in
``figures/`` and returns the matplotlib Figure, so it shows inline in Jupyter
and Quarto. The backend is not forced to "Agg" here: that would hide the
figures in the rendered report.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import config

# Fixed colour per sensor (categorical slots in a fixed order), so a sensor keeps
# its colour in every figure even when another figure shows fewer sensors.
STATION_COLORS = {
    "sensor_90941": "#257de0",    # blue
    "sensor_78340": "#f47230",    # orange
    "sensor_101172": "#00b894",   # aqua
    "sensor_84862": "#f2a600",    # yellow
}
STATION_LABELS = {
    "sensor_78340": "78340 (centre)",
    "sensor_90941": "90941 (west)",
    "sensor_84862": "84862 (far west)",
    "sensor_101172": "101172 (south)",
}
HEATING_COLOR, WARM_COLOR = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
WHO_DAILY_PM25 = 15.0    # WHO 2021 guideline for the 24-hour mean, µg/m³
SEASON_ORDER = ["winter", "spring", "summer", "autumn"]
HEATING_MONTHS = (11, 12, 1, 2, 3)   # the city heating season, roughly mid-October to mid-April

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
})


def _save(fig: plt.Figure, name: str, out_dir: str | Path | None = None) -> Path:
    """Save ``fig`` as ``<out_dir>/<name>.png`` (default: figures/) and return the path."""
    out_dir = Path(out_dir) if out_dir else config.FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return path


def _require(df: pd.DataFrame, columns) -> None:
    """Raise KeyError if any of ``columns`` is missing from ``df``."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for the figure: {missing}")


def _station_order(stations) -> list[str]:
    """Sensors in the fixed colour order; unknown names go last, alphabetically."""
    known = [s for s in STATION_COLORS if s in set(stations)]
    return known + sorted(set(stations) - set(known))


def plot_coverage(hourly: pd.DataFrame, value: str = "pm25", out_dir=None) -> plt.Figure:
    """Heatmap of the share of hours with a real reading, per sensor and month.

    Uses the raw hourly table (before imputation), so it shows when each sensor
    was actually online. Saved as ``fig0_coverage.png``.
    """
    _require(hourly, ["station", "ts", value])
    month = pd.to_datetime(hourly["ts"]).dt.to_period("M")
    share = (hourly[value].notna().groupby([hourly["station"], month]).mean()
             .unstack().reindex(_station_order(hourly["station"].unique())))
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#84b9f3", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(10, 2.8))
    im = ax.imshow(share.values * 100, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(share.shape[1]), [p.strftime("%b\n%Y") for p in share.columns], fontsize=8)
    ax.set_yticks(range(share.shape[0]), [STATION_LABELS.get(s, s) for s in share.index])
    for (i, j), v in np.ndenumerate(share.values):
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                color="white" if v > 0.55 else TEXT)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("When were the sensors online? Share of hours with a PM2.5 reading")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="% of hours")
    _save(fig, "fig0_coverage", out_dir)
    return fig


def plot_monthly_pm25(daily: pd.DataFrame, value: str = "pm25", out_dir=None,
                      title: str = "Monthly mean PM2.5 per sensor") -> plt.Figure:
    """Monthly mean PM2.5 per sensor over the whole period (seasonality).

    Months without measured days are reindexed to NaN, so the line breaks there
    instead of drawing a straight line across an outage. Saved as
    ``fig1_monthly_pm25.png``.
    """
    _require(daily, ["station", "day", value])
    month = pd.to_datetime(daily["day"]).dt.to_period("M")
    table = daily.groupby(["station", month])[value].mean().unstack(0)
    table = table.reindex(pd.period_range(month.min(), month.max(), freq="M"))
    x = table.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axhline(WHO_DAILY_PM25, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(x[len(x) // 2], WHO_DAILY_PM25 + 0.7, "WHO 24-h guideline, 15 µg/m³",
            color=MUTED, fontsize=8, ha="center")
    for st in _station_order(table.columns):
        s = table[st]
        ax.plot(x, s, color=STATION_COLORS.get(st, MUTED), lw=2, marker="o", ms=5,
                label=STATION_LABELS.get(st, st), zorder=3)
    ax.set_xticks(x, [p.strftime("%b\n%Y") if p.month in (1, 12) else p.strftime("%b")
                      for p in table.index], fontsize=8)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID)
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean PM2.5, µg/m³")
    ax.set_title(title)
    ax.legend(loc="upper center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.2))
    _save(fig, "fig1_monthly_pm25", out_dir)
    return fig


def wind_band(speed: pd.Series) -> pd.Series:
    """Cut daily mean wind speed (km/h) into four ordered bands."""
    return pd.cut(speed, bins=[-np.inf, 2, 4, 6, np.inf],
                  labels=["calm\n< 2 km/h", "2-4 km/h", "4-6 km/h", "windy\n6+ km/h"])


def plot_pm25_vs_wind(daily: pd.DataFrame, value: str = "pm25", out_dir=None,
                      title: str = "Daily PM2.5 by wind speed") -> plt.Figure:
    """Box plot of daily PM2.5 by wind-speed band, heating season vs warm season.

    Splitting by season keeps the comparison fair: calm days are more common in
    winter, so without the split wind would also carry the winter effect.
    Saved as ``fig2_pm25_vs_wind.png``.
    """
    _require(daily, ["day", "wspm", value])
    df = daily.assign(band=wind_band(daily["wspm"]),
                      heating=pd.to_datetime(daily["day"]).dt.month.isin(HEATING_MONTHS))
    bands = df["band"].cat.categories
    fig, ax = plt.subplots(figsize=(9, 4.4))
    width = 0.36
    for k, (flag, color, name) in enumerate([(True, HEATING_COLOR, "Heating season (Nov-Mar)"),
                                             (False, WARM_COLOR, "Warm season (Apr-Oct)")]):
        data = [df.loc[(df["band"] == b) & (df["heating"] == flag), value].dropna() for b in bands]
        pos = np.arange(len(bands)) + (k - 0.5) * (width + 0.04)
        ax.boxplot(data, positions=pos, widths=width, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=color, edgecolor="white", alpha=0.9),
                   medianprops=dict(color="white", lw=2),
                   whiskerprops=dict(color=color), capprops=dict(color=color))
        for p, d in zip(pos, data):
            ax.text(p, -2.2, f"n={len(d)}", ha="center", fontsize=7.5, color=MUTED)
        ax.plot([], [], color=color, lw=8, label=name)
    ax.set_xticks(np.arange(len(bands)), bands)
    ax.set_ylim(bottom=-4)
    ax.grid(axis="y", color=GRID)
    ax.set_xlabel("Daily mean wind speed")
    ax.set_ylabel("Daily mean PM2.5, µg/m³")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, "fig2_pm25_vs_wind", out_dir)
    return fig


def plot_season_box(daily: pd.DataFrame, value: str = "pm25", out_dir=None,
                    title: str = "Daily PM2.5 by season") -> plt.Figure:
    """Distribution of daily PM2.5 per season, all sensors pooled.

    Points are the individual sensor-days, so the box is never read without the
    number of days behind it. Saved as ``fig3_season_box.png``.
    """
    _require(daily, ["day", value])
    month = pd.to_datetime(daily["day"]).dt.month
    season = month.map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring",
                        5: "spring", 6: "summer", 7: "summer", 8: "summer",
                        9: "autumn", 10: "autumn", 11: "autumn"})
    data = [daily.loc[season == s, value].dropna() for s in SEASON_ORDER]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axhline(WHO_DAILY_PM25, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(-0.45, WHO_DAILY_PM25 + 1, "WHO 15", color=MUTED, fontsize=8)
    for i, d in enumerate(data):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=9, color="#84b9f3",
                   alpha=0.55, edgecolor="none", zorder=2)
    ax.boxplot(data, positions=range(len(data)), widths=0.5, showfliers=False,
               medianprops=dict(color="#0e3d7e", lw=2.2),
               boxprops=dict(color=TEXT), whiskerprops=dict(color=TEXT), capprops=dict(color=TEXT))
    ax.set_xticks(range(len(data)),
                  [f"{s.capitalize()}\n{len(d)} days\nmedian {d.median():.0f}"
                   for s, d in zip(SEASON_ORDER, data)], fontsize=9)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID)
    ax.set_ylabel("Daily mean PM2.5, µg/m³")
    ax.set_title(title)
    _save(fig, "fig3_season_box", out_dir)
    return fig


def plot_correlation_heatmap(daily: pd.DataFrame, columns=("pm25", "temp", "dewp", "rh", "pres",
                                                           "rain", "wspm"),
                             method: str = "spearman", out_dir=None) -> plt.Figure:
    """Rank (Spearman) correlation matrix of PM2.5 and the daily weather variables.

    Diverging colours: blue for negative, red for positive, grey for none.
    Saved as ``fig4_correlation.png``.
    """
    columns = list(columns)
    _require(daily, columns)
    corr = daily[columns].corr(method=method)
    names = {"pm25": "PM2.5", "temp": "temperature", "dewp": "dew point", "rh": "humidity",
             "pres": "pressure", "rain": "rain", "wspm": "wind speed"}
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef",
                                                     "#f19a9a", "#c42f30"])
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    labels = [names.get(c, c) for c in columns]
    ax.set_xticks(range(len(columns)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(columns)), labels)
    for (i, j), v in np.ndenumerate(corr.values):
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.5,
                color="white" if abs(v) > 0.6 else TEXT)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"{method.capitalize()} correlation, daily values")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="correlation")
    _save(fig, "fig4_correlation", out_dir)
    return fig


def plot_forecast(days, actual, predictions: dict, title: str, out_dir=None,
                  name: str = "fig5_forecast") -> plt.Figure:
    """Actual next-day PM2.5 against each forecast over the test period.

    ``predictions`` maps a label to a sequence aligned with ``days``; the first
    entry is drawn in blue, the second in orange (dashed). Days missing from
    ``days`` are left as gaps, so lines do not bridge an outage. Saved as ``<name>.png``.
    """
    if len(days) != len(actual) or any(len(p) != len(days) for p in predictions.values()):
        raise ValueError("days, actual and every prediction must have the same length")
    frame = pd.DataFrame({"actual": np.asarray(actual, dtype=float),
                          **{k: np.asarray(v, dtype=float) for k, v in predictions.items()}},
                         index=pd.DatetimeIndex(days)).sort_index().asfreq("D")
    days, actual = frame.index, frame["actual"]
    predictions = {k: frame[k] for k in predictions}
    styles = [dict(color="#257de0", lw=2), dict(color="#f47230", lw=1.6, ls="--")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(days, actual, color=TEXT, lw=2, label="actual")
    for (label, pred), style in zip(predictions.items(), styles):
        ax.plot(days, pred, label=label, **style)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID)
    ax.set_xlabel("Day the forecast is for")
    ax.set_ylabel("Daily mean PM2.5, µg/m³")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=9)
    fig.autofmt_xdate()
    _save(fig, name, out_dir)
    return fig
