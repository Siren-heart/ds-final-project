"""Stage 2: standardise raw files, clean sensor gaps and engineer forecasting features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def read_station_files(raw_dir: str | Path = config.RAW_DIR) -> pd.DataFrame:
    """Read sensors.csv, every pm_sensor_<id>.csv and weather_sensor_<id>.json.

    Returns one hourly table with standard column names, a ``station`` column
    and a ``ts`` column. PM and weather are joined on (station, hour); hours
    where the PM sensor sent nothing stay in the table with PM as NaN.

    Raises
    ------
    FileNotFoundError
        If sensors.csv or a sensor's files are missing.
    """
    raw_dir = Path(raw_dir)
    sensors_path = raw_dir / "sensors.csv"
    if not sensors_path.exists():
        raise FileNotFoundError(f"{sensors_path} not found; run python -m src.download first")
    sensors = pd.read_csv(sensors_path)
    frames = []
    for sid in sensors["sensor_id"]:
        pm_path = raw_dir / f"pm_sensor_{sid}.csv"
        wx_path = raw_dir / f"weather_sensor_{sid}.json"
        for path in (pm_path, wx_path):
            if not path.exists():
                raise FileNotFoundError(f"Missing raw file: {path.name}")
        pm = pd.read_csv(pm_path, parse_dates=["ts"])
        try:
            weather = json.loads(wx_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Could not parse {wx_path.name}: {exc}") from exc
        frames.append(standardise_schema(pm, weather, station=f"sensor_{sid}"))
    return pd.concat(frames, ignore_index=True)


def standardise_schema(pm: pd.DataFrame, weather: dict, station: str,
                       rename: dict = config.WEATHER_RENAME) -> pd.DataFrame:
    """Join hourly PM readings onto the hourly weather grid for one station.

    The weather grid has every hour, so the result shows PM gaps as NaN rows
    instead of silently skipping them.
    """
    hourly = weather.get("hourly") if isinstance(weather, dict) else None
    if not hourly or "time" not in hourly:
        raise KeyError("Weather data has no 'hourly.time' field")
    wx = pd.DataFrame(hourly).rename(columns={"time": "ts", **rename})
    wx["ts"] = pd.to_datetime(wx["ts"])
    if not {"ts", "pm25"}.issubset(pm.columns):
        raise KeyError("PM file needs 'ts' and 'pm25' columns")
    pm = pm.assign(ts=pd.to_datetime(pm["ts"])).drop(columns=["sensor_id"], errors="ignore")
    out = wx.merge(pm, on="ts", how="left")
    out.insert(0, "station", station)
    return out


class DataProcessor:
    """Clean an hourly or daily sensor table step by step and log each change.

    Example
    -------
    >>> clean = (DataProcessor(df, time_col="ts", group_col="station")
    ...          .drop_duplicates()
    ...          .flag_anomalies(["pm25"])
    ...          .impute_time(["pm25", "temp"])
    ...          .result())
    """

    def __init__(self, df: pd.DataFrame, time_col: str = "ts", group_col: str = "station") -> None:
        """Check the input and keep a copy of it with a datetime time column."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("DataProcessor expects a pandas DataFrame")
        if df.empty:
            raise ValueError("DataFrame is empty")
        for col in (time_col, group_col):
            if col not in df.columns:
                raise KeyError(f"Missing column: {col}")
        self.df = df.copy()
        self.df[time_col] = pd.to_datetime(self.df[time_col], errors="coerce")
        self.time_col, self.group_col = time_col, group_col
        self.log: list[str] = []

    def _check(self, columns) -> None:
        """Raise KeyError if any of ``columns`` is missing from the data."""
        missing = [c for c in columns if c not in self.df.columns]
        if missing:
            raise KeyError(f"Unknown columns: {missing}")

    def report(self) -> pd.DataFrame:
        """dtype, missing count and share for every column."""
        return pd.DataFrame({
            "dtype": self.df.dtypes.astype(str),
            "n_missing": self.df.isna().sum(),
            "pct_missing": self.df.isna().mean().round(3),
        })

    def drop_duplicates(self) -> "DataProcessor":
        """Keep one row per (station, timestamp)."""
        before = len(self.df)
        self.df = (self.df.drop_duplicates(subset=[self.group_col, self.time_col])
                   .sort_values([self.group_col, self.time_col]).reset_index(drop=True))
        self.log.append(f"drop_duplicates: removed {before - len(self.df)} rows")
        return self

    def flag_anomalies(self, columns, z: float = 4.0) -> "DataProcessor":
        """Set physically impossible (negative) or extreme values (|robust z| > z) to NaN.

        Robust z uses the median and MAD within each station and calendar month,
        so a polluted station is not flagged just for being polluted, and real
        winter smog is not flagged just for being far above the summer level.
        """
        self._check(columns)
        month = self.df[self.time_col].dt.month
        for col in columns:
            g = self.df.groupby([self.group_col, month])[col]
            med = g.transform("median")
            mad = g.transform(lambda s: (s - s.median()).abs().median()) * 1.4826
            robust_z = (self.df[col] - med) / mad.replace(0, np.nan)
            bad = (self.df[col] < 0) | (robust_z.abs() > z)
            self.df.loc[bad, col] = np.nan
            self.log.append(f"flag_anomalies: {col} set {int(bad.sum())} values to NaN")
        return self

    def impute_time(self, columns, limit: int = 6) -> "DataProcessor":
        """Fill short sensor gaps by time interpolation within each station.

        Gaps longer than ``limit`` steps stay NaN and are filled with the
        station's monthly median, so long outages are not invented as straight lines.
        """
        self._check(columns)
        before = int(self.df[columns].isna().sum().sum())
        idx = self.df.set_index(self.time_col)
        for col in columns:
            interp = (idx.groupby(self.group_col)[col]
                      .transform(lambda s: s.interpolate(method="time", limit=limit)))
            self.df[col] = interp.values
            month = self.df[self.time_col].dt.month
            fallback = self.df.groupby([self.group_col, month])[col].transform("median")
            self.df[col] = self.df[col].fillna(fallback)
        after = int(self.df[columns].isna().sum().sum())
        self.log.append(f"impute_time: filled {before - after} of {before} gaps")
        return self

    def result(self) -> pd.DataFrame:
        """Return the cleaned copy."""
        assert not self.df.empty, "cleaning removed every row"
        assert self.df[self.time_col].notna().all(), "some timestamps could not be parsed"
        return self.df


def to_daily(df: pd.DataFrame, time_col: str = "ts", group_col: str = "station") -> pd.DataFrame:
    """Aggregate hourly rows to one row per station per day (mean; rain is summed)."""
    numeric = df.select_dtypes("number").columns.tolist()
    agg = {c: ("sum" if c == "rain" else "mean") for c in numeric}
    daily = (df.assign(day=pd.to_datetime(df[time_col]).dt.floor("D"))
               .groupby([group_col, "day"]).agg(agg).reset_index())
    return daily


def add_forecast_features(daily: pd.DataFrame, value: str = "pm25", lags=config.LAGS,
                          group_col: str = "station", day_col: str = "day") -> pd.DataFrame:
    """Add lagged values, a 7-day rolling mean, calendar fields and the next-day target.

    Every feature uses only today or earlier, so the model never sees the future.
    Rows without a full history or without tomorrow's value are dropped.
    """
    if value not in daily.columns:
        raise KeyError(f"Column not found: {value}")
    df = daily.sort_values([group_col, day_col]).copy()
    g = df.groupby(group_col)[value]
    for k in lags:
        df[f"{value}_lag{k}"] = g.shift(k)
    df[f"{value}_roll7"] = g.transform(lambda s: s.rolling(7, min_periods=7).mean())
    df[f"{value}_next_day"] = g.shift(-1)
    day = pd.to_datetime(df[day_col])
    df["month"] = day.dt.month
    df["dayofweek"] = day.dt.day_of_week
    df["season"] = df["month"].map({12: "winter", 1: "winter", 2: "winter",
                                    3: "spring", 4: "spring", 5: "spring",
                                    6: "summer", 7: "summer", 8: "summer",
                                    9: "autumn", 10: "autumn", 11: "autumn"})
    return df.dropna(subset=[f"{value}_next_day", f"{value}_lag{max(lags)}",
                             f"{value}_roll7"]).reset_index(drop=True)


def seasonal_table(daily: pd.DataFrame, value: str = "pm25",
                   group_col: str = "station", day_col: str = "day") -> pd.DataFrame:
    """Pivot: mean ``value`` per station (rows) and month (columns)."""
    month = pd.to_datetime(daily[day_col]).dt.month
    return pd.pivot_table(daily.assign(month=month), index=group_col, columns="month",
                          values=value, aggfunc="mean")
