"""Synthetic data shaped like the downloaded files, so tests run without the network."""
import json

import numpy as np
import pandas as pd
import pytest


def _weather_payload(hours: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01", periods=hours, freq="h")
    return {"hourly": {
        "time": ts.strftime("%Y-%m-%dT%H:%M").tolist(),
        "temperature_2m": rng.normal(-5, 3, hours).round(1).tolist(),
        "relative_humidity_2m": rng.uniform(40, 90, hours).round(0).tolist(),
        "dew_point_2m": rng.normal(-10, 2, hours).round(1).tolist(),
        "surface_pressure": [920.0] * hours,
        "precipitation": [0.0] * hours,
        "wind_speed_10m": rng.uniform(0, 12, hours).round(1).tolist(),
        "wind_direction_10m": rng.uniform(0, 360, hours).round(0).tolist(),
    }}


def _pm_hourly(sensor_id: int, hours: int, seed: int, drop=()) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01", periods=hours, freq="h")
    pm = 80 + 40 * np.sin(np.arange(hours) / 24) + rng.normal(0, 10, hours)
    df = pd.DataFrame({"sensor_id": sensor_id, "ts": ts, "pm25": pm, "pm10": pm * 1.4,
                       "n_readings": 24})
    return df.drop(index=list(drop)).reset_index(drop=True)   # missing hours = sensor gaps


@pytest.fixture
def raw_dir(tmp_path):
    """A data/raw folder with 2 sensors x 72 hours; sensor 2 misses 4 hours."""
    pd.DataFrame({"sensor_id": [1, 2], "sensor_type": ["sds011"] * 2,
                  "lat": [43.24, 43.25], "lon": [76.89, 76.95]}).to_csv(
        tmp_path / "sensors.csv", index=False)
    for sid, seed, drop in [(1, 0, ()), (2, 1, (5, 6, 7, 8))]:
        _pm_hourly(sid, 72, seed, drop).to_csv(tmp_path / f"pm_sensor_{sid}.csv", index=False)
        (tmp_path / f"weather_sensor_{sid}.json").write_text(json.dumps(_weather_payload(72, seed)))
    return tmp_path


@pytest.fixture
def raw_hourly(raw_dir):
    from src.processing import read_station_files
    return read_station_files(raw_dir)


@pytest.fixture
def daily_panel():
    rng = np.random.default_rng(0)
    rows = []
    for st in ["A", "B", "C"]:
        days = pd.date_range("2026-01-01", periods=120, freq="D")
        pm = 70 + 30 * np.sin(np.arange(120) / 10) + rng.normal(0, 8, 120)
        rows.append(pd.DataFrame({"station": st, "day": days, "pm25": pm,
                                  "temp": rng.normal(10, 5, 120),
                                  "wspm": rng.uniform(0, 4, 120)}))
    return pd.concat(rows, ignore_index=True)
