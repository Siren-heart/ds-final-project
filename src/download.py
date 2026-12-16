"""Download fresh Almaty data: PM sensors from Sensor.Community, weather from Open-Meteo.

Run from the repository root:

    python -m src.download --days 365 --sensors 10

It writes to data/raw/:
    sensors.csv                 one row per PM sensor (id, type, lat, lon)
    pm_sensor_<id>.csv          hourly mean PM2.5 / PM10 per sensor; hours with no
                                readings are simply absent (gaps are handled in Stage 2)
    weather_sensor_<id>.json    raw Open-Meteo hourly weather at the sensor's location

Sources (no registration or API key):
    Sensor.Community open data   https://archive.sensor.community/
    Open-Meteo Historical API    https://open-meteo.com/en/docs/historical-weather-api (CC BY 4.0)
"""
from __future__ import annotations

import argparse
import http.client
import io
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import config

SENSOR_API = "https://data.sensor.community/airrohr/v1/filter/area={lat},{lon},{km}"
ARCHIVE = "https://archive.sensor.community/{d}/{d}_{type}_sensor_{id}.csv"
WEATHER_API = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
               "&start_date={start}&end_date={end}&hourly={vars}&timezone=Asia%2FAlmaty")
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
                "precipitation", "wind_speed_10m", "wind_direction_10m"]
PM_TYPES = {"SDS011", "PMS1003", "PMS3003", "PMS5003", "PMS7003", "SPS30", "HPM", "NEXTPM"}
USER_AGENT = "kbtu-ds-final-project/1.0"


def _get(url: str, retries: int = 3, timeout: int = 60) -> bytes | None:
    """GET a URL; return None on 404, retry other errors with a short back-off."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError,
                http.client.HTTPException):   # e.g. the server drops the connection
            if attempt == retries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    return None


# ---------- parsing (pure functions, unit-tested without the network) ----------

def parse_sensor_list(payload: list[dict], max_sensors: int = 10) -> pd.DataFrame:
    """Pick outdoor PM sensors from a Sensor.Community area query.

    The live API returns one entry per recent measurement, so sensors repeat;
    each sensor is kept once.
    """
    rows = {}
    for item in payload:
        sensor = item.get("sensor", {})
        stype = sensor.get("sensor_type", {}).get("name", "").upper()
        loc = item.get("location", {})
        values = {v.get("value_type") for v in item.get("sensordatavalues", [])}
        if stype in PM_TYPES and "P2" in values and str(loc.get("indoor", 0)) in ("0", "False"):
            rows[sensor["id"]] = {"sensor_id": int(sensor["id"]), "sensor_type": stype.lower(),
                                  "lat": float(loc["latitude"]), "lon": float(loc["longitude"])}
    if not rows:
        raise ValueError("No outdoor PM sensors found in this area")
    return pd.DataFrame(rows.values()).sort_values("sensor_id").head(max_sensors)


def parse_pm_day(text: str) -> pd.DataFrame:
    """Read one archive day file (semicolon CSV) and return its raw PM readings.

    In Sensor.Community files P1 is PM10 and P2 is PM2.5 (µg/m³).
    """
    df = pd.read_csv(io.StringIO(text), sep=";")
    missing = {"sensor_id", "timestamp", "P1", "P2"} - set(df.columns)
    if missing:
        raise KeyError(f"Archive file lacks columns {sorted(missing)}")
    out = pd.DataFrame({
        "sensor_id": df["sensor_id"],
        "ts": pd.to_datetime(df["timestamp"], utc=True, errors="coerce"),
        "pm10": pd.to_numeric(df["P1"], errors="coerce"),
        "pm25": pd.to_numeric(df["P2"], errors="coerce"),
    })
    return out.dropna(subset=["ts"])


def to_hourly_pm(readings: pd.DataFrame, tz: str = "Asia/Almaty") -> pd.DataFrame:
    """Hourly mean PM per sensor in local time, with the number of readings per hour."""
    if readings.empty:
        return pd.DataFrame(columns=["sensor_id", "ts", "pm25", "pm10", "n_readings"])
    r = readings.assign(ts=readings["ts"].dt.tz_convert(tz).dt.tz_localize(None).dt.floor("h"))
    hourly = (r.groupby(["sensor_id", "ts"])
                .agg(pm25=("pm25", "mean"), pm10=("pm10", "mean"), n_readings=("pm25", "size"))
                .reset_index())
    return hourly


def parse_weather(payload: dict) -> pd.DataFrame:
    """Turn an Open-Meteo archive response into an hourly table."""
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise KeyError("Open-Meteo response has no hourly data")
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df.rename(columns={"time": "ts"})


# ---------- downloading ----------

def find_sensors(lat: float = 43.238, lon: float = 76.889, km: int = 15,
                 max_sensors: int = 10) -> pd.DataFrame:
    """PM sensors active now within ``km`` of the given point (default: central Almaty)."""
    raw = _get(SENSOR_API.format(lat=lat, lon=lon, km=km))
    if raw is None:
        raise RuntimeError("Sensor list request returned 404")
    return parse_sensor_list(json.loads(raw), max_sensors=max_sensors)


def download_pm(sensor: pd.Series, days: list[date], raw_dir: Path, workers: int = 4) -> Path:
    """Fetch every day file for one sensor and save hourly means to pm_sensor_<id>.csv.

    A day that still fails after the retries in ``_get`` is skipped and becomes a
    gap, which Stage 2 imputes, instead of stopping the whole download.
    """
    def one(d: date) -> pd.DataFrame | None:
        """Download one day's archive file; return None if it is missing or keeps failing."""
        url = ARCHIVE.format(d=d.isoformat(), type=sensor.sensor_type, id=sensor.sensor_id)
        try:
            body = _get(url, retries=4)
        except (urllib.error.URLError, TimeoutError, ConnectionError,
                http.client.HTTPException) as exc:
            print(f"  skipped {d} for sensor {sensor.sensor_id}: {exc}")
            return None
        if body is None:
            return None
        try:
            return parse_pm_day(body.decode("utf-8", errors="replace"))
        except (KeyError, pd.errors.ParserError):
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = [p for p in pool.map(one, days) if p is not None and not p.empty]
    readings = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["sensor_id", "ts", "pm10", "pm25"])
    path = raw_dir / f"pm_sensor_{sensor.sensor_id}.csv"
    to_hourly_pm(readings).to_csv(path, index=False)
    return path


def download_weather(sensor: pd.Series, start: date, end: date, raw_dir: Path) -> Path:
    """Save the raw Open-Meteo JSON for one sensor location."""
    url = WEATHER_API.format(lat=round(sensor.lat, 4), lon=round(sensor.lon, 4),
                             start=start.isoformat(), end=end.isoformat(),
                             vars=",".join(WEATHER_VARS))
    body = _get(url)
    if body is None:
        raise RuntimeError(f"No weather data for sensor {sensor.sensor_id}")
    path = raw_dir / f"weather_sensor_{sensor.sensor_id}.json"
    path.write_bytes(body)
    return path


def main(argv=None) -> None:
    """Command-line entry point: find sensors, then download PM and weather files."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=365, help="how many past days to fetch")
    ap.add_argument("--sensors", type=int, default=10, help="how many PM sensors to use")
    ap.add_argument("--radius-km", type=int, default=15)
    args = ap.parse_args(argv)

    raw_dir = Path(config.RAW_DIR)
    raw_dir.mkdir(parents=True, exist_ok=True)
    end = date.today() - timedelta(days=2)      # archive files appear the next morning
    start = end - timedelta(days=args.days - 1)
    days = [start + timedelta(days=i) for i in range(args.days)]

    sensors = find_sensors(km=args.radius_km, max_sensors=args.sensors)
    sensors.to_csv(raw_dir / "sensors.csv", index=False)
    print(f"{len(sensors)} sensors, {start} .. {end}")
    for _, s in sensors.iterrows():
        pm_path = download_pm(s, days, raw_dir)
        w_path = download_weather(s, start, end, raw_dir)
        n = len(pd.read_csv(pm_path))
        print(f"sensor {s.sensor_id}: {n} hours of PM, weather -> {w_path.name}")


if __name__ == "__main__":
    main()
