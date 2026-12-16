"""Project settings for Topic 8: Air Quality & Weather Anomaly Monitor (Almaty)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "figures"
DB_PATH = PROCESSED_DIR / "air_quality.db"

# Data: Sensor.Community PM sensors in Almaty + Open-Meteo hourly weather at each sensor.
# Download with:  python -m src.download --days 365 --sensors 10
POLLUTANTS = ["pm25", "pm10"]
WEATHER = ["temp", "rh", "dewp", "pres", "rain", "wspm"]

# Open-Meteo variable -> standard name (Stage 2: standardise schemas across sources).
WEATHER_RENAME = {
    "temperature_2m": "temp", "relative_humidity_2m": "rh", "dew_point_2m": "dewp",
    "surface_pressure": "pres", "precipitation": "rain",
    "wind_speed_10m": "wspm", "wind_direction_10m": "wind_dir",
}

TARGET = "pm25_next_day"   # forecast: tomorrow's daily mean PM2.5
LAGS = [1, 2, 7]
TEST_FRACTION = 0.2        # last 20% of days are the test set (chronological split)
RANDOM_STATE = 42
