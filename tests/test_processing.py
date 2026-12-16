import numpy as np
import pandas as pd
import pytest

from src.processing import (DataProcessor, add_forecast_features, read_station_files,
                            to_daily)


def test_read_joins_pm_onto_full_weather_grid(raw_hourly):
    assert {"station", "ts", "pm25", "temp", "wspm"}.issubset(raw_hourly.columns)
    assert len(raw_hourly) == 2 * 72                      # every hour kept
    assert raw_hourly["pm25"].isna().sum() == 4           # sensor 2's gap shows as NaN


def test_missing_raw_file_raises(raw_dir):
    (raw_dir / "pm_sensor_2.csv").unlink()
    with pytest.raises(FileNotFoundError):
        read_station_files(raw_dir)


def test_duplicates_and_gaps_are_handled(raw_hourly):
    df = pd.concat([raw_hourly, raw_hourly.iloc[[0]]], ignore_index=True)  # duplicate hour
    clean = DataProcessor(df).drop_duplicates().impute_time(["pm25"]).result()
    assert len(clean) == len(raw_hourly)
    assert clean["pm25"].isna().sum() == 0


def test_negative_readings_flagged(raw_hourly):
    df = raw_hourly.copy()
    df.loc[3, "pm25"] = -50
    out = DataProcessor(df).flag_anomalies(["pm25"]).df
    assert np.isnan(out.loc[3, "pm25"])


def test_winter_level_not_flagged_but_spike_is():
    """A whole month at a high level is real smog; one spike inside a month is not."""
    ts = pd.date_range("2026-06-01", "2026-12-31 23:00", freq="h")
    pm = np.where(ts.month == 12, 60.0, 5.0) + np.random.default_rng(0).normal(0, 1, len(ts))
    df = pd.DataFrame({"station": "A", "ts": ts, "pm25": pm})
    df.loc[10, "pm25"] = 500.0                                   # June spike
    out = DataProcessor(df).flag_anomalies(["pm25"]).df
    assert np.isnan(out.loc[10, "pm25"])
    assert out.loc[ts.month == 12, "pm25"].notna().mean() > 0.99


def test_empty_dataframe_rejected():
    with pytest.raises(ValueError):
        DataProcessor(pd.DataFrame({"ts": [], "station": []}))


def test_unknown_column_rejected(raw_hourly):
    with pytest.raises(KeyError):
        DataProcessor(raw_hourly).impute_time(["not_a_column"])


def test_daily_aggregation(raw_hourly):
    daily = to_daily(raw_hourly)
    assert len(daily) == 2 * 3          # 2 stations x 3 days


def test_forecast_target_is_tomorrow(daily_panel):
    feats = add_forecast_features(daily_panel)
    a = daily_panel[daily_panel.station == "A"].set_index("day")["pm25"]
    row = feats[feats.station == "A"].iloc[0]
    assert row["pm25_next_day"] == pytest.approx(a[row["day"] + pd.Timedelta(days=1)])
    assert row["pm25_lag1"] == pytest.approx(a[row["day"] - pd.Timedelta(days=1)])
