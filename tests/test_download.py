"""Parsing of downloaded files, tested on small samples (no network)."""
import pytest

from src.download import parse_pm_day, parse_sensor_list, parse_weather, to_hourly_pm

PM_DAY = """sensor_id;sensor_type;location;lat;lon;timestamp;P1;durP1;ratioP1;P2;durP2;ratioP2
101;SDS011;55;43.24;76.89;2026-12-01T00:01:10;40.0;;;20.0;;
101;SDS011;55;43.24;76.89;2026-12-01T00:31:10;60.0;;;30.0;;
101;SDS011;55;43.24;76.89;2026-12-01T01:02:00;bad;;;10.0;;
"""


def test_pm_day_parsed_and_averaged_per_local_hour():
    hourly = to_hourly_pm(parse_pm_day(PM_DAY))
    assert list(hourly["pm25"]) == [25.0, 10.0]           # UTC 00:xx and 01:xx
    assert hourly["ts"].iloc[0].hour == 5                  # Almaty is UTC+5
    assert hourly["n_readings"].iloc[0] == 2


def test_sensor_list_keeps_outdoor_pm_sensors_once():
    item = lambda sid, t, indoor, vt: {
        "sensor": {"id": sid, "sensor_type": {"name": t}},
        "location": {"latitude": "43.2", "longitude": "76.9", "indoor": indoor},
        "sensordatavalues": [{"value_type": vt}]}
    payload = [item(1, "SDS011", 0, "P2"), item(1, "SDS011", 0, "P2"),
               item(2, "BME280", 0, "temperature"), item(3, "SDS011", 1, "P2")]
    df = parse_sensor_list(payload)
    assert list(df["sensor_id"]) == [1]


def test_weather_without_hourly_raises():
    with pytest.raises(KeyError):
        parse_weather({"latitude": 43.2})


def test_full_download_offline(monkeypatch, tmp_path):
    """Run the whole download with the network replaced by canned responses."""
    import json

    from src import config, download
    from src.processing import read_station_files

    sensor = [{"sensor": {"id": 101, "sensor_type": {"name": "SDS011"}},
               "location": {"latitude": "43.24", "longitude": "76.89", "indoor": 0},
               "sensordatavalues": [{"value_type": "P2"}]}]
    hours = [f"2026-12-01T{h:02d}:00" for h in range(24)]
    weather = {"hourly": {"time": hours, **{v: [1.0] * 24 for v in download.WEATHER_VARS}}}

    def fake_get(url, *a, **k):
        if "filter/area" in url:
            return json.dumps(sensor).encode()
        if "open-meteo" in url:
            return json.dumps(weather).encode()
        return PM_DAY.encode() if "2026-12-01" in url else None   # other days: 404

    monkeypatch.setattr(download, "_get", fake_get)
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setattr(download, "date", type("D", (), {
        "today": staticmethod(lambda: __import__("datetime").date(2026, 12, 3))}))
    download.main(["--days", "2", "--sensors", "1"])
    df = read_station_files(tmp_path)
    assert len(df) == 24 and df["pm25"].notna().sum() == 2
