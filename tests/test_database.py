import pytest

from src.database import DatabaseManager


def test_three_tables_and_join(raw_hourly):
    with DatabaseManager(":memory:") as db:
        db.build_air_quality_db(raw_hourly)
        assert set(db.tables()) >= {"stations", "air_readings", "weather"}
        out = db.query(
            "SELECT s.name, COUNT(*) AS n FROM air_readings a "
            "JOIN weather w ON w.station_id = a.station_id AND w.ts = a.ts "
            "JOIN stations s ON s.station_id = a.station_id "
            "WHERE a.pm25 IS NOT NULL GROUP BY s.name")
        assert out["n"].sum() == raw_hourly["pm25"].notna().sum()


def test_named_queries_run(raw_hourly):
    with DatabaseManager(":memory:") as db:
        db.build_air_quality_db(raw_hourly)
        panel = db.query(db.named_query("daily_station_panel"))
        assert len(panel) == 2 * 3
        worst = db.query(db.named_query("worst_stations"), params={"limit": 75})
        assert worst["avg_pm25"].is_monotonic_decreasing
        assert len(db.query(db.named_query("pm25_by_wind"))) >= 1


def test_missing_file_raises(tmp_path):
    with DatabaseManager(":memory:") as db:
        with pytest.raises(FileNotFoundError):
            db.load_file(tmp_path / "nope.csv", "t")


def test_bad_query_raises():
    with DatabaseManager(":memory:") as db:
        with pytest.raises(RuntimeError):
            db.query("SELECT * FROM missing_table")
