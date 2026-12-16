import matplotlib

matplotlib.use("Agg")   # tests only: no window; the report keeps the inline backend

import pandas as pd
import pytest

from src import viz


@pytest.fixture
def daily(daily_panel):
    return daily_panel.assign(station="sensor_90941", rh=60.0, dewp=-5.0, pres=920.0, rain=0.0)


@pytest.mark.parametrize("func, name", [
    (viz.plot_monthly_pm25, "fig1_monthly_pm25"),
    (viz.plot_pm25_vs_wind, "fig2_pm25_vs_wind"),
    (viz.plot_season_box, "fig3_season_box"),
    (viz.plot_correlation_heatmap, "fig4_correlation"),
])
def test_figures_are_saved(daily, tmp_path, func, name):
    fig = func(daily, out_dir=tmp_path)
    assert (tmp_path / f"{name}.png").exists()
    assert fig.axes[0].get_title()


def test_coverage_uses_raw_hours(raw_hourly, tmp_path):
    viz.plot_coverage(raw_hourly, out_dir=tmp_path)
    assert (tmp_path / "fig0_coverage.png").exists()


def test_monthly_breaks_on_missing_months(daily, tmp_path):
    gap = daily[~pd.to_datetime(daily["day"]).dt.month.eq(2)]      # drop February
    fig = viz.plot_monthly_pm25(gap, out_dir=tmp_path)
    y = fig.axes[0].lines[-1].get_ydata()
    assert pd.isna(y).any()                                      # a gap, not a bridged line


def test_missing_column_raises(daily, tmp_path):
    with pytest.raises(KeyError):
        viz.plot_pm25_vs_wind(daily.drop(columns="wspm"), out_dir=tmp_path)


def test_forecast_length_mismatch_raises(tmp_path):
    days = pd.date_range("2026-01-01", periods=5)
    with pytest.raises(ValueError):
        viz.plot_forecast(days, [1, 2, 3, 4, 5], {"model": [1, 2, 3]}, "t", out_dir=tmp_path)
