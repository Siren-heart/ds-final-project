import pytest

from src.modeling import ModelPipeline
from src.processing import add_forecast_features


def test_chronological_split_and_comparison(daily_panel):
    feats = add_forecast_features(daily_panel)
    mp = ModelPipeline(feats, target="pm25_next_day", test_start="2026-04-01").fit_all()
    assert mp.X_train.index.max() < mp.X_test.index.min()   # train strictly before test
    scores = mp.evaluate(persistence_col="pm25")
    assert len(scores) >= 3
    assert (scores["MAE"] >= 0).all()


def test_bad_target_raises(daily_panel):
    with pytest.raises(KeyError):
        ModelPipeline(daily_panel, target="nope")
