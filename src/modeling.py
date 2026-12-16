"""Stage 6: next-day pollution forecast with leak-free scikit-learn pipelines."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class ModelPipeline:
    """Chronological split first, then preprocessing + model inside one Pipeline.

    A random split would let the model train on days after the ones it is
    tested on, so the test set is every row from ``test_start`` onwards, or
    the last ``test_fraction`` of days when no date is given.
    """

    def __init__(self, df: pd.DataFrame, target: str, day_col: str = "day",
                 test_start: str | None = None, test_fraction: float = 0.2,
                 drop_cols=(), random_state: int = 42) -> None:
        """Validate the columns and split the data by date into train and test sets."""
        for col in (target, day_col):
            if col not in df.columns:
                raise KeyError(f"Column '{col}' not found")
        df = df.sort_values(day_col).reset_index(drop=True)
        day = pd.to_datetime(df[day_col])
        if test_start:
            cutoff = pd.Timestamp(test_start)
        else:   # last 20% of distinct days
            days = day.drop_duplicates().sort_values()
            cutoff = days.iloc[int(len(days) * (1 - test_fraction))]
        train, test = df[day < cutoff], df[day >= cutoff]
        if train.empty or test.empty:
            raise ValueError("Split left the train or test set empty; check test_start")
        X_cols = [c for c in df.columns if c not in {target, day_col, *drop_cols}]
        self.X_train, self.y_train = train[X_cols], train[target]
        self.X_test, self.y_test = test[X_cols], test[target]
        self.num_cols = self.X_train.select_dtypes("number").columns.tolist()
        self.cat_cols = [c for c in X_cols if c not in self.num_cols]
        self.random_state = random_state
        self.models: dict[str, Pipeline] = {}

    def preprocessor(self) -> ColumnTransformer:
        """Impute + scale numeric columns; impute + one-hot encode categorical ones."""
        numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler())])
        categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="ignore"))])
        return ColumnTransformer([("num", numeric, self.num_cols),
                                  ("cat", categorical, self.cat_cols)])

    def default_models(self) -> dict:
        """Three distinct regressors: linear, bagged trees, boosted trees."""
        return {
            "ridge": Ridge(alpha=1.0),
            "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                                   n_jobs=-1, random_state=self.random_state),
            "gradient_boosting": HistGradientBoostingRegressor(random_state=self.random_state),
        }

    def fit_all(self, models: dict | None = None) -> "ModelPipeline":
        """Fit one Pipeline per model on the training period only."""
        for name, model in (models or self.default_models()).items():
            pipe = Pipeline([("prep", self.preprocessor()), ("model", model)])
            pipe.fit(self.X_train, self.y_train)
            self.models[name] = pipe
        return self

    @staticmethod
    def _scores(y_true, y_pred) -> dict:
        """Return MAE, RMSE and R2 for one set of predictions."""
        return {"MAE": mean_absolute_error(y_true, y_pred),
                "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                "R2": r2_score(y_true, y_pred)}

    def evaluate(self, persistence_col: str | None = None) -> pd.DataFrame:
        """MAE, RMSE and R2 on the test period, best first.

        ``persistence_col`` adds a naive baseline (tomorrow = today) that every
        model should beat.
        """
        if not self.models:
            raise RuntimeError("Call fit_all() first")
        rows = [{"model": n, **self._scores(self.y_test, p.predict(self.X_test))}
                for n, p in self.models.items()]
        if persistence_col:
            rows.append({"model": "baseline_tomorrow_equals_today",
                         **self._scores(self.y_test, self.X_test[persistence_col])})
        return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
