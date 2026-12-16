"""Stage 1: build a local SQLite database from raw files and query it with SQL."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd


class DatabaseManager:
    """Create a SQLite database, load raw CSV/JSON files into tables and run queries.

    Parameters
    ----------
    db_path : str or Path
        Location of the SQLite file. Use ":memory:" for tests.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        """Open a connection to ``db_path`` (an in-memory database by default)."""
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)

    def load_file(self, path: str | Path, table: str, if_exists: str = "replace") -> int:
        """Load one CSV or JSON file into ``table`` and return the number of rows.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        ValueError
            If the format is not supported or the file is empty.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Raw file not found: {path}")
        suffix = path.suffix.lower()
        try:
            if suffix == ".csv":
                df = pd.read_csv(path)
            elif suffix == ".json":
                with open(path, encoding="utf-8") as f:
                    df = pd.json_normalize(json.load(f))
            else:
                raise ValueError(f"Unsupported file type: {suffix}")
        except (pd.errors.ParserError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not parse {path.name}: {exc}") from exc
        if df.empty:
            raise ValueError(f"{path.name} has no rows")
        return self.load_dataframe(df, table, if_exists=if_exists)

    def load_dataframe(self, df: pd.DataFrame, table: str, if_exists: str = "replace") -> int:
        """Write a DataFrame to ``table`` and return the number of rows written."""
        assert isinstance(df, pd.DataFrame), "df must be a pandas DataFrame"
        df.to_sql(table, self.conn, if_exists=if_exists, index=False)
        return len(df)

    def execute_script(self, sql: str) -> None:
        """Run several SQL statements, e.g. CREATE TABLE with keys."""
        self.conn.executescript(sql)
        self.conn.commit()

    def query(self, sql: str, params: tuple | dict | None = None) -> pd.DataFrame:
        """Run a SELECT (JOIN / WHERE / GROUP BY) and return the result as a DataFrame."""
        try:
            return pd.read_sql_query(sql, self.conn, params=params)
        except Exception as exc:  # sqlite3 and pandas raise different types
            raise RuntimeError(f"Query failed: {exc}") from exc

    def build_air_quality_db(self, df: pd.DataFrame,
                             schema_path: str | Path | None = None) -> dict[str, int]:
        """Split a standardised hourly table into stations / air_readings / weather.

        Returns the number of rows written to each table.
        """
        needed = {"station", "ts", "pm25", "temp"}
        missing = needed - set(df.columns)
        if missing:
            raise KeyError(f"Missing columns for the database: {sorted(missing)}")
        schema_path = Path(schema_path) if schema_path else (
            Path(__file__).resolve().parents[1] / "sql" / "schema.sql")
        self.execute_script(schema_path.read_text(encoding="utf-8"))

        stations = (pd.DataFrame({"name": sorted(df["station"].unique())})
                    .rename_axis("station_id").reset_index())
        stations["station_id"] += 1
        ids = dict(zip(stations["name"], stations["station_id"]))
        base = df.assign(station_id=df["station"].map(ids),
                         ts=pd.to_datetime(df["ts"]).dt.strftime("%Y-%m-%d %H:%M:%S"))
        air_cols = [c for c in ("pm25", "pm10", "n_readings") if c in base]
        wx_cols = [c for c in ("temp", "rh", "dewp", "pres", "rain", "wspm", "wind_dir") if c in base]

        counts = {
            "stations": self.load_dataframe(stations, "stations", if_exists="append"),
            "air_readings": self.load_dataframe(base[["station_id", "ts", *air_cols]],
                                                "air_readings", if_exists="append"),
            "weather": self.load_dataframe(base[["station_id", "ts", *wx_cols]],
                                           "weather", if_exists="append"),
        }
        assert counts["air_readings"] == counts["weather"], "tables should align row for row"
        return counts

    @staticmethod
    def named_query(name: str, path: str | Path | None = None) -> str:
        """Return the SQL that follows ``-- name: <name>`` in sql/queries.sql."""
        path = Path(path) if path else Path(__file__).resolve().parents[1] / "sql" / "queries.sql"
        text = path.read_text(encoding="utf-8")
        marker = f"-- name: {name}"
        if marker not in text:
            raise KeyError(f"No query named '{name}' in {path.name}")
        body = text.split(marker, 1)[1].split("\n", 1)[1]
        return body.split(";", 1)[0].strip()

    def tables(self) -> list[str]:
        """Return the names of the tables in the database."""
        rows = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        return [r[0] for r in rows]

    def close(self) -> None:
        """Close the connection."""
        self.conn.close()

    def __enter__(self) -> "DatabaseManager":
        """Return the manager itself so it can be used in a ``with`` block."""
        return self

    def __exit__(self, *exc) -> None:
        """Close the connection when the ``with`` block ends, even after an error."""
        self.close()
