# Air Quality & Weather Anomaly Monitor (Almaty)

Programming for Data Science, final project, **Group 3**, topic 8.
Қанат Мұхаммедканафия Бекзатұлы, Жалғас Жанат Қайратұлы.

A reproducible pipeline that takes a year of open PM2.5 sensor data for Almaty, joins it
with hourly weather, stores it in SQLite, cleans it, explores how pollution depends on
season and weather, and forecasts tomorrow's PM2.5.

The full report with code, tables and figures is in **[`report.html`](report.html)**
(source: [`report.qmd`](report.qmd)).

## Research questions

1. In which parts of Almaty and in which months is PM2.5 highest, and how large is the
   winter peak?
2. How are wind, temperature and humidity related to pollution on the same day?
3. How accurately can tomorrow's PM2.5 be forecast, compared with the naive forecast
   "tomorrow = today"?

## Data

| source | what | licence |
|---|---|---|
| [Sensor.Community](https://archive.sensor.community/) archive | hourly mean PM2.5 and PM10 from the 4 outdoor PM sensors in Almaty that published data | ODbL |
| [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) historical API | hourly temperature, humidity, dew point, pressure, precipitation, wind at each sensor | CC BY 4.0 |

Period: 15 December 2025 – 14 December 2026. The raw files are in `data/raw/` (see its
[README](data/raw/README.md)); to download them again:
`python -m src.download --days 365 --sensors 10`.

## Repository structure

```
├── data/
│   ├── raw/            downloaded files: sensors.csv, pm_sensor_<id>.csv, weather_sensor_<id>.json
│   └── processed/      air_quality.db is built here (not committed)
├── sql/
│   ├── schema.sql      three tables: stations, air_readings, weather
│   └── queries.sql     named queries used in the report
├── src/
│   ├── config.py       paths, column names, forecast settings
│   ├── download.py     download with retries (Stage 1)
│   ├── database.py     DatabaseManager: SQLite schema, loading, queries (Stage 1)
│   ├── processing.py   DataProcessor cleaning, daily table, forecast features (Stage 2)
│   ├── modeling.py     ModelPipeline: chronological split, Pipeline + ColumnTransformer (Stage 6)
│   └── viz.py          one function per figure, saved to figures/ (Stage 5)
├── tests/              pytest tests on synthetic data, no network needed (Stage 4)
├── figures/            PNG figures produced by the report
├── report.qmd          the report (Quarto), all stages and conclusions
├── report.html         the rendered report
└── requirements.txt
```

## How to run

Python 3.11+ and [Quarto](https://quarto.org/docs/get-started/) are needed. From the
repository root (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
$env:QUARTO_PYTHON = "$PWD\.venv\Scripts\python.exe"; quarto render report.qmd
```

On macOS / Linux use `.venv/bin/python` and `export QUARTO_PYTHON=$PWD/.venv/bin/python`.
If Quarto is not installed system-wide, `pip install quarto-cli` puts it in the virtual
environment (`.venv\Scripts\quarto`).

Rendering rebuilds `data/processed/air_quality.db`, reruns every step and rewrites the
figures in `figures/`. It takes about a minute.

## Method in short

* **Stage 1, SQL.** The hourly data goes into three related SQLite tables. Queries with
  `JOIN`, `WHERE`, `GROUP BY` and `HAVING` answer first questions: worst sensors, monthly
  pattern, wind bands, sensor coverage.
* **Stage 2, cleaning.**
    * Duplicates are removed.
    * Outliers are flagged with a robust z-score per sensor *and month*, so real winter
      smog is not deleted as an outlier.
    * Gaps of up to 6 hours are interpolated; longer gaps get the monthly median.
    * Only days with at least 18 of 24 hours really measured are analysed, so filled-in
      values never count as data.
* **Stage 5, figures.**
    * sensor coverage;
    * monthly seasonality;
    * PM2.5 against wind speed by season;
    * the distribution per season;
    * a weather correlation heatmap;
    * the forecast against the actual values.
* **Stage 6, forecast.**
    * Target: tomorrow's daily mean PM2.5. Features: today's PM2.5, its 1/2/7-day lags and
      7-day mean, today's weather, day of week and season.
    * Split: chronological, with the last 20% of days as the test set.
    * Three models (Ridge, Random Forest, gradient boosting), each inside a
      `Pipeline` with a `ColumnTransformer`, compared with "tomorrow = today".

## Results

Numbers below are for the measured days only.

| question | answer |
|---|---|
| **RQ1. When and where** | The season dominates. The winter mean is 26 µg/m³ against 5 in summer, about 5 times higher. 73% of winter sensor-days are above the WHO daily guideline of 15 µg/m³; no summer day is. December and January are the worst months. On the same days, the southern sensor reads ~20% above the western reference and the far-western one ~43% below. With 4 low-cost sensors this is a weak signal, not a map of the city. |
| **RQ2. Weather** | Calm air is the strongest driver. In the heating season the median day is ~32 µg/m³ when the wind is below 2 km/h and ~13 when it is above 6 km/h, and wind keeps a correlation of about −0.5 with PM2.5 within that season. Cold and humid days go with high PM2.5 over the year, but mostly because they are heating-season days. |
| **RQ3. Forecast** | Random Forest: MAE 7.2 µg/m³ against 8.2 for "tomorrow = today" (12% smaller), R² 0.43 against 0.35. All three models beat the baseline, but none foresees sudden smog episodes. That would need tomorrow's weather forecast as an input. |

**Limitations.**

* Only 4 sensors, two of them online for a few months.
* Low-cost instruments of two different models.
* Weather from a reanalysis model, not a station measurement.
* One winter to learn from.
