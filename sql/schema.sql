-- Stage 1: three related tables. air_readings and weather share (station_id, ts).
CREATE TABLE IF NOT EXISTS stations (
    station_id  INTEGER PRIMARY KEY,
    name        TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS air_readings (          -- Sensor.Community, hourly means
    station_id  INTEGER NOT NULL REFERENCES stations(station_id),
    ts          TEXT    NOT NULL,                  -- local time (Asia/Almaty), hourly
    pm25 REAL, pm10 REAL, n_readings INTEGER,
    PRIMARY KEY (station_id, ts)
);

CREATE TABLE IF NOT EXISTS weather (               -- Open-Meteo, hourly
    station_id  INTEGER NOT NULL REFERENCES stations(station_id),
    ts          TEXT    NOT NULL,
    temp REAL, rh REAL, dewp REAL, pres REAL, rain REAL, wspm REAL, wind_dir REAL,
    PRIMARY KEY (station_id, ts)
);
