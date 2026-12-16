-- Stage 1: queries used in the report.

-- name: daily_station_panel  (JOIN + GROUP BY) -> input for Stage 2
SELECT s.name AS station, DATE(a.ts) AS day,
       AVG(a.pm25) AS pm25, AVG(a.pm10) AS pm10, COUNT(a.pm25) AS hours_with_pm,
       AVG(w.temp) AS temp, AVG(w.rh) AS rh, AVG(w.dewp) AS dewp, AVG(w.pres) AS pres,
       SUM(w.rain) AS rain, AVG(w.wspm) AS wspm
FROM air_readings AS a
JOIN weather  AS w ON w.station_id = a.station_id AND w.ts = a.ts
JOIN stations AS s ON s.station_id = a.station_id
GROUP BY s.name, DATE(a.ts)
ORDER BY s.name, day;

-- name: worst_stations  (RQ: which sensors are most polluted?)
SELECT s.name AS station, AVG(a.pm25) AS avg_pm25,
       SUM(CASE WHEN a.pm25 > :limit THEN 1 ELSE 0 END) AS hours_over_limit
FROM air_readings AS a
JOIN stations AS s ON s.station_id = a.station_id
WHERE a.pm25 IS NOT NULL
GROUP BY s.name
ORDER BY avg_pm25 DESC;

-- name: pm25_by_month  (RQ: seasonal pattern)
SELECT CAST(STRFTIME('%m', ts) AS INTEGER) AS month, AVG(pm25) AS avg_pm25
FROM air_readings
WHERE pm25 IS NOT NULL
GROUP BY month
ORDER BY month;

-- name: pm25_by_wind  (RQ: does wind clear the air?)
SELECT CASE WHEN w.wspm < 2 THEN 'calm (<2 km/h)'
            WHEN w.wspm < 10 THEN 'light (2-10 km/h)'
            ELSE 'windy (10+ km/h)' END AS wind_band,
       AVG(a.pm25) AS avg_pm25, COUNT(*) AS hours
FROM air_readings AS a
JOIN weather AS w ON w.station_id = a.station_id AND w.ts = a.ts
WHERE a.pm25 IS NOT NULL
GROUP BY wind_band
ORDER BY avg_pm25 DESC;
