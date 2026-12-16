Raw data for the project. Recreate it from the repository root with:

    python -m src.download --days 365 --sensors 10

- sensors.csv: the outdoor PM sensors used (id, type, latitude, longitude)
- pm_sensor_<id>.csv: hourly mean PM2.5 and PM10 from the Sensor.Community archive;
  hours with no readings are absent
- weather_sensor_<id>.json: raw Open-Meteo hourly weather at that sensor (CC BY 4.0)
