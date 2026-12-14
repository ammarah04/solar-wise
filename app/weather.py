from pathlib import Path
import pandas as pd
import requests

BASE = Path(__file__).resolve().parent.parent
CACHE = BASE / "data" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

KNOWN = {
    "islamabad": (33.6844, 73.0479), "lahore": (31.5204, 74.3587), "karachi": (24.8607, 67.0011),
    "quetta": (30.1798, 66.9750), "peshawar": (34.0151, 71.5249),
}
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
GEO = "https://geocoding-api.open-meteo.com/v1/search"
HOURLY = "temperature_2m,shortwave_radiation"


def geocode(name):
    key = name.strip().lower()
    if key in KNOWN:
        lat, lon = KNOWN[key]
        return {"name": key.title(), "lat": lat, "lon": lon, "country": "Pakistan"}
    try:
        r = requests.get(GEO, params={"name": name.strip(), "count": 1, "language": "en"}, timeout=15)
        r.raise_for_status()
        res = r.json().get("results")
    except requests.RequestException:
        raise ValueError("Could not look up that city (no internet?). Try Islamabad, Lahore, Karachi, Quetta or Peshawar.")
    if not res:
        raise ValueError(f"City '{name}' was not found.")
    g = res[0]
    return {"name": g["name"], "lat": g["latitude"], "lon": g["longitude"], "country": g.get("country", "")}


def get_year_weather(place, year=2023):
    cache_file = CACHE / f"{place['lat']:.2f}_{place['lon']:.2f}_{year}.csv"
    try:
        r = requests.get(ARCHIVE, params={
            "latitude": place["lat"], "longitude": place["lon"],
            "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
            "hourly": HOURLY, "timezone": "auto"}, timeout=90)
        r.raise_for_status()
        df = pd.DataFrame(r.json()["hourly"])
        df.to_csv(cache_file, index=False)
        source = "live API"
    except (requests.RequestException, KeyError, ValueError):
        if cache_file.exists():
            df = pd.read_csv(cache_file)
            source = "FALLBACK: cached copy of an earlier API call"
        else:
            local = BASE / "data" / "raw" / "openmeteo_pakistan_hourly.csv"
            df = pd.read_csv(local, parse_dates=["time"])
            df = df[(df["city"] == place["name"]) & (df["time"].dt.year == year)]
            if df.empty:
                raise ValueError("The weather service is unavailable and there is no saved data for this location.")
            df = df[["time", "temperature_2m", "shortwave_radiation"]]
            source = "FALLBACK: saved dataset (API unavailable)"
    df["time"] = pd.to_datetime(df["time"])
    cols = ["temperature_2m", "shortwave_radiation"]
    df[cols] = df[cols].interpolate().bfill().ffill()
    return df.reset_index(drop=True), source


def get_forecast(place, days=7):
    r = requests.get(FORECAST, params={
        "latitude": place["lat"], "longitude": place["lon"],
        "hourly": HOURLY, "forecast_days": days, "timezone": "auto"}, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    cols = ["temperature_2m", "shortwave_radiation"]
    df[cols] = df[cols].interpolate().bfill().ffill()
    return df
