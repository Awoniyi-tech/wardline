"""
Wardline — Weather Intelligence Module
=======================================
Fetches live weather from Open-Meteo (free, no API key required) and caches
it locally so the fast agent loop (every 3s) never hits the network directly
— cloud cover and rain probability change over minutes/hours, not seconds.

Feeds the automation engine's DECIDE step with three layered signals (not
just one, to avoid the false-positive/miss problem real storm-detection
systems run into): cloud cover %, rain probability, and time-to-sunset.

Run standalone to test your location's live weather:
    python src/weather.py
"""

import os
import json
import time
import requests
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
CACHE_FILE = os.path.join(ROOT, 'weather_cache.json')
CACHE_TTL_SEC = 15 * 60  # refresh every 15 minutes

# Load .env directly here (don't rely on the importing script having already
# called load_dotenv() — Python import order would make that fragile).
load_dotenv(Path(ROOT) / ".env")

# Default location if LATITUDE/LONGITUDE aren't set in .env — Lagos, Nigeria.
DEFAULT_LAT = float(os.environ.get('LATITUDE', 6.5244))
DEFAULT_LON = float(os.environ.get('LONGITUDE', 3.3792))


def _fetch_live(lat, lon):
    """Hit Open-Meteo directly. No API key, no signup."""
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=cloud_cover,precipitation,is_day"
        "&daily=sunset,sunrise,precipitation_probability_max"
        "&timezone=auto"
    )
    resp = requests.get(url, timeout=8)
    resp.raise_for_status()
    data = resp.json()

    current = data.get('current', {})
    daily   = data.get('daily', {})

    sunset_str = (daily.get('sunset') or [None])[0]
    minutes_to_sunset = None
    if sunset_str:
        sunset_dt = datetime.fromisoformat(sunset_str)
        now = datetime.now()
        minutes_to_sunset = round((sunset_dt - now).total_seconds() / 60)

    rain_list = daily.get('precipitation_probability_max') or [None]

    return {
        'cloud_cover_pct':      current.get('cloud_cover'),
        'precipitation_mm':     current.get('precipitation'),
        'rain_probability_pct': rain_list[0],
        'is_daylight':          bool(current.get('is_day', 1)),
        'minutes_to_sunset':    minutes_to_sunset,
        'sunset_time':          sunset_str,
        'fetched_at':           datetime.now().isoformat(),
        'source':               'live',
    }


def get_weather(lat=None, lon=None, force_refresh=False):
    """
    Returns cached weather if fresh (<15 min old); otherwise fetches live and
    updates the cache. Never blocks the agent loop on a slow network — falls
    back to a stale cache (or a safe placeholder) if Open-Meteo is unreachable,
    rather than crashing the whole automation loop over a weather hiccup.
    """
    lat = lat if lat is not None else DEFAULT_LAT
    lon = lon if lon is not None else DEFAULT_LON

    if not force_refresh and os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE) as f:
                cached = json.load(f)
            if time.time() - cached.get('_cached_at', 0) < CACHE_TTL_SEC:
                return cached['data']
        except Exception:
            pass  # corrupt cache — fall through and refetch

    try:
        fresh = _fetch_live(lat, lon)
        with open(CACHE_FILE, 'w') as f:
            json.dump({'_cached_at': time.time(), 'data': fresh}, f)
        return fresh
    except Exception as e:
        if os.path.exists(CACHE_FILE):
            try:
                with open(CACHE_FILE) as f:
                    return json.load(f)['data']
            except Exception:
                pass
        return {
            'cloud_cover_pct': None, 'precipitation_mm': None,
            'rain_probability_pct': None, 'is_daylight': True,
            'minutes_to_sunset': None, 'sunset_time': None,
            'fetched_at': datetime.now().isoformat(),
            'source': 'unavailable', 'error': str(e),
        }


def describe_weather(weather):
    """Human-readable one-liner, used in terminal + dashboard."""
    if weather.get('source') == 'unavailable':
        return "Weather unavailable — using last known state."
    parts = []
    if weather.get('cloud_cover_pct') is not None:
        parts.append(f"{weather['cloud_cover_pct']:.0f}% cloud cover")
    if weather.get('rain_probability_pct') is not None:
        parts.append(f"{weather['rain_probability_pct']:.0f}% rain chance")
    if weather.get('minutes_to_sunset') is not None and weather['minutes_to_sunset'] >= 0:
        parts.append(f"sunset in {weather['minutes_to_sunset']} min")
    return ', '.join(parts) if parts else "No weather data yet."


if __name__ == '__main__':
    import pprint
    print(f"Fetching live weather for lat={DEFAULT_LAT}, lon={DEFAULT_LON} ...")
    w = get_weather(force_refresh=True)
    pprint.pprint(w)
    print(f"\nSummary: {describe_weather(w)}")
