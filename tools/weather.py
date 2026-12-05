"""Simple weather API integration for OpenWeatherMap."""

import time
import requests
from enum import StrEnum
from typing import Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from langchain_core.tools import tool
from config.settings import get_settings
from config.logger import get_logger

logger = get_logger(__name__)


class Region(StrEnum):
    """India regions Inventra knows, each pinned to a reference city's coordinates.

    StrEnum: Region.NORTH == "north", and f"{Region.NORTH}" prints "north",
    so members drop straight into SQL params, JSON and prompts.
    """
    lat: float
    lon: float

    NORTH = "north", 28.7041, 77.1025      # Delhi
    SOUTH = "south", 13.0827, 80.2707      # Chennai
    EAST = "east", 22.5726, 88.3639        # Kolkata
    WEST = "west", 19.0760, 72.8777        # Mumbai
    CENTRAL = "central", 23.2599, 77.4126  # Bhopal

    def __new__(cls, value: str, lat: float, lon: float) -> "Region":
        # Each member is the string `value`, with lat/lon attached as attributes.
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj.lat, obj.lon = lat, lon
        return obj

    @classmethod
    def parse(cls, name: Optional[str]) -> "Region":
        """'North ' / 'north' / Region.NORTH -> Region.NORTH. Unknown or empty -> CENTRAL."""
        if not name:
            return cls.CENTRAL
        try:
            return cls(name.strip().lower())
        except ValueError:
            logger.warning(f"Unknown region {name!r}, using central")
            return cls.CENTRAL


# ponytail: in-process dict cache, swap for Redis if running multiple workers
_CACHE: Dict[Tuple[Region, int], Tuple[float, Dict[str, Any]]] = {}


def classify_weather_risk(day: Dict[str, Any]) -> Dict[str, str]:
    """Tag a daily forecast with an anomaly + operational risk level.

    Pure function. Thresholds follow IMD-style cut-offs (heat wave >= 40C,
    heavy rain >= 64.5mm/day).
    """
    temp, rain, cond = day["temperature"], day["rainfall"], day["condition"]
    if temp >= 40:
        return {"anomaly": "Heat wave", "risk": "high"}
    if rain >= 64.5 or cond == "Thunderstorm":
        return {"anomaly": "Storm / heavy rain", "risk": "high"}
    if temp <= 5:
        return {"anomaly": "Cold wave", "risk": "high"}
    if temp >= 35 or rain >= 15 or cond in ("Rain", "Snow"):
        return {"anomaly": "Elevated heat/rain", "risk": "medium"}
    return {"anomaly": "None", "risk": "low"}


def get_weather_forecast(region: str, days: int = 5) -> Dict[str, Any]:
    """Cached wrapper (TTL = settings.weather_cache_ttl) around the API fetch."""
    region = Region.parse(region)
    key = (region, days)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < get_settings().weather_cache_ttl:
        return hit[1]
    result = _fetch_weather_forecast(region, days)
    for d in result["forecast"]:
        d.update(classify_weather_risk(d))
    if not result.get("fallback"):
        _CACHE[key] = (time.time(), result)
    return result


def _fetch_weather_forecast(region: Region, days: int = 5) -> Dict[str, Any]:
    """
    Get weather forecast for a region.

    Args:
        region: Region member (already parsed by get_weather_forecast)
        days: Number of forecast days (max 5)

    Returns:
        Dict with forecast data
    """
    settings = get_settings()
    lat, lon = region.lat, region.lon

    try:
        # Call OpenWeatherMap API
        url = f"{settings.openweather_base_url}/forecast"
        response = requests.get(url, params={
            "lat": lat,
            "lon": lon,
            "appid": settings.openweather_api_key,
            "units": "metric",
            "cnt": min(days * 8, 40)
        }, timeout=10)

        response.raise_for_status()
        data = response.json()

        # Process daily forecasts
        daily = {}
        for item in data.get("list", []):
            date = datetime.fromtimestamp(item["dt"]).date().isoformat()
            if date not in daily:
                daily[date] = {"temps": [], "rain": [], "humidity": [], "conditions": []}

            daily[date]["temps"].append(item["main"]["temp"])
            daily[date]["humidity"].append(item["main"]["humidity"])
            daily[date]["rain"].append(item.get("rain", {}).get("3h", 0))
            daily[date]["conditions"].append(item["weather"][0]["main"])

        # Calculate daily averages
        forecasts = []
        for date in sorted(daily.keys())[:days]:
            d = daily[date]
            forecasts.append({
                "date": date,
                "temperature": round(sum(d["temps"]) / len(d["temps"]), 1),
                "rainfall": round(sum(d["rain"]), 1),
                "humidity": round(sum(d["humidity"]) / len(d["humidity"]), 1),
                "condition": max(set(d["conditions"]), key=d["conditions"].count)
            })

        return {"region": region, "days": days, "forecast": forecasts}

    except Exception as e:
        logger.warning(f"Weather API failed for {region}, using fallback: {e}")
        # Fallback data if API fails
        return {
            "region": region,
            "days": days,
            "forecast": [
                {
                    "date": (datetime.now() + timedelta(days=i+1)).date().isoformat(),
                    "temperature": 25.0,
                    "rainfall": 0.0,
                    "humidity": 65.0,
                    "condition": "Clear"
                }
                for i in range(days)
            ],
            "fallback": True
        }


def _get_weather_forecast_impl(region: str, days: int = 5) -> str:
    """Forecast as LLM-readable lines, with risk tags."""
    result = get_weather_forecast(region, days)
    lines = "\n".join(
        f"  {f['date']}: {f['temperature']}°C, {f['rainfall']}mm rain, {f['humidity']}% humidity, "
        f"{f['condition']} | risk={f['risk']} ({f['anomaly']})"
        for f in result.get('forecast', [])
    )
    return f"Weather forecast for {result['region']} ({result['days']} days):\n{lines}"


@tool
def get_weather_forecast_tool(region: str, days: int = 5) -> str:
    """Get weather forecast for a region (north/south/east/west/central) to help with inventory planning. Returns temperature, rainfall, humidity and conditions plus a heat-wave/storm risk level for the next 5 days.
    
    Args:
        region: The region to get weather for. Must be one of: north, south, east, west, central.
        days: Number of days to forecast. Default is 5.
    """
    logger.info(f"TOOL CALL: get_weather_forecast_tool(region={region!r}, days={days})")
    return _get_weather_forecast_impl(region, days)
