from __future__ import annotations

from typing import Any

import requests
from langchain.tools import tool


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

REQUEST_TIMEOUT = 15


# Open-Meteo represents weather conditions using numeric WMO codes.
WEATHER_CODES = {
    0: "clear skies",
    1: "mainly clear conditions",
    2: "partly cloudy conditions",
    3: "overcast conditions",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "heavy drizzle",
    56: "light freezing drizzle",
    57: "heavy freezing drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "light snowfall",
    73: "moderate snowfall",
    75: "heavy snowfall",
    77: "snow grains",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "heavy rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorms",
    96: "thunderstorms with light hail",
    99: "thunderstorms with heavy hail",
}


def get_coordinates(city: str) -> tuple[float, float, str]:
    """
    Convert a city name into latitude and longitude using Open-Meteo's
    geocoding API.

    Args:
        city: City name, optionally including a province, state, or country.

    Returns:
        A tuple containing latitude, longitude, and a display name.

    Raises:
        ValueError: If the city is empty or no matching location is found.
        requests.RequestException: If the API request fails.
    """
    cleaned_city = city.strip()

    if not cleaned_city:
        raise ValueError("A city or location must be provided.")

    response = requests.get(
        GEOCODING_URL,
        params={
            "name": cleaned_city,
            "count": 1,
            "language": "en",
            "format": "json",
        },
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    response_data = response.json()
    results = response_data.get("results", [])

    if not results:
        raise ValueError(
            f"No location could be found for '{cleaned_city}'."
        )

    location = results[0]

    latitude = location.get("latitude")
    longitude = location.get("longitude")

    if latitude is None or longitude is None:
        raise ValueError(
            f"The location data for '{cleaned_city}' was incomplete."
        )

    display_name_parts = [
        location.get("name"),
        location.get("admin1"),
        location.get("country"),
    ]

    display_name = ", ".join(
        part for part in display_name_parts if part
    )

    return (
        float(latitude),
        float(longitude),
        display_name,
    )


def get_weather_from_service(
    latitude: float,
    longitude: float,
) -> requests.Response:
    """
    Request current weather data from Open-Meteo.

    Args:
        latitude: Location latitude.
        longitude: Location longitude.

    Returns:
        The HTTP response from Open-Meteo.
    """
    response = requests.get(
        WEATHER_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,"
                "apparent_temperature,"
                "relative_humidity_2m,"
                "precipitation,"
                "weather_code,"
                "wind_speed_10m"
            ),
            "timezone": "auto",
        },
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    return response


def transform_weather_response(
    response: requests.Response,
    location_name: str,
) -> dict[str, Any]:
    """
    Transform the raw Open-Meteo response into a smaller, cleaner dictionary.

    This prevents the full API response from being returned to the model.

    Args:
        response: Successful response from Open-Meteo.
        location_name: Human-readable location name.

    Returns:
        Cleaned current-weather data.
    """
    response_data = response.json()
    current = response_data.get("current")

    if not current:
        raise ValueError(
            "The weather service did not return current conditions."
        )

    weather_code = current.get("weather_code")

    if weather_code is not None:
        weather_code = int(weather_code)

    condition = WEATHER_CODES.get(
        weather_code,
        "unclassified weather conditions",
    )

    return {
        "location": location_name,
        "condition": condition,
        "temperature_c": current.get("temperature_2m"),
        "feels_like_c": current.get("apparent_temperature"),
        "humidity_percent": current.get("relative_humidity_2m"),
        "precipitation_mm": current.get("precipitation"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "observation_time": current.get("time"),
    }


@tool
def get_current_weather(city: str) -> dict[str, Any]:
    """
    Get the current weather for a city using the public Open-Meteo API.

    Use this tool when the user asks about current weather conditions,
    temperature, humidity, rain, or wind in a location.

    Args:
        city: A city name, optionally including a province, state, or country.

    Returns:
        A cleaned dictionary containing current weather information.
    """
    latitude, longitude, location_name = get_coordinates(city)

    response = get_weather_from_service(
        latitude=latitude,
        longitude=longitude,
    )

    weather_data = transform_weather_response(
        response=response,
        location_name=location_name,
    )

    return weather_data