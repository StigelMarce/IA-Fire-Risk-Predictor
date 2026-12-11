"""Open-Meteo historical and current weather clients."""

import logging
import time
from datetime import date, datetime, timedelta
from typing import Any, Iterable

import pandas as pd
import requests

from .config import (
    BATCH_DELAY_SECONDS,
    BATCH_SIZE,
    FEATURE_COLUMNS,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_FORECAST_URL,
    TIMEZONE,
)
from .georef_client import Municipio

logger = logging.getLogger(__name__)


def _chunks(items: list[Municipio], size: int) -> Iterable[list[Municipio]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _request_json(session: requests.Session, url: str, params: dict[str, Any]) -> Any:
    for attempt in range(3):
        try:
            response = session.get(url, params=params, timeout=60)
            if response.status_code == 429:
                if attempt == 2:
                    response.raise_for_status()
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            return response.json()
        except requests.Timeout:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("No se pudo obtener respuesta meteorológica.")


def _as_list(payload: Any) -> list[dict[str, Any]]:
    return payload if isinstance(payload, list) else [payload]


def fetch_historical_weather(
    municipios: list[Municipio], start_date: str, end_date: str, max_locations: int = 20,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch hourly historical weather for a distributed sample of municipalities."""
    selected = municipios if len(municipios) <= max_locations else municipios[:: max(1, len(municipios) // max_locations)][:max_locations]
    client = session or requests.Session()
    rows: list[dict[str, Any]] = []
    for batch_number, batch in enumerate(_chunks(selected, BATCH_SIZE)):
        payload = _request_json(client, OPEN_METEO_ARCHIVE_URL, {
            "latitude": ",".join(str(m.lat) for m in batch),
            "longitude": ",".join(str(m.lon) for m in batch),
            "hourly": ",".join(FEATURE_COLUMNS), "start_date": start_date, "end_date": end_date, "timezone": TIMEZONE,
        })
        for municipio, weather in zip(batch, _as_list(payload)):
            hourly = weather.get("hourly", {})
            for index, timestamp in enumerate(hourly.get("time", [])):
                row = {"municipio": municipio.nombre, "lat": municipio.lat, "lon": municipio.lon, "time": timestamp}
                row.update({feature: (hourly.get(feature) or [None])[index] for feature in FEATURE_COLUMNS})
                rows.append(row)
        if batch_number + 1 < (len(selected) + BATCH_SIZE - 1) // BATCH_SIZE:
            time.sleep(BATCH_DELAY_SECONDS)
    return pd.DataFrame(rows)


def fetch_current_weather(municipios: list[Municipio], session: requests.Session | None = None) -> pd.DataFrame:
    """Fetch current conditions and nearest informative precipitation probability."""
    client = session or requests.Session()
    rows: list[dict[str, Any]] = []
    for batch_number, batch in enumerate(_chunks(municipios, BATCH_SIZE)):
        payload = _request_json(client, OPEN_METEO_FORECAST_URL, {
            "latitude": ",".join(str(m.lat) for m in batch), "longitude": ",".join(str(m.lon) for m in batch),
            "current": ",".join(FEATURE_COLUMNS), "hourly": "precipitation_probability", "forecast_days": 1, "timezone": TIMEZONE,
        })
        for municipio, weather in zip(batch, _as_list(payload)):
            current = weather.get("current", {})
            hourly = weather.get("hourly", {})
            current_time = current.get("time")
            probabilities = hourly.get("precipitation_probability", [])
            hourly_times = hourly.get("time", [])
            probability = None
            if probabilities:
                index = min(range(len(hourly_times)), key=lambda i: abs(datetime.fromisoformat(hourly_times[i]).timestamp() - datetime.fromisoformat(current_time).timestamp())) if current_time and hourly_times else 0
                probability = probabilities[index]
            rows.append({"municipio": municipio.nombre, "lat": municipio.lat, "lon": municipio.lon, **{feature: current.get(feature) for feature in FEATURE_COLUMNS}, "precipitation_probability": probability})
        if batch_number + 1 < (len(municipios) + BATCH_SIZE - 1) // BATCH_SIZE:
            time.sleep(BATCH_DELAY_SECONDS)
    return pd.DataFrame(rows)


def fetch_future_weather(
    municipios: list[Municipio], target_date: date, session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch forecast conditions near noon for a future date up to 16 days ahead."""
    today = datetime.now().date()
    days_ahead = (target_date - today).days
    if days_ahead < 0 or days_ahead > 15:
        raise ValueError("La fecha futura debe estar entre hoy y 15 días hacia adelante.")

    client = session or requests.Session()
    rows: list[dict[str, Any]] = []
    requested_time = datetime.combine(target_date, datetime.min.time()).replace(hour=12)
    for batch_number, batch in enumerate(_chunks(municipios, BATCH_SIZE)):
        payload = _request_json(client, OPEN_METEO_FORECAST_URL, {
            "latitude": ",".join(str(m.lat) for m in batch),
            "longitude": ",".join(str(m.lon) for m in batch),
            "hourly": ",".join((*FEATURE_COLUMNS, "precipitation_probability")),
            "forecast_days": max(days_ahead + 1, 1),
            "timezone": TIMEZONE,
        })
        for municipio, weather in zip(batch, _as_list(payload)):
            hourly = weather.get("hourly", {})
            hourly_times = hourly.get("time", [])
            if not hourly_times:
                continue
            index = min(
                range(len(hourly_times)),
                key=lambda i: abs(datetime.fromisoformat(hourly_times[i]) - requested_time),
            )
            rows.append({
                "municipio": municipio.nombre,
                "lat": municipio.lat,
                "lon": municipio.lon,
                **{feature: (hourly.get(feature) or [None])[index] for feature in FEATURE_COLUMNS},
                "precipitation_probability": (hourly.get("precipitation_probability") or [None])[index],
                "forecast_date": target_date.isoformat(),
            })
        if batch_number + 1 < (len(municipios) + BATCH_SIZE - 1) // BATCH_SIZE:
            time.sleep(BATCH_DELAY_SECONDS)
    return pd.DataFrame(rows)
