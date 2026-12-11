"""Client for the Argentine Georef municipalities API."""

import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import CACHE_DIR, GEOREF_MUNICIPIOS_URL, GEOREF_PROVINCIAS_GEOJSON_URL

logger = logging.getLogger(__name__)


class Municipio(BaseModel):
    """Municipality with the centroid returned by Georef."""

    model_config = ConfigDict(extra="ignore")
    id: str
    nombre: str
    lat: float = Field(validation_alias="lat")
    lon: float = Field(validation_alias="lon")

    @field_validator("lat", "lon", mode="before")
    @classmethod
    def parse_coordinate(cls, value: Any) -> float:
        return float(value)


def _normalize_province(province: str) -> str:
    normalized = unicodedata.normalize("NFKD", province).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", normalized.lower()).strip("_")


def _municipality_from_api(item: dict[str, Any]) -> Municipio:
    centroid = item.get("centroide") or {}
    return Municipio(id=str(item["id"]), nombre=str(item["nombre"]), lat=centroid["lat"], lon=centroid["lon"])


def get_municipios(provincia: str, force_refresh: bool = False, session: requests.Session | None = None) -> list[Municipio]:
    """Return all municipalities for a province, using a normalized JSON cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{_normalize_province(provincia)}.json"
    if cache_path.exists() and not force_refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return [Municipio.model_validate(item) for item in payload]

    client = session or requests.Session()
    response = client.get(
        GEOREF_MUNICIPIOS_URL,
        params={"provincia": provincia, "max": 500, "campos": "id,nombre,centroide"},
        timeout=30,
    )
    response.raise_for_status()
    items = response.json().get("municipios", [])
    if not items:
        raise ValueError(f"La provincia '{provincia}' no devolvió municipios.")
    municipios = [_municipality_from_api(item) for item in items]
    cache_path.write_text(json.dumps([municipio.model_dump() for municipio in municipios], ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Se obtuvieron %d municipios de %s", len(municipios), provincia)
    return municipios


def get_province_geometry(provincia: str, force_refresh: bool = False, session: requests.Session | None = None) -> dict[str, Any]:
    """Return the official GeoJSON geometry for a province."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "provincias.geojson"
    if cache_path.exists() and not force_refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        client = session or requests.Session()
        response = client.get(GEOREF_PROVINCIAS_GEOJSON_URL, timeout=60)
        response.raise_for_status()
        payload = response.json()
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    wanted = _normalize_province(provincia)
    for feature in payload.get("features", []):
        name = feature.get("properties", {}).get("nombre", "")
        if _normalize_province(name) == wanted:
            geometry = feature.get("geometry")
            if geometry:
                return geometry
    raise ValueError(f"No se encontró la geometría oficial de la provincia '{provincia}'.")
