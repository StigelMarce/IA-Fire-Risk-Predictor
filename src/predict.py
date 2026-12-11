"""Inference and optional Folium map generation."""

import json
import logging
from datetime import date, timedelta
from typing import Any

import folium
import joblib
import numpy as np
from branca.colormap import LinearColormap

from .config import (
    FEATURE_COLUMNS,
    MODEL_PATH,
    RISK_COLORS,
    RISK_LABELS,
    TARGET_PROVINCE,
    TARGET_PROVINCE_CENTER,
)
from .georef_client import get_municipios, get_province_geometry
from .meteo_client import fetch_current_weather, fetch_future_weather

logger = logging.getLogger(__name__)

_RISK_RGB = np.array(
    [
        [0, 128, 0],       # Bajo
        [255, 255, 0],     # Medio
        [255, 165, 0],     # Alto
        [255, 0, 0],       # Muy Alto
    ],
    dtype=float,
)


def _inside_polygon(x: np.ndarray, y: np.ndarray, polygon: list[tuple[float, float]]) -> np.ndarray:
    """Vectorized point-in-polygon test for a grid."""
    if len(polygon) < 3:
        return np.ones(x.shape, dtype=bool)
    inside = np.zeros(x.shape, dtype=bool)
    polygon_x = np.array([point[0] for point in polygon])
    polygon_y = np.array([point[1] for point in polygon])
    previous = len(polygon) - 1
    for current in range(len(polygon)):
        crosses = (polygon_y[current] > y) != (polygon_y[previous] > y)
        intersections = (polygon_x[previous] - polygon_x[current]) * (y - polygon_y[current]) / (polygon_y[previous] - polygon_y[current] + 1e-12) + polygon_x[current]
        inside ^= crosses & (x < intersections)
        previous = current
    return inside


def _geometry_coordinates(geometry: dict[str, Any]) -> list[tuple[float, float]]:
    """Flatten GeoJSON polygon coordinates into longitude/latitude pairs."""
    coordinates = geometry.get("coordinates", [])
    if geometry.get("type") == "Polygon":
        return [tuple(point) for ring in coordinates for point in ring]
    return [tuple(point) for polygon in coordinates for ring in polygon for point in ring]


def _geometry_mask(x: np.ndarray, y: np.ndarray, geometry: dict[str, Any]) -> np.ndarray:
    """Return a mask for Polygon or MultiPolygon GeoJSON, including holes."""
    geometry_type = geometry.get("type")
    polygons = geometry.get("coordinates", [])
    if geometry_type == "Polygon":
        polygons = [polygons]
    mask = np.zeros(x.shape, dtype=bool)
    for polygon in polygons:
        if not polygon:
            continue
        outer = _inside_polygon(x, y, [tuple(point) for point in polygon[0]])
        for hole in polygon[1:]:
            outer &= ~_inside_polygon(x, y, [tuple(point) for point in hole])
        mask |= outer
    return mask


def _risk_surface(results: list[dict[str, Any]], geometry: dict[str, Any], grid_size: int = 420) -> tuple[np.ndarray, list[list[float]]]:
    """Build an RGBA IDW surface masked by the official province geometry."""
    longitudes = np.array([float(item["lon"]) for item in results])
    latitudes = np.array([float(item["lat"]) for item in results])
    risks = np.array([float(item["risk_level_id"]) for item in results])
    geometry_points = np.array(_geometry_coordinates(geometry), dtype=float)
    min_lon, max_lon = float(geometry_points[:, 0].min()), float(geometry_points[:, 0].max())
    min_lat, max_lat = float(geometry_points[:, 1].min()), float(geometry_points[:, 1].max())
    grid_lon = np.linspace(min_lon, max_lon, grid_size)
    grid_lat = np.linspace(min_lat, max_lat, grid_size)
    mesh_lon, mesh_lat = np.meshgrid(grid_lon, grid_lat)
    latitude_scale = np.cos(np.deg2rad(float(latitudes.mean())))
    distances = ((mesh_lon[..., None] - longitudes) * latitude_scale) ** 2 + (mesh_lat[..., None] - latitudes) ** 2
    weights = 1.0 / np.maximum(distances, 1e-10)
    interpolated = (weights * risks).sum(axis=2) / weights.sum(axis=2)
    mask = _geometry_mask(mesh_lon, mesh_lat, geometry)

    lower = np.floor(interpolated).astype(int).clip(0, 3)
    upper = np.ceil(interpolated).astype(int).clip(0, 3)
    fraction = interpolated - lower
    rgb = _RISK_RGB[lower] * (1.0 - fraction[..., None]) + _RISK_RGB[upper] * fraction[..., None]
    alpha = np.where(mask, 150, 0).astype(np.uint8)
    # ImageOverlay interpreta la primera fila como el extremo norte, mientras
    # que la malla se construye desde la latitud mínima hacia la máxima.
    image = np.flipud(np.dstack([rgb.clip(0, 255).astype(np.uint8), alpha]))
    bounds = [[min_lat, min_lon], [max_lat, max_lon]]
    return image, bounds


def _load_model() -> Any:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No existe el modelo; ejecute primero el comando 'train'.")
    return joblib.load(MODEL_PATH)


def _build_results(model: Any, weather: Any) -> list[dict[str, Any]]:
    """Build structured prediction results from weather rows."""
    predictions = model.predict(weather[FEATURE_COLUMNS])
    probabilities = model.predict_proba(weather[FEATURE_COLUMNS])
    results: list[dict[str, Any]] = []
    for index, prediction in enumerate(predictions):
        risk_id = int(prediction)
        row = weather.iloc[index]
        result = {"municipio": row["municipio"], "lat": float(row["lat"]), "lon": float(row["lon"]), **{feature: row[feature] for feature in FEATURE_COLUMNS}, "precipitation_probability": row["precipitation_probability"], "risk_level_id": risk_id, "risk_label": RISK_LABELS[risk_id], "confidence": round(float(max(probabilities[index])), 2)}
        if "forecast_date" in row:
            result["forecast_date"] = row["forecast_date"]
        results.append(result)
    return results


def render_risk_map(results: list[dict[str, Any]], provincia: str, output_map: str) -> None:
    """Render predictions as an interactive map with the provincial mask."""
    province_geometry = get_province_geometry(provincia)
    geometry_points = np.array(_geometry_coordinates(province_geometry), dtype=float)
    min_lon, max_lon = float(geometry_points[:, 0].min()), float(geometry_points[:, 0].max())
    min_lat, max_lat = float(geometry_points[:, 1].min()), float(geometry_points[:, 1].max())
    if provincia.casefold() == TARGET_PROVINCE.casefold():
        center = list(TARGET_PROVINCE_CENTER)
    else:
        center = [(min_lat + max_lat) / 2, (min_lon + max_lon) / 2]
    map_view = folium.Map(location=center, zoom_start=7, tiles=None)
    map_view.get_root().header.add_child(folium.Element(
        "<style>.leaflet-image-layer { image-rendering: auto !important; image-rendering: smooth !important; }</style>"
    ))
    map_name = map_view.get_name()
    map_view.get_root().script.add_child(folium.Element(
        f"setTimeout(function () {{ {map_name}.setMaxBounds([[{min_lat}, {min_lon}], [{max_lat}, {max_lon}]]); {map_name}.fitBounds([[{min_lat}, {min_lon}], [{max_lat}, {max_lon}]]); }}, 0);"
    ))
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri", name="Esri World Street Map", overlay=False, control=True,
    ).add_to(map_view)
    surface, surface_bounds = _risk_surface(results, province_geometry)
    folium.raster_layers.ImageOverlay(
        image=surface, bounds=surface_bounds, opacity=0.60,
        name="Superficie interpolada de riesgo", interactive=False,
        cross_origin=False, zindex=2,
    ).add_to(map_view)
    folium.GeoJson(
        data=province_geometry, name=f"Límite de {provincia}",
        style_function=lambda _: {"color": "#333333", "weight": 2, "fillOpacity": 0},
    ).add_to(map_view)
    LinearColormap(colors=["green", "yellow", "orange", "red"], vmin=0, vmax=3, caption="Riesgo interpolado").add_to(map_view)
    for item in results:
        popup = f"<b>{item['municipio']}</b><br>Riesgo: {item['risk_label']}<br>Temperatura: {item['temperature_2m']} °C<br>Humedad: {item['relative_humidity_2m']} %<br>Viento: {item['wind_speed_10m']} km/h"
        folium.CircleMarker([item["lat"], item["lon"]], radius=7, color=RISK_COLORS[item["risk_level_id"]], fill=True, fill_color=RISK_COLORS[item["risk_level_id"]], popup=popup).add_to(map_view)
    folium.LayerControl(collapsed=False).add_to(map_view)
    map_view.save(output_map)


def _save_results(results: list[dict[str, Any]], output_json: str | None) -> None:
    if output_json:
        with open(output_json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2, default=_json_default)


def predict_risk(provincia: str, output_json: str | None = None, output_map: str | None = None) -> list[dict[str, Any]]:
    """Predict current risk for every municipality in a province."""
    model = _load_model()
    municipios = get_municipios(provincia)
    weather = fetch_current_weather(municipios)
    results = _build_results(model, weather)
    _save_results(results, output_json)
    if output_map:
        render_risk_map(results, provincia, output_map)
    return results


def predict_future_risk(provincia: str, days_ahead: int, output_json: str | None = None, output_map: str | None = None) -> list[dict[str, Any]]:
    """Predict risk using the weather forecast for a future day."""
    if days_ahead < 0 or days_ahead > 15:
        raise ValueError("El horizonte debe estar entre 0 y 15 días.")
    model = _load_model()
    target_date = date.today() + timedelta(days=days_ahead)
    municipios = get_municipios(provincia)
    weather = fetch_future_weather(municipios, target_date)
    results = _build_results(model, weather)
    _save_results(results, output_json)
    if output_map:
        render_risk_map(results, provincia, output_map)
    return results


def _json_default(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else None
