"""Application configuration."""

from pathlib import Path

GEOREF_MUNICIPIOS_URL = "https://apis.datos.gob.ar/georef/api/v2.1/municipios"
GEOREF_PROVINCIAS_GEOJSON_URL = "https://apis.datos.gob.ar/georef/api/v2.0/provincias.geojson"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "America/Argentina/Buenos_Aires"
BATCH_SIZE = 50
BATCH_DELAY_SECONDS = 0.5
FEATURE_COLUMNS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]
RISK_LABELS = {0: "Bajo", 1: "Medio", 2: "Alto", 3: "Muy Alto"}
RISK_COLORS = {0: "green", 1: "yellow", 2: "orange", 3: "red"}
TARGET_PROVINCE = "Misiones"
# Centroide oficial de Misiones, en formato (latitud, longitud), para el
# punto de inicio de los mapas.
TARGET_PROVINCE_CENTER = (-26.875303, -54.651571)
TRAINING_START_DATE = "2021-12-01"
TRAINING_END_DATE = "2022-03-31"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
TRAINING_DATASET_PATH = DATA_DIR / "training_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "rf_fire_risk.joblib"
