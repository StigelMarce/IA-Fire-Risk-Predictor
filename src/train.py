"""Training pipeline."""

import logging
from datetime import date, datetime, timedelta

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, FEATURE_COLUMNS, MODEL_DIR, MODEL_PATH, TRAINING_DATASET_PATH, TRAINING_END_DATE, TRAINING_START_DATE
from .georef_client import get_municipios
from .labeling import label_risk
from .meteo_client import fetch_historical_weather

logger = logging.getLogger(__name__)


def train_model(
    provincia: str,
    months: int | None = None,
    max_locations: int = 15,
    start_date: str = TRAINING_START_DATE,
    end_date: str = TRAINING_END_DATE,
) -> RandomForestClassifier:
    """Download labeled history, train the random forest, and persist artifacts."""
    municipios = get_municipios(provincia)
    if months is not None:
        end = date.today() - timedelta(days=5)
        start = end - timedelta(days=months * 30)
        start_date, end_date = start.isoformat(), end.isoformat()
    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")
    if start_date > end_date:
        raise ValueError("La fecha inicial no puede ser posterior a la fecha final.")
    logger.info("Entrenando con histórico de %s a %s para %s", start_date, end_date, provincia)
    dataset = fetch_historical_weather(municipios, start_date, end_date, max_locations=max_locations)
    dataset = dataset.dropna(subset=FEATURE_COLUMNS).copy()
    dataset["risk_level_id"] = label_risk(dataset)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(TRAINING_DATASET_PATH, index=False)
    if dataset.empty or dataset["risk_level_id"].nunique() < 2:
        raise ValueError("El histórico no contiene suficientes clases para entrenar el modelo.")
    X, y = dataset[FEATURE_COLUMNS], dataset["risk_level_id"]
    counts = y.value_counts()
    stratify = y if counts.min() >= 2 else None
    if stratify is None:
        logger.warning("Alguna clase tiene menos de 2 muestras; se omite stratify.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)
    model = RandomForestClassifier(n_estimators=150, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    logger.info("Classification report:\n%s", classification_report(y_test, model.predict(X_test), zero_division=0))
    logger.info("Matriz de confusión:\n%s", confusion_matrix(y_test, model.predict(X_test)))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    logger.info("Modelo guardado en %s", MODEL_PATH)
    return model
