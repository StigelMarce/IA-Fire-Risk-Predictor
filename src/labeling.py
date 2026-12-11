"""Vectorized weighted fire-risk labeling rules."""

import numpy as np
import pandas as pd


def _score_temperature(value: pd.Series) -> pd.Series:
    return pd.cut(value, [-np.inf, 25, 30, 36, np.inf], labels=[0, 1, 2, 3], right=True).astype(int)


def _score_wind(value: pd.Series) -> pd.Series:
    return pd.Series(np.select([value < 10, value < 20, value <= 30], [0, 1, 2], default=3), index=value.index, dtype=int)


def _score_humidity(value: pd.Series) -> pd.Series:
    return pd.Series(np.select([value > 40, value >= 30, value >= 10], [0, 1, 2], default=3), index=value.index, dtype=int)


def _score_precipitation(value: pd.Series) -> pd.Series:
    return pd.Series(np.select([value > 5, value >= 1, value > 0], [0, 1, 2], default=3), index=value.index, dtype=int)


def label_risk(data: pd.DataFrame) -> pd.Series:
    """Return integer risk labels for each row using the weighted score and rain overrides."""
    required = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]
    missing = [column for column in required if column not in data]
    if missing:
        raise ValueError(f"Faltan columnas para etiquetar: {', '.join(missing)}")
    temp = _score_temperature(data["temperature_2m"])
    humidity = _score_humidity(data["relative_humidity_2m"])
    wind = _score_wind(data["wind_speed_10m"])
    precipitation = _score_precipitation(data["precipitation"])
    score = (0.30 * temp + 0.30 * humidity + 0.25 * wind + 0.15 * precipitation).round().clip(0, 3).astype(int)
    score = score.where(data["precipitation"] <= 5.0, score.clip(upper=1))
    score = score.where(data["precipitation"] <= 10.0, 0)
    return score.rename("risk_level_id")
