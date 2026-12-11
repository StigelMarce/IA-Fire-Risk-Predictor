import pandas as pd

from src.labeling import label_risk


def row(temp: float, humidity: float, wind: float, precipitation: float) -> pd.DataFrame:
    return pd.DataFrame([{"temperature_2m": temp, "relative_humidity_2m": humidity, "wind_speed_10m": wind, "precipitation": precipitation}])


def test_low_risk_conditions() -> None:
    assert label_risk(row(20, 60, 5, 8)).iloc[0] == 0


def test_medium_risk_conditions() -> None:
    assert label_risk(row(28, 35, 15, 2)).iloc[0] == 1


def test_high_risk_conditions() -> None:
    assert label_risk(row(34, 20, 25, 0.5)).iloc[0] == 2


def test_very_high_risk_conditions() -> None:
    assert label_risk(row(40, 5, 35, 0)).iloc[0] == 3


def test_humidity_between_10_and_20_is_supported() -> None:
    assert label_risk(row(34, 15, 25, 0.5)).iloc[0] == 2


def test_rain_override_limits_risk() -> None:
    assert label_risk(row(40, 5, 35, 6)).iloc[0] == 1
    assert label_risk(row(40, 5, 35, 11)).iloc[0] == 0
