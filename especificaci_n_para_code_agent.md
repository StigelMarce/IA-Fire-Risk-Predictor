# Fire Risk Predictor (Argentina) - Guía de Implementación para Code-Agent

## 1. Objetivo del Proyecto
Desarrollar una aplicación modular en Python (3.10+) que prediga el nivel de riesgo de incendio (`Bajo`, `Medio`, `Alto`, `Muy Alto`) para todos los municipios de una provincia argentina dada por parámetro.

El sistema debe:
1. Obtener los municipios y sus centroides geográficos desde la **API Georef (Argentina)**.
2. Obtener datos meteorológicos históricos y actuales desde **Open-Meteo**.
3. Etiquetar datos históricos con un sistema de puntaje basado en reglas meteorológicas y entrenar un modelo **`RandomForestClassifier`**.
4. Predecir el riesgo actual por municipio devolviendo resultados estructurados (JSON) y un mapa interactivo opcional en HTML (`folium`).

---

## 2. Stack Tecnológico y Dependencias
Crear un archivo `requirements.txt` con las siguientes librerías:

```text
requests>=2.31.0
pandas>=2.2.0
numpy>=1.26.0
scikit-learn>=1.4.0
joblib>=1.3.2
pydantic>=2.6.0
folium>=0.16.0
pytest>=8.0.0
```

---

## 3. Estructura del Repositorio
Respetar estrictamente la siguiente estructura de carpetas y módulos:

```text
fire-risk-predictor/
├── data/
│   ├── cache/                  # Caché JSON de municipios por provincia (Georef)
│   └── training_dataset.csv    # Dataset histórico descargado y etiquetado
├── models/
│   └── rf_fire_risk.joblib     # Modelo RandomForest entrenado y serializado
├── src/
│   ├── __init__.py
│   ├── config.py               # Constantes, URLs, hiperparámetros y mapeos
│   ├── georef_client.py        # Cliente API Georef con caché local
│   ├── meteo_client.py         # Cliente Open-Meteo (histórico y actual con batching)
│   ├── labeling.py             # Motor de reglas y puntaje para etiquetado
│   ├── train.py                # Pipeline de entrenamiento y evaluación
│   └── predict.py              # Pipeline de inferencia y generación de mapa
├── tests/
│   └── test_labeling.py        # Tests unitarios de la lógica de riesgo
├── main.py                     # Interfaz CLI (subcomandos: train, predict)
├── requirements.txt
└── AGENTS.md
```

*Nota:* Todos los módulos que escriban archivos deben asegurar la existencia de los directorios usando `pathlib.Path.mkdir(parents=True, exist_ok=True)`.

---

## 4. Especificación Detallada por Módulo

### 4.1. `src/config.py`
Centralizar configuraciones:
* `GEOREF_MUNICIPIOS_URL = "https://apis.datos.gob.ar/georef/api/v2.1/municipios"`
* `OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"`
* `OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"`
* `TIMEZONE = "America/Argentina/Buenos_Aires"`
* `BATCH_SIZE = 50` (cantidad máxima de coordenadas por request a Open-Meteo)
* `BATCH_DELAY_SECONDS = 0.5`
* `FEATURE_COLUMNS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]`
* `RISK_LABELS = {0: "Bajo", 1: "Medio", 2: "Alto", 3: "Muy Alto"}`
* `RISK_COLORS = {0: "green", 1: "yellow", 2: "orange", 3: "red"}`

### 4.2. `src/georef_client.py`
* Consultar `GEOREF_MUNICIPIOS_URL` con parámetros:
  * `provincia`: nombre ingresado por el usuario.
  * `max`: `500`
  * `campos`: `"id,nombre,centroide"`
* Validar la respuesta con un modelo Pydantic `Municipio(id: str, nombre: str, lat: float, lon: float)`.
* **Caché:** Guardar la lista serializada en `data/cache/{provincia_normalizada}.json`. Si el archivo existe, leer desde disco sin consultar la API (agregar flag opcional `force_refresh: bool = False`).
* Lanzar una excepción clara (`ValueError`) si la provincia no devuelve municipios.

### 4.3. `src/meteo_client.py`
Implementar dos funciones principales usando `requests.Session` con reintentos básicos (manejo de `429` y timeouts):

1. **`fetch_historical_weather(municipios, start_date, end_date) -> pd.DataFrame`**
   * Usa `OPEN_METEO_ARCHIVE_URL`.
   * Parámetros: `hourly="temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"`, `start_date` (`YYYY-MM-DD`), `end_date` (`YYYY-MM-DD`), `timezone=TIMEZONE`.
   * **Importante:** Para evitar descargar millones de filas innecesarias en provincias grandes, permitir un parámetro `max_locations: int = 20` para muestrear municipios distribuidos en el entrenamiento.

2. **`fetch_current_weather(municipios) -> pd.DataFrame`**
   * Usa `OPEN_METEO_FORECAST_URL`.
   * Parámetros: `current="temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"`, `hourly="precipitation_probability"`, `forecast_days=1`, `timezone=TIMEZONE`.
   * Extraer la `precipitation_probability` correspondiente a la hora actual únicamente como **campo informativo** para el reporte final (NO se usa como feature del modelo porque el endpoint histórico no dispone de esta variable).

* **Regla crítica de Open-Meteo (Caso Borde):** Cuando se envía una sola coordenada, Open-Meteo devuelve un objeto JSON (`dict`). Cuando se envían múltiples coordenadas separadas por coma, devuelve una lista de objetos (`list[dict]`). Normalizar siempre la respuesta a una lista antes de iterar.
* **Batching:** Dividir la lista de municipios en lotes de `BATCH_SIZE = 50` y aplicar `time.sleep(BATCH_DELAY_SECONDS)` entre lotes.

### 4.4. `src/labeling.py`
Las reglas de negocio base son:
* **Bajo (0):** Temperatura `<= 25` °C, viento `< 10` km/h, humedad relativa `> 40` %, precipitación `> 5` mm.
* **Medio (1):** Temperatura entre `25` y `30` °C, viento entre `10` y `20` km/h, humedad relativa entre `30` % y `40` %, precipitación entre `1` y `5` mm.
* **Alto (2):** Temperatura entre `30` y `36` °C, viento entre `20` y `30` km/h, humedad relativa entre `10` % y `30` % (cubre la brecha 10-20%), precipitación entre `0.1` y `5` mm.
* **Muy Alto (3):** Temperatura `> 36` °C, viento `> 30` km/h, humedad relativa `< 10` %, precipitación `== 0` mm.

**Implementación obligatoria (Puntaje Ponderado):**
No usar `if/elif` estrictos sobre las 4 variables simultáneas porque la mayoría de los registros reales quedarían sin clasificar. Implementar una función vectorizada (o aplicable a un `DataFrame`) que asigne un puntaje `0..3` a cada variable individualmente:
* `score_temp`: `<= 25 -> 0`, `<= 30 -> 1`, `<= 36 -> 2`, `> 36 -> 3`
* `score_wind`: `< 10 -> 0`, `< 20 -> 1`, `<= 30 -> 2`, `> 30 -> 3`
* `score_hum`: `> 40 -> 0`, `>= 30 -> 1`, `>= 10 -> 2`, `< 10 -> 3`
* `score_prec`: `> 5 -> 0`, `>= 1 -> 1`, `> 0 -> 2`, `== 0 -> 3`

Calcular el promedio ponderado (dando mayor peso a temperatura, humedad y viento, por ejemplo: `0.30 * score_temp + 0.30 * score_hum + 0.25 * score_wind + 0.15 * score_prec`) y redondear al entero más cercano en `[0, 3]`.

* **Regla Override por lluvia intensa:** Si `precipitation > 5.0`, limitar el nivel final a un máximo de `1` (o `0` si `precipitation > 10.0`).

### 4.5. `src/train.py`
1. Obtener municipios de la provincia indicada (con muestreo opcional `max_locations`).
2. Calcular fechas `start_date` y `end_date` según `--months` (dejando un margen de 5 días previos a hoy porque el archivo histórico de Open-Meteo tiene retraso de unos días).
3. Descargar datos históricos, eliminar filas con valores nulos (`dropna(subset=FEATURE_COLUMNS)`).
4. Etiquetar usando `labeling.py` y guardar el dataset en `data/training_dataset.csv`.
5. Dividir en train/test (80/20) con `stratify=y` (si alguna clase tiene menos de 2 muestras, manejar la excepción o advertir vía logging).
6. Entrenar `RandomForestClassifier(n_estimators=150, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)`.
7. Imprimir `classification_report` y matriz de confusión por consola/logger.
8. Serializar el modelo en `models/rf_fire_risk.joblib` usando `joblib.dump`.

### 4.6. `src/predict.py`
1. Cargar el modelo desde `models/rf_fire_risk.joblib` (si no existe, indicar al usuario que ejecute primero el comando `train`).
2. Obtener todos los municipios de `--provincia` vía `georef_client.py`.
3. Obtener el clima actual en lotes vía `meteo_client.py`.
4. Predecir clase (`model.predict`) y probabilidades (`model.predict_proba`) usando `FEATURE_COLUMNS`.
5. Construir salida estructurada por municipio:
   * `municipio`, `lat`, `lon`
   * `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `precipitation`, `precipitation_probability`
   * `risk_level_id`, `risk_label`, `confidence` (probabilidad máxima redondeada a 2 decimales)
6. Si se pasa `--output-json`, guardar el resultado en JSON.
7. Si se pasa `--output-map`, generar un mapa `folium.Map` centrado en el promedio de `(lat, lon)` de la provincia, con `CircleMarker` coloreados según `RISK_COLORS` y un popup con el detalle climático y nivel de riesgo.

### 4.7. `main.py`
Implementar CLI con `argparse`:
* Subcomando `train`:
  * `--provincia` (str, requerido)
  * `--months` (int, default `6`)
  * `--max-locations` (int, default `15`)
* Subcomando `predict`:
  * `--provincia` (str, requerido)
  * `--output-json` (str, opcional)
  * `--output-map` (str, opcional)

---

## 5. Estándares de Código
* Usar **type hints** en todas las funciones y métodos.
* Usar el módulo estándar `logging` (nivel `INFO`) en lugar de `print()` sueltos.
* Mantener funciones puras y testables (especialmente en `labeling.py`).
* No hardcodear rutas absolutas; usar `pathlib.Path`.

---

## 6. Criterios de Aceptación y Verificación
Antes de dar por finalizada la implementación, el agente debe ejecutar y verificar que pasen sin errores:

1. **Tests unitarios:**
   ```bash
   pytest tests/
   ```
   *(Debe incluir casos de prueba en `tests/test_labeling.py` para los 4 niveles de riesgo, el rango intermedio de humedad 10%-20% y el override por precipitación `> 5` mm).*

2. **Entrenamiento end-to-end:**
   ```bash
   python main.py train --provincia "Córdoba" --months 3 --max-locations 10
   ```
   *(Debe generar `data/training_dataset.csv` y `models/rf_fire_risk.joblib` mostrando el `classification_report`).*

3. **Predicción end-to-end:**
   ```bash
   python main.py predict --provincia "Misiones" --output-json resultados.json --output-map mapa_misiones.html
   ```
   *(Debe generar el JSON y el mapa HTML interactivo con todos los municipios de Misiones).*