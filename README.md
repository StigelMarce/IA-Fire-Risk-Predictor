# Fire Risk Predictor

Aplicación en Python para estimar y visualizar un **indicador meteorológico de riesgo de incendio por municipio**. El caso de uso de la interfaz gráfica está fijado en Misiones; los comandos de entrenamiento y predicción aceptan otras provincias disponibles en Georef.

> **Interpretación importante:** el proyecto no se entrena con registros observados de incendios. Primero asigna etiquetas mediante reglas meteorológicas y luego entrena un clasificador para reproducirlas. Por eso, sus niveles son un indicador basado en las cuatro variables incluidas, no una probabilidad validada de que ocurra un incendio ni un sistema de alerta oficial.

## Requisitos e instalación

- Python 3.10 o posterior.
- Acceso a internet para consultar Georef y Open-Meteo, y para cargar las teselas del mapa.
- En Linux, Tkinter del sistema para la interfaz gráfica. Si falta, se puede instalar con `sudo apt install python3-tk`.

Desde la raíz del proyecto:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

La primera vez que se use una provincia, la aplicación puede descargar sus municipios y guardar la respuesta en `data/cache/`. También necesita que exista un modelo entrenado en `models/rf_fire_risk.joblib`; el comando de entrenamiento de abajo lo genera.

## Qué hace el sistema

El flujo tiene cuatro partes:

1. **Ubicación.** `src/georef_client.py` obtiene de la API Georef los municipios, sus nombres y centroides. La lista se almacena en `data/cache/{provincia}.json`. Los límites provinciales se obtienen como GeoJSON y se guardan en la caché `data/cache/provincias.geojson`.
2. **Meteorología.** `src/meteo_client.py` obtiene datos horarios históricos del archivo de Open-Meteo para entrenar. Para predecir consulta las condiciones actuales o el pronóstico horario. Las consultas se agrupan en lotes de hasta 50 ubicaciones; el entrenamiento usa por defecto una muestra de hasta 15 municipios.
3. **Modelo.** `src/labeling.py` construye etiquetas de referencia con reglas de puntuación. `src/train.py` usa esas etiquetas para entrenar un `RandomForestClassifier` de scikit-learn.
4. **Predicción y visualización.** `src/predict.py` aplica el modelo a las condiciones meteorológicas de los centroides municipales. La interfaz de escritorio y el mapa HTML muestran los resultados y permiten consultar cada municipio.

## Cómo se define el nivel de riesgo

Cada variable meteorológica se convierte por separado en un puntaje entero entre 0 y 3. Los umbrales implementados son:

| Variable | Puntaje 0 | Puntaje 1 | Puntaje 2 | Puntaje 3 |
| --- | --- | --- | --- | --- |
| Temperatura a 2 m | hasta 25 °C | más de 25 y hasta 30 °C | más de 30 y hasta 36 °C | más de 36 °C |
| Humedad relativa a 2 m | más de 40 % | de 30 % a 40 % | de 10 % a menos de 30 % | menos de 10 % |
| Viento a 10 m | menos de 10 km/h | desde 10 hasta menos de 20 km/h | desde 20 hasta 30 km/h | más de 30 km/h |
| Precipitación | más de 5 mm | desde 1 hasta 5 mm | más de 0 y menos de 1 mm | 0 mm |

El puntaje combinado se calcula como `0.30 × temperatura + 0.30 × humedad + 0.25 × viento + 0.15 × precipitación`; se redondea al entero más cercano y se limita al intervalo 0–3. Después se aplican reglas adicionales para lluvia: con más de 5 mm el nivel no puede superar **Medio**; con más de 10 mm se fuerza a **Bajo**. Los identificadores resultantes corresponden a **0 Bajo**, **1 Medio**, **2 Alto** y **3 Muy Alto**.

Estas reglas se aplican a los datos históricos y generan la columna objetivo que aprende el modelo. En consecuencia, que el modelo reproduzca esas categorías no equivale a demostrar que anticipa incendios reales.

## Entrenamiento

El entrenamiento descarga el histórico horario de Open-Meteo, descarta filas incompletas en las cuatro variables, genera las etiquetas y guarda el conjunto etiquetado en `data/training_dataset.csv`. Por defecto usa del **1 de diciembre de 2021 al 31 de marzo de 2022** y hasta 15 ubicaciones. Se puede indicar otro período o una ventana móvil:

```bash
# Valores históricos predeterminados y muestreo predeterminado
python main.py train --provincia "Misiones"

# Ventana móvil aproximada; termina cinco días antes del día de ejecución
python main.py train --provincia "Misiones" --months 12 --max-locations 15

# Rango explícito
python main.py train --provincia "Misiones" --start-date 2023-01-01 --end-date 2023-03-31
```

El conjunto se divide aleatoriamente en 80 % para entrenamiento y 20 % para prueba, con semilla fija (`random_state=42`). Se usa estratificación cuando cada clase tiene al menos dos filas. El modelo es un bosque aleatorio con 150 árboles, profundidad máxima 12 y pesos de clase balanceados. Al terminar, se informa el reporte de clasificación y la matriz de confusión, y se serializa el modelo en `models/rf_fire_risk.joblib`.

Las métricas describen esa partición aleatoria de los datos etiquetados por reglas; no son una evaluación contra incendios observados ni una garantía de desempeño en otros períodos o municipios.

## Predicción y salidas

Predicción actual por línea de comandos:

```bash
python main.py predict --provincia "Misiones" --output-json resultados.json --output-map mapa.html
```

Para cada municipio, se consultan temperatura, humedad relativa, velocidad del viento y precipitación actuales. El modelo predice la categoría y se guarda, si se solicita, un JSON con nombre, coordenadas del centroide, las cuatro variables, probabilidad de precipitación, identificador y nombre del nivel, y `confidence`.

`confidence` es la mayor probabilidad de clase que devuelve el clasificador para esa fila; no está calibrada como probabilidad de que ocurra un incendio. La probabilidad de precipitación se muestra como dato meteorológico informativo y **no** es una entrada del modelo.

El mapa HTML de Folium incluye los centroides coloreados por categoría, una superficie de riesgo interpolada entre esos puntos y los límites provinciales. La superficie se calcula con ponderación inversa de la distancia y se recorta al polígono provincial: es una ayuda visual, no una predicción independiente en cada punto del territorio. Los mapas requieren conexión para cargar las teselas del proveedor cartográfico.

## Interfaz de escritorio

Inicia la interfaz con:

```bash
python main.py desktop
```

Al abrirse, calcula y muestra primero las condiciones actuales de Misiones y ajusta el encuadre para mostrar la provincia. El control de horizonte permite elegir de **0 a 15 días**; al pulsar **Renderizar mapa**, consulta el pronóstico de ese día alrededor del mediodía local y actualiza la superficie y los marcadores sin cambiar el encuadre actual. **Enfocar Misiones** vuelve a encuadrar la provincia. Si se vuelve a renderizar la misma fecha dentro de 10 minutos, se reutiliza el resultado en memoria. Por ello, horizonte 0 en el control representa el pronóstico de hoy alrededor del mediodía, mientras que la carga inicial usa las condiciones actuales.

1. **Cargando la predicción.** La aplicación consulta el tiempo actual, los límites provinciales y prepara la superficie del mapa.

   ![Interfaz calculando la predicción](img/1.png)

2. **Mapa cargado.** Usa el control deslizante para seleccionar el horizonte y pulsa **Renderizar mapa**. La leyenda indica las categorías: verde (Bajo), amarillo (Medio), naranja (Alto) y rojo (Muy Alto).

   ![Mapa de riesgo cargado](img/2.png)

3. **Consultar un municipio.** Haz clic en un marcador, ubicado en el centroide municipal. El panel **Municipio seleccionado** muestra el nivel, la confianza del clasificador y las condiciones meteorológicas usadas, incluida la probabilidad de precipitación como dato informativo.

   ![Datos del municipio seleccionado al hacer clic en su centroide](img/3.png)

## Componentes principales

- `main.py`: comandos `train`, `predict` y `desktop`.
- `src/config.py`: URLs, variables de entrada, categorías y rutas.
- `src/georef_client.py`: municipios, centroides, geometría provincial y caché.
- `src/meteo_client.py`: descarga histórica, actual y pronosticada.
- `src/labeling.py`: reglas y etiquetas de riesgo.
- `src/train.py`: preparación de datos, entrenamiento y evaluación.
- `src/predict.py`: inferencia, JSON y mapa HTML.
- `desktop_app.py`: interfaz gráfica interactiva para Misiones.
- `tests/test_labeling.py`: pruebas de las categorías y reglas de lluvia.

## Alcance y limitaciones

- La interfaz de escritorio está fijada a Misiones. La CLI recibe una provincia por parámetro.
- La estimación usa únicamente temperatura, humedad relativa, viento y precipitación. No incorpora vegetación, topografía, uso del suelo, fuentes de ignición ni reportes históricos de incendios.
- Los datos meteorológicos se asocian a centroides municipales; no describen variaciones dentro de cada municipio.
- El horizonte futuro depende de la disponibilidad y calidad del pronóstico de Open-Meteo, y se limita a 15 días.
- Las llamadas a Georef y Open-Meteo y la carga del mapa requieren conectividad. Las ubicaciones y geometrías ya almacenadas en caché pueden reutilizarse sin volver a descargarlas.
- El resultado es experimental y no reemplaza información oficial, evaluación de especialistas ni protocolos de prevención y respuesta.

## Pruebas

Ejecuta las pruebas unitarias de las reglas de etiquetado con:

```bash
pytest tests/
```

# 7. Pruebas y resultados

## 7.1. Estrategia de pruebas

La validación de **Fire Risk Predictor** se organizó en tres niveles:

- **Pruebas unitarias y funcionales:** comprobación de las categorías de riesgo, las reglas de precipitación, los casos límite y el cálculo del nivel de zoom de la interfaz.
- **Evaluación del modelo predictivo:** partición aleatoria de los datos etiquetados, entrenamiento con un bosque aleatorio y medición de accuracy, precision, recall, F1-score y matriz de confusión.
- **Pruebas de integración y visualización:** ejecución de la inferencia para Misiones, generación del JSON de resultados y renderizado de un mapa HTML con Folium.

## 7.2. Pruebas del sistema de etiquetado

La función `label_risk` se verificó con seis pruebas unitarias que cubren las cuatro categorías y las restricciones por lluvia:

- Temperatura de 20 °C, humedad de 60 %, viento de 5 km/h y lluvia de 8 mm: resultado **Bajo**.
- Temperatura de 28 °C, humedad de 35 %, viento de 15 km/h y lluvia de 2 mm: resultado **Medio**.
- Temperatura de 34 °C, humedad de 20 %, viento de 25 km/h y lluvia de 0,5 mm: resultado **Alto**.
- Temperatura de 40 °C, humedad de 5 %, viento de 35 km/h y lluvia nula: resultado **Muy Alto**.
- Humedad entre 10 % y 20 %: aceptación y clasificación correcta del caso límite.
- Precipitación de 6 mm y 11 mm: la categoría fue limitada a **Medio** y **Bajo**, respectivamente.

Las seis pruebas relacionadas con etiquetado y interfaz tuvieron resultado satisfactorio. En total, se ejecutaron **8 pruebas**, con 8 aprobadas y 0 fallidas.

## 7.3. Pruebas del entrenamiento del modelo

El conjunto histórico utilizado contiene **43.560 filas** de datos horarios correspondientes al período **1 de diciembre de 2021 al 31 de marzo de 2022**, con registros de 15 municipios de Misiones. No se encontraron valores faltantes en las cuatro variables de entrada ni filas duplicadas.

Los datos se dividieron aleatoriamente en:

- Entrenamiento: **80 %** — 34.848 filas.
- Prueba: **20 %** — 8.712 filas.
- Semilla utilizada: `random_state=42`.
- Estratificación: aplicada porque todas las clases tienen al menos dos registros.

El modelo utiliza 150 árboles, profundidad máxima 12 y `class_weight="balanced"`.

La distribución de clases en el conjunto completo fue:

| Clase | Cantidad |
| --- | ---: |
| 0 Bajo | 10.862 |
| 1 Medio | 29.175 |
| 2 Alto | 3.521 |
| 3 Muy Alto | 2 |

Matriz de confusión obtenida sobre el conjunto de prueba, usando el orden 0, 1, 2 y 3:

| Real \ Predicho | 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| 0 Bajo | 2.172 | 0 | 0 | 0 |
| 1 Medio | 0 | 5.831 | 4 | 0 |
| 2 Alto | 0 | 1 | 702 | 1 |
| 3 Muy Alto | 0 | 0 | 1 | 0 |

Resultados globales:

- Accuracy: **0,9991965**, equivalente a aproximadamente **99,92 %**.
- Promedio macro: precision **0,7482**, recall **0,7491**, F1-score **0,7487**.
- Promedio ponderado por soporte: precision **0,9992**, recall **0,9992**, F1-score **0,9992**.

Por clase sobre la partición de prueba:

| Clase | Precision | Recall | F1-score | Registros de prueba |
| --- | ---: | ---: | ---: | ---: |
| 0 Bajo | 1,0000 | 1,0000 | 1,0000 | 2.172 |
| 1 Medio | 0,9998 | 0,9993 | 0,9996 | 5.835 |
| 2 Alto | 0,9929 | 0,9972 | 0,9950 | 704 |
| 3 Muy Alto | 0,0000 | 0,0000 | 0,0000 | 1 |

La clase `Muy Alto` presenta únicamente 2 registros en todo el conjunto, por lo que su única instancia de prueba no fue clasificada correctamente. Esta métrica no representa una evaluación robusta de la categoría, sino una consecuencia directa de la escasa cantidad de ejemplos.

Importancia de variables reportada por el modelo:

1. Temperatura a 2 m: **35,94 %**.
2. Viento a 10 m: **35,65 %**.
3. Humedad relativa a 2 m: **25,43 %**.
4. Precipitación: **2,98 %**.

## 7.4. Pruebas del proceso de predicción

Se ejecutó el flujo completo el **11 de diciembre de 2026 a las 00:26:30**, hora local, con el siguiente comando:

```bash
python main.py predict --provincia "Misiones" --output-json resultados_informe.json --output-map mapa_informe.html
```

La corrida consultó las condiciones actuales y generó una predicción para los **77 municipios válidos**. Los resultados se almacenaron en `resultados_informe.json` y el mapa en `mapa_informe.html`.

La distribución territorial obtenida fue:

- Bajo: **71 municipios**.
- Medio: **6 municipios**.
- Alto: **0 municipios**.
- Muy Alto: **0 municipios**.

La confianza mínima fue **0,99**, la máxima **1,00** y el promedio **1,00**. Estas cifras representan la mayor probabilidad devuelta por el clasificador y no están calibradas como probabilidad de ocurrencia real de incendio.

La ejecución confirmó la recuperación de los municipios desde la caché/API de Georef, la consulta meteorológica de las variables requeridas y la generación conjunta de JSON y mapa. Para todas las filas se encontraron los campos municipales, coordenadas, variables meteorológicas, clase y confianza.

## 7.5. Pruebas de la interfaz gráfica y visualización

Se verificaron con pruebas automáticas dos aspectos del encuadre de la interfaz:

- Con un widget de 965 × 820 píxeles, `_fit_zoom` devuelve zoom 8.
- Con un widget de 500 × 450 píxeles, `_fit_zoom` devuelve zoom 7.
- Con dimensiones no disponibles, `_fit_zoom` rechaza la entrada con un error que indica el tamaño inválido.

El mapa generado por Folium contiene la superficie interpolada, el límite provincial y marcadores circulares por municipio. El archivo HTML generado tiene aproximadamente **181 KB**. Cada marcador utiliza un popup con municipio, nivel de riesgo y temperatura, humedad y viento. Como el navegador no fue inspeccionado en una sesión visual interactiva durante esta ejecución, la legibilidad visual definitiva y la interacción manual quedan sujetas a inspección visual del usuario.

## 7.6. Análisis e interpretación de los resultados

- El modelo reproduce con mucha precisión las categorías utilizadas para generar las etiquetas, especialmente las clases Bajo y Medio. La accuracy de aproximadamente **99,92 %** mide ajuste a esas reglas, no desempeño ante incendios observados.
- Temperatura y viento fueron las variables con mayor importancia, seguidas por humedad relativa. La precipitación tuvo poca importancia en el modelo existente; esto no impide que las reglas de etiquetado la utilicen como restricción explícita antes del entrenamiento.
- La clase Muy Alto estuvo prácticamente ausente del conjunto histórico, con solo dos ejemplos. Por ello, su matriz de desempeño no es representativa.
- En la corrida actual de Misiones, 71 municipios quedaron clasificados en Bajo y 6 en Medio. No aparecieron municipios en Alto ni Muy Alto. Las confidencias cercanas a 1,00 reflejan decisión interna del bosque, no calibración sobre siniestros reales.
- Los resultados demuestran que el flujo completo desde consulta de ubicaciones y clima hasta predicción y visualización es operativo.

## 7.7. Limitaciones de las pruebas y validez de los resultados

- Las etiquetas provienen de reglas meteorológicas definidas por el proyecto. Por lo tanto, el modelo aprende a reproducir el criterio de etiquetado y no confirma la ocurrencia real de incendios.
- La partición fue aleatoria, no temporal. Para una evaluación futura más rigurosa conviene usar períodos históricos independientes o validación temporal.
- La clase Muy Alto tiene un soporte insuficiente y debe considerarse no evaluada de manera estadística.
- No se incluyen combustible vegetal, carga de combustible, humedad acumulada a largo plazo, topografía, uso del suelo ni registros históricos confirmados de incendios.
- Las predicciones dependen de Georef y Open-Meteo y de la disponibilidad de datos en el momento de la consulta.
- La superficie interpolada es una representación visual entre puntos municipales y no es una predicción independiente para cada ubicación del territorio.

## 7.8. Relación con otros contenidos de la cátedra

- **Representación del conocimiento y reglas:** las variables meteorológicas se transforman en puntajes y luego se combinan mediante ponderaciones y restricciones por precipitación antes de generar las clases.
- **Aprendizaje automático supervisado:** el sistema aplica partición de datos, estratificación cuando corresponde, ensamble *Random Forest*, métricas de clasificación y análisis de importancia de atributos.
- **Ingeniería de datos e integración:** se conectan APIs externas, se normalizan datos tabulares, se almacenan resultados y se visualizan mediante mapas interactivos.