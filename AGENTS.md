# Fire Risk Predictor

Aplicación modular para entrenar y predecir riesgo de incendio por municipio.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py train --provincia "Misiones"
python main.py predict --provincia "Misiones" --output-json resultados.json --output-map mapa.html
python main.py desktop
```

El caso de estudio está acotado a Misiones. La interfaz de escritorio fija esa provincia y permite seleccionar un horizonte de 0 a 15 días para proyectar el riesgo usando el pronóstico meteorológico. Las operaciones que acceden a APIs externas requieren conectividad. Los municipios y geometrías de Georef se almacenan en `data/cache/`.
