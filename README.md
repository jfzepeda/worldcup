# worldcup-ml

Pipeline para predecir marcadores del Mundial 2026 (Dixon-Coles + ML→λ + Bayes MCMC + Ensemble) con UI Streamlit.

## Requisitos previos (una vez)

```bash
# 1. Instalar uv (gestor de Python)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Instalar dependencias del proyecto
make setup
```

## Flujo completo desde cero

```bash
make setup      # uv sync (instala todo)
make ingest     # descarga y cachea results.parquet (~49k partidos)
make features   # construye feature store point-in-time + ELO
make train      # entrena Dixon-Coles → data/models/dc.pkl
make ui         # arranca la UI en http://localhost:8501
```

> El primer arranque de `make ui` ajusta el modelo Bayes MCMC (~10–60s) y lo persiste en `data/models/bayes.pkl`. Arranques siguientes: <2s.

## Comandos día a día

### UI Streamlit

```bash
make ui
# equivalente a:
uv run streamlit run app/streamlit_app.py
```

Dos pestañas:
- **📊 Stats por país** — ELO histórico, últimos 10 partidos, ranking DC, distribución de goles, H2H opcional.
- **🎯 Simulador** — elige dos equipos, compara los 4 modelos lado a lado con heatmaps y top-10 marcadores.

En la sidebar: botón **🔄 Refit Bayes** que borra `data/models/bayes.pkl` y limpia la cache para forzar re-ajuste.

### Predicción por CLI

```bash
# Comparar dos equipos con los 4 modelos
make compare HOME_TEAM=Mexico AWAY_TEAM="South Korea" HOST_HOME=1

# Variantes:
make compare HOME_TEAM=Brazil AWAY_TEAM=Argentina NEUTRAL=1
make compare HOME_TEAM=France AWAY_TEAM=Germany STAGE=ko_quarter
```

Parámetros disponibles: `HOME_TEAM`, `AWAY_TEAM`, `NEUTRAL=1`, `HOST_HOME=1`, `HOST_AWAY=1`, `STAGE=group|ko_round_of_16|ko_quarter|ko_semi|ko_final`.

### Predicción batch para una fecha

```bash
make predict DATE=2026-06-28
# o con un CSV de fixtures custom:
make predict FIXTURES=ruta/a/fixtures.csv
```

### Notebook narrativo (genera PNGs)

```bash
uv run python notebooks/compare_models.py \
  --home Mexico --away "South Korea" \
  --neutral 1 --host-home 0 \
  --bayes-draws 600 --ensemble-alpha 0.6
# Salidas en data/predictions/figures/{HOME}_vs_{AWAY}_*.png
```

### Evaluación walk-forward

```bash
make eval       # RPS, Brier, reliability, benchmark vs mercado
```

### Tests y lint

```bash
make test       # pytest, incluye test_no_leakage (obligatorio)
make lint       # ruff check + format check
make format     # aplica ruff format
```

### Limpieza

```bash
make clean      # borra data/features/* y data/cache/*
# Para forzar re-fit de modelos:
rm data/models/dc.pkl data/models/bayes.pkl
```

## Notas importantes

- **Nombres de equipo en inglés**: el dataset usa "Turkey", "South Korea" — no "Turquia" ni "Corea del Sur".
- **Universo de equipos**: DC y ML cubren 214–327 equipos; Bayes solo 208 (filtro min-matches más estricto). La UI muestra un banner si eliges un equipo fuera del universo Bayes y omite ese modelo automáticamente.
- **Datos**: `data/raw/results.parquet` es inmutable. `data/models/*.pkl` se regenera con `make train` o desde la UI.
- **Variable de entorno opcional**: `WCML_DATA_DIR=/ruta/custom` cambia la ubicación de `data/`.
