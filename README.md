# worldcup-ml

Pipeline para predecir marcadores del Mundial 2026 (Dixon-Coles + ML→λ + Bayes MCMC + Ensemble) con capa de ajuste WC2026, calibración isotónica/temperature y UI Streamlit.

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

> El primer arranque de `make ui` ajusta el modelo Bayes MCMC (~10–60s) y lo persiste en `data/models/bayes.pkl`. Arranques siguientes: <2s. Si existen `data/models/calibration.json` y `data/models/ml_lambda_best_params.json` (versionados en el repo) se cargan automáticamente.

## Comandos día a día

### UI Streamlit

```bash
make ui
# equivalente a:
uv run streamlit run app/streamlit_app.py
```

Tres pestañas:

- **📊 Stats por país** — ELO histórico, últimos 10 partidos, ranking DC, distribución de goles, H2H opcional, snapshot WC2026 si el equipo está clasificado.
- **🎯 Simulador** — elige dos equipos, compara los 4 modelos lado a lado con heatmaps y top-10 marcadores. Incluye:
  - **🇲🇽 Ajuste WC2026** (se autoactiva cuando el par está en `wc2026_fixtures_context.csv`) — toggle, selectores de sede y fecha, 7 sliders de coeficientes, desglose transparente de los componentes (squad_value · pct_top5 · avg_caps · altitud · viaje · descanso) con sus multiplicadores `× λ` / `× μ` y la información de contexto físico.
  - **Calibrar probas** — aplica el calibrador isotónico/τ persistido en `data/models/calibration.json` a las probas W/D/L (default on).
- **🏆 Mundial 2026** — fixtures filtrables (rango de fechas + equipo), predicción Ensemble en batch sobre los 104 fixtures con toggles **Ajuste WC2026** y **Calibrar probas**, descarga CSV, mapa de sedes (`st.map`) y squad snapshot.

En la sidebar:
- Resumen de contexto, fixtures WC2026 cargados, calibradores activos.
- Botón **🔄 Refit Bayes** que borra `data/models/bayes.pkl` y limpia la cache para forzar re-ajuste.

### Predicción por CLI (un partido)

```bash
# Comparación 4-modelos por defecto
make compare HOME_TEAM=Mexico AWAY_TEAM="South Korea" HOST_HOME=1

# Variantes:
make compare HOME_TEAM=Brazil AWAY_TEAM=Argentina NEUTRAL=1
make compare HOME_TEAM=France AWAY_TEAM=Germany STAGE=ko_quarter

# Con capa de ajuste WC2026 (resuelve sede por la tabla de fixtures
# o por --wc2026-venue, y fecha por --wc2026-match-date):
uv run python -m worldcup_ml.serve.compare_cli \
  --home Mexico --away "South Korea" --neutral 0 \
  --wc2026-adjust --wc2026-match-date 2026-06-11

# Omitir el calibrador isotónico:
uv run python -m worldcup_ml.serve.compare_cli \
  --home Brazil --away Argentina --no-calibrate
```

Parámetros del target `make compare`: `HOME_TEAM`, `AWAY_TEAM`, `NEUTRAL=1`, `HOST_HOME=1`, `HOST_AWAY=1`, `STAGE=group|ko_round_of_16|ko_quarter|ko_semi|ko_final`.

Flags adicionales disponibles vía `python -m worldcup_ml.serve.compare_cli --help`: `--bayes-draws`, `--bayes-tune`, `--ensemble-alpha`, `--top-k`, `--no-calibrate`, `--wc2026-adjust`, `--wc2026-venue`, `--wc2026-match-date`.

### Predicción batch (varios fixtures / una fecha)

```bash
make predict DATE=2026-06-28
make predict FIXTURES=ruta/a/fixtures.csv

# Con ajuste WC2026 (aplica a fixtures cuyo (home, away, date) está
# en data/reference/wc2026/wc2026_fixtures_context.csv):
uv run python -m worldcup_ml.serve.cli --date 2026-06-28 --wc2026-adjust

# Imprime la matriz completa de marcadores y top-15 por fixture:
uv run python -m worldcup_ml.serve.cli --date 2026-06-28 --full-grid

# Omitir calibrador:
uv run python -m worldcup_ml.serve.cli --date 2026-06-28 --no-calibrate
```

### Simulación del Mundial completo (grupos + bracket KO)

```bash
# 10.000 simulaciones del torneo, parquet en data/predictions/wc2026_full_sim.parquet
uv run python scripts/simulate_wc2026.py --sims 10000

# Solo fase de grupos
uv run python scripts/simulate_wc2026.py --sims 10000 --no-ko

# Cambiar cutoff de entrenamiento (default = día del primer partido):
uv run python scripts/simulate_wc2026.py --sims 10000 --asof 2026-06-01
```

### Notebook narrativo (genera PNGs)

```bash
uv run python notebooks/compare_models.py \
  --home Mexico --away "South Korea" \
  --neutral 1 --host-home 0 \
  --bayes-draws 600 --ensemble-alpha 0.5
# Salidas en data/predictions/figures/{HOME}_vs_{AWAY}_*.png
```

### Evaluación walk-forward

```bash
make eval       # RPS, Brier, reliability, ECE por fold/modelo

# Variantes útiles:
uv run python -m worldcup_ml.eval.cli --models dc,ml,ens --calibrate
uv run python -m worldcup_ml.eval.cli --alpha-grid 0.3,0.4,0.5,0.6 --calibrate
uv run python -m worldcup_ml.eval.cli --per-stage-calibrate  # τ separado por slice
uv run python -m worldcup_ml.eval.cli --full-table           # fold × model × slice
uv run python -m worldcup_ml.eval.cli \
  --ml-params-json data/models/ml_lambda_best_params.json    # usa best de Optuna
```

### Tuning de hiperparámetros (Optuna)

```bash
# DC: half_life, l2, time-decay
uv run python scripts/tune_dc.py --trials 50

# ML→λ (LightGBM Poisson): best params → data/models/ml_lambda_best_params.json
uv run python scripts/tune_ml_lambda.py --trials 100
```

### Calibración

```bash
# Temperature scaling por modelo (dc/ml/ens) → data/models/calibration.json
uv run python scripts/fit_calibration.py --asof 2024-01-01

# Re-calibrar coeficientes WC2026 (altitud, rest_days) vía Poisson GLM sobre
# n=256 partidos históricos (WC 2010–2022) → imprime nuevos coefs.
uv run python scripts/calibrate_wc2026.py
```

### Importadores de datos externos (opcional)

```bash
# Odds de cierre para el benchmark de mercado → data/raw/odds.parquet
uv run python scripts/import_odds.py path/al/odds.csv --team-alias aliases.json

# Eventos StatsBomb (xG, etc.) → data/raw/statsbomb_events.parquet
uv run python scripts/import_statsbomb.py --aliases aliases.json
```

### Tests y lint

```bash
make test       # 45 tests: no_leakage, calibration, dc_importance, isotonic,
                #            ml_weighting, stage_override, wc2026_adjust, wc2026_sim
make lint       # ruff check + format check
make format     # aplica ruff format
```

### Limpieza

```bash
make clean      # borra data/features/* y data/cache/*

# Para forzar re-fit de modelos:
rm data/models/dc.pkl data/models/bayes.pkl

# Para descartar calibración y volver a raw:
rm data/models/calibration.json
```

## Datos de referencia versionados

- `data/reference/wc2026/wc2026_venues.csv` — 16 sedes con lat/lon/altitud.
- `data/reference/wc2026/wc2026_squad_snapshot.csv` — 48 equipos con squad value, % top-5 league, avg caps, FIFA overall.
- `data/reference/wc2026/wc2026_fixtures_context.csv` — 104 fixtures con sede, base cities y prev-match-date.
- `data/reference/tournaments/stage_windows.csv` — ventanas para clasificación group vs ko_*.

## Variables de entorno

- `WCML_DATA_DIR=/ruta/custom` — cambia la ubicación de `data/`.

## Notas importantes

- **Nombres de equipo en inglés**: el dataset usa "Turkey", "South Korea" — no "Turquia" ni "Corea del Sur".
- **Universo de equipos**: DC y ML cubren 214–327 equipos; Bayes solo 208 (filtro min-matches más estricto). La UI muestra un banner si eliges un equipo fuera del universo Bayes y omite ese modelo automáticamente.
- **Calibración por defecto**: `compare_cli`, `serve.cli` y el `compare_match()` que usa la UI aplican el calibrador isotónico/τ si `data/models/calibration.json` existe. Usar `--no-calibrate` (CLI) o desactivar el toggle (UI) para ver probas raw.
- **Ajuste WC2026 silencioso**: si el `(home, away, date)` no está en la tabla de fixtures y no se da `--wc2026-venue`, la capa post-hoc degrada por componente (solo aplica lo que pueda resolver, o nada si no hay datos). No rompe la predicción base.
- **Datos**: `data/raw/results.parquet` es inmutable. `data/models/*.pkl` se regenera con `make train` o desde la UI; `*.json` con los scripts de tuning/calibración.
