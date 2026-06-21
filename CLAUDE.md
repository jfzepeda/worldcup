# CLAUDE.md — worldcup-ml

> Contexto sincronizado para futuras sesiones. Actualizar tras cambios grandes.

## Qué es esto

Pipeline reproducible para predecir marcadores del Mundial 2026 con un **baseline Dixon-Coles** (paramétrico) y una **capa ML→λ** (LightGBM Poisson) sobre features point-in-time.

## Stack

- Python 3.11+, gestionado con `uv`
- pandas/numpy/scipy + pyarrow (Parquet)
- LightGBM (objective="poisson"), scikit-learn, statsmodels
- pydantic v2 para contratos de datos
- pytest (incluye **test anti-leakage obligatorio**)

## Comandos

```
make setup     # uv sync (instala deps + dev extras)
make ingest    # descarga + cachea resultados internacionales (martj42 mirror)
make features  # construye feature store point-in-time + computa ELO
make train     # entrena DC baseline (+ML si flag)
make eval      # RPS, Brier, reliability, walk-forward, vs mercado
make predict DATE=2026-06-28
make test      # incluye test_no_leakage
```

## Estructura

```
src/worldcup_ml/
├── ingest/      # un módulo por fuente, idempotente, cacheado
├── features/    # builders point-in-time + ELO + validación pydantic
├── models/      # dixon_coles.py, ml_lambda.py, ensemble.py
├── eval/        # rps, brier, reliability, benchmark_market
└── serve/       # inferencia / CLI

data/
├── raw/         # Parquet inmutable, particionado por fuente
├── features/    # feature store point-in-time
└── cache/       # downloads cacheados
```

## Contrato de datos

Una fila = un partido. Esquema canónico en `src/worldcup_ml/schema.py` (pydantic). Particionado en disco: `raw/results/year=YYYY.parquet`. Inmutable.

## Modelos disponibles (los 3, todos point-in-time, sin leakage)

| Modelo | Archivo | Idea | Cuándo usarlo |
|---|---|---|---|
| Dixon-Coles MLE | `models/dixon_coles.py` | Paramétrico clásico + τ + time-decay | Baseline robusto, rápido en serve |
| ML→λ (LightGBM Poisson) | `models/ml_lambda.py` | Predice λ desde features (ELO, forma, contexto) | Captura no-linealidades, top feat: elo_diff |
| Bayes MCMC (PyMC) | `models/bayes.py` | Jerárquico att/def + home_adv | Cuando importa cuantificar incertidumbre (CI sobre λ) |
| Ensemble | `models/ensemble.py` | log-mean de λs DC + ML | Default recomendado para predicción puntual |

Comparador: `make compare HOME_TEAM=Mexico AWAY_TEAM="South Korea" HOST_HOME=1`
→ tabla 4 modelos + top-15 scorelines con corrección DC aplicada.

Notebook narrativo: `uv run python notebooks/compare_models.py --home ... --away ...`
→ genera heatmaps, top-10 con colores y posterior Bayes en `data/predictions/figures/`.

## Capa de ajuste WC2026 (post-hoc, opcional)

Los CLIs (`make compare`, `make predict`) aceptan `--wc2026-adjust` y aplican
`λ' = λ · exp(Σ wᵢ · zᵢ)` antes de la corrección DC sobre los λ de los 3 modelos
y del ensemble. Solo destinado a fixtures del Mundial 2026.

Features que entran:
- Squad differential (z-scoreado sobre el snapshot): market value, % top-5, caps
- Contexto físico: altitud (centrada en 1000 m), viaje home vs away (haversine)
- Descanso relativo (home − away) en días
- Coefs `altitude_per_1000m` y `rest_days` calibrados vía Poisson GLM sobre n=256 partidos (snapshots ELO point-in-time + rest days desde raw history); resto sigue priors de literatura.

Tablas de referencia (versionadas) en `data/reference/wc2026/`:
- `wc2026_venues.csv` — 16 sedes con lat/lon/altitud
- `wc2026_squad_snapshot.csv` — métricas de squad junio 2026 (Transfermarkt-style)
- `wc2026_fixtures_context.csv` — venue + bases + fechas previas por fixture

**No es feature de entrenamiento.** El feature store y los tests de leakage
no la tocan; viaja solo por `serve/`. Si un equipo no está en el snapshot o el
fixture no resuelve, los componentes correspondientes se omiten en silencio.

Implementación: `serve/wc2026_adjust.py` + `features/wc2026_context.py`.
Tests: `tests/test_wc2026_adjust.py` (5 casos).

## Decisiones de modelado vigentes

- **ELO calculado desde resultados** (no se descarga de fuente externa). Garantiza point-in-time correctness y evita un segundo conector frágil. Implementación: K-factor variable por importancia de competición (Mundial=60, Continental=50, Qualifier=40, Friendly=20), ajuste por margen de goles tipo "World Football Elo Ratings".
- **Datos de partidos**: github.com/martj42/international_results (mismo dataset que el Kaggle pero sin auth).
- **Dixon-Coles**: estimación MLE conjunta de attack/defense por equipo + home advantage + rho, con decaimiento temporal (half-life por defecto ~ 365 días). L2 sobre attack/defense para evitar identificación pobre con datos escasos.
- **Anti-leakage**: toda feature usa solo info con `fecha < kickoff`. Verificado por `tests/test_no_leakage.py` (regenera y compara).
- **Validación**: walk-forward / TimeSeriesSplit. Random k-fold prohibido.
- **Métrica primaria**: RPS multiclase (W/D/L). Brier como complemento. Benchmark obligatorio contra mercado (RPS con odds des-overround).

## Reglas duras

1. **Cero secretos en código**. Todo va en `.env` (gitignored).
2. **Cero leakage**. Cualquier feature nueva debe pasar `test_no_leakage`.
3. **Train/serve parity**: el código de features se importa desde el mismo módulo en train y serve. Si una feature no está disponible en inferencia con N días de antelación, NO se entrena con ella.
4. **No odds como feature** (solo como benchmark).

## Resultados (snapshot)

Walk-forward 4 folds (2018, 2020, 2022, 2024), multi-modelo con stages
corregidos, ml_lambda Optuna-tuned, calibración por temperature scaling:

| Config | RPS_ens | Brier | log_loss | n_eval |
|---|---|---|---|---|
| baseline (no stages, no cal, no Optuna) | 0.1814 | 0.5460 | 0.9230 | 3475 |
| + stage_overrides + cal (τ=1.08) | 0.1778 | 0.5324 | 0.9073 | 1739 |
| **+ Optuna ML + α=0.4 (recipe final)** | **0.1772** | **0.5309** | **0.9027** | 1739 |

**Mejora total A→F: -2.3% RPS, -2.8% Brier, -2.2% log_loss.**

Calibración persistida en `data/models/calibration.json` (τ ens=1.076, ml=1.096, dc=1.223).
Per-stage τ disponible vía `--per-stage-calibrate` (group=1.14, knockout=1.07, friendly=1.25).

Referencias:
- RPS uniforme (1/3,1/3,1/3) ≈ 0.222 → modelo +20% sobre aleatorio
- Mercado típico en internacionales ~ 0.18–0.20 (estimación)
- **Benchmark de mercado**: `scripts/import_odds.py` acepta CSV manual con
  columnas `match_date,home_team,away_team,odds_home,odds_draw,odds_away`.

Feature importance (LightGBM ml_lambda, top 5 por gain):
1. `elo_diff_signed` — dominante
2. `ga_opp_roll` — defensa rival reciente
3. `competition` (categórica)
4. `is_home`
5. `matches_opp_seen`

## Cómo correr el flujo completo

```
make ingest                                            # martj42 results.csv
uv run python scripts/tune_ml_lambda.py --trials 30   # Optuna ML→λ (~8 min)
uv run python scripts/tune_dc.py --trials 25          # Optuna DC (~5 min)
uv run python scripts/fit_calibration.py --asof 2024-01-01  # τ por modelo
uv run python -m worldcup_ml.eval.cli --calibrate --alpha-grid 0.3,0.4,0.5
uv run python -m worldcup_ml.serve.compare_cli \
    --home Argentina --away France --neutral 1 --wc2026-adjust
```

Opcionales (requieren data adicional manual):
- `scripts/import_odds.py odds.csv` — sube cierres del mercado para benchmark RPS
- `scripts/import_statsbomb.py` — requiere `pip install statsbombpy`; cubre solo torneos finales

Monte Carlo del Mundial 2026 — fase de grupos + bracket KO completo:
```
uv run python scripts/simulate_wc2026.py --sims 10000 --asof 2026-06-11
uv run python scripts/simulate_wc2026.py --sims 5000 --no-ko  # solo grupos
```
Produce por equipo/grupo: P(avanza), P(top-2), P(1°), E[pts/gf/ga],
P(R16/QF/SF/Final/Campeón). Deriva los 12 grupos automáticamente desde
co-ocurrencia de partidos. Resuelve placeholders del bracket KO ("Winner Group A",
"3rd Group A/B/C/D/F", "Winner R32 Match 73", etc.) regex-matching contra
standings simulados + best-3rds rankeados + ganadores de rondas previas.

Snapshot 300 sims asof=2026-06-11: Argentina 13.7% título, England 9.7%, Spain 7.3%,
France 6.7%, Portugal 6.3%, Germany/Brazil/Morocco ~6%.

## Roadmap

- [x] Alcance A — DC baseline + walk-forward + inferencia para fixtures pendientes
- [x] Skeleton Alcance B — capa ML→λ entrenable + ensemble
- [x] Tuning Optuna sobre ml_lambda (`scripts/tune_ml_lambda.py`)
- [x] Tuning Optuna sobre DC (`scripts/tune_dc.py`)
- [x] Calibración temperature scaling global + per-stage (`eval/calibration.py`)
- [x] Etiquetado correcto de stage para Mundiales/Continentales 2010-2024
- [x] Multi-modelo walk-forward (DC + ML + Ensemble + Bayes point-est)
- [x] Importance weighting opcional por tier de competición
- [x] Persistencia τ + load desde serve
- [ ] Cargar odds de cierre y completar benchmark de mercado (interfaz lista: `scripts/import_odds.py`)
- [ ] Integrar StatsBomb xG (interfaz lista: `scripts/import_statsbomb.py`)
- [ ] Gradiente analítico para DC (acelerar fit 50–100×)
