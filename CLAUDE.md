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

Walk-forward 2 folds, half-life 365d, lookback 10 años, min-team-matches 20:

| fold | cutoff     | n_eval | RPS    | Brier  | ECE_home | ECE_away |
|------|------------|--------|--------|--------|----------|----------|
| 0    | 2022-01-01 | 970    | 0.1915 | 0.5586 | 0.072    | 0.049    |
| 1    | 2024-01-01 | 1229   | 0.1755 | 0.5331 | 0.032    | 0.041    |
| mean |            |        | **0.184** | 0.546  |          |          |

Referencias:
- RPS uniforme (1/3,1/3,1/3) ≈ 0.222 → modelo +17% sobre aleatorio
- Mercado típico en internacionales ~ 0.18–0.20 (estimación)
- **Sin benchmark de mercado real cargado.** Hace falta CSV de odds de cierre.

Feature importance (LightGBM ml_lambda, top 5 por gain):
1. `elo_diff_signed` — dominante
2. `ga_opp_roll` — defensa rival reciente
3. `competition` (categórica)
4. `is_home`
5. `matches_opp_seen`

## Roadmap

- [x] Alcance A — DC baseline + walk-forward + inferencia para fixtures pendientes
- [x] Skeleton Alcance B — capa ML→λ entrenable + ensemble
- [ ] Cargar odds de cierre y completar benchmark de mercado
- [ ] Gradiente analítico para DC (acelerar fit 50–100×)
- [ ] Tuning Optuna sobre ml_lambda
- [ ] Calibración isotónica sobre probs finales
- [ ] Etiquetado correcto de stage (group vs ko_*) cuando se conozca el bracket
