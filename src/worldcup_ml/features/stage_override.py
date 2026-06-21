"""Correcciones manuales del campo `stage` para torneos finales.

El dataset martj42 no separa fase de grupos de KO — solo trae el nombre del torneo.
`ingest._infer_stage` etiqueta a todos los partidos de un torneo final como `group`,
lo que invalida la feature para Mundiales/Continentales (los KO se vuelven invisibles
al modelo).

Este módulo carga `data/reference/tournaments/stage_windows.csv` y sobre-escribe el
campo `stage` cuando un partido cae dentro de una ventana (competition_substring +
[date_start, date_end]).

Trade-off: la curación es manual y solo cubre torneos importantes 2010+. Para todo
lo demás el `stage` inferido en ingest sigue mandando.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from ..logging_utils import get_logger
from ..paths import reference_dir

log = get_logger(__name__)

WINDOWS_REL_PATH = "tournaments/stage_windows.csv"


@lru_cache(maxsize=1)
def load_stage_windows() -> pd.DataFrame:
    """Carga la tabla de ventanas. Si no existe → DataFrame vacío con esquema correcto."""
    p = reference_dir() / WINDOWS_REL_PATH
    if not p.exists():
        log.info("stage_windows.csv not found at %s, no overrides applied", p)
        return pd.DataFrame(columns=["competition_substring", "date_start", "date_end",
                                     "stage", "note"])
    df = pd.read_csv(p)
    df["date_start"] = pd.to_datetime(df["date_start"]).dt.date
    df["date_end"] = pd.to_datetime(df["date_end"]).dt.date
    return df


def clear_cache() -> None:
    load_stage_windows.cache_clear()


def apply_stage_overrides(matches: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una copia de `matches` con `stage` re-etiquetado según ventanas.

    Si una fila matchea múltiples ventanas (no debería con curación correcta), gana
    la última (ko_* tiende a ir después de group en el CSV).
    """
    windows = load_stage_windows()
    if windows.empty:
        return matches

    out = matches.copy()
    if "match_date" not in out.columns:
        raise ValueError("apply_stage_overrides requires 'match_date' column")
    if "competition" not in out.columns:
        raise ValueError("apply_stage_overrides requires 'competition' column")
    if "stage" not in out.columns:
        out["stage"] = "other"

    md = pd.to_datetime(out["match_date"]).dt.date
    overrides_applied = 0
    for _, w in windows.iterrows():
        sub = w["competition_substring"]
        mask = (
            out["competition"].astype(str).str.contains(sub, regex=False, na=False)
            & (md >= w["date_start"])
            & (md <= w["date_end"])
        )
        if mask.any():
            out.loc[mask, "stage"] = w["stage"]
            overrides_applied += int(mask.sum())

    if overrides_applied:
        log.info("stage overrides applied: %d rows", overrides_applied)
    return out
