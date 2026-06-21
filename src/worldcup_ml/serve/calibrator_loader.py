"""Carga calibradores persistidos por `scripts/fit_calibration.py`.

El archivo `data/models/calibration.json` contiene τ por modelo. Si no existe →
los calibradores devueltos son identity (τ=1.0).

Uso típico desde serve:

    cal = load_calibrators()
    p_calibrated = cal["ens"].transform(p_ens_raw)
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from ..eval.calibration import TemperatureCalibrator
from ..logging_utils import get_logger
from ..paths import models_dir

log = get_logger(__name__)

CALIB_FILENAME = "calibration.json"

# Fallback identity para cualquier modelo no presente en el archivo.
_IDENTITY = TemperatureCalibrator(temperature=1.0)


@lru_cache(maxsize=1)
def load_calibrators() -> dict[str, TemperatureCalibrator]:
    path = models_dir() / CALIB_FILENAME
    if not path.exists():
        log.info("calibration.json not found at %s → identity calibrators", path)
        return {}
    doc = json.loads(path.read_text())
    cals = doc.get("calibrators", {})
    out: dict[str, TemperatureCalibrator] = {}
    for name, payload in cals.items():
        out[name] = TemperatureCalibrator.from_dict(payload)
    log.info("loaded %d calibrators from %s (τ=%s)",
             len(out), path.name,
             {k: round(v.temperature, 3) for k, v in out.items()})
    return out


def clear_cache() -> None:
    load_calibrators.cache_clear()


def calibrate_wdl(model_name: str, probs) -> np.ndarray:
    """Aplica el τ del modelo si existe, o identity. probs shape (n, 3)."""
    cals = load_calibrators()
    cal = cals.get(model_name, _IDENTITY)
    return cal.transform(np.asarray(probs))
