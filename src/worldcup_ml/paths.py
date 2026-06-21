"""Rutas canónicas del proyecto. Centralizadas para evitar paths hardcodeados."""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = Path(os.environ.get("WCML_DATA_DIR") or (_REPO_ROOT / "data"))


def repo_root() -> Path:
    return _REPO_ROOT


def data_dir() -> Path:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    return _DATA_DIR


def raw_dir() -> Path:
    p = data_dir() / "raw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def features_dir() -> Path:
    p = data_dir() / "features"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir() -> Path:
    p = data_dir() / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def predictions_dir() -> Path:
    p = data_dir() / "predictions"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    p = data_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def reference_dir() -> Path:
    p = data_dir() / "reference"
    p.mkdir(parents=True, exist_ok=True)
    return p
