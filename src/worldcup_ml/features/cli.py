"""CLI: `python -m worldcup_ml.features.cli`."""

from __future__ import annotations

import argparse

from ..ingest.results import load_results
from ..paths import features_dir
from .builder import build_features


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Construye el feature store point-in-time.")
    p.add_argument("--out", default=None, help="ruta de salida Parquet")
    args = p.parse_args(argv)

    results = load_results()
    feats = build_features(results)
    out_path = args.out or (features_dir() / "matches.parquet")
    feats.to_parquet(out_path, index=False)
    print(f"features: rows={len(feats)} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
