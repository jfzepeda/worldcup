"""CLI: `python -m worldcup_ml.eval.cli`."""

from __future__ import annotations

import argparse

import pandas as pd
from tabulate import tabulate

from ..ingest.results import load_results
from ..features.builder import build_features
from ..models.dixon_coles import FitConfig
from .walk_forward import walk_forward


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluación walk-forward del baseline DC.")
    p.add_argument("--years", type=str, default="2018,2020,2022,2024",
                   help="años de cutoff separados por coma")
    p.add_argument("--horizon-days", type=int, default=365)
    p.add_argument("--half-life", type=float, default=365.0)
    p.add_argument("--min-team-matches", type=int, default=10)
    args = p.parse_args(argv)

    cutoffs = [pd.Timestamp(f"{y.strip()}-01-01") for y in args.years.split(",")]
    f = build_features(load_results())
    cfg = FitConfig(half_life_days=args.half_life,
                    min_team_matches=args.min_team_matches,
                    verbose=False)
    out = walk_forward(f, cutoffs=cutoffs, horizon_days=args.horizon_days, config=cfg)
    print(tabulate(out, headers="keys", tablefmt="github", floatfmt=".4f"))
    print()
    print(f"mean RPS: {out['rps_mean'].mean():.4f}")
    print(f"mean Brier: {out['brier_mean'].mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
