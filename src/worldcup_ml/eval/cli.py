"""CLI: `python -m worldcup_ml.eval.cli`.

Evalúa los 4 estimadores (DC, ML→λ, Ensemble) en walk-forward sobre los mismos folds.
Imprime tabla larga + summary por modelo (slice "all") + breakdown por stage.
"""

from __future__ import annotations

import argparse

import pandas as pd
from tabulate import tabulate

from ..features.builder import build_features
from ..ingest.results import load_results
from ..models.dixon_coles import FitConfig
from .walk_forward import summarize, walk_forward


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluación walk-forward multi-modelo.")
    p.add_argument(
        "--years",
        type=str,
        default="2018,2020,2022,2024",
        help="años de cutoff separados por coma",
    )
    p.add_argument("--horizon-days", type=int, default=365)
    p.add_argument("--half-life", type=float, default=365.0)
    p.add_argument("--min-team-matches", type=int, default=10)
    p.add_argument(
        "--models",
        type=str,
        default="dc,ml,ens",
        help="subset de {dc,ml,ens} separado por coma",
    )
    p.add_argument("--alpha-dc", type=float, default=0.5,
                   help="peso del DC en ensemble (resto a ML; 0.5 ganador en WF)")
    p.add_argument("--alpha-grid", type=str, default=None,
                   help="grid de alphas separado por coma para barrer ensemble")
    p.add_argument("--ml-rounds", type=int, default=800,
                   help="cap de LightGBM boost rounds por fold")
    p.add_argument(
        "--full-table",
        action="store_true",
        help="imprime tabla larga completa (fold × model × slice)",
    )
    p.add_argument("--calibrate", action="store_true",
                   help="aplica temperature scaling por fold (cal_fraction=0.5)")
    p.add_argument("--per-stage-calibrate", action="store_true",
                   help="τ separado por stage_slice cuando hay >=30 partidos cal por slice")
    p.add_argument("--ml-params-json", type=str, default=None,
                   help="path a JSON con best params de Optuna para ml_lambda")
    args = p.parse_args(argv)

    cutoffs = [pd.Timestamp(f"{y.strip()}-01-01") for y in args.years.split(",")]
    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    f = build_features(load_results())
    cfg = FitConfig(
        half_life_days=args.half_life,
        min_team_matches=args.min_team_matches,
        verbose=False,
    )
    alpha_grid = (
        tuple(float(x) for x in args.alpha_grid.split(",") if x.strip())
        if args.alpha_grid
        else None
    )

    ml_params = None
    if args.ml_params_json:
        import json as _json
        with open(args.ml_params_json) as fh:
            doc = _json.load(fh)
        ml_params = doc.get("params", doc)
        print(f"Using ml_lambda overrides from {args.ml_params_json}: {ml_params}")

    out = walk_forward(
        f,
        cutoffs=cutoffs,
        horizon_days=args.horizon_days,
        config=cfg,
        models=models,
        alpha_dc=args.alpha_dc,
        alpha_grid=alpha_grid,
        ml_num_boost_round=args.ml_rounds,
        ml_lgb_params_override=ml_params,
        calibrate=args.calibrate,
        per_stage_calibrate=args.per_stage_calibrate,
    )
    if out.empty:
        print("(no rows — no test data found in horizon)")
        return 1

    if args.full_table:
        print("=== full table (fold × model × slice) ===")
        print(tabulate(out, headers="keys", tablefmt="github", floatfmt=".4f"))
        print()

    print("=== summary: slice='all' (promedio sobre folds) ===")
    print(tabulate(summarize(out, slice_name="all"), headers="keys",
                   tablefmt="github", floatfmt=".4f"))
    print()

    print("=== summary por stage_slice ===")
    for slice_name in ("group", "knockout", "qualifier", "friendly"):
        sub = summarize(out, slice_name=slice_name)
        if sub.empty:
            continue
        print(f"-- stage_slice = {slice_name} --")
        print(tabulate(sub, headers="keys", tablefmt="github", floatfmt=".4f"))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
