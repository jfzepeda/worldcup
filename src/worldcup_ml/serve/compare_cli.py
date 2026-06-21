"""CLI: `make compare HOME=Mexico AWAY="South Korea" [NEUTRAL=0] [HOST_HOME=1]`."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from tabulate import tabulate

from ..logging_utils import get_logger
from ..models.bayes import BayesConfig
from .compare import build_comparison_context, compare_match, comparison_summary

log = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compara DC, ML→λ y Bayes sobre un partido.")
    p.add_argument("--home", required=True)
    p.add_argument("--away", required=True)
    p.add_argument("--abbr-home", default=None)
    p.add_argument("--abbr-away", default=None)
    p.add_argument("--competition", default="FIFA World Cup")
    p.add_argument("--stage", default="group")
    p.add_argument("--neutral", type=int, default=1, help="1=campo neutral, 0=local")
    p.add_argument("--host-home", type=int, default=0)
    p.add_argument("--host-away", type=int, default=0)
    p.add_argument("--bayes-draws", type=int, default=600)
    p.add_argument("--bayes-tune", type=int, default=600)
    p.add_argument("--ensemble-alpha", type=float, default=0.5,
                   help="peso DC en ensemble log-mean (0.5 ganador en WF)")
    p.add_argument("--top-k", type=int, default=15)
    p.add_argument("--no-calibrate", action="store_true",
                   help="omite temperature scaling persistido en data/models/calibration.json")
    p.add_argument("--wc2026-adjust", action="store_true",
                   help="Aplica capa post-hoc (squad + altitud + viaje + descanso).")
    p.add_argument("--wc2026-venue", default=None,
                   help="venue_id de wc2026_venues.csv (override del lookup por fecha).")
    p.add_argument("--wc2026-match-date", default=None,
                   help="ISO YYYY-MM-DD; usa wc2026_fixtures_context.csv si está presente.")
    args = p.parse_args(argv)

    abbr_h = args.abbr_home or args.home[:3].upper()
    abbr_a = args.abbr_away or args.away[:3].upper()

    print(f"\n=== {args.home} vs {args.away}  (neutral={bool(args.neutral)}) ===\n")

    ctx = build_comparison_context(
        bayes_cfg=BayesConfig(draws=args.bayes_draws, tune=args.bayes_tune, chains=2),
    )
    wc_md = pd.Timestamp(args.wc2026_match_date) if args.wc2026_match_date else None
    preds = compare_match(
        ctx,
        home=args.home, away=args.away,
        competition=args.competition, stage=args.stage,
        neutral=bool(args.neutral),
        is_host_home=bool(args.host_home), is_host_away=bool(args.host_away),
        ensemble_alpha=args.ensemble_alpha,
        wc2026_adjust=args.wc2026_adjust,
        wc2026_match_date=wc_md,
        wc2026_venue_id=args.wc2026_venue,
        calibrate=not args.no_calibrate,
    )

    df = comparison_summary(preds, abbr_h, abbr_a)
    print(tabulate(df, headers="keys", tablefmt="github", showindex=False))

    for pred in preds:
        print(f"\n--- {pred.name}: top {args.top_k} marcadores ---")
        mat = pred.matrix
        flat = mat.flatten()
        idx = np.argsort(flat)[::-1][:args.top_k]
        n = mat.shape[0]
        for k, i in enumerate(idx, 1):
            h, a = int(i // n), int(i % n)
            marker = "·"
            if h > a:
                marker = f"{abbr_h:3s}"
            elif h < a:
                marker = f"{abbr_a:3s}"
            else:
                marker = "DRA"
            print(f"  {k:2d}. {marker} {h}-{a:<2d}  {flat[i]*100:5.2f}%")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
