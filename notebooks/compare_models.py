"""Notebook-script: compara DC, ML→λ, Bayes y Ensemble para un partido.

Ejecutable como script:
    uv run python notebooks/compare_models.py --home Mexico --away "South Korea" --host-home 1

Genera 3 figuras PNG en data/predictions/figures/:
    - heatmap_grid.png       : 4 heatmaps de la matriz de marcadores
    - top_scorelines.png     : top-10 marcadores por modelo
    - lambda_credibility.png : intervalos de credibilidad Bayes

Diseñado para abrir también en Jupyter (cells están delimitadas con `# %%`).
"""

from __future__ import annotations

# %%
import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from worldcup_ml.models.bayes import BayesConfig, predict_match_bayes
from worldcup_ml.paths import predictions_dir
from worldcup_ml.serve.compare import (
    ModelPrediction,
    build_comparison_context,
    compare_match,
    comparison_summary,
)

sns.set_style("whitegrid")

# Paleta neutra (no específica de un equipo). El usuario puede pasar la suya.
C_HOME = "#1f6f4a"
C_DRAW = "#9aa0a6"
C_AWAY = "#a83232"


# %% [markdown]
# # Comparación de modelos
#
# Cuatro estimadores de λ/μ, todos cruzados con la corrección Dixon-Coles para
# construir la matriz de marcadores. Sin leakage temporal — los 3 modelos se
# entrenan sobre el mismo feature store point-in-time.

# %%
def plot_heatmap_grid(preds: list[ModelPrediction], home: str, away: str,
                       abbr_home: str, abbr_away: str, out: Path, max_grid: int = 7) -> None:
    n = len(preds)
    rows = 2 if n > 2 else 1
    cols = (n + rows - 1) // rows
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5.8 * rows))
    axes = np.atleast_1d(axes).flatten()

    for ax, p in zip(axes, preds, strict=False):
        mat = p.matrix[: max_grid + 1, : max_grid + 1]
        sns.heatmap(
            mat * 100, annot=True, fmt=".1f", cmap="YlOrRd",
            xticklabels=[f"{abbr_away} {j}" for j in range(max_grid + 1)],
            yticklabels=[f"{abbr_home} {i}" for i in range(max_grid + 1)],
            cbar_kws={"label": "Prob (%)"}, ax=ax,
        )
        title = p.name
        if p.lam_home_ci:
            title += (
                f"\nλ={p.lam_home:.2f} [{p.lam_home_ci[0]:.2f}, {p.lam_home_ci[1]:.2f}]"
                f"  μ={p.mu_away:.2f}"
            )
        else:
            title += f"\nλ={p.lam_home:.2f}  μ={p.mu_away:.2f}"
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(f"Goles {away}")
        ax.set_ylabel(f"Goles {home}")

    for ax in axes[len(preds):]:
        ax.axis("off")
    fig.suptitle(f"Probabilidad por marcador — {home} vs {away}",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


# %%
def plot_top_scorelines(preds: list[ModelPrediction], abbr_home: str, abbr_away: str,
                        out: Path, top_k: int = 10) -> None:
    n = len(preds)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 4.5 * rows))
    axes = np.atleast_1d(axes).flatten()

    for ax, p in zip(axes, preds, strict=False):
        mat = p.matrix
        flat = mat.flatten()
        idx = np.argsort(flat)[::-1][:top_k]
        ng = mat.shape[0]
        labels, vals, colors = [], [], []
        for i in idx:
            h, a = int(i // ng), int(i % ng)
            label = f"{abbr_home} {h}-{a} {abbr_away}"
            color = C_HOME if h > a else (C_AWAY if h < a else C_DRAW)
            labels.append(label)
            vals.append(flat[i] * 100)
            colors.append(color)

        order = np.argsort(vals)
        ax.barh([labels[i] for i in order], [vals[i] for i in order],
                color=[colors[i] for i in order])
        for j, k in enumerate(order):
            ax.text(vals[k] + 0.15, j, f"{vals[k]:.1f}%", va="center", fontsize=9)
        ax.set_title(p.name, fontweight="bold")
        ax.set_xlabel("Probabilidad (%)")
        ax.grid(axis="x", alpha=0.35)

    legend = [
        mpatches.Patch(color=C_HOME, label=f"{abbr_home} gana"),
        mpatches.Patch(color=C_DRAW, label="Empate"),
        mpatches.Patch(color=C_AWAY, label=f"{abbr_away} gana"),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.02))

    for ax in axes[len(preds):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


# %%
def plot_lambda_credibility(ctx, home: str, away: str, neutral: bool, rho: float,
                            abbr_home: str, abbr_away: str, out: Path) -> None:
    """Distribución posterior Bayes para λ y μ con intervalos de credibilidad."""
    res = predict_match_bayes(ctx.bayes_post, home, away, neutral=neutral, rho=rho)
    lam_s = res["lam_samples"]
    mu_s = res["mu_samples"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, samples, label, color, mean, ci_lo, ci_hi in [
        (axes[0], lam_s, f"λ ({home})", C_HOME,
         res["lam_mean"], res["lam_q05"], res["lam_q95"]),
        (axes[1], mu_s, f"μ ({away})", C_AWAY,
         res["mu_mean"], res["mu_q05"], res["mu_q95"]),
    ]:
        sns.histplot(samples, ax=ax, color=color, bins=40, kde=True, alpha=0.55)
        ax.axvline(mean, color="black", lw=1.5, label=f"media={mean:.2f}")
        ax.axvline(ci_lo, color="black", lw=1, ls="--",
                    label=f"90% CI [{ci_lo:.2f}, {ci_hi:.2f}]")
        ax.axvline(ci_hi, color="black", lw=1, ls="--")
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("goles esperados")
        ax.set_ylabel("draws posteriores")
        ax.legend()

    fig.suptitle(f"Distribución posterior Bayes — {home} vs {away}",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


# %%
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--home", required=True)
    p.add_argument("--away", required=True)
    p.add_argument("--abbr-home", default=None)
    p.add_argument("--abbr-away", default=None)
    p.add_argument("--neutral", type=int, default=1)
    p.add_argument("--host-home", type=int, default=0)
    p.add_argument("--host-away", type=int, default=0)
    p.add_argument("--stage", default="group")
    p.add_argument("--competition", default="FIFA World Cup")
    p.add_argument("--bayes-draws", type=int, default=600)
    p.add_argument("--bayes-tune", type=int, default=600)
    p.add_argument("--ensemble-alpha", type=float, default=0.6)
    p.add_argument("--wc2026-adjust", action="store_true",
                   help="Aplica capa post-hoc (squad + altitud + viaje + descanso) "
                        "sobre los λ de cada modelo. Solo válido para fixtures WC2026.")
    p.add_argument("--wc2026-venue", default=None,
                   help="venue_id (ver data/reference/wc2026/wc2026_venues.csv). "
                        "Si no se pasa, se busca el fixture por fecha+equipos.")
    p.add_argument("--wc2026-match-date", default=None,
                   help="ISO date YYYY-MM-DD del fixture WC2026.")
    args = p.parse_args(argv)

    abbr_h = args.abbr_home or args.home[:3].upper()
    abbr_a = args.abbr_away or args.away[:3].upper()

    print(f"\n=== Comparando {args.home} vs {args.away} ===\n")
    ctx = build_comparison_context(
        bayes_cfg=BayesConfig(draws=args.bayes_draws, tune=args.bayes_tune, chains=2),
    )
    wc_md = pd.Timestamp(args.wc2026_match_date) if args.wc2026_match_date else None
    preds = compare_match(
        ctx, home=args.home, away=args.away,
        competition=args.competition, stage=args.stage,
        neutral=bool(args.neutral),
        is_host_home=bool(args.host_home), is_host_away=bool(args.host_away),
        ensemble_alpha=args.ensemble_alpha,
        wc2026_adjust=args.wc2026_adjust,
        wc2026_match_date=wc_md,
        wc2026_venue_id=args.wc2026_venue,
    )

    summary = comparison_summary(preds, abbr_h, abbr_a)
    print(summary.to_string(index=False))

    fig_dir = predictions_dir() / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    safe_h = args.home.replace(" ", "_")
    safe_a = args.away.replace(" ", "_")
    base = f"{safe_h}_vs_{safe_a}"

    heatmap_p = fig_dir / f"{base}_heatmap_grid.png"
    top_p = fig_dir / f"{base}_top_scorelines.png"
    ci_p = fig_dir / f"{base}_lambda_credibility.png"

    plot_heatmap_grid(preds, args.home, args.away, abbr_h, abbr_a, heatmap_p)
    plot_top_scorelines(preds, abbr_h, abbr_a, top_p)
    plot_lambda_credibility(ctx, args.home, args.away,
                             neutral=bool(args.neutral), rho=ctx.dc_params.rho,
                             abbr_home=abbr_h, abbr_away=abbr_a, out=ci_p)

    print(f"\nfiguras escritas en {fig_dir}:")
    print(f"  {heatmap_p.name}")
    print(f"  {top_p.name}")
    print(f"  {ci_p.name}")
    return 0


# %%
if __name__ == "__main__":
    raise SystemExit(main())
