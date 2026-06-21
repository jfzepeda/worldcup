"""Wrappers Plotly. Plotly se renderiza nativo en Streamlit y es interactivo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_elo_history(df: pd.DataFrame, team: str, asof: pd.Timestamp | None = None) -> go.Figure:
    fig = px.line(df, x="match_date", y="elo",
                  title=f"ELO histórico — {team}",
                  labels={"match_date": "Fecha", "elo": "ELO"})
    fig.update_traces(line={"width": 1.4})
    fig.add_hline(y=1500, line_dash="dot", line_color="gray",
                  annotation_text="baseline 1500", annotation_position="bottom right")
    if asof is not None:
        fig.add_vline(x=asof, line_dash="dash", line_color="orange")
    fig.update_layout(height=380, margin={"l": 20, "r": 20, "t": 60, "b": 20})
    return fig


def plot_score_matrix(matrix: np.ndarray, home: str, away: str, title: str | None = None
                      ) -> go.Figure:
    m = np.asarray(matrix)
    fig = px.imshow(
        m, origin="lower",
        labels={"x": f"Goles {away}", "y": f"Goles {home}", "color": "P"},
        x=list(range(m.shape[1])), y=list(range(m.shape[0])),
        color_continuous_scale="Viridis", aspect="equal",
        title=title or f"P(marcador) — {home} vs {away}",
    )
    fig.update_layout(height=420, margin={"l": 20, "r": 20, "t": 60, "b": 20})
    return fig


def plot_top_scorelines(top: list[tuple[int, int, float]], home: str, away: str,
                        title: str | None = None) -> go.Figure:
    labels = [f"{h}-{a}" for h, a, _ in top]
    probs = [p for _, _, p in top]
    fig = go.Figure(go.Bar(
        x=probs[::-1], y=labels[::-1], orientation="h",
        marker={"color": probs[::-1], "colorscale": "Viridis"},
        text=[f"{p:.1%}" for p in probs[::-1]], textposition="outside",
    ))
    fig.update_layout(
        title=title or f"Top marcadores — {home} vs {away}",
        xaxis={"title": "Probabilidad", "tickformat": ".0%"},
        yaxis={"title": ""},
        height=420, margin={"l": 60, "r": 20, "t": 60, "b": 20},
    )
    return fig


def plot_bayes_ci(lam_ci: tuple[float, float], lam_mean: float,
                  mu_ci: tuple[float, float], mu_mean: float,
                  home: str, away: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[lam_mean, mu_mean], y=[f"λ ({home})", f"μ ({away})"],
        mode="markers", marker={"size": 14, "color": ["#1f77b4", "#d62728"]},
        error_x={"type": "data",
                 "symmetric": False,
                 "array": [lam_ci[1] - lam_mean, mu_ci[1] - mu_mean],
                 "arrayminus": [lam_mean - lam_ci[0], mu_mean - mu_ci[0]]},
        name="posterior (90% CI)",
    ))
    fig.update_layout(
        title="Bayes — intervalos de credibilidad 90% sobre goles esperados",
        xaxis_title="Goles esperados", yaxis_title="",
        height=260, margin={"l": 60, "r": 20, "t": 60, "b": 20},
    )
    return fig


def plot_wc2026_components(components: dict[str, float],
                            log_delta_home: float, log_delta_away: float,
                            home: str, away: str) -> go.Figure:
    """Bar chart firmado de los componentes del ajuste WC2026 en log-λ."""
    if not components:
        fig = go.Figure()
        fig.update_layout(title="Sin componentes aplicados",
                          height=260, margin={"l": 20, "r": 20, "t": 60, "b": 20})
        return fig
    labels = list(components.keys())
    values = [components[k] for k in labels]
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in values]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker={"color": colors},
        text=[f"{v:+.3f}" for v in values], textposition="outside",
    ))
    fig.add_vline(x=0.0, line_color="gray", line_width=1)
    fig.update_layout(
        title=(f"Componentes WC2026 en log-λ  ·  "
               f"Δlog(λ_{home})={log_delta_home:+.3f}  ·  "
               f"Δlog(μ_{away})={log_delta_away:+.3f}"),
        xaxis_title="contribución (log-λ)", yaxis_title="",
        height=320, margin={"l": 100, "r": 20, "t": 70, "b": 20},
    )
    return fig


def plot_goals_hist(df: pd.DataFrame, team: str) -> go.Figure:
    long = df.melt(var_name="Tipo", value_name="Goles")
    fig = px.histogram(long, x="Goles", color="Tipo", barmode="group",
                       title=f"Distribución de goles — {team}",
                       color_discrete_map={"Goles a favor": "#2ca02c",
                                            "Goles en contra": "#d62728"})
    fig.update_layout(height=360, margin={"l": 20, "r": 20, "t": 60, "b": 20},
                      bargap=0.05)
    return fig
