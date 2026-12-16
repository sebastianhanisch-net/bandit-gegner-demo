"""Plotly-Abbildungen. Alle Achsen sind fest (fixedrange), damit Touch-Scrollen auf der Seite nicht am Diagramm hängt."""

import plotly.graph_objects as go

import bge_constants as C
import bge_exact as E


def _fest(fig: go.Figure, height: int = 360, **layout) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", yanchor="top", y=-0.2, x=0), **layout)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _rgba(hexfarbe: str, alpha: float) -> str:
    h = hexfarbe.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def build_kurven(erg: dict, falle: bool) -> go.Figure:
    """Regret im Rückblick über die Runden, Mittel mit Band ± 2 Standardfehler. Referenz: t - floor(t/K) nur in der Falle; die Schranke von Satz 11.2 bei T als Waagrechte."""
    K, T = erg["K"], erg["T"]
    fig = go.Figure()
    for name in C.ALGORITHMEN:
        k = erg["kurven"][name]
        x = k.zeiten
        farbe = C.FARBEN[name]
        if k.laeufe > 1:
            fig.add_trace(go.Scatter(x=list(x) + list(x)[::-1], y=list(k.mittel + 2 * k.se) + list(k.mittel - 2 * k.se)[::-1], fill="toself", fillcolor=_rgba(farbe, 0.15),
                                     line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=k.mittel, mode="lines", name=C.ALG_NAMEN[name], line=dict(color=farbe, width=2.2)))
    if falle:
        x = erg["kurven"]["ucb1"].zeiten
        fig.add_trace(go.Scatter(x=x, y=x - x // K, mode="lines", name="t − ⌊t/K⌋ (Falle für kleinsten Index)", line=dict(color=C.FARBEN["falle"], dash="dot", width=1.5)))
    fig.add_trace(go.Scatter(x=[1, T], y=[erg["schranke"]] * 2, mode="lines", name="Schranke √(2TK ln K) bei T (EXP3)", line=dict(color=C.FARBEN["schranke"], dash="dash", width=1.3)))
    fig.update_xaxes(title_text="Runde")
    fig.update_yaxes(title_text="Regret im Rückblick")
    return _fest(fig, height=420)


def build_schwelle(zeilen: list, delta: float) -> go.Figure:
    """Regret je Runde von UCB1 bei T = 10^5 gegen den Anteil q gezielter Runden, mit der eigenen Überlegung q - (1 - q) D und der Schwelle."""
    q = [z["q"] for z in zeilen]
    fig = go.Figure()
    for schl, name in (("je_runde", "UCB1"), ("ts_je_runde", "Thompson"), ("exp3_je_runde", "EXP3")):
        alg = "ucb1" if schl == "je_runde" else "ts" if schl.startswith("ts") else "exp3"
        fig.add_trace(go.Scatter(x=q, y=[z[schl] for z in zeilen], mode="lines+markers", name=name, line=dict(color=C.FARBEN[alg], width=2)))
    q_fein = [i / 100 for i in range(0, 101)]
    fig.add_trace(go.Scatter(x=q_fein, y=[E.mischung_regret_je_runde(v, delta) for v in q_fein], mode="lines", name="Überlegung q − (1 − q)Δ", line=dict(color="#888888", dash="dash", width=1.3)))
    fig.add_vline(x=E.schwelle(delta), line=dict(color="#888888", dash="dot", width=1), annotation_text="Δ/(1+Δ)", annotation_position="top")
    fig.update_xaxes(title_text="Anteil q gezielter Runden", range=[-0.02, 1.02])
    fig.update_yaxes(title_text="Regret je Runde (T = 100.000)", range=[-0.15, 1.05])
    return _fest(fig, height=420)


def build_preis(zeilen: list, spalte: str, titel: str) -> go.Figure:
    """Verhältnis des Pseudo-Regrets von EXP3 zu dem eines Verfahrens über T (logarithmisch), neun Instanzen."""
    fig = go.Figure()
    farben = {2: "#1f77b4", 5: "#ff7f0e", 10: "#2ca02c"}
    striche = {0.05: "solid", 0.1: "dash", 0.2: "dot"}
    for K in C.ZUFALL_K:
        for d in C.DELTAS:
            teil = [z for z in zeilen if z["K"] == K and z["delta"] == d]
            fig.add_trace(go.Scatter(x=[z["T"] for z in teil], y=[z[spalte] for z in teil], mode="lines+markers", name=f"K = {K}, Δ = {str(d).replace('.', ',')}",
                                     line=dict(color=farben[K], dash=striche[d], width=1.8)))
    fig.add_hline(y=1, line=dict(color="#888888", width=1))
    fig.update_xaxes(title_text="Horizont T", type="log")
    fig.update_yaxes(title_text=titel, type="log")
    return _fest(fig, height=420)


def build_anteil_schranke(zeilen: list) -> go.Figure:
    fig = go.Figure()
    farben = {2: "#1f77b4", 5: "#ff7f0e", 10: "#2ca02c"}
    striche = {0.05: "solid", 0.1: "dash", 0.2: "dot"}
    for K in C.ZUFALL_K:
        for d in C.DELTAS:
            teil = [z for z in zeilen if z["K"] == K and z["delta"] == d]
            fig.add_trace(go.Scatter(x=[z["T"] for z in teil], y=[z["zu_schranke"] for z in teil], mode="lines+markers", name=f"K = {K}, Δ = {str(d).replace('.', ',')}",
                                     line=dict(color=farben[K], dash=striche[d], width=1.8)))
    fig.add_hline(y=1, line=dict(color="#888888", width=1, dash="dash"), annotation_text="Schranke", annotation_position="top left")
    fig.update_xaxes(title_text="Horizont T", type="log")
    fig.update_yaxes(title_text="EXP3 / Schranke", range=[0, 1.1])
    return _fest(fig, height=420)
