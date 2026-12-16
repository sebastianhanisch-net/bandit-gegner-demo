"""Die Zellen der vorgerechneten Tabelle und ihre Rechnung. Eine Zelle ist ein Gegner mit festen Größen; gerechnet wird je Verfahren für jede Horizontlänge in `zeiten`.

Die anytime-Verfahren (UCB1, Thompson) laufen einmal bis zum größten Horizont und werden an den Zwischenpunkten gemessen; EXP3 bekommt für jeden Horizont seine eigene Lernrate (bekannter Horizont) und läuft deshalb
je Horizont einmal. Weil die Tabellen und Zufallsströme von vorn gleich sind, ergeben kürzere Zeitlisten dieselben Zahlen (die Suite rechnet damit Stichproben nach)."""

import math

import numpy as np

import bge_algorithms as A
import bge_constants as C
import bge_game as G
import bge_tables as Tb


def mittel_se(x):
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0
    return [round(m, 3), round(se, 3)]


def baue_tabelle(spec: dict, T: int, seed: int) -> np.ndarray:
    g = spec["gegner"]
    if g == "zufall":
        return Tb.zufallstabelle(seed, spec["laeufe"], T, spec["K"], spec["delta"])
    if g == "mischung":
        return Tb.mischung(seed, spec["laeufe"], T, spec["K"], spec["delta"], spec["q"])
    if g == "bloecke":
        return Tb.blocktabelle(T, spec["laenge"], spec["phase"])
    if g == "einer":
        return Tb.eine_aus_k(T, spec["K"], spec["versatz"])
    if g == "ausser":
        return Tb.alle_ausser_einer(T, spec["K"], spec["versatz"])
    if g == "falle":
        return Tb.falle(T, spec["K"])
    raise ValueError(g)


def _anytime(name: str, spec: dict, tabelle, zeiten, seed: int, theta):
    K = tabelle.shape[2]
    runs = spec["laeufe"]
    if name in ("ucb1_min", "ucb1_max"):
        runs = tabelle.shape[0]                       # deterministisch: je verschiedene Tabelle ein Lauf
        alg = A.UCB1(runs, K, name.split("_")[1])
    elif name == "ucb1_zufall":
        alg = A.UCB1(runs, K, "zufall", seed)
    elif name == "ts":
        alg = A.Thompson(runs, K, seed)
    else:
        raise ValueError(name)
    return G.spiele(alg, tabelle, zeiten, theta)


def rechne_zelle(spec: dict, zeiten, seed: int = C.TABELLE_SEED) -> dict:
    """spec: gegner, laeufe, algorithmen (Liste) und die Größen des Gegners. Rückgabe: {"T": [...], name: {"r": [[Mittel, SE], ...], "p": [...] oder None}}."""
    zeiten = sorted(int(z) for z in zeiten)
    tabelle = baue_tabelle(spec, max(zeiten), seed)
    theta = Tb.theta_vektor(spec["K"], spec["delta"]) if spec["gegner"] == "zufall" else None
    aus = {"T": zeiten}
    for name in spec["algorithmen"]:
        if name == "exp3":
            r, p = [], []
            for T in zeiten:
                eta = A.exp3_eta(tabelle.shape[2], int(round(T * spec.get("horizont", 1.0))), spec.get("eta", 1.0))
                sp = G.spiele(A.EXP3(spec["laeufe"], tabelle.shape[2], eta, seed), tabelle, [T], theta)
                r.append(mittel_se(sp.regret[:, 0]))
                if theta is not None:
                    p.append(mittel_se(sp.pseudo[:, 0]))
        else:
            sp = _anytime(name, spec, tabelle, zeiten, seed, theta)
            r = [mittel_se(sp.regret[:, i]) for i in range(len(zeiten))]
            p = None if theta is None else [mittel_se(sp.pseudo[:, i]) for i in range(len(zeiten))]
        aus[name] = {"r": r, "p": p if theta is not None else None}
    return aus


def alle_zellen() -> dict:
    """{Gruppe: {Schlüssel: (spec, Zeiten)}}: alle Zellen der Tabelle."""
    basis = ["ucb1_min", "ts", "exp3"]
    alle = ["ucb1_min", "ucb1_max", "ucb1_zufall", "ts", "exp3"]
    n, m = C.TABELLE_LAEUFE, C.TABELLE_LAEUFE_MISCHUNG
    z = {g: {} for g in ("falle", "schwach", "mischung", "zufall", "hart", "eta", "zwei")}
    for K in C.FALLE_K:
        z["falle"][f"K{K}"] = ({"gegner": "falle", "K": K, "laeufe": n, "algorithmen": alle}, C.ZEITEN_LANG)
    for b in C.BLOCKLAENGEN:
        for ph in (0, 1):
            z["schwach"][f"bloecke_b{b}_p{ph}"] = ({"gegner": "bloecke", "K": 2, "laenge": b, "phase": ph, "laeufe": n, "algorithmen": alle}, C.ZEITEN_SCHWACH)
    for gegner in ("einer", "ausser"):
        for K in (3, 5):
            for v in (0, 1):
                z["schwach"][f"{gegner}_K{K}_v{v}"] = ({"gegner": gegner, "K": K, "versatz": v, "laeufe": n, "algorithmen": alle}, C.ZEITEN_SCHWACH)
    for d in C.MISCHUNG_DELTAS:
        for q in C.MISCHUNG_Q:
            z["mischung"][f"D{d}_q{q}"] = ({"gegner": "mischung", "K": C.MISCHUNG_K, "delta": d, "q": q, "laeufe": m, "algorithmen": basis}, C.ZEITEN_MISCHUNG)
    for K in C.ZUFALL_K:
        for d in C.DELTAS:
            z["zufall"][f"K{K}_D{d}"] = ({"gegner": "zufall", "K": K, "delta": d, "laeufe": n, "algorithmen": basis}, C.ZEITEN_LANG)
    for K in C.ZUFALL_K:
        for T in C.HART_T:
            z["hart"][f"K{K}_T{T}"] = ({"gegner": "zufall", "K": K, "delta": math.sqrt(K / T), "laeufe": n, "algorithmen": basis}, (T,))
    zufall = {"gegner": "zufall", "K": C.ETA_K, "delta": C.ETA_DELTA, "laeufe": n}
    for f in C.ETA_FAKTOREN:
        z["eta"][f"eta{f}"] = (dict(zufall, eta=f, algorithmen=["exp3"]), (C.ETA_T,))
    for h in C.ETA_HORIZONTE:
        z["eta"][f"horizont{h}"] = (dict(zufall, horizont=h, algorithmen=["exp3"]), (C.ETA_T,))
    z["zwei"]["ref"] = ({"gegner": "zufall", "K": C.ZWEI_K, "delta": C.ZWEI_DELTA, "laeufe": C.ZWEI_LAEUFE, "algorithmen": basis}, (C.ZWEI_T,))
    return z


def seed_zellen() -> dict:
    """Die Zellen der Seed-Probe: die Zufallsinstanzen wie in der Tabelle und die Mischung am Übergang (nur UCB1)."""
    mischung = {}
    for d, qs in C.PROBE_Q.items():
        for q in qs:
            spec, zeiten = alle_zellen()["mischung"][f"D{d}_q{q}"]
            mischung[f"D{d}_q{q}"] = (dict(spec, algorithmen=["ucb1_min"]), zeiten)
    return {"zufall": alle_zellen()["zufall"], "mischung": mischung}
