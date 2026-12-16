"""Lesen der vorgerechneten Tabelle (bge_tabellen.json) und die Größen, die die App und die README daraus ableiten."""

import json
from functools import lru_cache
from pathlib import Path

import bge_constants as C
import bge_evaluation as ev
import bge_exact as E
import bge_zellen as Z


@lru_cache(maxsize=1)
def lade() -> dict:
    return json.loads((Path(__file__).resolve().parent / C.TABELLE_DATEI).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def lade_seeds() -> dict:
    return json.loads((Path(__file__).resolve().parent / C.SEEDS_DATEI).read_text(encoding="utf-8"))


def alle_seeds() -> tuple:
    return (C.TABELLE_SEED,) + C.PROBE_SEEDS


def seed_zelle(gruppe: str, schluessel: str, seed: int) -> dict:
    """Die Zelle zu einem Zufalls-Seed: die Tabelle selbst bzw. die Seed-Probe."""
    return zelle(gruppe, schluessel) if seed == C.TABELLE_SEED else lade_seeds()[str(seed)][gruppe][schluessel]


def zelle(gruppe: str, schluessel: str) -> dict:
    return lade()[gruppe][schluessel]


def wert(z: dict, name: str, T: int, mass: str = "r"):
    """(Mittel, Standardfehler) eines Verfahrens beim Horizont T; mass "r" = Rückblick, "p" = Pseudo-Regret."""
    i = z["T"].index(T)
    return tuple(z[name][mass][i])


def mischung_zeilen(delta: float) -> list[dict]:
    """Je q: Regret von UCB1 bei 10^3, 10^4, 10^5, Steigung der letzten Dekade, Regret je Runde und die Überlegung q - (1 - q) D."""
    zeilen = []
    for q in C.MISCHUNG_Q:
        z = zelle("mischung", f"D{delta}_q{q}")
        r = {T: wert(z, "ucb1_min", T)[0] for T in C.ZEITEN_MISCHUNG}
        art, s = ev.steigung(r[10000], r[100000])
        zeilen.append({
            "q": q, "r": r, "art": art, "s": s, "je_runde": r[100000] / 100000, "se_je_runde": wert(z, "ucb1_min", 100000)[1] / 100000,
            "formel": E.mischung_regret_je_runde(q, delta), "ts_je_runde": wert(z, "ts", 100000)[0] / 100000, "exp3_je_runde": wert(z, "exp3", 100000)[0] / 100000,
        })
    return zeilen


def erster_linearer_anteil(delta: float):
    """Kleinstes q des Gitters, ab dem UCB1 in diesem und jedem größeren q linear ist (None, wenn keines)."""
    zeilen = mischung_zeilen(delta)
    erstes = None
    for z in reversed(zeilen):
        if z["art"] != "linear":
            break
        erstes = z["q"]
    return erstes


def preis_zeilen(mass: str = "p", seed: int = C.TABELLE_SEED) -> list[dict]:
    """Je Instanz (K, D) und Horizont: die Verhältnisse EXP3/UCB1, EXP3/Thompson und der Anteil an der Schranke."""
    zeilen = []
    for K in C.ZUFALL_K:
        for d in C.DELTAS:
            z = seed_zelle("zufall", f"K{K}_D{d}", seed)
            for T in C.ZEITEN_LANG:
                u, t, x = wert(z, "ucb1_min", T, mass)[0], wert(z, "ts", T, mass)[0], wert(z, "exp3", T, mass)[0]
                zeilen.append({"K": K, "delta": d, "T": T, "ucb1": u, "ts": t, "exp3": x, "zu_ucb1": x / u, "zu_ts": x / t, "zu_schranke": x / E.schranke(T, K)})
    return zeilen


def preis_zaehlung(T: int, faktor: float = 2.0, seed: int = C.TABELLE_SEED) -> dict:
    """In wie vielen der neun Instanzen verschenkt EXP3 beim Horizont T mindestens das faktor-fache (Pseudo-Regret)?"""
    zeilen = [z for z in preis_zeilen(seed=seed) if z["T"] == T]
    return {"gegen_ucb1": sum(z["zu_ucb1"] >= faktor for z in zeilen), "gegen_ts": sum(z["zu_ts"] >= faktor for z in zeilen), "von": len(zeilen)}


def spanne(T: int, spalte: str, seed: int = C.TABELLE_SEED) -> tuple:
    werte = [z[spalte] for z in preis_zeilen(seed=seed) if z["T"] == T]
    return min(werte), max(werte)


def probe_zaehlung(T: int, gegen: str, faktor: float = 2.0) -> tuple:
    """(kleinste, größte) Zahl der Instanzen mit mindestens dem faktor-fachen, über alle Zufalls-Seeds; gegen = "ucb1" oder "ts"."""
    werte = [preis_zaehlung(T, faktor, seed)[f"gegen_{gegen}"] for seed in alle_seeds()]
    return min(werte), max(werte)


def probe_spanne(T: int, spalte: str) -> tuple:
    """(kleinster, größter) Wert einer Spalte über alle Instanzen und Zufalls-Seeds."""
    werte = [spanne(T, spalte, seed) for seed in alle_seeds()]
    return min(w[0] for w in werte), max(w[1] for w in werte)


def preis_probe() -> dict:
    return {
        "seeds": alle_seeds(), "von": len(C.ZUFALL_K) * len(C.DELTAS), "ts_10k": probe_zaehlung(10000, "ts"), "ts_100k": probe_zaehlung(100000, "ts"),
        "ucb_100k": probe_zaehlung(100000, "ucb1"), "spanne_ts": probe_spanne(100000, "zu_ts"), "spanne_ucb": probe_spanne(100000, "zu_ucb1"),
    }


def probe_mischung(delta: float, q: float) -> list[float]:
    """Steigung von UCB1 (10^4 nach 10^5) je Zufalls-Seed."""
    aus = []
    for seed in alle_seeds():
        z = seed_zelle("mischung", f"D{delta}_q{q}", seed)
        aus.append(ev.steigung(wert(z, "ucb1_min", 10000)[0], wert(z, "ucb1_min", 100000)[0])[1])
    return aus


def hart_zeilen() -> list[dict]:
    zeilen = []
    for K in C.ZUFALL_K:
        for T in C.HART_T:
            z = zelle("hart", f"K{K}_T{T}")
            u, t, x = wert(z, "ucb1_min", T, "p")[0], wert(z, "ts", T, "p")[0], wert(z, "exp3", T, "p")[0]
            zeilen.append({"K": K, "T": T, "delta": (K / T) ** 0.5, "ucb1": u, "ts": t, "exp3": x, "zu_ucb1": x / u, "zu_ts": x / t, "zu_schranke": x / E.schranke(T, K)})
    return zeilen


def exp3_zellen() -> list[dict]:
    """Alle Zellen mit EXP3 in Standardeinstellung (Lernrate aus Satz 11.2 für den jeweiligen Horizont), mit der Schranke."""
    aus = []
    zellen = Z.alle_zellen()
    for gruppe in ("falle", "schwach", "mischung", "zufall", "hart"):
        for schluessel, (spec, zeiten) in zellen[gruppe].items():
            z = zelle(gruppe, schluessel)
            K = spec.get("K", 2)
            for T in zeiten:
                m, se = wert(z, "exp3", T)
                aus.append({"gruppe": gruppe, "schluessel": schluessel, "K": K, "T": T, "mittel": m, "se": se, "schranke": E.schranke(T, K)})
    return aus


def exp3_schranke_zusammenfassung() -> dict:
    zellen = exp3_zellen()
    groesste = max(zellen, key=lambda z: z["mittel"] / z["schranke"])
    return {
        "zellen": len(zellen),
        "ueber": sum(z["mittel"] - 2 * z["se"] > z["schranke"] for z in zellen),
        "groesstes_verhaeltnis": groesste["mittel"] / groesste["schranke"],
        "groesste": groesste,
    }


def eta_zeilen() -> list[dict]:
    z = lade()["eta"]
    zeilen = []
    for f in C.ETA_FAKTOREN:
        m, se = wert(z[f"eta{f}"], "exp3", C.ETA_T, "p")
        zeilen.append({"faktor": f, "horizont": 1.0, "regret": m, "se": se})
    for h in C.ETA_HORIZONTE:
        m, se = wert(z[f"horizont{h}"], "exp3", C.ETA_T, "p")
        zeilen.append({"faktor": 1.0, "horizont": h, "regret": m, "se": se})
    return zeilen


def gleichverteilung_regret() -> float:
    """Pseudo-Regret, wenn man die Station jede Runde gleichverteilt wählt (Instanz der Lernraten-Zellen)."""
    return C.ETA_T * C.ETA_DELTA * (C.ETA_K - 1) / C.ETA_K


def zwei_masse() -> dict:
    z = zelle("zwei", "ref")
    aus = {}
    for name in ("ucb1_min", "ts", "exp3"):
        r, p = wert(z, name, C.ZWEI_T)[0], wert(z, name, C.ZWEI_T, "p")[0]
        aus[name] = {"rueckblick": r, "pseudo": p, "differenz": r - p}
    return aus


SCHWACH_NAMEN = {"bloecke": "Blöcke", "einer": "Reihum zahlt eine Station", "ausser": "Reihum zahlt eine Station nicht"}


def schwach_zeilen(T: int = 10000) -> list[dict]:
    """Die abwechselnden Folgen: je Tabelle der Regret je Verfahren beim Horizont T."""
    zellen = Z.alle_zellen()["schwach"]
    zeilen = []
    for schluessel, (spec, _) in zellen.items():
        z = zelle("schwach", schluessel)
        g = spec["gegner"]
        if g == "bloecke":
            name = f"Blöcke der Länge {spec['laenge']}, Phase {spec['phase']}"
        else:
            name = f"{SCHWACH_NAMEN[g]}, Versatz {spec['versatz']}"
        zeile = {"schluessel": schluessel, "name": name, "K": spec["K"], "T": T}
        for n in ("ucb1_min", "ucb1_max", "ucb1_zufall", "ts", "exp3"):
            zeile[n] = wert(z, n, T)[0]
        zeilen.append(zeile)
    return zeilen


def falle_zeilen() -> list[dict]:
    """Die berechnete Falle: je K, Horizont und Verfahren Regret, dazu die Steigung der letzten Dekade."""
    zeilen = []
    for K in C.FALLE_K:
        z = zelle("falle", f"K{K}")
        for n in ("ucb1_min", "ucb1_max", "ucb1_zufall", "ts", "exp3"):
            r = {T: wert(z, n, T)[0] for T in C.ZEITEN_LANG}
            art, s = ev.steigung(r[10000], r[100000])
            zeilen.append({"K": K, "name": n, "r": r, "art": art, "s": s})
    return zeilen
