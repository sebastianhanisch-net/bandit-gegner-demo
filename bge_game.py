"""Ein Verfahren gegen eine feste Tabelle. Gemessen wird der Regret im Rückblick (Lattimore und Szepesvári, Gl. 11.1): Ertrag der besten festen Station minus Ertrag des Verfahrens,
und bei Zufallstabellen zusätzlich der Pseudo-Regret: Summe (theta* - theta der gezogenen Station)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Spiel:
    zeiten: np.ndarray          # (Z,) Prüfpunkte t (nach t Runden)
    regret: np.ndarray          # (Läufe, Z) Regret im Rückblick
    pseudo: np.ndarray | None   # (Läufe, Z) Pseudo-Regret oder None
    ertrag: np.ndarray          # (Läufe,) Ertrag nach T Runden
    zuege: np.ndarray           # (Läufe, K) Züge je Station nach T Runden


def spiele(alg, tabelle: np.ndarray, zeiten, theta=None) -> Spiel:
    """Spielt bis zum größten Prüfpunkt. `tabelle` hat die Form (Läufe oder 1, T, K), `alg` hat `runs` Läufe."""
    zeiten = np.asarray(sorted(set(int(z) for z in zeiten)), dtype=np.int64)
    T = int(zeiten[-1])
    runs, K = alg.runs, tabelle.shape[2]
    if T > tabelle.shape[1]:
        raise ValueError("Die Tabelle ist kürzer als der letzte Prüfpunkt.")
    if tabelle.shape[0] not in (1, runs):
        raise ValueError("Tabelle und Verfahren haben verschiedene Laufzahlen.")
    idx = np.arange(runs)
    zeile = idx if tabelle.shape[0] == runs else np.zeros(runs, dtype=np.int64)
    summen = np.zeros((tabelle.shape[0], K), dtype=np.int64)
    ertrag = np.zeros(runs)
    pseudo = np.zeros(runs)
    zuege = np.zeros((runs, K), dtype=np.int64)
    aus = np.zeros((runs, len(zeiten)))
    aus_p = None if theta is None else np.zeros((runs, len(zeiten)))
    gezaehlt = 0                                   # bis zu dieser Runde sind die Spaltensummen der Tabelle aufaddiert
    if theta is not None:
        theta = np.asarray(theta, dtype=float)
        luecke = theta.max() - theta
    k = 0
    for t in range(T):
        a = alg.choose(t)
        x = tabelle[zeile, t, a].astype(np.float64)
        alg.update(a, x)
        ertrag += x
        zuege[idx, a] += 1
        if theta is not None:
            pseudo += luecke[a]
        if t + 1 == zeiten[k]:
            summen += tabelle[:, gezaehlt:t + 1, :].sum(axis=1, dtype=np.int64)
            gezaehlt = t + 1
            aus[:, k] = summen.max(axis=1)[zeile] - ertrag
            if theta is not None:
                aus_p[:, k] = pseudo
            k += 1
    return Spiel(zeiten, aus, aus_p, ertrag, zuege)
