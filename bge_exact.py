"""Größen, die man ohne Simulation rechnen kann: EXP3 per Pfadaufzählung, die Schranke aus Satz 11.2, der Regret in der Falle und die eigene Überlegung zur Mischung."""

import math

import numpy as np


def exp3_erwarteter_ertrag(tabelle, eta: float) -> float:
    """Erwarteter Ertrag von EXP3 auf einer Tabelle (T, K) durch Aufzählung aller K^T Pfade (nur für kleines T)."""
    tab = np.asarray(tabelle, dtype=float)
    T, K = tab.shape

    def rek(t, L):
        if t == T:
            return 0.0
        w = np.exp(-eta * (L - L.min()))
        P = w / w.sum()
        e = 0.0
        for a in range(K):
            if P[a] <= 0.0:
                continue
            L2 = L.copy()
            L2[a] += (1.0 - tab[t, a]) / P[a]
            e += P[a] * (tab[t, a] + rek(t + 1, L2))
        return e

    return float(rek(0, np.zeros(K)))


def schranke(T: int, K: int) -> float:
    """Satz 11.2 (Lattimore und Szepesvári): erwarteter Regret von EXP3 höchstens sqrt(2 T K ln K), mit eta = sqrt(2 ln K / (T K)) und bekanntem T."""
    return math.sqrt(2.0 * T * K * math.log(K))


def falle_regret(T: int, K: int) -> int:
    """Regret von UCB1 (kleinster Index) in der berechneten Falle: T - floor(T / K). Er bekommt nichts, jede Station zahlt in allen Runden außer jeder K-ten."""
    return T - T // K


def mischung_regret_je_runde(q: float, delta: float) -> float:
    """Eigene Überlegung (kein Satz aus der Literatur): spielt UCB1 fast nur Station 1, bleibt je Runde etwa q - (1 - q) * D liegen.
    Sie setzt voraus, dass UCB1 überwiegend die im Mittel beste Station spielt, und ist für q nahe 1 falsch."""
    return q - (1.0 - q) * delta


def schwelle(delta: float) -> float:
    """Ab diesem Anteil q ist q - (1 - q) * D positiv."""
    return delta / (1.0 + delta)
