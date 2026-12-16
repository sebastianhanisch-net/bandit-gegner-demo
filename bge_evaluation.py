"""Die Live-Rechnung der App (Abschnitt „Eine Tabelle“) und die Urteilsregel für die Wachstumsart."""

import math
from dataclasses import dataclass

import numpy as np

import bge_algorithms as A
import bge_constants as C
import bge_exact as E
import bge_game as G
import bge_tables as Tb
import bge_zellen as Z


@dataclass(frozen=True)
class Settings:
    gegner: int = C.DEFAULT_GEGNER       # Index in C.GEGNER
    k: int = C.DEFAULT_K
    delta: float = C.DEFAULT_DELTA
    q: int = C.DEFAULT_Q                 # Prozent gezielter Runden
    laenge: int = C.DEFAULT_BLOCKLAENGE
    phase: bool = False                  # Phase der Blöcke bzw. Versatz bei „eine aus K“
    tie: int = C.DEFAULT_TIE             # Index in C.TIE_WERTE
    t: int = C.DEFAULT_T
    eta: float = C.DEFAULT_ETA
    horizont: float = C.DEFAULT_HORIZONT
    runs: int = C.DEFAULT_RUNS
    seed: int = C.DEFAULT_SEED

    @property
    def art(self) -> str:
        return C.GEGNER[self.gegner]

    @property
    def K(self) -> int:
        return 2 if self.art == "bloecke" else self.k

    @property
    def tie_regel(self) -> str:
        return C.TIE_WERTE[self.tie]

    @property
    def schranke_gilt(self) -> bool:
        """Satz 11.2 setzt die Lernrate aus dem richtigen Horizont voraus."""
        return self.eta == 1.0 and self.horizont == 1.0

    def spec(self) -> dict:
        d = {"gegner": self.art, "K": self.K, "laeufe": self.runs}
        if self.art in ("zufall", "mischung"):
            d["delta"] = self.delta
        if self.art == "mischung":
            d["q"] = self.q / 100.0
        if self.art == "bloecke":
            d["laenge"], d["phase"] = self.laenge, int(self.phase)
        if self.art == "einer":
            d["versatz"] = int(self.phase)
        return d


def steigung(r_frueh: float, r_spaet: float):
    """Urteil aus zwei Prüfpunkten T/10 und T: (Art, Steigung s von ln R gegen ln T). Arten: linear, sublinear, unklar, kein (R(T) <= 0), klein (R(T) < 5), ohne (R(T/10) < 5: keine Steigung)."""
    if r_spaet <= 0:
        return "kein", None
    if r_spaet < C.R_MIN:
        return "klein", None
    if r_frueh < C.R_MIN:
        return "ohne", None
    s = math.log10(r_spaet / r_frueh)
    if s >= C.S_LINEAR:
        return "linear", s
    if s <= C.S_SUBLINEAR:
        return "sublinear", s
    return "unklar", s


@dataclass(frozen=True)
class Kurve:
    zeiten: np.ndarray
    mittel: np.ndarray
    se: np.ndarray
    pseudo: np.ndarray | None
    frueh: float            # R(T/10) (bei EXP3 mit der Lernrate für T/10)
    ende: float             # R(T)
    ende_se: float
    pseudo_ende: float | None
    art: str
    s: float | None
    laeufe: int


def _mittel_se(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    se = x.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.zeros(x.shape[1:])
    return x.mean(axis=0), se


def _kurve(sp: G.Spiel, T: int, frueh: float) -> Kurve:
    m, se = _mittel_se(sp.regret)
    p = None if sp.pseudo is None else sp.pseudo.mean(axis=0)
    art, s = steigung(frueh, float(m[-1]))
    return Kurve(sp.zeiten, m, se, p, float(frueh), float(m[-1]), float(se[-1]), None if p is None else float(p[-1]), art, s, sp.regret.shape[0])


def zeitpunkte(T: int, n: int = 100):
    """Prüfpunkte der Kurve: gleichmäßig bis T, dazu T/10."""
    return sorted(set([max(1, round(T * i / n)) for i in range(1, n + 1)] + [T // 10, T]))


def analysiere(s: Settings) -> dict:
    """Die drei Verfahren auf der Tabelle der Einstellung. Rückgabe {Verfahren: Kurve}, dazu K, T."""
    T, K = s.t, s.K
    zeiten = zeitpunkte(T)
    tabelle = Z.baue_tabelle(s.spec(), T, s.seed)
    theta = Tb.theta_vektor(K, s.delta) if s.art == "zufall" else None
    aus = {}

    if s.tie_regel == "zufall":
        alg = A.UCB1(s.runs, K, "zufall", s.seed)
    else:
        alg = A.UCB1(tabelle.shape[0], K, s.tie_regel)
    sp = G.spiele(alg, tabelle, zeiten, theta)
    frueh = sp.regret[:, np.searchsorted(sp.zeiten, T // 10)].mean()
    aus["ucb1"] = _kurve(sp, T, frueh)

    sp = G.spiele(A.Thompson(s.runs, K, s.seed), tabelle, zeiten, theta)
    frueh = sp.regret[:, np.searchsorted(sp.zeiten, T // 10)].mean()
    aus["ts"] = _kurve(sp, T, frueh)

    eta = A.exp3_eta(K, int(round(T * s.horizont)), s.eta)
    sp = G.spiele(A.EXP3(s.runs, K, eta, s.seed), tabelle, zeiten, theta)
    eta_kurz = A.exp3_eta(K, int(round(T // 10 * s.horizont)), s.eta)
    kurz = G.spiele(A.EXP3(s.runs, K, eta_kurz, s.seed), tabelle, [T // 10], theta)
    aus["exp3"] = _kurve(sp, T, kurz.regret[:, 0].mean())
    return {"K": K, "T": T, "kurven": aus, "schranke": E.schranke(T, K), "falle": E.falle_regret(T, K), "eta": eta}
