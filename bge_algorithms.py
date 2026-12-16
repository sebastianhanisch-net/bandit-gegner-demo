"""Drei Verfahren, jeweils über R unabhängige Läufe gleichzeitig gerechnet (nur die Runde ist eine Schleife).

* **UCB1** (Auer, Cesa-Bianchi, Fischer 2002): Index = Mittelwert + sqrt(2 ln t / n), t = 0-basierte Runde, nie gezogene Station = +inf (wie in der Demo „Bandit“).
  Gleichstand: kleinster Index („min“), größter Index („max“) oder Los („zufall“, wie in der Demo „Bandit“). Der Vergleich ist exakt: Gleiche (n, Summe) geben bitgleiche Werte.
* **Thompson Sampling** (Beta(1,1)): größte Beta-Ziehung.
* **EXP3** (Lattimore und Szepesvári, Algorithmus 9): Schätzer S_i = S_i + 1 - I{A = i}(1 - X)/P_i, P proportional zu exp(eta S). Die Konstante 1 kürzt sich; gerechnet wird mit L = Summe I{A = i}(1 - X)/P_i
  und P proportional zu exp(-eta L). eta = Faktor * sqrt(2 ln K / (T K)) (Satz 11.2, Faktor 1), T ist der vorab angenommene Horizont.

EXP3 muss auf jeder Plattform bitgleich rechnen: eine selten gezogene Station bekommt den Schätzer 1/P, und damit verstärkt sich eine Abweichung in der letzten Stelle von P über die Runden, bis andere Stationen
gezogen werden (gemessen: eine Stelle in exp ändert den mittleren Regret bei T = 10.000). Die exp-Funktionen der Plattformen (libm, NumPy-SIMD) unterscheiden sich in der letzten Stelle. Deshalb nutzt EXP3 nur
Operationen, die IEEE 754 exakt festlegt (+, -, *, /, sqrt, Skalieren mit Zweierpotenzen), dazu `exp_fest` und feste Werte für ln K."""

import math

import numpy as np

import bge_rng as R_

TIE_REGELN = ("min", "max", "zufall")
_BLOCK = 256

# ln K als feste Gleitkommazahlen (K = 2 bis 10, die Grenzen der Demo)
LN_K = {2: 0.6931471805599453, 3: 1.0986122886681098, 4: 1.3862943611198906, 5: 1.6094379124341003, 6: 1.791759469228055,
        7: 1.9459101490553132, 8: 2.0794415416798357, 9: 2.1972245773362196, 10: 2.302585092994046}

# ln 2 in zwei Teilen (der obere hat hinten Nullen, k * LN2_HOCH ist deshalb exakt) und die Taylor-Koeffizienten 1/n!
_LN2_HOCH, _LN2_TIEF = 6.93147180369123816490e-01, 1.90821492927058770002e-10
_EINS_DURCH_LN2 = 1.44269504088896338700
_KOEFFIZIENTEN = tuple(1.0 / math.factorial(n) for n in range(13, -1, -1))


def exp_fest(x) -> np.ndarray:
    """e^x für x <= 0, auf jeder Plattform bitgleich (nur Grundrechenarten): x = k ln 2 + r mit |r| <= ln 2 / 2, Taylor-Polynom in r, Skalieren mit 2^k. Unter -700 ist der Wert 0."""
    x = np.asarray(x, dtype=np.float64)
    y = np.maximum(x, -700.0)
    k = np.rint(y * _EINS_DURCH_LN2)
    r = (y - k * _LN2_HOCH) - k * _LN2_TIEF
    p = np.full_like(r, _KOEFFIZIENTEN[0])
    for c in _KOEFFIZIENTEN[1:]:
        p = p * r + c
    return np.where(x < -700.0, 0.0, np.ldexp(p, k.astype(np.int32)))


class _Zufall:
    """Die Gleichverteilten eines Verfahrens, blockweise für viele Runden auf einmal erzeugt (dieselben Werte wie einzeln, nur schneller)."""

    def __init__(self, seed: int, basis):
        self.seed, self.basis = seed, np.asarray(basis)
        self.anfang, self.block = 0, None

    def __call__(self, t: int) -> np.ndarray:
        if self.block is None or not self.anfang <= t < self.anfang + _BLOCK:
            runden = np.arange(t, t + _BLOCK, dtype=np.int64).reshape((_BLOCK,) + (1,) * self.basis.ndim)
            self.anfang, self.block = t, R_.uniform(self.seed, self.basis[None] + runden)
        return self.block[t - self.anfang]


class UCB1:
    def __init__(self, runs: int, K: int, tie: str = "min", seed: int = 0):
        if tie not in TIE_REGELN:
            raise ValueError(tie)
        self.runs, self.K, self.tie, self.seed = runs, K, tie, seed
        self.counts = np.zeros((runs, K), dtype=np.int64)
        self.sums = np.zeros((runs, K), dtype=np.float64)
        self._idx = np.arange(runs)
        if tie == "zufall":
            self._u = _Zufall(seed, R_.schluessel(R_.GLEICHSTAND, np.arange(runs)[:, None], np.arange(K)[None, :]))

    def index(self, t: int) -> np.ndarray:
        n = np.maximum(self.counts, 1)
        bonus = np.sqrt(2.0 * math.log(max(t, 1)) / n)
        return np.where(self.counts > 0, self.sums / n + bonus, np.inf)

    def choose(self, t: int) -> np.ndarray:
        v = self.index(t)
        if self.tie == "min":
            return np.argmax(v, axis=1)
        if self.tie == "max":
            return self.K - 1 - np.argmax(v[:, ::-1], axis=1)
        oben = v == v.max(axis=1, keepdims=True)
        los = np.where(oben, self._u(t), -1.0)
        return np.argmax(los, axis=1)

    def update(self, a: np.ndarray, x: np.ndarray) -> None:
        self.counts[self._idx, a] += 1
        self.sums[self._idx, a] += x


class Thompson:
    def __init__(self, runs: int, K: int, seed: int = 0):
        self.runs, self.K, self.seed = runs, K, seed
        self.counts = np.zeros((runs, K), dtype=np.int64)
        self.sums = np.zeros((runs, K), dtype=np.float64)
        self._idx = np.arange(runs)
        self._u = _Zufall(seed, R_.schluessel(R_.THOMPSON, np.arange(runs)[:, None], np.arange(K)[None, :]))

    def choose(self, t: int) -> np.ndarray:
        ziehung = R_.beta(self.sums + 1.0, self.counts - self.sums + 1.0, self._u(t))
        return np.argmax(ziehung, axis=1)

    def update(self, a: np.ndarray, x: np.ndarray) -> None:
        self.counts[self._idx, a] += 1
        self.sums[self._idx, a] += x


def exp3_eta(K: int, T: int, faktor: float = 1.0) -> float:
    """Lernrate aus Satz 11.2, mit Faktor; T ist der angenommene Horizont."""
    return faktor * math.sqrt(2.0 * LN_K[K] / (T * K))


class EXP3:
    def __init__(self, runs: int, K: int, eta: float, seed: int = 0):
        self.runs, self.K, self.eta, self.seed = runs, K, eta, seed
        self.L = np.zeros((runs, K))
        self._idx = np.arange(runs)
        self._u = _Zufall(seed, R_.schluessel(R_.EXP3, np.arange(runs)))
        self.P = None

    def probs(self) -> np.ndarray:
        w = exp_fest(-self.eta * (self.L - self.L.min(axis=1, keepdims=True)))
        return w / np.cumsum(w, axis=1)[:, -1:]                  # Summe der Reihe nach, nicht plattformabhängig gruppiert

    def choose(self, t: int) -> np.ndarray:
        self.P = self.probs()
        u = self._u(t)
        a = np.minimum((u[:, None] > np.cumsum(self.P, axis=1)).sum(axis=1), self.K - 1)
        leer = self.P[self._idx, a] <= 0.0                       # Rundungsrand: nie eine Station mit Wahrscheinlichkeit 0 ziehen
        if leer.any():
            a = np.where(leer, np.argmax(self.P, axis=1), a)
        return a

    def update(self, a: np.ndarray, x: np.ndarray) -> None:
        self.L[self._idx, a] += (1.0 - x) / self.P[self._idx, a]
