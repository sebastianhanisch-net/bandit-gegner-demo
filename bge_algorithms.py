"""Drei Verfahren, jeweils über R unabhängige Läufe gleichzeitig gerechnet (nur die Runde ist eine Schleife).

* **UCB1** (Auer, Cesa-Bianchi, Fischer 2002): Index = Mittelwert + sqrt(2 ln t / n), t = 0-basierte Runde, nie gezogene Station = +inf (wie in der Demo „Bandit“).
  Gleichstand: kleinster Index („min“), größter Index („max“) oder Los („zufall“, wie in der Demo „Bandit“). Der Vergleich ist exakt: Gleiche (n, Summe) geben bitgleiche Werte.
* **Thompson Sampling** (Beta(1,1)): größte Beta-Ziehung.
* **EXP3** (Lattimore und Szepesvári, Algorithmus 9): Schätzer S_i = S_i + 1 - I{A = i}(1 - X)/P_i, P proportional zu exp(eta S). Die Konstante 1 kürzt sich; gerechnet wird mit L = Summe I{A = i}(1 - X)/P_i
  und P proportional zu exp(-eta L). eta = Faktor * sqrt(2 ln K / (T K)) (Satz 11.2, Faktor 1), T ist der vorab angenommene Horizont."""

import math

import numpy as np

import bge_rng as R_

TIE_REGELN = ("min", "max", "zufall")
_BLOCK = 256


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
    return faktor * math.sqrt(2.0 * math.log(K) / (T * K))


class EXP3:
    def __init__(self, runs: int, K: int, eta: float, seed: int = 0):
        self.runs, self.K, self.eta, self.seed = runs, K, eta, seed
        self.L = np.zeros((runs, K))
        self._idx = np.arange(runs)
        self._u = _Zufall(seed, R_.schluessel(R_.EXP3, np.arange(runs)))
        self.P = None

    def probs(self) -> np.ndarray:
        w = np.exp(-self.eta * (self.L - self.L.min(axis=1, keepdims=True)))
        return w / w.sum(axis=1, keepdims=True)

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
