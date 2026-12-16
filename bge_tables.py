"""Belohnungstabellen x[t, k] in {0, 1}, vor dem Spiel festgelegt (der Gegner sieht die Züge nicht). Form (Läufe, T, K) oder (1, T, K), wenn alle Läufe dieselbe Tabelle spielen.

* **Zufall:** jede Zelle ist eine Münze mit der Rate der Station, theta = (0,5; 0,5 - D; ...).
* **Blöcke** (K = 2): Station 1 zahlt in den Blöcken gerader (Phase 0) bzw. ungerader Nummer (Phase 1), Station 2 im Komplement.
* **Eine aus K:** Station k zahlt nur in den Runden (t + Versatz) mod K = k.
* **Alle außer einer:** Station k zahlt 0 genau in den Runden (t + Versatz) mod K = k. Mit Versatz 0 ist das die aus UCB1 berechnete Falle (Selbsttest).
* **Falle:** aus UCB1 (kleinster Index) berechnet: in jeder Runde bekommt die Station, die UCB1 ziehen wird, eine 0, alle anderen eine 1 (Lattimore und Szepesvári, Übung 11.2).
* **Mischung:** Zufallszeilen; mit Wahrscheinlichkeit q ist eine Zeile gezielt (0 für den Zug von UCB1, sonst 1). Auch dafür wird UCB1 (kleinster Index) beim Bauen mitgerechnet.

Die ersten t Zeilen einer langen Tabelle gleichen der kurzen Tabelle, und die ersten k Läufe einer großen gleichen der kleinen."""

import numpy as np

import bge_algorithms as A
import bge_rng as R_

_BLOCK = 4096


def theta_vektor(K: int, delta: float) -> np.ndarray:
    th = np.full(K, 0.5 - delta)
    th[0] = 0.5
    return th


def zufallstabelle(seed: int, runs: int, T: int, K: int, delta: float) -> np.ndarray:
    th = theta_vektor(K, delta)
    tab = np.empty((runs, T, K), dtype=np.uint8)
    basis = R_.schluessel(R_.TABELLE, np.arange(runs)[:, None, None], np.arange(K)[None, None, :])
    for t0 in range(0, T, _BLOCK):
        t1 = min(T, t0 + _BLOCK)
        tab[:, t0:t1, :] = R_.uniform(seed, basis + np.arange(t0, t1, dtype=np.int64)[None, :, None]) < th
    return tab


def blocktabelle(T: int, laenge: int, phase: int) -> np.ndarray:
    t = np.arange(T)
    x0 = (((t // laenge) % 2) == phase).astype(np.uint8)
    return np.stack([x0, 1 - x0], axis=1)[None, :, :]


def eine_aus_k(T: int, K: int, versatz: int = 0) -> np.ndarray:
    t = np.arange(T)[:, None]
    return (((t + versatz) % K) == np.arange(K)[None, :]).astype(np.uint8)[None, :, :]


def alle_ausser_einer(T: int, K: int, versatz: int = 0) -> np.ndarray:
    t = np.arange(T)[:, None]
    return (((t + versatz) % K) != np.arange(K)[None, :]).astype(np.uint8)[None, :, :]


def falle(T: int, K: int) -> np.ndarray:
    """Die aus UCB1 (kleinster Index) berechnete Folge: UCB1 gegen eine Tabelle, in der er nie etwas bekommt."""
    alg = A.UCB1(1, K, "min")
    tab = np.ones((1, T, K), dtype=np.uint8)
    for t in range(T):
        a = alg.choose(t)
        tab[0, t, a[0]] = 0
        alg.update(a, np.zeros(1))
    return tab


def mischung(seed: int, runs: int, T: int, K: int, delta: float, q: float) -> np.ndarray:
    tab = zufallstabelle(seed, runs, T, K, delta)
    basis = R_.schluessel(R_.GEZIELT, np.arange(runs)[:, None])
    gezielt = R_.uniform(seed, basis + np.arange(T, dtype=np.int64)[None, :]) < q
    alg = A.UCB1(runs, K, "min")
    idx = np.arange(runs)
    for t in range(T):
        a = alg.choose(t)
        z = gezielt[:, t]
        if z.any():
            tab[z, t, :] = 1
            tab[idx[z], t, a[z]] = 0
        alg.update(a, tab[idx, t, a].astype(np.float64))
    return tab
