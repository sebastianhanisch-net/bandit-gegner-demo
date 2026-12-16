"""Gelesene Aussagen der Literatur an eigenen Messungen: Satz 11.2 und Übung 11.2 (Lattimore und Szepesvári), Pseudo-Regret höchstens so groß wie der Regret im Rückblick (Slivkins, Bem. 5.4)."""

import math

import numpy as np
import pytest

import bge_algorithms as A
import bge_exact as E
import bge_game as G
import bge_tables as Tb
import bge_zellen as Z


def _se(x):
    return x.std(ddof=1) / math.sqrt(len(x))


@pytest.mark.parametrize("spec", [
    {"gegner": "falle", "K": 2}, {"gegner": "falle", "K": 5}, {"gegner": "bloecke", "K": 2, "laenge": 1, "phase": 1}, {"gegner": "bloecke", "K": 2, "laenge": 50, "phase": 0},
    {"gegner": "einer", "K": 3, "versatz": 1}, {"gegner": "zufall", "K": 5, "delta": 0.1}, {"gegner": "mischung", "K": 3, "delta": 0.1, "q": 0.3},
])
def test_satz_11_2_exp3_bleibt_unter_der_schranke_bis_auf_zwei_standardfehler(spec):
    T, runs = 2000, 60
    tab = Z.baue_tabelle(dict(spec, laeufe=runs), T, 7)
    K = tab.shape[2]
    sp = G.spiele(A.EXP3(runs, K, A.exp3_eta(K, T), 7), tab, [T])
    assert sp.regret[:, 0].mean() - 2 * _se(sp.regret[:, 0]) <= E.schranke(T, K)


@pytest.mark.parametrize("tie", ["min", "max"])
@pytest.mark.parametrize("K", [2, 3, 5])
def test_uebung_11_2_fuer_ucb1_mit_festem_bruch(K, tie):
    """Die aus genau dieser Regel berechnete Folge zwingt sie zu Regret >= n (1 - 1/K)."""
    T = 600
    alg = A.UCB1(1, K, tie)
    tab = np.ones((1, T, K), dtype=np.uint8)
    for t in range(T):
        a = alg.choose(t)
        tab[0, t, a[0]] = 0
        alg.update(a, np.zeros(1))
    sp = G.spiele(A.UCB1(1, K, tie), tab, [T])
    assert sp.ertrag[0] == 0 and sp.regret[0, 0] >= T * (1 - 1 / K) - 1e-9


def test_bemerkung_5_4_pseudo_regret_hoechstens_regret_im_rueckblick_im_mittel():
    K, delta, T, runs, seed = 10, 0.05, 100, 500, 8          # kurzer Horizont, kleiner Abstand: hier ist der Unterschied der beiden Maße groß
    tab = Tb.zufallstabelle(seed, runs, T, K, delta)
    theta = Tb.theta_vektor(K, delta)
    for alg in (A.UCB1(runs, K, "min"), A.Thompson(runs, K, seed), A.EXP3(runs, K, A.exp3_eta(K, T), seed)):
        sp = G.spiele(alg, tab, [T], theta)
        d = sp.regret[:, 0] - sp.pseudo[:, 0]
        assert d.mean() > 2 * _se(d)
