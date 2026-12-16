"""Unabhängige Rechenwege: EXP3 per Pfadaufzählung mit Brüchen bzw. gegen Monte Carlo, die Spielschleife gegen eine skalare Fassung mit dem skalaren SplitMix64."""

import math

import numpy as np
import pytest
from scipy.special import betaincinv

import bge_algorithms as A
import bge_exact as E
import bge_game as G
import bge_rng as R_
import bge_tables as Tb


@pytest.mark.parametrize("K,T,seed", [(2, 8, 1), (2, 12, 2), (3, 7, 3)])
def test_exp3_monte_carlo_gegen_pfadaufzaehlung(K, T, seed):
    tab = Tb.zufallstabelle(seed, 1, T, K, 0.2)
    eta = math.sqrt(2 * math.log(K) / (T * K))
    exakt = E.exp3_erwarteter_ertrag(tab[0], eta)
    sp = G.spiele(A.EXP3(40000, K, eta, seed), tab, [T])
    se = sp.ertrag.std(ddof=1) / math.sqrt(len(sp.ertrag))
    assert abs(sp.ertrag.mean() - exakt) < 4 * se


def _u(seed, strom, lauf, arm, t):
    idx = (((strom << 28) | (lauf << 8) | arm) << 32) + t
    return ((R_.splitmix_skalar(seed, idx) >> 11) + 0.5) / (1 << 53)


def _skalar_ucb1(tab, K, tie, seed, lauf):
    n, s, ertrag, zuege = [0] * K, [0.0] * K, 0, []
    for t, zeile in enumerate(tab):
        v = [math.inf if n[k] == 0 else s[k] / n[k] + math.sqrt(2 * math.log(max(t, 1)) / n[k]) for k in range(K)]
        oben = [k for k in range(K) if v[k] == max(v)]
        a = oben[0] if tie == "min" else oben[-1] if tie == "max" else max(oben, key=lambda k: _u(seed, 2, lauf, k, t))
        n[a] += 1
        s[a] += zeile[a]
        ertrag += zeile[a]
        zuege.append(a)
    return ertrag, zuege


def _skalar_thompson(tab, K, seed, lauf):
    n, s, ertrag = [0] * K, [0.0] * K, 0
    for t, zeile in enumerate(tab):
        z = [betaincinv(s[k] + 1, n[k] - s[k] + 1, _u(seed, 3, lauf, k, t)) for k in range(K)]
        a = max(range(K), key=lambda k: z[k])
        n[a] += 1
        s[a] += zeile[a]
        ertrag += zeile[a]
    return ertrag


def _skalar_exp3(tab, K, eta, seed, lauf):
    L, ertrag = [0.0] * K, 0
    for t, zeile in enumerate(tab):
        w = np.exp(-eta * (np.array(L) - min(L))).tolist()          # dieselbe Exponentialfunktion wie der Kern, sonst kann die letzte Stelle zwischen Plattformen abweichen
        P = [x / sum(w) for x in w]
        u, c, a = _u(seed, 4, lauf, 0, t), 0.0, K - 1
        for k in range(K):
            c += P[k]
            if u <= c:
                a = k
                break
        L[a] += (1 - zeile[a]) / P[a]
        ertrag += zeile[a]
    return ertrag


@pytest.mark.parametrize("tie", ["min", "max", "zufall"])
def test_ucb1_gegen_skalare_fassung(tie):
    K, T, runs, seed = 4, 300, 5, 17
    tab = Tb.zufallstabelle(seed, runs, T, K, 0.1)
    sp = G.spiele(A.UCB1(runs, K, tie, seed), tab, [T])
    for lauf in range(runs):
        ertrag, zuege = _skalar_ucb1(tab[lauf].tolist(), K, tie, seed, lauf)
        assert sp.ertrag[lauf] == ertrag
        assert sp.zuege[lauf].tolist() == [zuege.count(k) for k in range(K)]


def test_thompson_gegen_skalare_fassung():
    K, T, runs, seed = 3, 200, 4, 23
    tab = Tb.zufallstabelle(seed, runs, T, K, 0.2)
    sp = G.spiele(A.Thompson(runs, K, seed), tab, [T])
    assert [_skalar_thompson(tab[i].tolist(), K, seed, i) for i in range(runs)] == sp.ertrag.tolist()


def test_exp3_gegen_skalare_fassung():
    K, T, runs, seed = 3, 300, 6, 29
    eta = A.exp3_eta(K, T)
    tab = Tb.zufallstabelle(seed, runs, T, K, 0.1)
    sp = G.spiele(A.EXP3(runs, K, eta, seed), tab, [T])
    assert [_skalar_exp3(tab[i].tolist(), K, eta, seed, i) for i in range(runs)] == sp.ertrag.tolist()


def test_regret_gegen_direkte_rechnung():
    K, T, runs = 3, 250, 4
    tab = Tb.zufallstabelle(31, runs, T, K, 0.2)
    sp = G.spiele(A.Thompson(runs, K, 31), tab, [T], Tb.theta_vektor(K, 0.2))
    for i in range(runs):
        assert sp.regret[i, 0] == tab[i].sum(axis=0).max() - sp.ertrag[i]
        assert sp.pseudo[i, 0] == pytest.approx(0.2 * (T - sp.zuege[i, 0]))
