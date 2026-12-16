"""Eigenschaften: Verfahrensunabhängigkeit von Rückblick minus Pseudo, die Falle gegen andere Regeln, Präfixstabilität und Grenzfälle."""

import math

import numpy as np
import pytest

import bge_algorithms as A
import bge_evaluation as ev
import bge_game as G
import bge_tables as Tb
import bge_zellen as Z


def _se(x):
    return x.std(ddof=1) / math.sqrt(len(x))


def test_rueckblick_minus_pseudo_ist_in_allen_verfahren_im_mittel_gleich():
    K, delta, T, runs, seed = 10, 0.05, 100, 3000, 5
    tab = Tb.zufallstabelle(seed, runs, T, K, delta)
    theta = Tb.theta_vektor(K, delta)
    algs = [A.UCB1(runs, K, "min"), A.Thompson(runs, K, seed), A.EXP3(runs, K, A.exp3_eta(K, T), seed)]
    diffs = [G.spiele(a, tab, [T], theta) for a in algs]
    d = [sp.regret[:, 0] - sp.pseudo[:, 0] for sp in diffs]
    erwartet = float(tab.sum(axis=1).max(axis=1).mean() - T * theta.max())
    for x in d:
        assert abs(x.mean() - erwartet) < 4 * _se(x)


def test_die_falle_trifft_die_anderen_regeln_nicht_so_stark():
    T, K = 3000, 3
    tab = Tb.falle(T, K)
    voll = G.spiele(A.UCB1(1, K, "min"), tab, [T]).regret[0, 0]
    for tie in ("max", "zufall"):
        sp = G.spiele(A.UCB1(20 if tie == "zufall" else 1, K, tie, 3), tab, [T])
        assert sp.regret[:, 0].mean() < 0.2 * voll


def test_praefix_und_laufzahl_stabil():
    """Kurze Horizonte und weniger Läufe geben dieselben Zahlen wie ein großer Aufruf."""
    spec = {"gegner": "mischung", "K": 3, "delta": 0.1, "q": 0.2, "laeufe": 8}
    gross = Z.baue_tabelle(spec, 800, 4)
    klein = Z.baue_tabelle(dict(spec, laeufe=3), 300, 4)
    assert np.array_equal(gross[:3, :300], klein)
    a = G.spiele(A.Thompson(8, 3, 4), gross, [300, 800])
    b = G.spiele(A.Thompson(3, 3, 4), klein, [300])
    assert np.array_equal(a.regret[:3, 0], b.regret[:, 0])


def test_kleinere_zeitliste_gibt_dieselbe_zelle():
    spec = {"gegner": "zufall", "K": 2, "delta": 0.1, "laeufe": 5, "algorithmen": ["ucb1_min", "ts", "exp3"]}
    gross = Z.rechne_zelle(spec, (100, 1000, 3000), seed=3)
    klein = Z.rechne_zelle(spec, (100, 1000), seed=3)
    for n in spec["algorithmen"]:
        assert klein[n]["r"] == gross[n]["r"][:2] and klein[n]["p"] == gross[n]["p"][:2]


def test_analyse_ist_vom_zufalls_seed_abhaengig_und_reproduzierbar():
    s = ev.Settings(gegner=0, k=3, t=1000, runs=10, seed=1)
    a, b = ev.analysiere(s), ev.analysiere(s)
    assert a["kurven"]["ts"].ende == b["kurven"]["ts"].ende
    c = ev.analysiere(ev.Settings(gegner=0, k=3, t=1000, runs=10, seed=2))
    assert c["kurven"]["ts"].ende != a["kurven"]["ts"].ende


def test_analyse_der_falle_ist_unabhaengig_von_der_laufzahl_fuer_ucb1_mit_index():
    a = ev.analysiere(ev.Settings(gegner=3, k=3, t=1000, runs=10))
    assert a["kurven"]["ucb1"].laeufe == 1 and a["kurven"]["ucb1"].ende == 667 and a["kurven"]["ucb1"].ende_se == 0
    assert a["falle"] == 667


@pytest.mark.parametrize("K", [2, 10])
def test_exp3_wahrscheinlichkeiten_bleiben_eine_verteilung(K):
    T = 3000
    alg = A.EXP3(5, K, A.exp3_eta(K, T, 16), 1)
    tab = Tb.falle(T, K)
    for t in range(T):
        a = alg.choose(t)
        assert np.all(alg.P >= 0) and np.allclose(alg.P.sum(axis=1), 1.0)
        assert np.all(alg.P[np.arange(5), a] > 0)
        alg.update(a, tab[0, t, a].astype(float))
    assert np.isfinite(alg.L).all()
