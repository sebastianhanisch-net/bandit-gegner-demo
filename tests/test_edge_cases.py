"""Randfälle der Rechnung: kleinste und größte Werte, Regret 0, Gleichstand, ein Lauf."""

import numpy as np
import pytest

import bge_algorithms as A
import bge_constants as C
import bge_evaluation as ev
import bge_game as G
import bge_tables as Tb
import bge_verdicts as V


def test_alle_belohnungen_gleich_gibt_regret_0_bei_jedem_verfahren():
    tab = np.ones((1, 100, 3), dtype=np.uint8)
    for alg in (A.UCB1(1, 3, "min"), A.UCB1(4, 3, "zufall", 1), A.Thompson(4, 3, 1), A.EXP3(4, 3, 0.1, 1)):
        sp = G.spiele(alg, tab, [10, 100])
        assert np.all(sp.regret == 0)
    art, _ = ev.steigung(0, 0)
    assert art == "kein"


def test_runde_1_und_zeitpunkte():
    assert ev.zeitpunkte(1000)[-1] == 1000 and 100 in ev.zeitpunkte(1000)
    sp = G.spiele(A.UCB1(1, 2, "min"), np.array([[[0, 1]]], dtype=np.uint8), [1])
    assert sp.regret[0, 0] == 1


@pytest.mark.parametrize("gegner", range(len(C.GEGNER)))
def test_analyse_an_den_raendern(gegner):
    """K = 2 und 10, ein Lauf-Minimum, kleinster Horizont, extreme Lernrate."""
    for k in (C.K_MIN, C.K_MAX):
        s = ev.Settings(gegner=gegner, k=k, t=C.T_WERTE[0], runs=C.RUNS_MIN, eta=C.ETA_FAKTOREN[-1], horizont=C.HORIZONT_FAKTOREN[0], q=C.Q_MAX, delta=C.DELTAS[-1])
        erg = ev.analysiere(s)
        for name in C.ALGORITHMEN:
            kurve = erg["kurven"][name]
            assert np.isfinite(kurve.mittel).all() and kurve.zeiten[-1] == s.t
        assert erg["K"] == (2 if C.GEGNER[gegner] == "bloecke" else k)
        for f in (V.verdikt_ucb1, V.verdikt_exp3, V.verdikt_thompson):
            art, text = f(s, erg)
            assert art in ("success", "info", "warning", "error") and text


def test_mischung_q_0_ist_reiner_zufall_und_q_100_die_falle():
    a = ev.analysiere(ev.Settings(gegner=4, k=3, q=0, t=1000, runs=10, seed=3))
    b = ev.analysiere(ev.Settings(gegner=0, k=3, t=1000, runs=10, seed=3))
    assert a["kurven"]["ts"].ende == b["kurven"]["ts"].ende
    c = ev.analysiere(ev.Settings(gegner=4, k=3, q=100, t=1000, runs=10))
    assert c["kurven"]["ucb1"].ende == 667 and c["kurven"]["ucb1"].ende_se == 0


def test_versatz_bei_reihum_aendert_das_vorzeichen():
    ohne = ev.analysiere(ev.Settings(gegner=2, k=3, t=1000, runs=10, phase=False))["kurven"]["ucb1"].ende
    mit = ev.analysiere(ev.Settings(gegner=2, k=3, t=1000, runs=10, phase=True))["kurven"]["ucb1"].ende
    assert ohne < 0 < mit
