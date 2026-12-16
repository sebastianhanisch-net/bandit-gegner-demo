"""Kern gegen Handrechnung mit Brüchen, Zufallsquelle gegen die Skalar-Fassung, Tabellen und Falle gegen die Schlussform."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

import bge_algorithms as A
import bge_evaluation as ev
import bge_exact as E
import bge_game as G
import bge_rng as R_
import bge_tables as Tb


def test_splitmix_vektorisiert_gleicht_der_skalar_fassung():
    for seed in (0, 1, 2026, (1 << 64) - 1):
        idx = np.array([0, 1, 2, 1000, 1 << 40])
        assert [int(v) for v in R_.splitmix_u64(seed, idx)] == [R_.splitmix_skalar(seed, int(i)) for i in idx]


def test_splitmix_referenzwerte_zum_seed_0():
    """Die ersten Ausgaben des Standard-Generators SplitMix64 mit Start 0."""
    assert [int(v) for v in R_.splitmix_u64(0, np.arange(3))] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_stroeme_und_laeufe_haben_getrennte_indexbereiche():
    indizes = [int(R_.schluessel(s, lauf, arm)) for s in range(5) for lauf in (0, 1, 99) for arm in (0, 1, 9)]
    assert len(set(indizes)) == len(indizes)
    assert min(abs(a - b) for i, a in enumerate(indizes) for b in indizes[i + 1:]) >= 1 << 32


def test_gleichverteilte_liegen_im_offenen_intervall():
    u = R_.uniform(3, np.arange(100000))
    assert 0 < u.min() and u.max() < 1 and abs(u.mean() - 0.5) < 0.005


def test_exp3_handrechnung_erwarteter_ertrag_ist_23_zwanzigstel(station2_zahlt):
    """eta = ln 2: nach Station 1 (Ertrag 0) ist L = (2, 0), P = (1/4 : 1) = (1/5, 4/5); nach Station 2 (Ertrag 1) bleibt P = (1/2, 1/2)."""
    hand = F(1, 2) * (0 + F(4, 5)) + F(1, 2) * (1 + F(1, 2))
    assert hand == F(23, 20)
    assert E.exp3_erwarteter_ertrag(station2_zahlt[0], math.log(2)) == pytest.approx(float(hand), abs=1e-12)


def test_exp3_wahrscheinlichkeiten_nach_einem_fehlschlag(station2_zahlt):
    alg = A.EXP3(1, 2, math.log(2))
    alg.P = alg.probs()
    assert alg.P[0] == pytest.approx([0.5, 0.5])
    alg.update(np.array([0]), np.array([0.0]))
    assert alg.probs()[0] == pytest.approx([1 / 5, 4 / 5])


def test_exp3_monte_carlo_gleicht_der_handrechnung(station2_zahlt):
    sp = G.spiele(A.EXP3(100000, 2, math.log(2), 11), station2_zahlt, [2])
    se = sp.ertrag.std(ddof=1) / math.sqrt(len(sp.ertrag))
    assert abs(sp.ertrag.mean() - 23 / 20) < 4 * se


def test_ucb1_kleinster_index_zieht_1_2_2_wenn_station_2_immer_zahlt():
    """t = 0: beide unendlich, Station 1. t = 1: Station 2. t = 2: Index1 = 0 + sqrt(2 ln 2), Index2 = 1 + sqrt(2 ln 2)."""
    tab = np.array([[0, 1]] * 3, dtype=np.uint8)[None]
    alg = A.UCB1(1, 2, "min")
    zuege = []
    for t in range(3):
        a = alg.choose(t)
        zuege.append(int(a[0]))
        alg.update(a, tab[0, t, a].astype(float))
    assert zuege == [0, 1, 1]


def test_ucb1_index_von_hand():
    alg = A.UCB1(1, 2, "min")
    alg.counts[:] = [[2, 1]]
    alg.sums[:] = [[1.0, 0.0]]
    assert alg.index(3)[0] == pytest.approx([0.5 + math.sqrt(2 * math.log(3) / 2), math.sqrt(2 * math.log(3))])


def test_ungezogene_stationen_sind_unendlich_und_gleichstand_folgt_der_regel():
    assert np.all(np.isinf(A.UCB1(1, 3, "min").index(0)))
    assert A.UCB1(1, 3, "min").choose(0)[0] == 0
    assert A.UCB1(1, 3, "max").choose(0)[0] == 2
    los = A.UCB1(3000, 3, "zufall", 5).choose(0)
    anteile = np.bincount(los, minlength=3) / len(los)
    assert np.all(np.abs(anteile - 1 / 3) < 0.03)


@pytest.mark.parametrize("K", [2, 3, 5, 10])
def test_berechnete_falle_gleicht_der_schlussform(K):
    T = 500
    assert np.array_equal(Tb.falle(T, K), Tb.alle_ausser_einer(T, K, 0))


@pytest.mark.parametrize("K", [2, 3, 5, 10])
@pytest.mark.parametrize("T", [1000, 1001])
def test_ucb1_verliert_in_der_falle_genau_T_minus_T_durch_K(K, T):
    sp = G.spiele(A.UCB1(1, K, "min"), Tb.falle(T, K), [T])
    assert sp.ertrag[0] == 0
    assert sp.regret[0, 0] == T - T // K == E.falle_regret(T, K)


def test_falle_regret_als_bruch_fuer_teiler():
    assert E.falle_regret(9999, 3) == F(9999) * (1 - F(1, 3))


def test_blocktabelle_von_hand():
    assert Tb.blocktabelle(6, 2, 0)[0].tolist() == [[1, 0], [1, 0], [0, 1], [0, 1], [1, 0], [1, 0]]
    assert Tb.blocktabelle(4, 1, 1)[0].tolist() == [[0, 1], [1, 0], [0, 1], [1, 0]]


def test_reihum_tabellen_von_hand():
    assert Tb.eine_aus_k(3, 3, 0)[0].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert Tb.eine_aus_k(2, 3, 1)[0].tolist() == [[0, 1, 0], [0, 0, 1]]
    assert Tb.alle_ausser_einer(3, 3, 0)[0].tolist() == [[0, 1, 1], [1, 0, 1], [1, 1, 0]]


def test_zufallstabelle_hat_die_raten_und_ist_praefixstabil():
    tab = Tb.zufallstabelle(9, 4, 20000, 3, 0.2)
    assert tab.shape == (4, 20000, 3)
    assert np.abs(tab.mean(axis=(0, 1)) - [0.5, 0.3, 0.3]).max() < 0.01
    assert np.array_equal(Tb.zufallstabelle(9, 2, 50, 3, 0.2), tab[:2, :50])


def test_mischung_bei_q_0_ist_die_zufallstabelle_und_bei_q_1_die_falle():
    assert np.array_equal(Tb.mischung(3, 5, 200, 3, 0.1, 0.0), Tb.zufallstabelle(3, 5, 200, 3, 0.1))
    voll = Tb.mischung(3, 5, 200, 3, 0.1, 1.0)
    assert all(np.array_equal(voll[i], Tb.falle(200, 3)[0]) for i in range(5))


def test_mischung_gezielte_zeilen_treffen_den_zug_von_ucb1():
    """Beim Nachspielen zieht UCB1 (kleinster Index) dieselben Stationen wie beim Bauen, und in den gezielten Runden bekommt er 0, alle anderen 1."""
    R, T, K, q = 6, 400, 3, 0.3
    tab = Tb.mischung(5, R, T, K, 0.1, q)
    basis = R_.schluessel(R_.GEZIELT, np.arange(R)[:, None])
    gezielt = R_.uniform(5, basis + np.arange(T, dtype=np.int64)[None, :]) < q
    alg = A.UCB1(R, K, "min")
    for t in range(T):
        a = alg.choose(t)
        x = tab[np.arange(R), t, a].astype(float)
        z = gezielt[:, t]
        assert np.all(x[z] == 0) and np.all(tab[z, t].sum(axis=1) == K - 1)
        alg.update(a, x)


def test_spiel_zaehlt_regret_gegen_die_beste_feste_station():
    tab = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.uint8)[None]
    sp = G.spiele(A.UCB1(1, 2, "min"), tab, [1, 3])
    # Züge: Station 1 (Ertrag 1), Station 2 (0), dann Index1 = 1 + sqrt(2 ln 2) > Index2 = sqrt(2 ln 2): Station 1 (0)
    assert sp.zuege[0].tolist() == [2, 1]
    assert sp.ertrag[0] == 1
    assert sp.regret[0].tolist() == [0, 1]


def test_spiel_verweigert_zu_kurze_tabelle():
    with pytest.raises(ValueError):
        G.spiele(A.UCB1(1, 2, "min"), np.zeros((1, 3, 2), dtype=np.uint8), [4])


def test_schranke_und_schwelle_von_hand():
    assert E.schranke(100, 2) == pytest.approx(math.sqrt(400 * math.log(2)))
    assert E.schwelle(0.1) == pytest.approx(1 / 11)
    assert E.mischung_regret_je_runde(E.schwelle(0.2), 0.2) == pytest.approx(0.0, abs=1e-12)
    assert E.mischung_regret_je_runde(0.2, 0.1) == pytest.approx(0.12)


def test_exp3_lernrate_ist_die_aus_satz_11_2():
    assert A.exp3_eta(5, 1000) == pytest.approx(math.sqrt(2 * math.log(5) / 5000))
    assert A.exp3_eta(5, 1000, 4) == pytest.approx(4 * math.sqrt(2 * math.log(5) / 5000))


def test_steigung_und_urteilsgrenzen():
    assert ev.steigung(100, 1000) == ("linear", pytest.approx(1.0))
    assert ev.steigung(100, 316.228)[0] == "sublinear"
    art, s = ev.steigung(100, 660.0)          # s = 0,8196
    assert art == "unklar" and s == pytest.approx(math.log10(6.6))
    assert ev.steigung(-3, -10)[0] == "kein"
    assert ev.steigung(2, 100) == ("ohne", None)
    assert ev.steigung(-4, 100) == ("ohne", None)
    assert ev.steigung(2, 4) == ("klein", None)
    assert ev.steigung(10, 4) == ("klein", None)


def test_exp_fest_ist_genau():
    x = np.concatenate([-np.linspace(0.0, 40.0, 4001), -np.linspace(40.0, 699.0, 700)])
    soll = np.array([math.exp(v) for v in x])
    assert np.all(np.abs(A.exp_fest(x) - soll) <= 5e-16 * soll)
    assert A.exp_fest(0.0) == 1.0 and A.exp_fest(-701.0) == 0.0 and A.exp_fest(-1e9) == 0.0


def test_exp_fest_ist_bitgleich_auf_jeder_plattform():
    """Absichtlich bitgenau: die Funktion nutzt nur Grundrechenarten. Weicht eine Stelle ab, rechnet EXP3 auf dieser Plattform andere Verläufe als die vorgerechnete Tabelle."""
    ist = [float(v).hex() for v in A.exp_fest(np.array([-0.1, -1.0, -7.5, -123.456, -650.0]))]
    assert ist == ["0x1.cf46d99d52b3ap-1", "0x1.78b56362cef38p-2", "0x1.21f9ba40f31d5p-11", "0x1.da9fb9e4ee720p-179", "0x1.300ff6c7c2e28p-938"]


def test_exp3_nutzt_keine_exp_funktion_der_plattform(monkeypatch):
    def verboten(*_):
        raise AssertionError("EXP3 darf die exp/log-Funktionen der Plattform nicht nutzen")

    for modul, name in ((np, "exp"), (np, "log"), (math, "exp"), (math, "log")):
        monkeypatch.setattr(modul, name, verboten)
    alg = A.EXP3(3, 4, A.exp3_eta(4, 100), 1)
    for t in range(20):
        a = alg.choose(t)
        alg.update(a, np.ones(3))


def test_exp3_langer_lauf_trifft_dieselben_ziehungen():
    """Probe über 5000 Runden: schon eine Abweichung in der letzten Stelle von P verstärkt sich und ändert die Ziehungen."""
    tab = Tb.mischung(2026, 20, 5000, 3, 0.1, 0.15)
    sp = G.spiele(A.EXP3(20, 3, A.exp3_eta(3, 5000), 2026), tab, [5000])
    assert sp.zuege.sum(axis=0).tolist() == [38541, 29722, 31737]
