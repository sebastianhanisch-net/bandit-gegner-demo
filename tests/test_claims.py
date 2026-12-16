"""JEDE Zahl aus README und App-Text, nachgerechnet über dieselben Funktionen wie die App (vorgerechnete Tabelle; test_tabelle.py rechnet Stichproben davon nach)."""

import math

import numpy as np
import pytest

import bge_algorithms as A
import bge_constants as C
import bge_evaluation as ev
import bge_exact as E
import bge_game as G
import bge_tabelle as T
import bge_tables as Tb

pytestmark = pytest.mark.usefixtures("einmal_rechnen")


def _falle(K, name):
    return next(z for z in T.falle_zeilen() if z["K"] == K and z["name"] == name)


# --- Die Falle -----------------------------------------------------------------------------------------------------------------------------------

def test_falle_ucb1_kleinster_index_genau_t_minus_t_durch_k():
    for K, hunderttausend in ((2, 50000), (3, 66667), (5, 80000), (10, 90000)):
        z = _falle(K, "ucb1_min")
        for t, r in z["r"].items():
            assert r == t - t // K
        assert z["r"][100000] == hunderttausend and z["art"] == "linear"


def test_falle_andere_regeln():
    assert _falle(2, "ucb1_max")["r"][100000] == -50000
    assert _falle(10, "ucb1_max")["r"][100000] == -10000 and _falle(10, "ucb1_max")["r"][10000] == -1000
    assert [_falle(K, "ucb1_max")["r"][100000] for K in (3, 5)] == [179, 1776]
    los = [_falle(K, "ucb1_zufall")["r"][100000] for K in (2, 3, 5, 10)]
    assert los == pytest.approx([91, 272, 1721, 2377], abs=1)
    assert all(_falle(K, "ucb1_zufall")["r"][10000] / 10000 <= 0.07 for K in (2, 3, 5, 10))
    assert [_falle(K, "ucb1_zufall")["s"] for K in (2, 3, 5, 10)] == pytest.approx([0.13, 0.18, 0.56, 0.54], abs=0.01)
    # keine der anderen Regeln wächst in der letzten Dekade linear
    assert all(_falle(K, n)["art"] in ("kein", "sublinear") for K in (2, 3, 5, 10) for n in ("ucb1_max", "ucb1_zufall"))


def test_falle_thompson_und_exp3():
    assert [_falle(K, "ts")["r"][100000] for K in (2, 3, 5, 10)] == pytest.approx([119.5, 97, 72, 55], abs=1)
    exp3 = [_falle(K, "exp3")["r"][100000] for K in (2, 3, 5, 10)]
    assert exp3 == pytest.approx([39, 11, 15, 12], abs=1) and max(exp3) < 40
    se = [T.zelle("falle", f"K{K}")["exp3"]["r"][3][1] for K in (2, 3, 5, 10)]
    assert se == pytest.approx([16, 14, 12, 9], abs=1)


# --- Abwechselnde Folgen -------------------------------------------------------------------------------------------------------------------------

def _zeile(schluessel, t=10000):
    return next(z for z in T.schwach_zeilen(t) if z["schluessel"] == schluessel)


def test_bloecke():
    assert _zeile("bloecke_b1_p1")["ucb1_min"] == 5000 and _zeile("bloecke_b1_p0")["ucb1_min"] == -5000
    for b, r in ((5, -2596), (50, -4756), (500, -4804)):
        for p in (0, 1):
            z = _zeile(f"bloecke_b{b}_p{p}")
            assert [z["ucb1_min"], z["ucb1_max"], z["ucb1_zufall"]] == pytest.approx([r] * 3, abs=1), (b, p)


def test_reihum():
    assert [_zeile(f"einer_K{K}_v1")["ucb1_min"] for K in (3, 5)] == [3334, 2000]
    assert [_zeile(f"einer_K{K}_v0")["ucb1_min"] for K in (3, 5)] == [-6666, -8000]
    andere = [_zeile(f"{g}_K{K}_v{v}")[n] for g in ("einer", "ausser") for K in (3, 5) for v in (0, 1) for n in ("ucb1_max", "ucb1_zufall")]
    assert min(andere) == pytest.approx(138, abs=1) and max(andere) == pytest.approx(1980, abs=1)
    # klar unter der berechneten Folge (kleinster Index) bei derselben Stationenzahl
    for g in ("einer", "ausser"):
        for K in (3, 5):
            for v in (0, 1):
                z = _zeile(f"{g}_K{K}_v{v}")
                assert max(z["ucb1_max"], z["ucb1_zufall"]) < 0.5 * (10000 - 10000 // K)
    assert _zeile("ausser_K3_v0")["ucb1_min"] == 6667 and _zeile("ausser_K5_v0")["ucb1_min"] == 8000


def test_thompson_und_exp3_auf_allen_abwechselnden_folgen():
    zeilen = T.schwach_zeilen()
    assert len(zeilen) == 16
    assert max(z["ts"] for z in zeilen) <= 36 and max(z["exp3"] for z in zeilen) <= 20


def test_nur_die_passende_phase_schadet_ucb1_mit_kleinstem_index():
    schadet = {z["schluessel"] for z in T.schwach_zeilen() if z["ucb1_min"] > 0}
    assert schadet == {"bloecke_b1_p1", "einer_K3_v1", "einer_K5_v1", "ausser_K3_v0", "ausser_K5_v0"}


# --- Mischung --------------------------------------------------------------------------------------------------------------------------------------

def _q(delta, q):
    return next(z for z in T.mischung_zeilen(delta) if z["q"] == q)


def test_mischung_spaetestens_ab_diesem_anteil_linear():
    assert T.erster_linearer_anteil(0.1) == 0.15 and T.erster_linearer_anteil(0.2) == 0.2
    assert E.schwelle(0.1) == pytest.approx(0.091, abs=0.001) and E.schwelle(0.2) == pytest.approx(0.167, abs=0.001)
    assert 0.1 > E.schwelle(0.1) and _q(0.1, 0.1)["art"] == "sublinear"          # knapp über der Schwelle noch nicht linear


def test_mischung_uebergang_ueber_die_zufalls_seeds():
    assert len(T.alle_seeds()) == 9 and T.alle_seeds()[0] == 2026 and T.alle_seeds()[1:] == (1, 2, 3, 4, 5, 6, 7, 8)
    for delta, unten, oben in ((0.1, 0.1, 0.15), (0.2, 0.15, 0.2)):
        assert max(T.probe_mischung(delta, unten)) <= C.S_SUBLINEAR
        assert min(T.probe_mischung(delta, oben)) >= C.S_LINEAR


def test_mischung_steigungen_und_regret_je_runde():
    z = _q(0.1, 0.1)
    assert z["art"] == "sublinear" and z["s"] == pytest.approx(0.52, abs=0.01) and z["je_runde"] == pytest.approx(0.0122, abs=0.0005)
    assert _q(0.1, 0.15)["s"] == pytest.approx(0.98, abs=0.01) and _q(0.2, 0.2)["s"] == pytest.approx(0.945, abs=0.01)
    for d, q, r in ((0.1, 0.15, 0.0661), (0.1, 0.2, 0.1196), (0.1, 0.3, 0.2267), (0.1, 0.5, 0.4307), (0.2, 0.2, 0.0416), (0.2, 0.3, 0.1606), (0.2, 0.5, 0.3962)):
        assert _q(d, q)["je_runde"] == pytest.approx(r, abs=0.001), (d, q)
    assert _q(0.2, 0.15)["art"] == "sublinear"


def test_die_ueberlegung_passt_oberhalb_der_schwelle():
    for d in C.MISCHUNG_DELTAS:
        for z in T.mischung_zeilen(d):
            if E.schwelle(d) < z["q"] <= 0.3:
                assert abs(z["je_runde"] - z["formel"]) <= 0.004, (d, z["q"])
        assert abs(_q(d, 0.5)["je_runde"] - _q(d, 0.5)["formel"]) <= 0.02 and _q(d, 0.5)["je_runde"] < _q(d, 0.5)["formel"]
        assert _q(d, 1.0)["je_runde"] == pytest.approx(0.667, abs=0.001) and _q(d, 1.0)["formel"] == pytest.approx(1.0)
        for z in T.mischung_zeilen(d):
            if z["q"] < E.schwelle(d) / 2:
                assert z["formel"] < 0 < z["je_runde"]


def test_thompson_und_exp3_auf_den_gemischten_tabellen():
    zeilen = [z for d in C.MISCHUNG_DELTAS for z in T.mischung_zeilen(d)]
    assert len(zeilen) == 18
    assert max(z["ts_je_runde"] for z in zeilen) <= 0.002 and max(z["exp3_je_runde"] for z in zeilen) <= 0.006          # T = 100.000
    for t, ts, exp3 in ((1000, 0.031, 0.049), (10000, 0.008, 0.018)):
        zellen = [T.zelle("mischung", f"D{d}_q{q}") for d in C.MISCHUNG_DELTAS for q in C.MISCHUNG_Q]
        assert max(T.wert(z, "ts", t)[0] / t for z in zellen) == pytest.approx(ts, abs=0.0005)
        assert max(T.wert(z, "exp3", t)[0] / t for z in zellen) == pytest.approx(exp3, abs=0.0006)


# --- Preis ----------------------------------------------------------------------------------------------------------------------------------------

def test_exp3_gegen_die_schranke():
    z = T.exp3_schranke_zusammenfassung()
    assert z["zellen"] == 160 and z["ueber"] == 0
    assert z["groesstes_verhaeltnis"] == pytest.approx(0.70, abs=0.005)
    assert all(x["mittel"] <= x["schranke"] for x in T.exp3_zellen())


def test_anteil_an_der_schranke_je_horizont():
    assert T.spanne(100, "zu_schranke") == pytest.approx((0.07, 0.41), abs=0.005)
    assert T.spanne(1000, "zu_schranke") == pytest.approx((0.20, 0.69), abs=0.005)
    lang = [z["zu_schranke"] for z in T.preis_zeilen() if z["T"] >= 10000]
    assert (min(lang), max(lang)) == pytest.approx((0.52, 0.70), abs=0.006)
    wurzel = [z["exp3"] / math.sqrt(z["T"] * z["K"] * math.log(z["K"])) for z in T.preis_zeilen() if z["T"] >= 10000]
    assert (min(wurzel), max(wurzel)) == pytest.approx((0.74, 0.99), abs=0.005)


def test_verhaeltnisse_gegen_ucb1_und_thompson():
    assert T.spanne(100, "zu_ucb1") == pytest.approx((1.00, 1.09), abs=0.005)
    assert T.spanne(1000, "zu_ucb1") == pytest.approx((0.95, 1.14), abs=0.005)
    assert T.spanne(10000, "zu_ucb1") == pytest.approx((0.77, 1.57), abs=0.005)
    assert T.spanne(100000, "zu_ucb1") == pytest.approx((0.71, 3.03), abs=0.005)
    assert T.spanne(100, "zu_ts") == pytest.approx((1.02, 1.75), abs=0.005)
    assert T.spanne(1000, "zu_ts") == pytest.approx((1.06, 3.80), abs=0.005)
    assert T.spanne(10000, "zu_ts") == pytest.approx((1.63, 8.32), abs=0.005)
    assert T.spanne(100000, "zu_ts") == pytest.approx((3.85, 18.77), abs=0.01)


def test_zaehlungen_mindestens_doppelt_so_viel():
    assert [T.preis_zaehlung(t)["gegen_ts"] for t in C.ZEITEN_LANG] == [0, 4, 8, 9]
    assert [T.preis_zaehlung(t)["gegen_ucb1"] for t in C.ZEITEN_LANG] == [0, 0, 0, 1]
    assert T.preis_zaehlung(100000, 2.5)["gegen_ucb1"] == 1
    bei = sorted(z["zu_ucb1"] for z in T.preis_zeilen() if z["T"] == 100000)
    assert bei[-1] == pytest.approx(3.03, abs=0.01) and bei[-2] == pytest.approx(2.00, abs=0.01)
    assert sum(z < 1 for z in bei) == 3


def test_zaehlungen_ueber_die_zufalls_seeds():
    assert [T.probe_zaehlung(t, "ts") for t in C.ZEITEN_LANG] == [(0, 0), (2, 4), (7, 8), (9, 9)]
    assert [T.probe_zaehlung(t, "ucb1") for t in C.ZEITEN_LANG] == [(0, 0), (0, 0), (0, 0), (1, 2)]
    assert {sum(z["zu_ucb1"] < 1 for z in T.preis_zeilen(seed=s) if z["T"] == 100000) for s in T.alle_seeds()} == {3}
    assert T.probe_spanne(100000, "zu_ucb1") == pytest.approx((0.68, 3.14), abs=0.005)
    assert T.probe_spanne(100000, "zu_ts") == pytest.approx((3.2, 19.0), abs=0.05)
    assert min(T.probe_spanne(t, "zu_schranke")[0] for t in (10000, 100000)) == pytest.approx(0.51, abs=0.005)
    assert max(T.probe_spanne(t, "zu_schranke")[1] for t in (10000, 100000)) == pytest.approx(0.72, abs=0.005)


def test_harte_instanz():
    zeilen = T.hart_zeilen()
    assert len(zeilen) == 6
    assert (min(z["zu_ucb1"] for z in zeilen), max(z["zu_ucb1"] for z in zeilen)) == pytest.approx((0.94, 1.05), abs=0.006)
    assert (min(z["zu_ts"] for z in zeilen), max(z["zu_ts"] for z in zeilen)) == pytest.approx((1.24, 1.67), abs=0.006)
    assert (min(z["zu_schranke"] for z in zeilen), max(z["zu_schranke"] for z in zeilen)) == pytest.approx((0.33, 0.38), abs=0.005)


def test_lernrate_und_horizont():
    faktoren = {z["faktor"]: z["regret"] for z in T.eta_zeilen() if z["horizont"] == 1.0}
    assert [faktoren[f] for f in C.ETA_FAKTOREN] == pytest.approx([594, 416, 277, 221, 270, 406, 529], abs=1)
    horizonte = {z["horizont"]: z["regret"] for z in T.eta_zeilen() if z["faktor"] == 1.0}
    assert [horizonte[h] for h in (0.01, 0.1, 10.0, 100.0)] == pytest.approx([452, 242, 538, 727], abs=1)
    assert T.gleichverteilung_regret() == pytest.approx(800)
    assert min(faktoren, key=faktoren.get) == 2.0
    # außerhalb der Einstellung aus Satz 11.2 kann der Pseudo-Regret (also erst recht der Regret im Rückblick) über der Schranke liegen
    b = E.schranke(C.ETA_T, C.ETA_K)
    assert b == pytest.approx(401, abs=0.5)
    assert [f for f in C.ETA_FAKTOREN if faktoren[f] > b] == [0.25, 0.5, 8.0, 16.0] and [h for h, r in horizonte.items() if r > b] == [0.01, 10.0, 100.0]


def test_zwei_regret_masse():
    m = T.zwei_masse()
    assert [m[n]["differenz"] for n in ("ucb1_min", "ts", "exp3")] == pytest.approx([3.80, 3.93, 3.81], abs=0.02)
    assert [m[n]["pseudo"] for n in ("ucb1_min", "ts", "exp3")] == pytest.approx([4.45, 4.41, 4.45], abs=0.02)
    assert max(m[n]["pseudo"] for n in m) - min(m[n]["pseudo"] for n in m) < 0.1 < min(m[n]["differenz"] for n in m)


# --- Handrechnung und App ------------------------------------------------------------------------------------------------------------------------

def test_beispiel_von_hand_regret_17_zwanzigstel():
    tab = np.array([[0, 1], [0, 1]])
    assert 2 - E.exp3_erwarteter_ertrag(tab, math.log(2)) == pytest.approx(17 / 20, abs=1e-12)


def test_falle_von_hand_reihum_bei_zwei_stationen():
    alg = A.UCB1(1, 2, "min")
    zuege = []
    for t in range(6):
        a = alg.choose(t)
        zuege.append(int(a[0]) + 1)
        alg.update(a, np.zeros(1))
    assert zuege == [1, 2, 1, 2, 1, 2]
    assert G.spiele(A.UCB1(1, 2, "min"), Tb.falle(7, 2), [7]).regret[0, 0] == 7 - 3


def test_zahlen_der_vorgabe_regler_und_presets():
    """Die Standardwerte, die README und App nennen."""
    assert C.TABELLE_SEED == 2026 and C.TABELLE_LAEUFE == 100 and C.TABELLE_LAEUFE_MISCHUNG == 20 and C.ZWEI_LAEUFE == 2000
    assert (C.S_LINEAR, C.S_SUBLINEAR, C.R_MIN) == (0.9, 0.75, 5.0)
    assert max(C.ZEITEN_LANG) == 100000 and max(C.T_WERTE) == 10000 and C.K_MAX == 10
    s = ev.analysiere(ev.Settings())
    assert s["kurven"]["ucb1"].ende == 6667 and s["kurven"]["ts"].ende == pytest.approx(24, abs=3) and s["kurven"]["exp3"].ende == pytest.approx(7, abs=4)
    assert s["schranke"] == pytest.approx(257, abs=0.5)


def test_preset_werte_in_der_readme():
    los = ev.analysiere(ev.Settings(**C.PRESETS["Gleiche Folge, Los statt Index"]))["kurven"]["ucb1"]
    assert los.ende == pytest.approx(181, abs=3)
    gezielt = ev.analysiere(ev.Settings(**C.PRESETS["30 Prozent gezielt"]))["kurven"]
    assert gezielt["ucb1"].ende == pytest.approx(2162, abs=20) and gezielt["ts"].ende == pytest.approx(78, abs=8) and gezielt["exp3"].ende == pytest.approx(108, abs=10)
    zufall = ev.analysiere(ev.Settings(**C.PRESETS["Reiner Zufall"]))["kurven"]
    assert zufall["ucb1"].ende == pytest.approx(310, abs=8) and zufall["ts"].ende == pytest.approx(68, abs=6) and zufall["exp3"].ende == pytest.approx(262, abs=10)
