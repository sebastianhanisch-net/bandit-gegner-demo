"""Verdikt- und Hinweistexte: reine Funktionen an handgesetzten Werten (Schwellen und jede Zahl im Text), dazu die Fälle Gleichstand und Regret 0."""

import numpy as np

import bge_evaluation as ev
import bge_verdicts as V


def _kurve(ende, frueh, se=0.0, laeufe=1):
    art, s = ev.steigung(frueh, ende)
    z = np.array([1, 2])
    return ev.Kurve(z, z * 0.0, z * 0.0, None, frueh, ende, se, None, art, s, laeufe)


def _erg(ucb=(6667, 667), ts=(30, 10), exp3=(10, 5), se_exp3=0.0, schranke=100.0, T=10000, K=3):
    return {"K": K, "T": T, "schranke": schranke, "falle": T - T // K,
            "kurven": {"ucb1": _kurve(*ucb), "ts": _kurve(*ts), "exp3": _kurve(exp3[0], exp3[1], se_exp3, 40)}}


def test_zahlenformat():
    assert V.zahl(6667) == "6667"
    assert V.zahl(10000) == "10.000"
    assert V.zahl(-0.2) == "0"
    assert V.zahl(1234.5, 1) == "1234,5"
    assert V.zahl(12345.25, 2) == "12.345,25"
    assert V.zahl(None) == "–"
    assert V.prozent(0.066667, 2) == "6,67 %"


def test_falle_mit_kleinstem_index_nennt_die_exakte_zahl():
    art, text = V.verdikt_ucb1(ev.Settings(gegner=3, k=3, tie=0), _erg())
    assert art == "warning"
    assert "6667 = T − ⌊T/K⌋ = 10.000 − 3333" in text and "nie etwas" in text


def test_falle_mit_kleinstem_index_behauptet_nichts_bei_abweichung():
    art, text = V.verdikt_ucb1(ev.Settings(gegner=3, k=3, tie=0), _erg(ucb=(500, 100)))
    assert art == "info" and "sollte" in text


def test_falle_mit_los_unterscheidet_linear_negativ_und_sonst():
    s = ev.Settings(gegner=3, k=3, tie=2)
    art, text = V.verdikt_ucb1(s, _erg(ucb=(1000, 100)))
    assert art == "info" and "linear" in text and "Los" in text and "nur diese Strecke" in text
    art, text = V.verdikt_ucb1(s, _erg(ucb=(660, 100)))
    assert art == "info" and "unklar" in text
    art, text = V.verdikt_ucb1(s, _erg(ucb=(-5, -1)))
    assert art == "success" and "besser als jede feste Station" in text
    art, text = V.verdikt_ucb1(s, _erg(ucb=(68, 40)))
    assert art == "success" and "gegen 6667 mit kleinstem Index" in text


def test_ucb1_allgemein_je_art():
    s = ev.Settings(gegner=0)
    art, text = V.verdikt_ucb1(s, _erg(ucb=(1000, 100)))
    assert art == "info" and "Anlauf, kein Gegner" in text
    assert V.verdikt_ucb1(ev.Settings(gegner=4), _erg(ucb=(1000, 100)))[0] == "warning"
    assert V.verdikt_ucb1(s, _erg(ucb=(300, 100)))[0] == "success"
    assert V.verdikt_ucb1(s, _erg(ucb=(660, 100)))[0] == "info"
    art, text = V.verdikt_ucb1(s, _erg(ucb=(-100, -10)))
    assert art == "success" and "mindestens so viel Ertrag" in text
    art, text = V.verdikt_ucb1(s, _erg(ucb=(0, 0)))
    assert art == "success"
    art, text = V.verdikt_ucb1(s, _erg(ucb=(4.0, 3.0)))
    assert art == "info" and "zu klein" in text
    art, text = V.verdikt_ucb1(s, _erg(ucb=(94, 3.0), T=1000))
    assert art == "info" and "Regret 94 nach 1000 Runden" in text and "Nach 100 Runden lag er noch unter 5" in text and "zu klein" not in text


def test_mischung_nahe_der_schwelle_warnt_nicht():
    steil = dict(ucb=(1000, 100))
    for q, delta, wort in ((0, 0.1, "Anlauf, kein Gegner"), (5, 0.1, "nicht über der Schwelle"), (5, 0.2, "nicht über der Schwelle"), (10, 0.1, "knapp über der Schwelle"), (5, 0.05, "knapp über der Schwelle")):
        art, text = V.verdikt_ucb1(ev.Settings(gegner=4, q=q, delta=delta), _erg(**steil))
        assert art == "info" and wort in text, (q, delta)
    for q, delta in ((15, 0.1), (30, 0.1), (10, 0.05)):
        assert V.verdikt_ucb1(ev.Settings(gegner=4, q=q, delta=delta), _erg(**steil))[0] == "warning", (q, delta)


def test_falle_verweist_nur_bei_den_k_der_tabelle_auf_die_tabelle():
    assert "Tabelle unten" in V.verdikt_ucb1(ev.Settings(gegner=3, k=3, tie=2), _erg(ucb=(1000, 100), K=3))[1]
    assert "Tabelle unten" not in V.verdikt_ucb1(ev.Settings(gegner=3, k=7, tie=2), _erg(ucb=(1000, 100), K=7))[1]


def test_exp3_verdikt_unter_knapp_und_ueber_der_schranke():
    s = ev.Settings()
    art, text = V.verdikt_exp3(s, _erg(exp3=(60, 20), schranke=100.0))
    assert art == "success" and "Anteil 60 %" in text
    art, text = V.verdikt_exp3(s, _erg(exp3=(105, 20), se_exp3=5.0, schranke=100.0))
    assert art == "info" and "zwei Standardfehlern" in text
    art, text = V.verdikt_exp3(s, _erg(exp3=(150, 20), se_exp3=5.0, schranke=100.0))
    assert art == "warning" and "deutlich darüber" in text
    art, text = V.verdikt_exp3(s, _erg(exp3=(-20, -5), schranke=100.0))
    assert art == "success" and "Regret ≤ 0" in text


def test_exp3_verdikt_behauptet_die_schranke_nicht_bei_anderer_lernrate_oder_horizont():
    for s in (ev.Settings(eta=4.0), ev.Settings(horizont=0.1)):
        art, text = V.verdikt_exp3(s, _erg(exp3=(150, 20), schranke=100.0))
        assert art == "info" and "nur für die Lernrate" in text and "Schranke bleibt" not in text


def test_thompson_nennt_keine_garantie_nur_bei_festen_folgen():
    assert "keine Garantie" in V.verdikt_thompson(ev.Settings(gegner=3), _erg())[1]
    assert "Garantie" not in V.verdikt_thompson(ev.Settings(gegner=0), _erg())[1]


def test_schwelle_nennt_das_erste_durchgehend_lineare_q():
    zeilen = [{"q": q, "art": a, "s": sv} for q, a, sv in ((0.0, "sublinear", 0.1), (0.1, "sublinear", 0.5), (0.15, "linear", 0.98), (0.3, "linear", 1.0))]
    art, text = V.verdikt_schwelle(0.1, zeilen)
    assert art == "info" and "spätestens ab q = 0,15 linear" in text and "q = 0,10 (oberhalb der Schwelle)" in text and "zeigt das Gitter nicht" in text and "-fache" not in text
    art, text = V.verdikt_schwelle(0.1, [dict(z, art="sublinear") for z in zeilen])
    assert "bei keinem q" in text


def test_preis_nennt_beide_vergleiche():
    p = {"seeds": (2026, 1, 8), "von": 9, "ts_10k": (7, 8), "ts_100k": (9, 9), "ucb_100k": (1, 2), "spanne_ts": (3.74, 18.77), "spanne_ucb": (0.71, 3.03)}
    art, text = V.verdikt_preis(p)
    assert art == "info" and "Zufalls-Seeds 2026 und 1 bis 8" in text and "in 7 bis 8 von 9 Instanzen bei T = 10.000 und in 9 bei T = 100.000" in text
    assert "3,7- bis 18,8-fache" in text and "zwischen 0,71 und 3,03" in text and "in 1 bis 2 von 9" in text
