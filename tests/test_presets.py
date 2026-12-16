"""Presets: jedes setzt nur bekannte Größen und zeigt den Befund, den sein Name verspricht (Werte mit Toleranz, Verdikt-Art exakt)."""

import pytest

import bge_constants as C
import bge_evaluation as ev
import bge_presets as P
import bge_verdicts as V

pytestmark = pytest.mark.usefixtures("einmal_rechnen")


def _erg(name):
    s = ev.Settings(**C.PRESETS[name])
    return s, ev.analysiere(s)


def test_presets_kennen_nur_regler_der_app():
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert name in C.PRESET_HELP


def test_das_erste_preset_ist_der_standardfall():
    erstes = next(iter(C.PRESETS.values()))
    s, d = ev.Settings(**erstes), ev.Settings()
    assert s == d


def test_falle():
    s, e = _erg("UCB1 in der Falle")
    assert e["kurven"]["ucb1"].ende == 6667
    assert V.verdikt_ucb1(s, e)[0] == "warning"
    assert V.verdikt_exp3(s, e)[0] == "success"
    assert e["kurven"]["ts"].ende < 100 and e["kurven"]["exp3"].ende < 100


def test_los_entkommt():
    s, e = _erg("Gleiche Folge, Los statt Index")
    k = e["kurven"]["ucb1"]
    assert k.ende == pytest.approx(181, rel=0.1) and k.art == "sublinear"
    assert V.verdikt_ucb1(s, e)[0] == "success"


def test_abwechselnd_falsche_phase():
    s, e = _erg("Abwechselnd, falsche Phase")
    assert e["kurven"]["ucb1"].ende == -5000 and e["kurven"]["ucb1"].art == "kein"
    assert V.verdikt_ucb1(s, e)[0] == "success"


def test_dreissig_prozent_gezielt():
    s, e = _erg("30 Prozent gezielt")
    k = e["kurven"]["ucb1"]
    assert k.art == "linear" and k.ende == pytest.approx(2162, rel=0.05)
    assert V.verdikt_ucb1(s, e)[0] == "warning"
    assert e["kurven"]["ts"].art == "sublinear"


def test_reiner_zufall():
    s, e = _erg("Reiner Zufall")
    kurven = e["kurven"]
    assert kurven["exp3"].ende == pytest.approx(262, rel=0.1) and kurven["ts"].ende == pytest.approx(68, rel=0.15)
    assert kurven["exp3"].ende > 3 * kurven["ts"].ende and kurven["exp3"].ende < e["schranke"]
    assert V.verdikt_ucb1(s, e)[0] == "success" and V.verdikt_exp3(s, e)[0] == "success"
