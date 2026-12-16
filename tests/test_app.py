"""AppTest-Rauchtests: jeder Gegner, jedes Preset, jeder Regler an beiden Grenzen, der Permalink, der Seed-Button und die Abschnitte."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import bge_constants as C
import bge_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
pytestmark = pytest.mark.usefixtures("einmal_rechnen")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(at) -> str:
    return " ".join(e.value for art in ("success", "info", "warning", "error") for e in getattr(at, art))


def test_start_zeigt_die_falle_mit_exakter_zahl():
    at = _app()
    assert at.metric[0].label == "Regret UCB1" and at.metric[0].value == "6667"
    assert "6667 = T − ⌊T/K⌋" in _texte(at)
    assert not at.error


@pytest.mark.parametrize("gegner", range(len(C.GEGNER)))
def test_jeder_gegner_rechnet_ohne_fehler(gegner):
    at = _app()
    at.sidebar.selectbox(key="gegner_select").set_value(gegner).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error and at.success.values + at.info.values + at.warning.values
    sichtbar = {w.key for art in ("slider", "select_slider", "selectbox", "toggle") for w in getattr(at.sidebar, art)}
    art = C.GEGNER[gegner]
    assert ("k_slider" in sichtbar) == (art != "bloecke")
    assert ("delta_slider" in sichtbar) == (art in ("zufall", "mischung"))
    assert ("q_slider" in sichtbar) == (art == "mischung")
    assert ("laenge_select" in sichtbar) == (art == "bloecke")
    assert ("phase_toggle" in sichtbar) == (art in ("bloecke", "einer"))


@pytest.mark.usefixtures("klein_rechnen")
def test_ausgeblendete_regler_behalten_ihren_wert():
    at = _app()
    at.sidebar.slider(key="k_slider").set_value(7).run()
    at.sidebar.selectbox(key="gegner_select").set_value(1).run()
    assert not [w for w in at.sidebar.slider if w.key == "k_slider"]
    at.sidebar.selectbox(key="gegner_select").set_value(4).run()
    assert at.sidebar.slider(key="k_slider").value == 7


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception and not at.error


def test_los_statt_index_entkommt_der_falle():
    at = _app()
    at.sidebar.button(key="preset_Gleiche Folge, Los statt Index").click().run()
    assert int(at.metric[0].value) < 1000 and "gegen 6667 mit kleinstem Index" in _texte(at)


def test_abwechselnd_in_der_falschen_phase_gewinnt_ucb1():
    at = _app()
    at.sidebar.button(key="preset_Abwechselnd, falsche Phase").click().run()
    assert at.metric[0].value == "-5000" and "mindestens so viel Ertrag" in _texte(at)


def _grenzen_setzen(at, oben: bool):
    for key in ("k_slider", "runs_slider"):
        w = at.sidebar.slider(key=key)
        w.set_value(P.SETTING_SPECS[key].hi if oben else P.SETTING_SPECS[key].lo)
    for key in ("eta_slider", "horizont_slider", "t_slider"):
        werte = {"eta_slider": C.ETA_FAKTOREN, "horizont_slider": C.HORIZONT_FAKTOREN, "t_slider": C.T_WERTE}[key]
        at.sidebar.select_slider(key=key).set_value(werte[-1] if oben else werte[0])
    at.sidebar.selectbox(key="tie_select").set_value(len(C.TIE_WERTE) - 1 if oben else 0)
    at.sidebar.number_input(key="seed_input").set_value(C.SEED_MAX if oben else 0)


@pytest.mark.parametrize("oben", [False, True])
def test_alle_regler_am_rand(oben):
    at = _app()
    at.sidebar.selectbox(key="gegner_select").set_value(4).run()
    _grenzen_setzen(at, oben)
    at.sidebar.slider(key="q_slider").set_value(C.Q_MAX if oben else C.Q_MIN)
    at.sidebar.select_slider(key="delta_slider").set_value(C.DELTAS[-1] if oben else C.DELTAS[0])
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error


@pytest.mark.parametrize("laenge", [C.BLOCKLAENGEN[0], C.BLOCKLAENGEN[-1]])
@pytest.mark.parametrize("phase", [False, True])
@pytest.mark.usefixtures("klein_rechnen")
def test_bloecke_an_den_raendern(laenge, phase):
    at = _app()
    at.sidebar.selectbox(key="gegner_select").set_value(1).run()
    at.sidebar.selectbox(key="laenge_select").set_value(laenge)
    at.sidebar.toggle(key="phase_toggle").set_value(phase)
    at.run()
    assert not at.exception and not at.error


@pytest.mark.usefixtures("klein_rechnen")
def test_seed_button_und_delta_radio():
    at = _app()
    vorher = at.sidebar.number_input(key="seed_input").value
    next(b for b in at.sidebar.button if b.label.startswith("🎲")).click().run()
    assert not at.exception and at.sidebar.number_input(key="seed_input").value != vorher
    at.radio(key="delta_schwelle").set_value(C.MISCHUNG_DELTAS[-1]).run()
    assert not at.exception and "Bei Δ = 0,20" in _texte(at)


def test_zufall_zeigt_beide_regret_masse():
    at = _app()
    at.sidebar.button(key="preset_Reiner Zufall").click().run()
    assert any("Ihre Einstellung" in m.value for m in at.markdown)
    assert "Schranke" in _texte(at)


def test_abschnitte_und_expander_sind_da():
    at = _app()
    titel = [s.value for s in at.subheader]
    for wort in ("linear", "Folgen schaden", "EXP3 im reinen Zufall", "Regret-Maße", "Annahmen enden"):
        assert any(wort in t for t in titel), wort
    assert {e.label for e in at.expander} >= {"So ist die Demo aufgebaut", "📐 Mathematische Formulierung", "🧮 Beispiel von Hand: EXP3 über zwei Runden"}


@pytest.mark.usefixtures("klein_rechnen")
def test_permalink_setzt_die_regler():
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in {"g": "4", "k": "4", "delta": "0.2", "q": "40", "t": "2000", "tie": "2", "eta": "4", "h": "0.1", "runs": "20", "seed": "11"}.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception
    assert at.sidebar.selectbox(key="gegner_select").value == 4
    assert at.sidebar.slider(key="k_slider").value == 4 and at.sidebar.slider(key="q_slider").value == 40
    assert at.sidebar.select_slider(key="delta_slider").value == 0.2
    assert at.sidebar.select_slider(key="t_slider").value == 2000 and at.sidebar.selectbox(key="tie_select").value == 2
    assert at.sidebar.select_slider(key="eta_slider").value == 4.0 and at.sidebar.select_slider(key="horizont_slider").value == 0.1
    assert at.sidebar.slider(key="runs_slider").value == 20 and at.sidebar.number_input(key="seed_input").value == 11


@pytest.mark.usefixtures("klein_rechnen")
def test_permalink_begrenzt_und_ueberspringt_unsinn():
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in {"g": "99", "k": "1000", "t": "nan", "runs": "-5", "eta": "abc"}.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception
    assert at.sidebar.selectbox(key="gegner_select").value == len(C.GEGNER) - 1
    assert at.sidebar.slider(key="k_slider").value == C.K_MAX and at.sidebar.slider(key="runs_slider").value == C.RUNS_MIN
    assert at.sidebar.select_slider(key="t_slider").value == C.DEFAULT_T and at.sidebar.select_slider(key="eta_slider").value == C.DEFAULT_ETA
