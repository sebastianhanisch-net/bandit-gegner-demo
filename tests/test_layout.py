"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben, jeder Regler hebt die Hervorhebung auf."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import bge_constants as C
import bge_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
pytestmark = pytest.mark.usefixtures("klein_rechnen")          # hier zählt nur, welche Regler und Knöpfe was tun
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "toggle", "checkbox", "text_input")
# Beim Gegner „Mischung“ (4) stehen K, Δ und q da; bei Blöcken (1) Blocklänge und Phase.
GEGNER_FUER = {"laenge_select": 1, "phase_toggle": 1, "delta_slider": 4, "q_slider": 4, "k_slider": 3}


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def _anderer_wert(key, regler):
    spec = P.SETTING_SPECS[key]
    if key == "phase_toggle":
        return not regler.value
    if key in ("gegner_select", "tie_select"):
        return 0 if regler.value != 0 else 1
    if key in ("delta_slider", "t_slider", "eta_slider", "horizont_slider", "laenge_select"):
        return spec.hi if regler.value != spec.hi else spec.lo
    return spec.hi if regler.value != spec.hi else spec.lo


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_erste_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    assert not at.exception


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    gesehen = set()
    for gegner in range(len(C.GEGNER)):
        at.sidebar.selectbox(key="gegner_select").set_value(gegner).run()
        gesehen |= {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    assert gesehen == set(P.SETTING_SPECS)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    if state_key in GEGNER_FUER:
        at.sidebar.selectbox(key="gegner_select").set_value(GEGNER_FUER[state_key]).run()
    regler = _regler(at, state_key)
    vorher = regler.value
    regler.set_value(_anderer_wert(state_key, regler)).run()
    assert not at.exception
    assert _regler(at, state_key).value != vorher
    assert "primary" not in _typen(at).values()
    name = next(iter(C.PRESETS))
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_ein_preset_setzt_jeden_regler_auch_den_ausgeblendeten(name):
    at = _app()
    at.sidebar.slider(key="k_slider").set_value(9)
    at.sidebar.slider(key="runs_slider").set_value(70)
    at.run()
    at.sidebar.selectbox(key="gegner_select").set_value(1).run()
    at.sidebar.toggle(key="phase_toggle").set_value(True).run()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception and _typen(at)[name] == "primary"
    preset_key_of = {state_key: key for key, state_key in P.PRESET_KEYS.items()}
    for state_key, spec in P.SETTING_SPECS.items():
        erwartet = C.PRESETS[name].get(preset_key_of[state_key], spec.default)
        wert = at.session_state[state_key] if state_key in at.session_state else at.session_state[P.KEPT[state_key]]
        assert wert == erwartet, (name, state_key)
