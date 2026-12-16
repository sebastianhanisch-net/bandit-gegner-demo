"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

K, Δ, q, Blocklänge und Phase stehen nur da, wenn der gewählte Gegner sie benutzt. Für sie gilt das KEPT-Muster (DEMO-PLAYBOOK §3): Permalink und Preset schreiben den Wert nur in einen Ablageschlüssel,
der Regler liest ihn unmittelbar vor dem Zeichnen (`seed_widget`)."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import bge_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: float | None = None
    hi: float | None = None


def _naechster(werte):
    """Auf den nächsten erlaubten Wert einrasten (kleinerer Wert bei Gleichstand)."""
    def cast(value):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(value)
        return min(werte, key=lambda w: (abs(w - x), w))
    return cast


def _raster(lo, hi, schritt):
    def cast(value):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(value)
        x = min(hi, max(lo, x))
        return int(lo + math.floor((x - lo) / schritt + 0.5) * schritt)
    return cast


def _ja_nein(value):
    text = str(value).strip().lower()
    if text in ("1", "true", "ja"):
        return True
    if text in ("0", "false", "nein"):
        return False
    raise ValueError(value)


SETTING_SPECS = {
    "gegner_select": SettingSpec("g", int, C.DEFAULT_GEGNER, 0, len(C.GEGNER) - 1),
    "k_slider": SettingSpec("k", int, C.DEFAULT_K, C.K_MIN, C.K_MAX),
    "delta_slider": SettingSpec("delta", _naechster(C.DELTAS), C.DEFAULT_DELTA, C.DELTAS[0], C.DELTAS[-1]),
    "q_slider": SettingSpec("q", _raster(C.Q_MIN, C.Q_MAX, C.Q_SCHRITT), C.DEFAULT_Q, C.Q_MIN, C.Q_MAX),
    "laenge_select": SettingSpec("b", _naechster(C.BLOCKLAENGEN), C.DEFAULT_BLOCKLAENGE, C.BLOCKLAENGEN[0], C.BLOCKLAENGEN[-1]),
    "phase_toggle": SettingSpec("phase", _ja_nein, False),
    "t_slider": SettingSpec("t", _naechster(C.T_WERTE), C.DEFAULT_T, C.T_WERTE[0], C.T_WERTE[-1]),
    "tie_select": SettingSpec("tie", int, C.DEFAULT_TIE, 0, len(C.TIE_WERTE) - 1),
    "eta_slider": SettingSpec("eta", _naechster(C.ETA_FAKTOREN), C.DEFAULT_ETA, C.ETA_FAKTOREN[0], C.ETA_FAKTOREN[-1]),
    "horizont_slider": SettingSpec("h", _naechster(C.HORIZONT_FAKTOREN), C.DEFAULT_HORIZONT, C.HORIZONT_FAKTOREN[0], C.HORIZONT_FAKTOREN[-1]),
    "runs_slider": SettingSpec("runs", _raster(C.RUNS_MIN, C.RUNS_MAX, C.RUNS_SCHRITT), C.DEFAULT_RUNS, C.RUNS_MIN, C.RUNS_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"gegner": "gegner_select", "k": "k_slider", "delta": "delta_slider", "q": "q_slider", "laenge": "laenge_select", "phase": "phase_toggle", "t": "t_slider",
               "tie": "tie_select", "eta": "eta_slider", "horizont": "horizont_slider", "runs": "runs_slider", "seed": "seed_input"}
# Regler, die je nach Gegner ausgeblendet sind: der zuletzt gewählte Wert bleibt in KEPT erhalten
KEPT = {key: f"_kept_{key}" for key in ("k_slider", "delta_slider", "q_slider", "laenge_select", "phase_toggle")}


def wert(state_key):
    """Aktueller Wert eines Reglers, auch wenn er gerade ausgeblendet ist."""
    if state_key in st.session_state:
        return st.session_state[state_key]
    if state_key in KEPT and KEPT[state_key] in st.session_state:
        return st.session_state[KEPT[state_key]]
    return SETTING_SPECS[state_key].default


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def seed_widget(state_key):
    """Vor dem Zeichnen eines ausblendbaren Reglers: fehlt sein Zustand, kommt der zuletzt gewählte (oder der Standard-)Wert."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)


def merke(state_key, value):
    st.session_state[KEPT[state_key]] = value


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[KEPT.get(state_key, state_key)] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            if isinstance(value, bool):
                value = int(value)
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler (auch ausgeblendete, dort über KEPT); ein Preset ohne Eintrag meint den Standardwert."""
    for key, state_key in PRESET_KEYS.items():
        value = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)
        if state_key in KEPT:
            st.session_state[KEPT[state_key]] = value
            st.session_state.pop(state_key, None)
        else:
            st.session_state[state_key] = value


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos, über alle Regler aus SETTING_SPECS)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(wert(state_key) == preset.get(preset_key_of[state_key], spec.default) for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
