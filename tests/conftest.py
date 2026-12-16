"""Gemeinsame Fixtures: die Mini-Tabelle, an der EXP3 und UCB1 von Hand geprüft werden (DEMO-PLAYBOOK §1b)."""

import dataclasses
import functools
import sys
from pathlib import Path

import numpy as np
import pytest
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bge_evaluation as ev  # noqa: E402

_gerechnet = functools.lru_cache(maxsize=None)(ev.analysiere)      # jede Einstellung je Testlauf nur einmal rechnen (ev.Settings ist unveränderlich)


def _ersetzen(monkeypatch, funktion):
    monkeypatch.setattr(ev, "analysiere", funktion)
    st.cache_resource.clear()                                      # sonst liefert die App das Ergebnis eines früheren Tests


@pytest.fixture
def einmal_rechnen(monkeypatch):
    """Die echte Live-Rechnung, über den Testlauf zwischengespeichert: für Tests, die Zahlen prüfen oder die Rechnung selbst an den Rändern."""
    _ersetzen(monkeypatch, _gerechnet)
    yield
    st.cache_resource.clear()


@pytest.fixture
def klein_rechnen(einmal_rechnen, monkeypatch):
    """Für reine Widget- und Layout-Tests, die keine Zahl prüfen: dieselbe Rechnung mit T = 1000 und 10 Läufen."""
    _ersetzen(monkeypatch, lambda s: _gerechnet(dataclasses.replace(s, t=1000, runs=10)))


@pytest.fixture
def station2_zahlt():
    """Zwei Stationen, zwei Runden, Station 2 zahlt immer: x = [[0, 1], [0, 1]]. Form (1, T, K)."""
    return np.array([[[0, 1], [0, 1]]], dtype=np.uint8)
