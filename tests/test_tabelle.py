"""Die vorgerechnete Tabelle: vollständig, und Stichproben werden mit denselben Funktionen nachgerechnet (kurze Horizonte sind vorn gleich)."""

import pytest

import bge_constants as C
import bge_tabelle as T
import bge_zellen as Z

ZELLEN = Z.alle_zellen()


def test_jede_zelle_steht_in_der_datei_mit_allen_horizonten():
    for gruppe, teil in ZELLEN.items():
        assert set(T.lade()[gruppe]) == set(teil), gruppe
        for schluessel, (spec, zeiten) in teil.items():
            z = T.zelle(gruppe, schluessel)
            assert z["T"] == sorted(zeiten)
            for n in spec["algorithmen"]:
                assert len(z[n]["r"]) == len(zeiten) and ((z[n]["p"] is None) == (spec["gegner"] != "zufall"))
    assert T.lade()["meta"]["seed"] == C.TABELLE_SEED


def test_die_seed_probe_ist_vollstaendig():
    probe = Z.seed_zellen()
    assert set(T.lade_seeds()) == {str(s) for s in C.PROBE_SEEDS}
    for seed in C.PROBE_SEEDS:
        for gruppe, teil in probe.items():
            assert set(T.lade_seeds()[str(seed)][gruppe]) == set(teil)
            for schluessel, (spec, zeiten) in teil.items():
                z = T.seed_zelle(gruppe, schluessel, seed)
                assert z["T"] == sorted(zeiten) and all(len(z[n]["r"]) == len(zeiten) for n in spec["algorithmen"])


def test_stichprobe_der_seed_probe_nachgerechnet():
    """Die knappste Zählung (K = 5, Δ = 0,05, T = 10.000, Seed 3) mit denselben Funktionen."""
    spec, _ = Z.seed_zellen()["zufall"]["K5_D0.05"]
    neu = Z.rechne_zelle(spec, (100, 1000, 10000), 3)
    z = T.seed_zelle("zufall", "K5_D0.05", 3)
    for n in spec["algorithmen"]:
        for i in range(3):
            assert neu[n]["p"][i][0] == pytest.approx(z[n]["p"][i][0], abs=max(0.5, 0.01 * abs(z[n]["p"][i][0])))


@pytest.mark.parametrize("gruppe,schluessel,zeiten", [
    ("falle", "K3", (100, 1000)), ("falle", "K10", (100, 1000)), ("schwach", "bloecke_b50_p0", (100, 1000)), ("schwach", "einer_K5_v0", (100, 1000)),
    ("mischung", "D0.1_q0.15", (1000, 10000)), ("mischung", "D0.2_q0.3", (1000,)), ("zufall", "K2_D0.2", (100, 1000)), ("zufall", "K10_D0.05", (100, 1000)),
    ("hart", "K5_T1000", (1000,)), ("eta", "eta2.0", (10000,)), ("eta", "horizont0.1", (10000,)), ("zwei", "ref", (100,)),
])
def test_stichprobe_nachgerechnet(gruppe, schluessel, zeiten):
    spec, _ = ZELLEN[gruppe][schluessel]
    neu = Z.rechne_zelle(spec, zeiten)
    z = T.zelle(gruppe, schluessel)
    for n in spec["algorithmen"]:
        for mass in ("r", "p"):
            if neu[n][mass] is None:
                continue
            for i, t in enumerate(sorted(zeiten)):
                soll = z[n][mass][z["T"].index(t)]
                assert neu[n][mass][i][0] == pytest.approx(soll[0], abs=max(0.5, 0.01 * abs(soll[0]))), (n, mass, t)
