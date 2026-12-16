"""Rechnet die vorgerechnete Tabelle bge_tabellen.json (alle Zellen aus bge_zellen.alle_zellen, Zufalls-Seed 2026).

Aufruf (im Demo-Ordner):  python tools/bge_tabellen.py [--prozesse N]
Die Rechnung ist über den zählerbasierten Zufall unabhängig von der Aufteilung auf Prozesse; die Suite rechnet Stichproben nach (tests/test_tabelle.py)."""

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

import bge_constants as C  # noqa: E402
import bge_zellen as Z  # noqa: E402


def rechne(aufgabe):
    gruppe, schluessel, spec, zeiten = aufgabe
    t0 = time.perf_counter()
    zelle = Z.rechne_zelle(spec, zeiten)
    return gruppe, schluessel, zelle, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prozesse", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    t0 = time.perf_counter()
    zellen = Z.alle_zellen()
    aufgaben = [(g, s, spec, zeiten) for g, teil in zellen.items() for s, (spec, zeiten) in teil.items()]
    # große Zellen zuerst
    aufgaben.sort(key=lambda a: -(a[2]["laeufe"] * max(a[3]) * a[2]["K"]))
    ergebnis = {g: {} for g in zellen}
    with ProcessPoolExecutor(max_workers=args.prozesse) as pool:
        offen = [pool.submit(rechne, a) for a in aufgaben]
        for i, f in enumerate(as_completed(offen)):
            g, s, zelle, dauer = f.result()
            ergebnis[g][s] = zelle
            print(f"{i + 1}/{len(aufgaben)} {g}/{s} in {dauer:.0f} s, gesamt {time.perf_counter() - t0:.0f} s", flush=True)
    daten = {
        "meta": {"seed": C.TABELLE_SEED, "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "system": platform.system()},
        **{g: {s: ergebnis[g][s] for s in zellen[g]} for g in zellen},
    }
    (ROOT / C.TABELLE_DATEI).write_text(json.dumps(daten, separators=(",", ":")), encoding="utf-8")
    print(f"fertig: {len(aufgaben)} Zellen in {time.perf_counter() - t0:.0f} s, {(ROOT / C.TABELLE_DATEI).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
