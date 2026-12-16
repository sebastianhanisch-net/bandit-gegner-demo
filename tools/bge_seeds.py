"""Seed-Probe: die Aussagen mit Zählungen und am Übergang der Mischung für weitere Zufalls-Seeds, nach bge_seeds.json.

Aufruf (im Demo-Ordner):  python tools/bge_seeds.py [--prozesse N]
Zellen: die neun Zufallsinstanzen (UCB1, Thompson, EXP3; alle Horizonte) und die Mischung beiderseits des Übergangs zum linearen Wachstum (nur UCB1), je Seed."""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bge_constants as C  # noqa: E402
import bge_zellen as Z  # noqa: E402


def rechne(aufgabe):
    seed, gruppe, schluessel, spec, zeiten = aufgabe
    return seed, gruppe, schluessel, Z.rechne_zelle(spec, zeiten, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prozesse", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    t0 = time.perf_counter()
    zellen = Z.seed_zellen()
    aufgaben = [(seed, g, s, spec, zeiten) for seed in C.PROBE_SEEDS for g, teil in zellen.items() for s, (spec, zeiten) in teil.items()]
    aufgaben.sort(key=lambda a: -(a[3]["laeufe"] * max(a[4]) * a[3]["K"]))
    ergebnis = {str(seed): {g: {} for g in zellen} for seed in C.PROBE_SEEDS}
    with ProcessPoolExecutor(max_workers=args.prozesse) as pool:
        offen = [pool.submit(rechne, a) for a in aufgaben]
        for i, f in enumerate(as_completed(offen)):
            seed, g, s, zelle = f.result()
            ergebnis[str(seed)][g][s] = zelle
            print(f"{i + 1}/{len(aufgaben)} Seed {seed} {g}/{s}, gesamt {time.perf_counter() - t0:.0f} s", flush=True)
    daten = {str(seed): {g: {s: ergebnis[str(seed)][g][s] for s in zellen[g]} for g in zellen} for seed in C.PROBE_SEEDS}
    (ROOT / C.SEEDS_DATEI).write_text(json.dumps(daten, separators=(",", ":")), encoding="utf-8")
    print(f"fertig: {len(aufgaben)} Zellen in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
