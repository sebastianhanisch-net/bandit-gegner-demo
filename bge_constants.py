"""Regler-Grenzen, feste Annahmen, Namen, Farben und Presets."""

GEGNER = ("zufall", "bloecke", "einer", "falle", "mischung")
GEGNER_NAMEN = {
    "zufall": "Zufall (jede Station hat eine feste Rate)",
    "bloecke": "Abwechselnde Blöcke (2 Stationen)",
    "einer": "Reihum zahlt nur eine Station",
    "falle": "Aus UCB1 berechnet (Falle)",
    "mischung": "Zufall plus gezielte Runden",
}
DEFAULT_GEGNER = 3

K_MIN, K_MAX, DEFAULT_K = 2, 10, 3
DELTAS = (0.05, 0.1, 0.2)
DEFAULT_DELTA = 0.1
Q_MIN, Q_MAX, Q_SCHRITT, DEFAULT_Q = 0, 100, 5, 15           # Anteil gezielter Runden in Prozent
BLOCKLAENGEN = (1, 5, 50, 500)
DEFAULT_BLOCKLAENGE = 1
T_WERTE = (1000, 2000, 5000, 10000)
DEFAULT_T = 10000
RUNS_MIN, RUNS_MAX, RUNS_SCHRITT, DEFAULT_RUNS = 10, 100, 10, 40
TIE_NAMEN = {"min": "kleinster Index", "max": "größter Index", "zufall": "Los"}
TIE_WERTE = ("min", "max", "zufall")
DEFAULT_TIE = 0
ETA_FAKTOREN = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_ETA = 1.0
HORIZONT_FAKTOREN = (0.01, 0.1, 1.0, 10.0, 100.0)
DEFAULT_HORIZONT = 1.0
SEED_MAX, DEFAULT_SEED = 999999, 1

ALGORITHMEN = ("ucb1", "ts", "exp3")
ALG_NAMEN = {"ucb1": "UCB1", "ts": "Thompson", "exp3": "EXP3"}
FARBEN = {"ucb1": "#1f77b4", "ts": "#ff7f0e", "exp3": "#2ca02c", "schranke": "#2ca02c", "falle": "#1f77b4"}

# Urteilsregel: Steigung s = log10(R(T) / R(T/10)); linear s >= 0,9, sublinear s <= 0,75, sonst unklar. Unter R_MIN wird nichts gewertet.
S_LINEAR = 0.9
S_SUBLINEAR = 0.75
R_MIN = 5.0

PRESETS = {
    "UCB1 in der Falle": {"gegner": 3, "k": 3, "t": 10000, "runs": 40, "seed": 1},
    "Gleiche Folge, Los statt Index": {"gegner": 3, "k": 3, "t": 10000, "tie": 2, "runs": 40, "seed": 1},
    "Abwechselnd, falsche Phase": {"gegner": 1, "laenge": 1, "phase": False, "t": 10000, "runs": 40, "seed": 1},
    "30 Prozent gezielt": {"gegner": 4, "k": 3, "delta": 0.1, "q": 30, "t": 10000, "runs": 40, "seed": 1},
    "Reiner Zufall": {"gegner": 0, "k": 5, "delta": 0.1, "t": 10000, "runs": 40, "seed": 1},
}
PRESET_HELP = {
    "UCB1 in der Falle": "Die Folge wird aus UCB1 (kleinster Index) berechnet: UCB1 bekommt nie etwas.",
    "Gleiche Folge, Los statt Index": "Dieselbe Folge, aber UCB1 entscheidet Gleichstände per Los: die Falle trifft viel schwächer.",
    "Abwechselnd, falsche Phase": "Zwei Stationen zahlen abwechselnd, mit der für UCB1 günstigen Phase: UCB1 gewinnt gegen die beste feste Station.",
    "30 Prozent gezielt": "Zufall, aber 30 Prozent der Runden sind gegen UCB1 gezielt.",
    "Reiner Zufall": "Kein Gegner: fünf Stationen mit festen Raten. Hier verschenkt EXP3 ein Mehrfaches von Thompson.",
}

# Vorgerechnete Tabelle (tools/bge_tabellen.py)
TABELLE_DATEI = "bge_tabellen.json"
SEEDS_DATEI = "bge_seeds.json"                       # Seed-Probe (tools/bge_seeds.py)
PROBE_SEEDS = (1, 2, 3, 4, 5, 6, 7, 8)
PROBE_Q = {0.1: (0.1, 0.15), 0.2: (0.15, 0.2)}       # Mischung: je Δ der letzte nicht lineare und der erste lineare Wert des Gitters
TABELLE_SEED = 2026
TABELLE_LAEUFE = 100          # Läufe bei festen und bei Zufallstabellen
TABELLE_LAEUFE_MISCHUNG = 20  # Tabellen je (D, q) der Mischung
ZEITEN_LANG = (100, 1000, 10000, 100000)
ZEITEN_MISCHUNG = (1000, 10000, 100000)
ZEITEN_SCHWACH = (100, 1000, 10000)
FALLE_K = (2, 3, 5, 10)
ZUFALL_K = (2, 5, 10)
MISCHUNG_K = 3
MISCHUNG_DELTAS = (0.1, 0.2)
MISCHUNG_Q = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)
HART_T = (1000, 10000)
ETA_K, ETA_DELTA, ETA_T = 5, 0.1, 10000
ETA_HORIZONTE = (0.01, 0.1, 10.0, 100.0)
ZWEI_K, ZWEI_DELTA, ZWEI_T, ZWEI_LAEUFE = 10, 0.05, 100, 2000
