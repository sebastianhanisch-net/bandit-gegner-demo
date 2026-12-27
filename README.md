# Gegner statt Zufall: Bandits gegen eine festgelegte Folge – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-bandit-gegner-demo.streamlit.app/)**

Sechstes Stück der Reihe „Bandits: Entscheiden, während man lernt“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Wurzel ist die Demo
[Bandit](https://sebastianhanisch-bandit-demo.streamlit.app/) mit demselben Vehikel: **K Ladestationen**, jede liefert eine kurze (1) oder lange (0) Ladezeit. Hier werden die Ergebnisse aber nicht gewürfelt,
sondern als **Tabelle vor dem Spiel festgelegt**, notfalls von einem Gegner, der die Regel des Spielers kennt.

## Warum dieses Problem

UCB1 und Thompson Sampling setzen gewürfelte Belohnungen voraus. Wer das nicht garantieren kann, braucht ein Verfahren für **jede** vorab festgelegte Folge, hier **EXP3**. Die Demo zeigt, wen eine gegnerische
Folge trifft, wen nicht, und was der Schutz im reinen Zufall kostet.

**Die Kernbotschaft:** Gegen eine feste Tabelle, die das Verfahren kennt, verliert jedes **deterministische** Verfahren linear (Übung 11.2 bei Lattimore und Szepesvári): UCB1 mit festem Gleichstandsbruch (kleinster Index)
verliert gegen die aus ihm berechnete Folge genau T − ⌊T/K⌋. In der Mischung mit Zufall wird er nach der Überlegung ab einem Anteil gezielter Runden oberhalb der Schwelle Δ/(1+Δ) linear; gemessen (K = 3, bis T = 100.000) ist er es
spätestens ab q = 0,15 (Δ = 0,1) bzw. 0,2 (Δ = 0,2), knapp über der Schwelle (Δ = 0,1, q = 0,1) noch nicht. EXP3 liegt mit der Lernrate aus Satz 11.2 in allen 160 dafür gemessenen Zellen unter der Schranke √(2TK ln K). Im reinen Zufall
verschenkt es in den neun Instanzen mit festem Abstand ab T = 10.000 zwischen 0,53 und 0,70 dieser Schranke. Wie viel mehr als andere das ist, hängt am Vergleich: gegen Thompson bei T = 100.000 in allen neun Instanzen mindestens doppelt so viel,
gegen UCB1 nur in 1 bis 2 von neun (Verhältnis 0,68 bis 3,15, je nach Instanz und Zufalls-Seed).

## Modell

* **Gegner (oblivious):** eine Tabelle x ∈ {0,1}^(T×K), vor dem Spiel festgelegt. Fünf Arten: **Zufall** (Station 1 mit Rate 0,5, alle anderen 0,5 − Δ), **Blöcke** (K = 2, abwechselnd), **Reihum** (in jeder
  Runde zahlt nur eine Station, bzw. nur eine zahlt nicht), **Falle** (aus UCB1 berechnet: die Station, die UCB1 ziehen wird, bekommt 0, alle anderen 1) und **Mischung** (Zufall, mit Wahrscheinlichkeit q eine gezielte Zeile).
* **Verfahren** (`bge_algorithms.py`): UCB1 (Index mittel + √(2 ln t/n), Gleichstand kleinster Index, größter Index oder Los), Thompson Sampling (Beta(1,1)), EXP3 (Lattimore Algorithmus 9, Lernrate
  η = Faktor · √(2 ln K/(T·K)) mit angenommenem Horizont T).
* **Maß:** Regret im Rückblick = Ertrag der besten festen Station minus Ertrag des Verfahrens (Lattimore Gl. 11.1); bei Zufallstabellen auch der Pseudo-Regret. Er kann negativ sein.
* **Urteilsregel:** Steigung s von ln R gegen ln T zwischen den letzten zwei Prüfpunkten (T/10 und T): s ≥ 0,9 linear, s ≤ 0,75 sublinear, sonst unklar; liegt R(T/10) oder R(T) unter 5, wird nichts gewertet. Eine Messkonvention dieser
  Demo; sie beschreibt nur diese Strecke, nicht den Grenzwert.
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Zufall:** SplitMix64, zählerbasiert und vektorisiert (`bge_rng.py`), getrennte Ströme für Tabelle, gezielte Runden, Los, Thompson und EXP3; Beta-Ziehungen über die Umkehrfunktion `scipy.special.betaincinv`.
* **Live** (App, Abschnitt 1): bis T = 10.000, bis 100 Läufe. **Vorgerechnet** (`bge_tabellen.json`, `tools/bge_tabellen.py`, Zufalls-Seed 2026; `bge_seeds.json`, `tools/bge_seeds.py`: die neun Zufallsinstanzen und der Übergang der Mischung für die Seeds 1 bis 8): Horizonte bis 100.000; 100 Läufe je Zelle, bei der Mischung
  20 Tabellen je (Δ, q), im Vergleich der Regret-Maße 2000 Läufe. Die Zahlentests lesen diese Dateien; die Suite rechnet davon Stichproben mit kurzen Horizonten (bis 10.000) nach, keinen Wert bei T = 100.000.

## Befunde (gemessen, keine Behauptungen)

Zahlen aus `tests/test_claims.py`, nachgerechnet über dieselben Funktionen wie die App; wenn nichts anderes steht, vorgerechnete Tabelle (Zufalls-Seed 2026).

| Frage | Befund | Test |
|---|---|---|
| Trifft die berechnete Folge UCB1 (kleinster Index)? | **Ja, genau:** Regret T − ⌊T/K⌋ für K = 2, 3, 5, 10 und T = 100 bis 100.000 (bei 100.000: 50.000, 66.667, 80.000, 90.000). | `test_falle_ucb1_kleinster_index_genau_t_minus_t_durch_k` |
| Und mit anderem Gleichstandsbruch? | Größter Index: K = 2 Regret −T/2, K = 10 −T/10 (er gewinnt); K = 3 bzw. 5 sublinear (179 bzw. 1776 bei T = 100.000). Los: 91, 272, 1721, 2377 bei T = 100.000 (R/T ≤ 0,07 bei 10.000), Steigung 0,13 bis 0,56. Keine dieser beiden Regeln wächst in der letzten Dekade linear. **Die Folge trifft die Regel, für die sie berechnet wurde.** | `test_falle_andere_regeln` |
| Thompson und EXP3 auf der Falle? | Thompson 120, 97, 72, 55 (K = 2, 3, 5, 10; T = 100.000), ohne dass hier eine Garantie für solche Folgen zitiert wird; EXP3 38 ± 16, 11 ± 14, 16 ± 12, 12 ± 9. | `test_falle_thompson_und_exp3` |
| Sind abwechselnde Folgen ein starker Gegner? | **Für den kleinsten Index nur, wenn Phase oder Versatz passen** (die Falle selbst ist eine reihum laufende Folge: „eine Station zahlt nicht“, Versatz 0). Von 16 Tabellen (T = 10.000) verliert UCB1 mit kleinstem Index in 5: Blöcke der Länge 1, Phase 1: +5000, Phase 0: −5000; Blöcke der Länge 5, 50, 500: −2596, −4756, −4804 (in allen drei Fassungen); Reihum: T/K bei Versatz 1 (3334, 2000), −6666 bzw. −8000 bei Versatz 0. Größter Index und Los verlieren in den Reihum-Tabellen bei beiden Versätzen 138 bis 1980, weniger als die Hälfte dessen, was die berechnete Folge bei kleinstem Index erreicht. Thompson höchstens 36, EXP3 höchstens 20 auf allen 16. | `test_bloecke`, `test_reihum`, `test_nur_die_passende_phase_schadet_ucb1_mit_kleinstem_index`, `test_thompson_und_exp3_auf_allen_abwechselnden_folgen` |
| Ab welchem Anteil gezielter Runden ist UCB1 linear? (K = 3) | Δ = 0,1 (Schwelle 0,091): spätestens ab q = 0,15; bei q = 0,10 noch sublinear (Steigung 0,52, R/T 0,012). Δ = 0,2 (Schwelle 0,167): spätestens ab q = 0,20; bei q = 0,15 sublinear. Für die Seeds 1 bis 8 sind nur diese beiden Anteile je Δ nachgerechnet (nicht die größeren q): dort gilt dasselbe wie mit Seed 2026. Zwischen den Werten des Gitters kippt die Einstufung; wo, hängt an der Grenze 0,9 der Urteilsregel. | `test_mischung_spaetestens_ab_diesem_anteil_linear`, `test_mischung_uebergang_ueber_die_zufalls_seeds`, `test_mischung_steigungen_und_regret_je_runde` |
| Stimmt die eigene Überlegung q − (1 − q)Δ? | Bei T = 100.000 oberhalb der Schwelle bis q = 0,3 auf 0,004 je Runde genau; bei q = 0,5 um bis zu 0,02 darunter; bei q = 1 sind es 0,667 statt 1; unterhalb der Schwelle bedeutungslos. **Kein Satz aus der Literatur.** | `test_die_ueberlegung_passt_oberhalb_der_schwelle` |
| Thompson und EXP3 auf den gemischten Tabellen? | Regret je Runde höchstens (Thompson / EXP3) 0,031 / 0,049 bei T = 1000, 0,008 / 0,018 bei 10.000 und 0,002 / 0,006 bei 100.000, in allen 18 (Δ, q)-Zellen. Die Tabellen sind gegen UCB1 gerichtet, nicht gegen sie. | `test_thompson_und_exp3_auf_den_gemischten_tabellen` |
| Bleibt EXP3 unter der Schranke √(2TK ln K)? | Mit der Lernrate aus Satz 11.2 und bekanntem Horizont: in allen 160 Zellen (feste und Zufallstabellen) liegt das Mittel darunter, größtes Verhältnis 0,70. Mit anderer Lernrate nicht immer (siehe unten). | `test_exp3_gegen_die_schranke`, `test_lernrate_und_horizont` |
| Was kostet EXP3 im Zufall? (Pseudo-Regret, K = 2, 5, 10; Δ = 0,05, 0,1, 0,2; Zufalls-Seed 2026) | Anteil an der Schranke: 0,07 bis 0,41 (T = 100), 0,20 bis 0,69 (1000), 0,53 bis 0,70 (ab 10.000; über alle neun Zufalls-Seeds 0,51 bis 0,72); bezogen auf √(TK ln K) 0,74 bis 0,99 (ab 10.000). EXP3/UCB1: 1,00 bis 1,09 (T = 100), 0,95 bis 1,14 (1000), 0,77 bis 1,57 (10.000), 0,72 bis 3,02 (100.000). EXP3/Thompson: 1,02 bis 1,75, 1,06 bis 3,80, 1,63 bis 8,33, 3,86 bis 18,7. | `test_anteil_an_der_schranke_je_horizont`, `test_verhaeltnisse_gegen_ucb1_und_thompson` |
| In wie vielen der 9 Instanzen mindestens doppelt so viel? (kleinste bis größte Zahl über die Zufalls-Seeds 2026 und 1 bis 8) | Gegen Thompson bei T = 100, 1000, 10.000, 100.000: 0, 2 bis 4, 7 bis 8, 9. Gegen UCB1: 0, 0, 0, 1 bis 2. Eine Instanz liegt gegen UCB1 bei rund 2,0 und fällt je nach Zufalls-Seed darunter oder darüber; bei T = 100.000 ist EXP3 in 3 Instanzen besser als UCB1. Verhältnisse bei T = 100.000 über alle Seeds: gegen UCB1 0,68 bis 3,15, gegen Thompson 3,2 bis 18,9. | `test_zaehlungen_mindestens_doppelt_so_viel`, `test_zaehlungen_ueber_die_zufalls_seeds` |
| Harte Instanz Δ = √(K/T) (T = 1000, 10.000) | EXP3/UCB1 0,94 bis 1,05, EXP3/Thompson 1,24 bis 1,67; EXP3 verschenkt hier nur 0,33 bis 0,38 der Schranke. | `test_harte_instanz` |
| Wie empfindlich ist EXP3? (K = 5, Δ = 0,1, T = 10.000) | Faktor der Lernrate 0,25, 0,5, 1, 2, 4, 8, 16: Pseudo-Regret 594, 416, 277, 219, 267, 398, 541. Angenommener Horizont 0,01·T, 0,1·T, 10·T, 100·T: 450, 246, 538, 727 (gleichverteiltes Raten: 800). Die Schranke 401 gilt für Faktor 1 mit richtigem Horizont; mehrere der anderen Werte liegen darüber. Auf dieser Instanz ist der Faktor 2 etwas besser als die Lernrate aus Satz 11.2. | `test_lernrate_und_horizont` |
| Zwei Regret-Maße (K = 10, Δ = 0,05, T = 100, 2000 Läufe) | Rückblick minus Pseudo: 3,80, 3,93, 3,81 (UCB1, Thompson, EXP3), bei Pseudo-Regret 4,45, 4,41, 4,45. Die Differenz ist im Erwartungswert verfahrensunabhängig (eigene Überlegung, die Tabelle weiß nichts vom Zufall des Verfahrens). | `test_zwei_regret_masse` |
| Standardfall der App (Falle, K = 3, T = 10.000, 40 Läufe, Zufalls-Seed 1) | UCB1 6667, Thompson 24, EXP3 7, Schranke 257. Preset „Gleiche Folge, Los statt Index“: UCB1 181. „30 Prozent gezielt“: UCB1 2162, Thompson 78, EXP3 108. „Reiner Zufall“ (K = 5, Δ = 0,1): UCB1 310, Thompson 68, EXP3 263. | `test_zahlen_der_vorgabe_regler_und_presets`, `test_preset_werte_in_der_readme` |
| Von Hand: EXP3 über zwei Runden (η = ln 2, Station 2 zahlt immer) | Erwarteter Ertrag 23/20, erwarteter Regret 17/20 (Pfadaufzählung, Brüche, Monte Carlo). | `test_exp3_handrechnung_erwarteter_ertrag_ist_23_zwanzigstel`, `test_beispiel_von_hand_regret_17_zwanzigstel` |

## Literatur (gelesen bzw. nur sekundär)

* **Lattimore und Szepesvári**, *Bandit Algorithms*, Kapitel 11: Regret im Rückblick (Gl. 11.1), Algorithmus 9 (EXP3), Satz 11.2 (R ≤ √(2nk ln k) bei bekanntem Horizont; Aussage gelesen, Beweis nicht nachvollzogen) und
  Übung 11.2 (deterministische Verfahren verlieren linear; als Verweis im Text gelesen).
* **Auer, Cesa-Bianchi, Fischer 2002** (UCB1, Satz 1); seine Schranke setzt gewürfelte Belohnungen voraus.
* **Auer, Cesa-Bianchi, Freund, Schapire 2002** (EXP3): Die Formeln waren in der gelesenen Fassung nicht lesbar; die Schranke stützt sich nur auf das Lehrbuch.
* **Slivkins**, *Introduction to Multi-Armed Bandits* (arXiv 1904.07272v8), Bem. 5.5: Pseudo-Regret höchstens so groß wie der Regret im Rückblick (Erwartung). <!-- lint-ok: dezimalpunkt -->
* Für Thompson Sampling auf solchen Tabellen zitiert diese Demo **keine** Garantie.

## Ehrliche Grenzen

* **Nur vorab festgelegte Folgen.** Gegner, die auf die Züge reagieren, sind nicht gemessen; über EXP3 und Thompson gegen sie wird nichts behauptet. Für ein deterministisches Verfahren fallen beide Arten zusammen (eigene Überlegung).
* **Nur 0/1-Belohnungen, K ≤ 10, T ≤ 100.000, 20 bis 2000 Läufe.** Nichts darüber hinaus ist gemessen.
* **Die berechnete Folge trifft nur die gewählte Regel.** Gegen den größten Index ließe sich eine eigene Folge berechnen (Übung 11.2); das Los ist kein deterministisches Verfahren.
* **Die Formel q − (1 − q)Δ ist eine eigene Überlegung**, an den gemessenen Zellen geprüft und nur in ihrem Bereich brauchbar (sie setzt voraus, dass UCB1 überwiegend die im Mittel beste Station spielt).
* **Nur EXP3 mit bekanntem Horizont.** Eine Fassung ohne Horizont (anytime) und EXP3.P (für reagierende Gegner) sind nicht gebaut und nicht gelesen.
* **Der Preisvergleich gilt für „eine beste Station, alle anderen gleich“.** Andere Abstandsprofile sind nicht gemessen.
* **Die Einstufung linear/sublinear ist eine Konvention** auf einer Dekade und kann am Anlauf hängen (Zufallsinstanzen mit kleinem Abstand wachsen am Anfang proportional zu T).
* **Gleitkomma:** EXP3 rechnet mit einer eigenen exp-Funktion aus Grundrechenarten (`bge_algorithms.exp_fest`) und ist damit zwischen Plattformen bitgleich. Das ist nötig: eine Abweichung in der letzten Stelle verstärkt sich bei EXP3 über die Runden und änderte in einer Messung den mittleren Regret bei T = 10.000. Die Beta-Ziehungen von Thompson (Umkehrfunktion aus SciPy) können in der letzten Stelle abweichen; eine Wahl ändert sich dadurch nur bei einem Beinahe-Gleichstand.

## Nicht verwechseln mit

[No-Regret-Lernen](https://sebastianhanisch-noregret-demo.streamlit.app/) ([Code](https://github.com/sebastian-hanisch/noregret-demo)): dort lernen mehrere Lkw gleichzeitig und beeinflussen sich (Torwahl mit EXP3 und 2 % Erkundung);
hier spielt **ein** Verfahren gegen eine vorab festgelegte Tabelle. Verwandt in der Reihe: [Die Welt ändert sich](https://sebastianhanisch-bandit-wandel-demo.streamlit.app/) (andere Vergleichsgröße: die beste Station
jeder Runde).

## Verifikation

Die Suite hat 189 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI (Python 3.12) ist noch nicht gelaufen.

* **Kern gegen Handrechnung** (`tests/test_algorithm.py`): EXP3 über zwei Runden mit Brüchen, UCB1-Züge und -Index, Tabellen, die Falle gegen ihre Schlussform, die Zufallsquelle gegen die Skalar-Fassung.
* **Orakel** (`tests/test_oracle_gegner.py`): EXP3 gegen die vollständige Pfadaufzählung, UCB1, Thompson und EXP3 gegen skalare Fassungen mit denselben Zufallswerten, der Regret gegen die direkte Rechnung.
* **Literatur** (`tests/test_literatur_gegner.py`): Satz 11.2, Übung 11.2, Slivkins Bem. 5.5. <!-- lint-ok: dezimalpunkt -->
* **Eigenschaften, Randfälle, Verdikte, Zahlen der README, vorgerechnete Tabelle, Presets** sowie AppTest-Rauchtest (jeder Gegner, jedes Preset, Regler an Minimum und Maximum, Permalink), Layout, Footer und Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `app.py` | Streamlit-App |
| `bge_algorithms.py` | UCB1, Thompson, EXP3 (über alle Läufe gleichzeitig) |
| `bge_tables.py` | Belohnungstabellen, Falle, Mischung |
| `bge_game.py` | ein Verfahren gegen eine Tabelle, Regret |
| `bge_exact.py` | Pfadaufzählung, Schranke, eigene Überlegung |
| `bge_evaluation.py` | Live-Rechnung und Urteilsregel |
| `bge_verdicts.py` | Verdikt- und Hinweistexte |
| `bge_zellen.py`, `bge_tabelle.py`, `bge_tabellen.json`, `bge_seeds.json` | Zellen, Zugriff, Werte der vorgerechneten Tabelle und der Seed-Probe |
| `bge_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `bge_presets.py`, `bge_constants.py`, `bge_layout.py`, `bge_rng.py` | Presets und Permalink, Grenzen, fester Kopf, Zufallsquelle |
| `tools/bge_tabellen.py`, `tools/bge_seeds.py` | rechnen Tabelle und Seed-Probe neu |
| `tests/` | siehe oben |

## Bewusst nicht umgesetzt

* **Reagierende (adaptive) Gegner** und EXP3.P: eigene Messreihe und Quellen nötig.
* **Ein Regler für beliebige eigene Tabellen:** die fünf Arten reichen für den Befund.
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
