"""Verdikt- und Hinweistexte der App: reine Funktionen, die (Art, Text) zurückgeben. Art ist "success", "info", "warning" oder "error" (Name der Streamlit-Funktion)."""

import bge_constants as C
import bge_exact as E


def zahl(x: float, stellen: int = 0) -> str:
    """Deutsche Schreibweise: Komma als Dezimalzeichen, Punkt ab fünf Stellen als Tausendertrenner; -0 wird zu 0."""
    if x is None:
        return "–"
    r = round(float(x), stellen)
    if r == 0:
        r = 0.0
    text = f"{r:,.{stellen}f}" if abs(r) >= 10000 else f"{r:.{stellen}f}"
    return text.replace(",", " ").replace(".", ",").replace(" ", ".")


def prozent(x: float, stellen: int = 0) -> str:
    return zahl(100 * x, stellen) + " %"


ART_NAMEN = {"linear": "linear", "sublinear": "sublinear", "unklar": "unklar", "kein": "kein Regret (R ≤ 0)", "klein": "zu klein zum Werten (R(T) < 5)",
             "ohne": "ohne Steigung (R(T/10) < 5)"}


def art_text(art: str, s) -> str:
    return ART_NAMEN[art] + ("" if s is None else f" (Steigung {zahl(s, 2)})")


KNAPP = 1.5      # bis zum 1,5-fachen der Schwelle gilt ein steiler Regret der Mischung nicht als Warnung (Setzung dieser Demo)


def verdikt_ucb1(s, erg: dict):
    """Verdikt zu UCB1 für die Einstellung `s` (bge_evaluation.Settings) und das Ergebnis von `analysiere`."""
    k = erg["kurven"]["ucb1"]
    T, K = erg["T"], erg["K"]
    r = k.ende
    if s.art == "falle" and s.tie_regel == "min":
        genau = erg["falle"]
        if round(r) == genau and k.ende_se == 0:
            return "warning", (f"**UCB1 bekommt nie etwas:** Regret {zahl(r)} = T − ⌊T/K⌋ = {zahl(T)} − {zahl(T // K)}. Die Folge ist aus genau dieser Regel berechnet (kleinster Index bei Gleichstand); "
                               "der Regret wächst deshalb proportional zu T.")
        return "info", f"UCB1 verliert {zahl(r)}; die berechnete Folge sollte T − ⌊T/K⌋ = {zahl(genau)} ergeben."
    if s.art == "falle":
        regel = C.TIE_NAMEN[s.tie_regel]
        kopf = f"Die Folge ist gegen den **kleinsten Index** berechnet; mit der Regel „{regel}“ verliert UCB1 hier {zahl(r)} nach {zahl(T)} Runden"
        if r <= 0:
            return "success", kopf + ": er ist sogar besser als jede feste Station (Regret ≤ 0)."
        kopf += f" (gegen {zahl(erg['falle'])} mit kleinstem Index). Wachstum von T/10 nach T: {art_text(k.art, k.s)}."
        if k.art == "linear":
            verweis = " Bis T = 100.000 steht diese Folge in der Tabelle unten." if K in C.FALLE_K else ""
            return "info", kopf + " Das beschreibt nur diese Strecke, nicht den Grenzwert." + verweis
        if k.art == "sublinear":
            return "success", kopf
        return "info", kopf
    if k.art == "kein":
        return "success", f"**UCB1 liegt vorn:** Regret {zahl(r)} nach {zahl(T)} Runden, also mindestens so viel Ertrag wie die beste feste Station."
    if k.art == "klein":
        return "info", f"UCB1: Regret {zahl(r, 1)} nach {zahl(T)} Runden, zu klein, um die Art des Wachstums zu werten."
    if k.art == "ohne":
        return "info", (f"UCB1: Regret {zahl(r)} nach {zahl(T)} Runden. Nach {zahl(T // 10)} Runden lag er noch unter {zahl(C.R_MIN)}, deshalb wird keine Steigung berechnet und die Art des Wachstums nicht gewertet.")
    kopf = f"UCB1: Regret {zahl(r)} nach {zahl(T)} Runden ({prozent(r / T, 1)} der Runden), Wachstum von T/10 nach T {art_text(k.art, k.s)}."
    if k.art == "linear":
        if s.art == "mischung" and s.q > 0:
            schwelle = E.schwelle(s.delta)
            anteil = s.q / 100.0
            if anteil <= schwelle:
                return "info", ("**Zwischen T/10 und T wächst der Regret von UCB1 noch etwa proportional zu T.** " + kopf + f" Der Anteil gezielter Runden liegt nicht über der Schwelle Δ/(1+Δ) = {prozent(schwelle, 1)} der Überlegung: "
                                "vermutlich ist das der Anlauf und nicht die gezielten Runden.")
            if anteil < KNAPP * schwelle:
                return "info", ("**Zwischen T/10 und T wächst der Regret von UCB1 noch etwa proportional zu T.** " + kopf + f" Der Anteil gezielter Runden liegt nur knapp über der Schwelle Δ/(1+Δ) = {prozent(schwelle, 1)}: "
                                "die Steigung auf dieser Strecke kann auch vom Anlauf stammen.")
        if s.art == "zufall" or (s.art == "mischung" and s.q == 0):
            return "info", "**Zwischen T/10 und T wächst der Regret von UCB1 noch etwa proportional zu T.** " + kopf + " Bei reinem Zufall ist das der Anlauf, kein Gegner: vermutlich sind die Stationen noch nicht unterschieden."
        return "warning", "**UCB1 verliert hier etwa proportional zu T.** " + kopf
    if k.art == "sublinear":
        return "success", "**UCB1 bleibt hier sublinear.** " + kopf
    return "info", "**Weder klar linear noch klar sublinear.** " + kopf


def verdikt_exp3(s, erg: dict):
    k = erg["kurven"]["exp3"]
    T = erg["T"]
    b = erg["schranke"]
    r = k.ende
    if not s.schranke_gilt:
        return "info", (f"EXP3 mit Lernrate-Faktor {zahl(s.eta, 2)} und angenommenem Horizont {zahl(s.horizont, 2)}·T: Regret {zahl(r)}. Die Schranke {zahl(b)} aus Satz 11.2 gilt nur für die Lernrate "
                        "mit passendem Horizont (Faktor 1) und ist hier nur ein Vergleichswert.")
    kopf = f"EXP3: Regret {zahl(r)} ± {zahl(k.ende_se, 1)}, Schranke √(2TK ln K) = {zahl(b)}"
    if r <= b:
        anteil = max(r, 0.0) / b
        return "success", f"**EXP3 liegt hier unter der Schranke.** {kopf}" +(f" (Anteil {prozent(anteil)})." if r > 0 else " (Regret ≤ 0).")
    if r - 2 * k.ende_se <= b:
        return "info", f"{kopf}: knapp darüber, innerhalb von zwei Standardfehlern (die Schranke gilt für den Erwartungswert)."
    return "warning", f"{kopf}: deutlich darüber, obwohl Satz 11.2 den Erwartungswert beschränkt."


def verdikt_thompson(s, erg: dict):
    k = erg["kurven"]["ts"]
    T = erg["T"]
    r = k.ende
    wachstum = "" if k.art in ("kein", "klein", "ohne") else f", Wachstum {art_text(k.art, k.s)}"
    text = f"Thompson: Regret {zahl(r)} nach {zahl(T)} Runden{wachstum}."
    if s.art != "zufall":
        text += " Für Thompson auf solchen Folgen wird hier keine Garantie zitiert; das sind Messwerte für diese Tabelle."
    return "info", text


def verdikt_schwelle(delta: float, zeilen: list[dict]):
    """Text zur vorgerechneten q-Kurve: ab welchem q des Gitters UCB1 linear ist."""
    s = E.schwelle(delta)
    linear = None
    for z in reversed(zeilen):
        if z["art"] != "linear":
            break
        linear = z["q"]
    if linear is None:
        return "info", f"Auf diesem Gitter ist UCB1 bei keinem q durchgehend linear. Die Überlegung nennt die Schwelle q = {zahl(s, 3)}."
    text = (f"Bei Δ = {zahl(delta, 2)} ist UCB1 spätestens ab q = {zahl(linear, 2)} linear (Steigung von 10⁴ nach 10⁵ mindestens {zahl(C.S_LINEAR, 1)}). "
            f"Die Überlegung nennt die Schwelle Δ/(1+Δ) = {zahl(s, 3)}.")
    kleiner = [z for z in zeilen if z["q"] < linear]
    if kleiner:
        z = kleiner[-1]
        lage = "oberhalb" if z["q"] > s else "unterhalb"
        text += (f" Beim nächstkleineren Wert des Gitters, q = {zahl(z['q'], 2)} ({lage} der Schwelle), ist das Wachstum {art_text(z['art'], z['s'])}. "
                 "Wo dazwischen die Einstufung kippt, zeigt das Gitter nicht.")
    return "info", text


def _von_bis(spanne: tuple, stellen: int = 0, wort: str = " bis ") -> str:
    lo, hi = zahl(spanne[0], stellen), zahl(spanne[1], stellen)
    return lo if lo == hi else lo + wort + hi


def verdikt_preis(p: dict):
    """`p` = bge_tabelle.preis_probe(): Spannen über die Zufalls-Seeds."""
    return "info", (f"**Der Preis hängt am Vergleichsverfahren.** Über die Zufalls-Seeds 2026 und {p['seeds'][1]} bis {p['seeds'][-1]}: Gegen Thompson verschenkt EXP3 mindestens doppelt so viel in {_von_bis(p['ts_10k'])} von {p['von']} "
                    f"Instanzen bei T = 10.000 und in {_von_bis(p['ts_100k'])} bei T = 100.000 (dort das {_von_bis(p['spanne_ts'], 1, '- bis ')}-fache). Gegen UCB1 liegt das Verhältnis bei T = 100.000 zwischen "
                    f"{zahl(p['spanne_ucb'][0], 2)} und {zahl(p['spanne_ucb'][1], 2)}, mindestens doppelt so viel in {_von_bis(p['ucb_100k'])} von {p['von']} Instanzen.")
