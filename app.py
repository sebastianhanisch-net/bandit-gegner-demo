"""Gegner statt Zufall: Bandits gegen eine vorab festgelegte Folge - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Sechstes Stück der Reihe „Bandits: Entscheiden, während man lernt“. K Ladestationen, deren Belohnungen nicht gewürfelt, sondern vorab festgelegt sind, notfalls gegen den Spieler: UCB1, Thompson und EXP3
gegen solche Tabellen, und der Preis, den EXP3 im reinen Zufall zahlt.

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

import bge_algorithms as A
import bge_constants as C
import bge_evaluation as ev
import bge_tabelle as Tab
import bge_verdicts as V
import bge_visualization as D
import bge_zellen as Z
from bge_layout import dunkles_design, kopf_css
from bge_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    merke,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
    wert,
)

st.set_page_config(page_title="Gegner statt Zufall (Bandits) – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=8)
def _analyse(settings):
    return ev.analysiere(settings)


@st.cache_data(show_spinner=False, max_entries=16)
def _anfang(settings, runden):
    """Die ersten Runden der Tabelle des ersten Laufs und die Züge von UCB1 (kleinster Index) darauf."""
    spec = dict(settings.spec(), laeufe=1)
    tabelle = Z.baue_tabelle(spec, runden, settings.seed)
    alg = A.UCB1(1, settings.K, "min")
    zuege = []
    for t in range(runden):
        a = alg.choose(t)
        zuege.append(int(a[0]))
        alg.update(a, tabelle[0, t, a].astype(float))
    return tabelle[0].tolist(), zuege


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in bge_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🪤 Gegner statt Zufall: Bandits gegen eine festgelegte Folge")
st.markdown(
    """
Ein Lagerroboter wählt in jeder Runde eine **Ladestation** und sieht nur, ob diese eine kurze Ladezeit geliefert hat. Bisher waren die Erfolge gewürfelt. Hier legt ein **Gegner vor dem Spiel** fest,
welche Station in welcher Runde liefert, und er darf dabei die Regel des Roboters kennen. Die Kernfrage: **Wen trifft das, und was kostet es, sich dagegen zu schützen?**
Verglichen werden **UCB1** und **Thompson Sampling** (für gewürfelte Belohnungen gebaut) mit **EXP3** (für jede vorab festgelegte Folge gebaut).

Weiter unten: **ab welchem Anteil gezielter Runden** UCB1 linear verliert, **welche Folgen** überhaupt schaden, **was EXP3 im reinen Zufall kostet**, zwei **Regret-Maße** im Vergleich,
ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        """
1. **Die Tabelle** (Regler „Gegner“): für jede Station und jede Runde eine 0 oder 1, festgelegt, bevor das Spiel beginnt. Gewürfelt (Zufall), abwechselnd, **aus UCB1 berechnet** oder eine Mischung.
2. **Gemessen wird der Regret im Rückblick:** Ertrag der besten **festen** Station minus Ertrag des Verfahrens. Er kann negativ sein (dann ist das Verfahren besser als jede feste Station).
3. **Die Urteilsregel** dieser Demo: Steigung von ln R gegen ln T zwischen T/10 und T; ab 0,9 **linear**, bis 0,75 **sublinear**, dazwischen **unklar**; liegt R(T/10) oder R(T) unter 5, wird nichts gewertet.

Abschnitt 1 rechnet live mit Ihren Einstellungen (bis T = 10.000). Die Abschnitte 2 bis 4 und die Vergleichszahlen in Abschnitt 5 stammen aus einer **vorgerechneten Tabelle** (Zufalls-Seed 2026, Horizonte bis 100.000).
"""
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🎭 Gegner")
    gegner = st.selectbox("Folge der Belohnungen", options=list(range(len(C.GEGNER))), format_func=lambda i: C.GEGNER_NAMEN[C.GEGNER[i]], key="gegner_select",
                          help="Zufall: kein Gegner. Die anderen Folgen stehen vor dem Spiel fest; „aus UCB1 berechnet“ und die Mischung kennen die Regel von UCB1.")
    art = C.GEGNER[gegner]
    if art != "bloecke":
        seed_widget("k_slider")
        k = st.slider("Stationen K", *bounds("k_slider"), key="k_slider")
        merke("k_slider", k)
    else:
        k = wert("k_slider")
    if art in ("zufall", "mischung"):
        seed_widget("delta_slider")
        delta = st.select_slider("Abstand Δ der besten Station", options=list(C.DELTAS), format_func=lambda d: V.zahl(d, 2), key="delta_slider",
                                 help="Erfolgswahrscheinlichkeit 0,5 für Station 1, 0,5 − Δ für alle anderen.")
        merke("delta_slider", delta)
    else:
        delta = wert("delta_slider")
    if art == "mischung":
        seed_widget("q_slider")
        q = st.slider("Gezielte Runden q (%)", *bounds("q_slider"), step=C.Q_SCHRITT, key="q_slider",
                      help="Anteil der Runden, in denen die Zeile der Tabelle gegen den Zug von UCB1 (kleinster Index) gerichtet ist; sonst wird gewürfelt.")
        merke("q_slider", q)
    else:
        q = wert("q_slider")
    if art == "bloecke":
        seed_widget("laenge_select")
        laenge = st.selectbox("Blocklänge", options=list(C.BLOCKLAENGEN), key="laenge_select", help="So viele Runden zahlt dieselbe Station, dann die andere.")
        merke("laenge_select", laenge)
    else:
        laenge = wert("laenge_select")
    if art in ("bloecke", "einer"):
        seed_widget("phase_toggle")
        phase = st.toggle("Station 2 beginnt" if art == "bloecke" else "Versatz um eine Runde", key="phase_toggle",
                          help="Verschiebt die Folge um einen Block bzw. eine Runde. Das kann darüber entscheiden, ob UCB1 gewinnt oder verliert.")
        merke("phase_toggle", phase)
    else:
        phase = wert("phase_toggle")

    st.header("🎰 Verfahren")
    tie = st.selectbox("UCB1: bei Gleichstand", options=list(range(len(C.TIE_WERTE))), format_func=lambda i: C.TIE_NAMEN[C.TIE_WERTE[i]], key="tie_select",
                       help="Wen UCB1 wählt, wenn mehrere Stationen denselben Index haben. Die Falle ist gegen den kleinsten Index gebaut.")
    eta = st.select_slider("EXP3: Faktor der Lernrate", options=list(C.ETA_FAKTOREN), format_func=lambda f: V.zahl(f, 2), key="eta_slider",
                           help="1 ist die Lernrate aus Satz 11.2, η = √(2 ln K / (T K)).")
    horizont = st.select_slider("EXP3: angenommener Horizont", options=list(C.HORIZONT_FAKTOREN), format_func=lambda f: f"{V.zahl(f, 2)}·T", key="horizont_slider",
                                help="EXP3 muss den Horizont vorab kennen, um die Lernrate zu setzen. Hier kann er falsch angenommen werden.")

    st.header("🔢 Rechnung")
    t = st.select_slider("Runden T", options=list(C.T_WERTE), format_func=V.zahl, key="t_slider", help="Länge eines Laufs. Längere Horizonte bis 100.000 stehen vorgerechnet in den Abschnitten unten.")
    runs = st.slider("Läufe", *bounds("runs_slider"), step=C.RUNS_SCHRITT, key="runs_slider",
                     help="Unabhängige Wiederholungen von Thompson, EXP3 und UCB1 mit Los; bei Zufall und Mischung auch verschiedene Tabellen. Viele Läufe und Stationen rechnen deutlich länger (vor allem Thompson).")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

sync_query_params({"gegner_select": int(gegner), "k_slider": int(k), "delta_slider": float(delta), "q_slider": int(q), "laenge_select": int(laenge), "phase_toggle": bool(phase),
                   "t_slider": int(t), "tie_select": int(tie), "eta_slider": float(eta), "horizont_slider": float(horizont), "runs_slider": int(runs), "seed_input": int(seed)})

s = ev.Settings(int(gegner), int(k), float(delta), int(q), int(laenge), bool(phase), int(tie), int(t), float(eta), float(horizont), int(runs), int(seed))

# --- 1. Eine Tabelle ----------------------------------------------------------------------------------------------------------------------------

st.markdown(f"## 1️⃣ Eine Tabelle: {C.GEGNER_NAMEN[s.art]}")
with st.spinner("Rechne die Läufe …"):
    erg = _analyse(s)
K, T = erg["K"], erg["T"]
kurven = erg["kurven"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Regret UCB1", V.zahl(kurven["ucb1"].ende), delta=C.TIE_NAMEN[s.tie_regel], delta_color="off")
m2.metric("Regret Thompson", V.zahl(kurven["ts"].ende), delta=f"Mittel über {s.runs} Läufe", delta_color="off")
m3.metric("Regret EXP3", V.zahl(kurven["exp3"].ende), delta=f"Mittel über {s.runs} Läufe", delta_color="off")
m4.metric("Schranke EXP3", V.zahl(erg["schranke"]), delta=f"√(2TK ln K), K = {K}", delta_color="off")

art_u, text_u = V.verdikt_ucb1(s, erg)
getattr(st, art_u)(text_u)
art_x, text_x = V.verdikt_exp3(s, erg)
getattr(st, art_x)(text_x)
art_t, text_t = V.verdikt_thompson(s, erg)
getattr(st, art_t)(text_t)

st.plotly_chart(D.build_kurven(erg, s.art == "falle"), width="stretch", key="kurven")
st.caption(
    f"Regret im Rückblick nach t Runden, Mittel über die Läufe, Band ± 2 Standardfehler (deterministisches UCB1 auf fester Tabelle: ein Lauf). EXP3 spielt mit der Lernrate für T = {V.zahl(T)}; "
    "die gestrichelte Schranke gilt für diesen Horizont."
)

zeilen = []
for name in C.ALGORITHMEN:
    k_ = kurven[name]
    zeile = {"Verfahren": C.ALG_NAMEN[name], "R(T/10)": V.zahl(k_.frueh, 1), "R(T)": f"{V.zahl(k_.ende, 1)} ± {V.zahl(k_.ende_se, 1)}", "R(T)/T": V.prozent(k_.ende / T, 2),
             "Wachstum": V.art_text(k_.art, k_.s)}
    if s.art == "zufall":
        zeile["Pseudo-Regret"] = V.zahl(k_.pseudo_ende, 1)
    zeilen.append(zeile)
st.dataframe(zeilen, hide_index=True, width="stretch")
st.caption("Die Spalte „Wachstum“ beschreibt nur die Strecke von T/10 nach T, sie ist keine Aussage über den Grenzwert.")
st.caption(f"R(T/10) von EXP3 stammt aus einem eigenen Lauf mit der Lernrate für T/10 (bekannter Horizont); bei UCB1 und Thompson ist es derselbe Lauf nach {V.zahl(T // 10)} Runden.")

st.markdown("**Die ersten Runden der Tabelle** (erster Lauf)")
RUNDEN_ANFANG = 12
tabelle_anfang, zuege_anfang = _anfang(s, RUNDEN_ANFANG)
zeilen_t = []
for i in range(K):
    zeile = {"Station": f"Station {i + 1}"}
    for r in range(RUNDEN_ANFANG):
        zeile[str(r + 1)] = f"{'▶ ' if zuege_anfang[r] == i else ''}{int(tabelle_anfang[r][i])}"
    zeilen_t.append(zeile)
st.dataframe(zeilen_t, hide_index=True, width="stretch")
st.caption("Spalten: Runde. ▶ = Zug von UCB1 mit kleinstem Index. In der Falle steht bei jedem ▶ eine 0, in gezielten Runden der Mischung ebenso.")

st.markdown("---")

# --- 2. Wo bricht UCB1 ein? -----------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Ab wann verliert UCB1 linear?")
st.caption(
    f"Vorgerechnet: Zufallstabellen mit K = {C.MISCHUNG_K}, in denen ein Anteil q der Runden gegen UCB1 (kleinster Index) gerichtet ist; je (Δ, q) {C.TABELLE_LAEUFE_MISCHUNG} Tabellen, T bis 100.000. "
    "**Eigene Überlegung** (kein Satz aus der Literatur): Spielt UCB1 fast nur die im Mittel beste Station, verschenkt er je Runde etwa q − (1 − q)Δ; das ist positiv ab q > Δ/(1+Δ)."
)
d_wahl = st.radio("Abstand Δ für diesen Abschnitt", options=list(C.MISCHUNG_DELTAS), format_func=lambda d: V.zahl(d, 2), horizontal=True, key="delta_schwelle")
zeilen_q = Tab.mischung_zeilen(d_wahl)
st.plotly_chart(D.build_schwelle(zeilen_q, d_wahl), width="stretch", key="schwelle")
art_s, text_s = V.verdikt_schwelle(d_wahl, zeilen_q)
getattr(st, art_s)(text_s)
tabelle = [{"q": V.zahl(z["q"], 2), "R(10⁴)": V.zahl(z["r"][10000]), "R(10⁵)": V.zahl(z["r"][100000]), "Wachstum 10⁴ → 10⁵": V.art_text(z["art"], z["s"]),
            "UCB1 je Runde (10⁵)": V.zahl(z["je_runde"], 4), "Überlegung": V.zahl(z["formel"], 3), "Thompson je Runde (10⁵)": V.zahl(z["ts_je_runde"], 4), "EXP3 je Runde (10⁵)": V.zahl(z["exp3_je_runde"], 4)} for z in zeilen_q]
st.dataframe(tabelle, hide_index=True, width="stretch", height=min(35 * (len(tabelle) + 1) + 3, 360))
st.caption(
    "Bei T = 100.000: Oberhalb der Schwelle liegt UCB1 bis q = 0,3 nah an der Überlegung (höchstens 0,004 je Runde), bei q = 0,5 um bis zu 0,02 darunter; bei q = 1 sind es 0,667 statt 1, und unterhalb der Schwelle ist sie bedeutungslos "
    "(dort ist der Ausdruck negativ, der gemessene Regret nicht). Die Tabellen sind gegen UCB1 gerichtet: Thompson und EXP3 werden von ihnen nicht gezielt getroffen, das sagt nichts über Tabellen, die gegen sie gerichtet wären."
)

st.markdown("---")

# --- 3. Welche Folgen schaden? -----------------------------------------------------------------------------------------------------------------------

st.subheader("🔍 Welche Folgen schaden überhaupt?")
st.markdown(f"**Abwechselnde Folgen** (vorgerechnet, T = 10.000, je {C.TABELLE_LAEUFE} Läufe für die zufälligen Verfahren). Ein negativer Wert heißt: besser als jede feste Station.")
tabelle = [{"Folge": z["name"], "K": z["K"], "UCB1 kleinster Index": V.zahl(z["ucb1_min"]), "UCB1 größter Index": V.zahl(z["ucb1_max"]), "UCB1 Los": V.zahl(z["ucb1_zufall"]),
            "Thompson": V.zahl(z["ts"]), "EXP3": V.zahl(z["exp3"])} for z in Tab.schwach_zeilen()]
st.dataframe(tabelle, hide_index=True, width="stretch", height=380)
st.info(
    "Abwechseln allein macht **keinen starken Gegner**: UCB1 mit kleinstem Index verliert in diesen Tabellen nur, wenn Phase bzw. Versatz passen (bei Blöcken der Länge 5, 50 und 500 gar nicht), sonst gewinnt er. "
    "Die Falle ist selbst eine reihum laufende Folge (die Zeile „Reihum zahlt eine Station nicht, Versatz 0“): schädlich ist sie, weil sie genau zur Regel passt. "
    "Größter Index und Los treffen die Reihum-Tabellen bei beiden Versätzen etwas, aber klar unter dem, was die berechnete Folge bei kleinstem Index erreicht."
)
st.markdown("**Die Falle gegen die drei Gleichstandsregeln** (vorgerechnet, je K fünf Verfahren; Regret bei T = 10³, 10⁴, 10⁵ und Wachstum der letzten Dekade)")
tabelle = [{"K": z["K"], "Verfahren": {"ucb1_min": "UCB1 kleinster Index", "ucb1_max": "UCB1 größter Index", "ucb1_zufall": "UCB1 Los", "ts": "Thompson", "exp3": "EXP3"}[z["name"]],
            "R(10³)": V.zahl(z["r"][1000]), "R(10⁴)": V.zahl(z["r"][10000]), "R(10⁵)": V.zahl(z["r"][100000]), "Wachstum 10⁴ → 10⁵": V.art_text(z["art"], z["s"])} for z in Tab.falle_zeilen()]
st.dataframe(tabelle, hide_index=True, width="stretch", height=420)
st.info(
    "Zu jeder deterministischen Strategie gibt es eine Tabelle mit Regret mindestens n(1 − 1/k) (Lattimore und Szepesvári, Übung 11.2). Die Falle ist gegen den **kleinsten Index** gebaut; größter Index und Los wachsen auf ihr "
    "in der letzten Dekade sublinear oder liegen vorn (Tabelle oben). Das ist kein Schutz: Gegen den größten Index ließe sich genauso eine eigene Folge berechnen; das Los ist kein deterministisches Verfahren, für das gilt der Satz nicht."
)

st.markdown("---")

# --- 4. Preis -----------------------------------------------------------------------------------------------------------------------------------------

st.subheader("💰 Was kostet EXP3 im reinen Zufall?")
st.caption(
    f"Vorgerechnet: eine beste Station (Rate 0,5), alle anderen 0,5 − Δ; K ∈ {{2, 5, 10}}, Δ ∈ {{0,05; 0,1; 0,2}}, je {C.TABELLE_LAEUFE} Läufe. Verglichen wird der **Pseudo-Regret** (gegen den besten Erwartungswert). "
    "EXP3 bekommt je Horizont seine eigene Lernrate."
)
preise = Tab.preis_zeilen()
c1, c2 = st.columns(2)
with c1:
    st.markdown("**EXP3 geteilt durch UCB1**")
    st.plotly_chart(D.build_preis(preise, "zu_ucb1", "EXP3 / UCB1"), width="stretch", key="preis_ucb")
with c2:
    st.markdown("**EXP3 geteilt durch Thompson**")
    st.plotly_chart(D.build_preis(preise, "zu_ts", "EXP3 / Thompson"), width="stretch", key="preis_ts")
art_p, text_p = V.verdikt_preis(Tab.preis_probe())
getattr(st, art_p)(text_p)
st.markdown("**EXP3 gegen die Schranke** (Anteil des Pseudo-Regrets an √(2TK ln K), die neun Instanzen mit festem Δ)")
st.plotly_chart(D.build_anteil_schranke(preise), width="stretch", key="anteil_schranke")
zus = Tab.exp3_schranke_zusammenfassung()
st.caption(
    f"Geprüft über alle {zus['zellen']} vorgerechneten Zellen mit EXP3 (feste und Zufallstabellen, Regret im Rückblick, Lernrate aus Satz 11.2): Zellen, die auch nach Abzug von zwei Standardfehlern über der Schranke "
    f"liegen: {zus['ueber']}. Das größte Verhältnis Regret zu Schranke ist {V.zahl(zus['groesstes_verhaeltnis'], 2)}."
)

st.markdown("**Harte Instanz** Δ = √(K/T) (ein Abstand, bei dem sich die Stationen in T Runden schwer unterscheiden lassen; eigene Einordnung)")
tabelle = [{"K": z["K"], "T": V.zahl(z["T"]), "Δ": V.zahl(z["delta"], 3), "UCB1": V.zahl(z["ucb1"]), "Thompson": V.zahl(z["ts"]), "EXP3": V.zahl(z["exp3"]),
            "EXP3 / UCB1": V.zahl(z["zu_ucb1"], 2), "EXP3 / Thompson": V.zahl(z["zu_ts"], 2), "EXP3 / Schranke": V.zahl(z["zu_schranke"], 2)} for z in Tab.hart_zeilen()]
st.dataframe(tabelle, hide_index=True, width="stretch")

st.markdown(f"**Wie empfindlich ist EXP3?** (K = {C.ETA_K}, Δ = {V.zahl(C.ETA_DELTA, 1)}, T = {V.zahl(C.ETA_T)}, Pseudo-Regret, Mittel über {C.TABELLE_LAEUFE} Läufe)")
tabelle = [{"Faktor der Lernrate": V.zahl(z["faktor"], 2), "angenommener Horizont": f"{V.zahl(z['horizont'], 2)}·T", "Pseudo-Regret": f"{V.zahl(z['regret'])} ± {V.zahl(z['se'])}"} for z in Tab.eta_zeilen()]
st.dataframe(tabelle, hide_index=True, width="stretch")
st.caption(f"Zum Vergleich: Wählt man die Station jede Runde gleichverteilt, ist der Pseudo-Regret {V.zahl(Tab.gleichverteilung_regret())}. Die Lernrate aus Satz 11.2 ist auf den schlechtesten Fall abgestimmt; auf dieser Instanz liegt der Faktor 2 etwas besser.")

st.markdown("---")

# --- 5. Zwei Regret-Maße ---------------------------------------------------------------------------------------------------------------------------

st.subheader("⚖️ Zwei Regret-Maße")
st.markdown(
    "Der **Regret im Rückblick** vergleicht mit der besten Station der *gezogenen* Tabelle, der **Pseudo-Regret** mit der Station mit dem größten *Erwartungswert*. Bei einer Zufallstabelle ist der Unterschied "
    "im Erwartungswert E[maximale Spaltensumme] − T·θ*; er hängt nicht vom Verfahren ab, denn die Tabelle weiß nichts von dessen Zufall (eigene Überlegung). Dass der Pseudo-Regret im Erwartungswert höchstens so groß ist wie der im Rückblick, steht bei Slivkins (arXiv-Fassung v8, Bem. 5.5)."  # lint-ok: dezimalpunkt
)
if s.art == "zufall":
    tabelle = []
    for name in C.ALGORITHMEN:
        k_ = kurven[name]
        tabelle.append({"Verfahren": C.ALG_NAMEN[name], "Rückblick": V.zahl(k_.ende, 1), "Pseudo": V.zahl(k_.pseudo_ende, 1), "Differenz": V.zahl(k_.ende - k_.pseudo_ende, 1)})
    st.markdown(f"**Ihre Einstellung** (T = {V.zahl(T)}, {s.runs} Läufe)")
    st.dataframe(tabelle, hide_index=True, width="stretch")
else:
    st.caption("Mit dem Gegner „Zufall“ in der Seitenleiste zeigt dieser Abschnitt auch Ihre Einstellung. Bei festen Folgen gibt es keinen Pseudo-Regret.")
masse = Tab.zwei_masse()
tabelle = [{"Verfahren": {"ucb1_min": "UCB1", "ts": "Thompson", "exp3": "EXP3"}[n], "Rückblick": V.zahl(m["rueckblick"], 2), "Pseudo": V.zahl(m["pseudo"], 2), "Differenz": V.zahl(m["differenz"], 2)}
           for n, m in masse.items()]
st.markdown(f"**Vorgerechnet** (K = {C.ZWEI_K}, Δ = {V.zahl(C.ZWEI_DELTA, 2)}, T = {C.ZWEI_T}, {V.zahl(C.ZWEI_LAEUFE)} Läufe): die Differenz (rund 3,8) ist fast so groß wie der Pseudo-Regret selbst (rund 4,4) und viel größer als die Unterschiede zwischen den Verfahren.")
st.dataframe(tabelle, hide_index=True, width="stretch")

st.markdown("---")

with st.expander("🧮 Beispiel von Hand: EXP3 über zwei Runden"):
    st.markdown(
        r"""
**Zwei Stationen, zwei Runden, Station 2 zahlt immer:** Zeilen der Tabelle $(0, 1)$ und $(0, 1)$. EXP3 mit $\eta = \ln 2$ (damit die Gewichte Zweierpotenzen werden). Es führt je Station eine Summe $L_i$
der geschätzten Verluste und wählt mit $P_i \propto 2^{-L_i}$.

* **Runde 1:** $L = (0, 0)$, also $P = (\tfrac12, \tfrac12)$.
  * Zieht es Station 1 (Belohnung 0), wird $L_1 = (1 - 0)/\tfrac12 = 2$, also $P = (\tfrac14 : 1) = (\tfrac15, \tfrac45)$.
  * Zieht es Station 2 (Belohnung 1), bleibt $L = (0, 0)$ und $P = (\tfrac12, \tfrac12)$.
* **Erwarteter Ertrag:** $\tfrac12\,(0 + \tfrac45) + \tfrac12\,(1 + \tfrac12) = \tfrac25 + \tfrac34 = \tfrac{23}{20}$.
* Die beste feste Station (2) erzielt 2, also erwarteter Regret $2 - \tfrac{23}{20} = \tfrac{17}{20}$.

**Die Falle für UCB1** (kleinster Index, zwei Stationen): Er zieht erst Station 1, dann Station 2, dann wieder Station 1 (gleiche Indizes, kleinster gewinnt), immer reihum. Die berechnete Tabelle gibt jeweils der
gezogenen Station eine 0. UCB1 bekommt nichts, die beste feste Station etwa die Hälfte: Regret $T - \lfloor T/2 \rfloor$.
"""
    )

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Der Gegner legt die Folge vorher fest** | Reagiert er auf die Züge, ist der Regret gegen die beste feste Station eine fragwürdige Größe; für EXP3 und Thompson wird hier **nichts** über solche Gegner gesagt. Für ein deterministisches Verfahren wie UCB1 mit festem Gleichstandsbruch ist eine reagierende Folge dasselbe wie eine vorab berechnete (eigene Überlegung). | adaptive Gegner (nicht Teil der Demo) |
| **EXP3 kennt den Horizont** | Falsch angenommen, ist die Lernrate falsch (Tabelle oben). Eine Fassung, die den Horizont nicht braucht (anytime), ist nicht gebaut und nicht gemessen. | – |
| **Belohnungen 0 oder 1, K ≤ 10, T ≤ 100.000** | Nichts darüber hinaus ist gemessen. | – |
| **Es gibt eine beste Station, alle anderen gleich** (Preisvergleich) | Bei anderen Abstandsprofilen können die Verhältnisse anders sein. | – |
| **UCB1 entscheidet Gleichstände fest** | Die berechnete Folge trifft nur die Regel, für die sie berechnet wurde. | – |

**Nicht verwechseln mit** [No-Regret-Lernen](https://sebastianhanisch-noregret-demo.streamlit.app/): dort lernen mehrere Lkw gleichzeitig und beeinflussen sich (EXP3 mit 2 % Erkundung bei der Torwahl); hier spielt
**ein** Verfahren gegen eine vorab festgelegte Tabelle. **Weiter in der Reihe:** [Die Welt ändert sich](https://sebastianhanisch-bandit-wandel-demo.streamlit.app/) (andere Vergleichsgröße: die beste Station jeder
Runde) und die Wurzel [Bandit](https://sebastianhanisch-bandit-demo.streamlit.app/).
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben ist eine Tabelle $x \in \{0,1\}^{n \times k}$, die ein Gegner **vor** dem Spiel festlegt. In jeder Runde $t$ wählt das Verfahren eine Station $A_t$ und sieht nur $x_{t A_t}$.
Gesucht ist ein Verfahren, dessen Regret langsamer als $n$ wächst.

| Symbol | Bedeutung |
|---|---|
| $n$ bzw. $T$ | Zahl der Runden |
| $k$ bzw. $K$ | Zahl der Stationen |
| $x_{ti}$ | Belohnung der Station $i$ in Runde $t$ |
| $A_t$ | gewählte Station, $X_t = x_{tA_t}$ die Belohnung |
| $P_{ti}$ | Wahrscheinlichkeit, mit der EXP3 Station $i$ in Runde $t$ wählt |
| $\eta$ | Lernrate von EXP3 |
| $\Delta$, $q$ | Abstand der besten Station und Anteil gezielter Runden |

**Regret im Rückblick** (Lattimore und Szepesvári, Gl. 11.1): $R_n = \max_i \sum_{t=1}^n x_{ti} - \mathbb E\left[\sum_{t=1}^n x_{tA_t}\right]$.

**EXP3** (Algorithmus 9): $\hat S_{ti} = \hat S_{t-1,i} + 1 - \dfrac{\mathbb 1\{A_t = i\}(1 - X_t)}{P_{ti}}$ und $P_{ti} = \dfrac{\exp(\eta \hat S_{t-1,i})}{\sum_j \exp(\eta \hat S_{t-1,j})}$.

**Satz 11.2** (Aussage; Beweis nicht nachvollzogen): Ist die Tabelle vorab gewählt, der Horizont $n$ bekannt und $\eta = \sqrt{2 \ln k/(n k)}$, so gilt $R_n \le \sqrt{2 n k \ln k}$. Für die Formeln der ursprünglichen
EXP3-Arbeit (Auer u. a. 2002) stützt sich diese Demo nur auf das Lehrbuch.

**UCB1** (Auer, Cesa-Bianchi und Fischer 2002): wähle die Station mit dem größten $\hat\mu_i + \sqrt{2 \ln t / n_i}$. Seine Regret-Schranke dort setzt gewürfelte Belohnungen voraus.

**Deterministische Verfahren** (Übung 11.2): Zu jeder deterministischen Strategie gibt es eine Tabelle mit $R_n \ge n(1 - 1/k)$. Die Demo berechnet sie für UCB1 mit kleinstem Index, indem sie in jeder Runde
der gewählten Station eine 0 gibt.

**Eigene Überlegung zur Mischung:** Sei $q$ der Anteil gezielter Runden und spiele UCB1 fast nur Station 1 (im Mittel die beste). Dann erhält er etwa $0{,}5\,(1-q)$, die beste feste andere Station etwa
$(1-q)(0{,}5-\Delta) + q$, also $R_n/n \approx q - (1-q)\Delta$, positiv ab $q > \Delta/(1+\Delta)$.
"""
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
