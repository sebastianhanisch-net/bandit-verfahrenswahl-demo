"""Welches Verfahren? Eine Regel und ihre Probe.

Zehntes Stück der Reihe „Bandits: Entscheiden, während man lernt“: fünf Fragen an ein Problem, eine Empfehlung aus den vorigen Stücken und die Messung, wie oft sie trifft.
Gerechnet wird mit bvw_zellen (Vorhersage-Zellen) und bvw_endwahl (Nur den Besten finden); die Tabellen in daten/ stammen aus tools/bvw_tabellen.py."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import plotly.graph_objects as go
import streamlit as st

import bvw_auswertung as A
import bvw_constants as C
import bvw_daten as D
import bvw_presets as P
import bvw_texte as T
import bvw_zellen as Z
from bvw_layout import dunkles_design, kopf_css

st.set_page_config(page_title="Welches Verfahren? Die Verfahrenswahl für Bandits", layout="wide")
A.pruefen()

GEGENPROBE = {"S3": "Ohne Besonderheit (Bayes, 3 Optionen, 150 Runden)", "W1": "Die Welt springt (5 Optionen, 4000 Runden)",
              "E1": "Nur die Wahl am Ende (12 Optionen, 480 Versuche)", "U2": "Budget (4 Optionen, Vorrat 300)"}
FAMILIEN = {"ga": "eine Beste, alle anderen gleich", "e": "ein naher Konkurrent, Rest weit hinten", "z": "Ladestationen (30 Zufallsinstanzen)",
            "gross": "viele Optionen (32 bis 128)"}
LINIEN = {"gleich": "Gleichverteilt", "sh": "Sequential Halving (ohne frühere Runden)", "sh_alle": "Sequential Halving (alle Züge)", "sr": "Successive Rejects", "ucb1_mittel": "UCB1, bester Mittelwert",
          "ucb1_meist": "UCB1, meistgezogen", "ucb1_vert": "UCB1, nach Zuganteilen", "ts_mittel": "Thompson, bester Mittelwert"}


def zelle_nach_kuerzel(satz: str, kuerzel: str) -> dict:
    for z in D.zellen(satz):
        if z["name"].split()[0] == kuerzel:
            return z
    raise KeyError(kuerzel)


@st.cache_data(show_spinner="Rechne die Zelle neu …", max_entries=16)
def rechne_live(kuerzel: str, seed: int) -> dict:
    """Die Zelle von v1 mit dem gewählten Zufalls-Seed; mit dem Seed der Zelle sind es genau die Zahlen der Tabelle."""
    z = dict(zelle_nach_kuerzel("v1", kuerzel))
    z["seed"] = int(seed)
    return Z.rechne(z, breite=1.0)["werte"]


def tabellenzeilen(satz: str) -> list:
    b1, b2 = D.bilanz(satz, "v1"), D.bilanz(satz, "v2")
    zeilen = []
    for x1, x2 in zip(b1["zeilen"], b2["zeilen"]):
        werte = D.werte(satz)[x1["name"]]["werte"]
        sieger = x1["sieger"]
        reihe = sorted(werte, key=lambda k: werte[k][0])
        zeilen.append({
            "Zelle": T.anzeige(x1["name"]),
            "Verlust je Verfahren (● = nicht schlechter als das beste)": " · ".join(
                f"{'● ' if k in sieger else ''}{C.KURZ[k]} {T.mit_se(*werte[k])}" for k in reihe),
            "Regel v1": T.liste(x1["emp"]) if x1["emp"] else "keine",
            "v1": "–" if x1["emp"] is None else ("trifft" if x1["treffer"] else "verfehlt"),
            "Regel v2": T.liste(x2["emp"]) if x2["emp"] else "keine",
            "v2": "–" if x2["emp"] is None else ("trifft" if x2["treffer"] else "verfehlt"),
        })
    return zeilen


# --- Seitenleiste -----------------------------------------------------------------------------------------------------------------------------
P.load_permalink_settings()
P.init_session_state_defaults()

with st.sidebar:
    P.sidebar_presets()
    st.header("Fünf Fragen")
    for name, (frage, optionen, texte) in C.FRAGEN.items():
        st.radio(frage, optionen, format_func=lambda o, t=texte: t[o], key=f"{name}_wahl")
    st.header("Größen")
    st.number_input("Zahl der Optionen K", *P.bounds("k_input"), key="k_input", step=1)
    st.number_input("Zahl der Runden bzw. Versuche T", *P.bounds("t_input"), key="t_input", step=100)
    st.slider("Sprünge je 1000 Runden", *P.bounds("sprung_slider"), key="sprung_slider", step=0.1, help="Nur bei „die Welt springt“.")
    st.slider("Was das Merkmal höchstens bringt (Regret)", *P.bounds("gewinn_slider"), key="gewinn_slider", step=10,
              help="Nur bei „Merkmal je Runde“: was die beste feste Option über alle Runden gegenüber der besten Option je Runde verschenkt. "
                   "In der Simulation ist das bekannt, in Wirklichkeit muss man es schätzen.")
    st.radio("Zahl der Merkmale", C.MERKMALE, key="merkmale_wahl", format_func=lambda m: "höchstens zwei" if m == 2 else "fünf")
    st.toggle("Die Frequenz des Musters ist bekannt", key="passt_toggle", help="Nur bei „Merkmal je Runde“.")
    st.toggle("Es gibt eine Option, die jede andere schlägt", key="gewinner_toggle", help="Nur bei „nur als Vergleich“ (Condorcet-Gewinner).")

P.sync_query_params({k: st.session_state[k] for k in P.SETTING_SPECS})

antwort = dict(
    rueckmeldung=st.session_state["rueckmeldung_wahl"], ziel=st.session_state["ziel_wahl"], budget=st.session_state["budget_wahl"],
    umwelt=st.session_state["umwelt_wahl"], kontext=st.session_state["kontext_wahl"], K=int(st.session_state["k_input"]), T=int(st.session_state["t_input"]),
    sprungrate=float(st.session_state["sprung_slider"]), merkmale=int(st.session_state["merkmale_wahl"]),
    kontext_gewinn=float(st.session_state["gewinn_slider"]), kontext_passt=bool(st.session_state["passt_toggle"]),
    gewinner=bool(st.session_state["gewinner_toggle"]),
)
klasse = D.klasse(antwort)
emp2, grund2 = A.V2.empfehle(antwort)
emp1, grund1 = A.V1.empfehle(antwort)
if klasse == "kontext" and antwort["merkmale"] > 2 and emp2 is not None:
    grund2 = (f"Für fünf Merkmale ist hier keine Zelle gemessen. Die festgehaltene Regel v2 nennt nach ihrer Datei {T.namen(emp2)}; ihre Schwelle für fünf "
              "Merkmale stammt aus der Demo „Kontextuelle Bandits“.")
    emp2 = None
grund1, grund2 = T.begruendung(grund1), T.begruendung(grund2)

# --- Kopf und Kurzfassung ---------------------------------------------------------------------------------------------------------------------
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("Welches Verfahren? Eine Regel und ihre Probe")

st.caption("Zehntes Stück der Reihe „Bandits: Entscheiden, während man lernt“. Die vorigen Stücke haben je eine Annahme des einfachen Bandit-Modells verletzt: "
           "Rückmeldung sofort, Ertrag zählt, kein Budget, Umwelt gleich, kein Merkmal. Hier steht daraus eine Auswahlregel und die Messung, wie oft sie trifft. "
           "Laufendes Beispiel: Ladestationen, von denen man die zuverlässigste finden will.")

b21, b22, b11, b12 = D.bilanz("v2", "v2"), D.bilanz("v2", "v1"), D.bilanz("v1", "v2"), D.bilanz("v1", "v1")
th_treffer, th_gesamt = D.thompson_bilanz()
zw, reihe = D.zugewinn(), D.seed_reihe()
v1_mindestens = sum(x["v1_streng"] >= x["v2_streng"] for x in reihe)
st.info(
    f"**Kurz.** Auf {b21['mit_empfehlung']} frischen Zellen (neue Zufalls-Seeds, teils neue Parameter) nennt die nachträglich überarbeitete Regel v2 in "
    f"{b21['treffer']} Fällen mindestens ein Verfahren, das nicht schlechter ist als das beste gemessene; die vorher eingefrorene Regel v1 in {b22['treffer']}. "
    f"Von den {b21['treffer'] - b22['treffer']} zusätzlichen Treffern kommen {len(zw['zweite'])} von einem zweiten genannten Verfahren und "
    f"{len(zw['andere'])} ({', '.join(zw['andere'])}) von der neuen Schwelle beim Merkmal. **Streng gezählt** (jedes empfohlene Verfahren ist gut) steht es mit dem "
    f"Zufalls-Seed der Tabelle {b21['alle']} gegen {b22['alle']}; bei {v1_mindestens} von {len(reihe)} Zufalls-Seeds ist v1 streng mindestens so gut – v2 ist streng nicht besser. "
    f"„Immer Thompson“ (auch mit „bester Mittelwert“ und, beim Merkmal, ohne Kontext) liegt über beide Zellensätze in {th_treffer} von {th_gesamt} Zellen unter "
    "den besten – kein Verfahren gewinnt überall."
)

# --- Empfehlung ------------------------------------------------------------------------------------------------------------------------------
st.header("Die Empfehlung für Ihr Problem")
if emp2 is None:
    st.warning(f"**Keine Empfehlung: nicht gemessen.** {grund2}")
else:
    st.success(f"**Empfehlung: {T.namen(emp2)}.** {grund2}")
    herkunft = [T.link(s) for s in T.HERKUNFT[klasse]] or ["Abschnitt „Nur den Besten finden“ weiter unten"]
    st.caption("Regel v2 (nachträglich). Herkunft der Zeile: " + ", ".join(herkunft) + ".")
    for satz_text in T.hinweise(klasse, emp2):
        st.caption(satz_text)
if emp1 == emp2 and emp1 is not None:
    st.caption("Die eingefrorene Regel v1 sagt hier dasselbe.")
elif emp1 is None:
    st.caption(f"Die eingefrorene Regel v1 sagt ebenfalls: keine Empfehlung ({grund1})." if emp2 is None else f"Die eingefrorene Regel v1 gibt keine Empfehlung: {grund1}")
else:
    st.caption(f"Die eingefrorene Regel v1 hätte gesagt: {T.namen(emp1)} ({grund1}).")

bereich = D.bereich(klasse) if klasse != "mehrere" else None
if klasse == "endentscheidung":
    kk = [z["K"] for z in D.endwahl_zellen()]
    tt = [z["c"] * z["K"] for z in D.endwahl_zellen()]
    bereich = (min(bereich[0], min(kk)), max(bereich[1], max(kk)), min(bereich[2], min(tt)), max(bereich[3], max(tt)), bereich[4] + len(kk))
if bereich is not None:
    kmin, kmax, tmin, tmax, anzahl = bereich
    ausserhalb = not (kmin <= antwort["K"] <= kmax and tmin <= antwort["T"] <= tmax)
    text = (f"Gemessen wurde diese Art von Problem in {anzahl} Zellen mit K = {kmin if kmin == kmax else f'{kmin} bis {kmax}'} und T = {tmin if tmin == tmax else f'{tmin} bis {tmax}'}")
    zusatz = D.groessen_bereich(klasse)
    if zusatz is not None:
        lo, hi = zusatz
        wert = antwort["sprungrate"] if klasse == "wandel" else antwort["kontext_gewinn"]
        stellen = 1 if klasse == "wandel" else 0
        was = "Sprüngen je 1000 Runden" if klasse == "wandel" else "einem Merkmal, das höchstens"
        ende = "" if klasse == "wandel" else " bringt"
        text += f", mit {T.zahl(lo, stellen)} bis {T.zahl(hi, stellen)} {was}{ende}" if klasse == "wandel" else f"; das Merkmal brachte {T.zahl(lo, 0)} bis {T.zahl(hi, 0)}"
        ausserhalb = ausserhalb or not (lo - 1e-9 <= wert <= hi + 1e-9)
    text += "."
    if ausserhalb:
        folge = " Die Empfehlung ist dort eine Fortschreibung, keine Messung." if emp2 is not None else ""
        st.warning(f"**Ihre Größen liegen außerhalb des Gemessenen.** {text}{folge}")
    else:
        st.caption(text + " Nicht jede Kombination darin ist gemessen.")
if klasse == "kontext":
    st.caption("Alle Kontext-Zellen haben fünf Optionen, zwei Merkmale und eine Welt, in der das Muster mit der Uhrzeit schwingt.")

if emp2 is not None:
    st.subheader("Preisschild")
    bilanz = D.verfahren_bilanz()
    st.dataframe(
        [{"Verfahren": C.KURZ[k], "Was man vorher wissen muss": T.PREIS[k][0], "Garantie laut Quelle (nicht hier gemessen)": T.PREIS[k][1],
          "Gemessen: unter den besten (Zellen mit genau diesem Verfahren)": f"{bilanz[k][0]} von {bilanz[k][1]} Zellen" if k in bilanz else "in keiner Zelle gemessen"}
         for k in C.KURZ if k in emp2],
        hide_index=True, width="stretch")

if klasse not in ("mehrere",):
    st.subheader(f"Gemessene Zellen dieser Art: {D.KLASSEN[klasse]}")
    zeilen = []
    for satz, z, eintrag in D.zellen_der_klasse(klasse):
        a = dict(z["a"])
        a.update(eintrag["extra"])
        emp, _ = A.V2.empfehle(a)
        werte = eintrag["werte"]
        sieger = A.sieger_menge(werte)
        zeilen.append({"Satz": satz, "Zelle": T.anzeige(z["name"]), "Unter den besten": T.liste(sieger),
                       "Regel v2 dort": T.liste(emp) if emp else "keine", "trifft": "–" if not emp else ("ja" if set(emp) & sieger else "nein")})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption("„Satz v1“: auf diesen Zellen wurde v1 geprüft und danach v2 geändert, sie sind für v2 also keine Prüfung. Alle Werte stehen weiter unten.")

# --- Wie gut ist die Regel? ------------------------------------------------------------------------------------------------------------------
st.header("Wie oft trifft die Regel?")
st.markdown(
    "Ein Kandidat ist **schlechter** als der beste, wenn sein Verlust um mehr als zwei Standardfehler der Differenz **und** um mehr als zehn Prozent darüber liegt. "
    "Alle anderen sind „unter den besten“. **Trifft** heißt: mindestens ein empfohlenes Verfahren ist darunter. **Vorn**: die Empfehlung enthält alle guten. "
    "**Streng**: jedes empfohlene Verfahren ist gut."
)
st.dataframe(
    [{"Zellen": f"{'frisch für v2' if satz == 'v2' else 'für v1 eingefroren'} ({b['mit_empfehlung']})", "Regel": regel, "trifft": b["treffer"], "vorn": b["vorn"],
      "streng": b["alle"], "immer Thompson": f"{b['thompson']['treffer']} von {b['thompson']['zellen']}", "immer UCB1": f"{b['ucb1']['treffer']} von {b['ucb1']['zellen']}"}
     for satz, regel, b in (("v2", "v2", b21), ("v2", "v1", b22), ("v1", "v1", b12), ("v1", "v2", b11))],
    hide_index=True, width="stretch")
st.caption("„Immer Thompson“ und „immer UCB1“ zählen nur Zellen, in denen ein solcher Kandidat gemessen wurde. „Immer UCB1“ enthält auf den frischen Zellen "
           "drei Folgen, die gegen UCB1 gebaut sind. v2 auf den Zellen von v1 ist keine Prüfung.")
st.markdown(f"**Frische Zellen ({b21['mit_empfehlung']}) mit {len(reihe)} Zufalls-Seeds**")
st.dataframe([{"Zufalls-Seed": "Tabelle" if x["versatz"] == 0 else f"Tabelle + {T.zahl(x['versatz'], 0)}", "v2 trifft": x["v2_trifft"], "v2 streng": x["v2_streng"],
               "v1 trifft": x["v1_trifft"], "v1 streng": x["v1_streng"]} for x in reihe], hide_index=True, width="stretch")
st.caption(f"Am Zufalls-Seed hängt auch: v2 verfehlt die Zelle C7 bei {sum('C7' in x['verfehlt'] for x in reihe)} von {len(reihe)} Seeds; in der Zelle U4 ist „erst "
           f"erkunden“ bei {sum(x['u4_nur_erst'] for x in reihe)} von {len(reihe)} allein unter den besten; Successive Rejects ist bei "
           f"{sum(x['sr_ueberall'] for x in reihe)} von {len(reihe)} in allen sechs Zellen mit „nur die Wahl am Ende“ unter den besten.")
tab_neu, tab_alt = st.tabs(["Frische Zellen (Prüfung von v2)", "Zellen der eingefrorenen Regel v1"])
with tab_neu:
    st.dataframe(tabellenzeilen("v2"), hide_index=True, width="stretch", height=420)
with tab_alt:
    st.dataframe(tabellenzeilen("v1"), hide_index=True, width="stretch", height=420)
st.caption("Verlust: Regret (kleiner ist besser); bei „nur die Wahl am Ende“ der Abstand der genannten Option zur besten. Werte: Mittel ± Standardfehler.")

# --- Gegenprobe ------------------------------------------------------------------------------------------------------------------------------
st.header("Gegenprobe live")
kuerzel = st.selectbox("Welche Zelle neu rechnen?", list(GEGENPROBE), format_func=GEGENPROBE.get, key="live_zelle")
zelle = zelle_nach_kuerzel("v1", kuerzel)
seed = st.number_input("Zufalls-Seed der Gegenprobe", 0, C.SEED_MAX, zelle["seed"], key=f"live_seed_{kuerzel}",
                       help="Vorbelegt mit dem Seed der Tabelle: dann kommen genau dieselben Zahlen heraus.")
if st.button("Neu rechnen", key="live_knopf"):
    st.session_state["live_gerechnet"] = (kuerzel, int(seed))
if st.session_state.get("live_gerechnet") == (kuerzel, int(seed)):
    live = rechne_live(kuerzel, int(seed))
    band = D.werte("v1")[zelle["name"]]["werte"]
    s_live, s_band = A.sieger_menge(live), A.sieger_menge(band)
    st.dataframe([{"Verfahren": C.KURZ[k], "Tabelle": T.mit_se(*band[k]), "jetzt gerechnet": T.mit_se(*live[k])} for k in zelle["kand"]],
                 hide_index=True, width="stretch")
    if live == band or all(abs(live[k][0] - band[k][0]) <= 1e-6 * max(1.0, abs(band[k][0])) for k in band):
        st.success("Dieselben Zahlen wie in der Tabelle.")
    elif s_live == s_band:
        st.success(f"Andere Zufallszahlen, dieselben guten Verfahren: {T.liste(s_live)}.")
    else:
        st.warning(f"Mit diesem Zufalls-Seed sind andere Verfahren unter den besten: {T.liste(s_live)} (Tabelle: {T.liste(s_band)}).")

# --- Nur den Besten finden ---------------------------------------------------------------------------------------------------------------------
st.header("Nur den Besten finden")
st.markdown(
    "Wenn nach T Versuchen **nur eine Option genannt** wird und der Ertrag unterwegs nicht zählt, ist das Ziel ein anderes. Maß: wie oft die falsche genannt wird "
    "(Fehlerwahrscheinlichkeit). Verglichen: gleichverteilt testen, Sequential Halving, Successive Rejects, UCB1 und Thompson, jeweils mit einer Regel, wie am Ende "
    "genannt wird."
)
g_alle = ("ga", "e", "z")
u_gl = D.paar_zaehlung("ucb1_mittel", "gleich", g_alle)
u_gross = D.paar_zaehlung("ucb1_mittel", "gleich", ("gross",))
sh_u = D.paar_zaehlung("sh", "ucb1_mittel", g_alle)
sh_u_gross = D.paar_zaehlung("sh", "ucb1_mittel", ("gross",))
sha_u, sha_u_gross = D.paar_zaehlung("sh_alle", "ucb1_mittel", g_alle), D.paar_zaehlung("sh_alle", "ucb1_mittel", ("gross",))
sha_sh = D.paar_zaehlung("sh_alle", "sh")
sh_gl, sha_gl = D.paar_zaehlung("sh", "gleich"), D.paar_zaehlung("sh_alle", "gleich")
vert = D.paar_zaehlung("ucb1_vert", "gleich", g_alle)
meist = D.paar_zaehlung("ucb1_meist", "ucb1_mittel", g_alle)
sr_u, ts_u = D.paar_zaehlung("sr", "ucb1_mittel", g_alle), D.paar_zaehlung("ts_mittel", "ucb1_mittel", g_alle)
sr_u_gross, ts_u_gross = D.paar_zaehlung("sr", "ucb1_mittel", ("gross",)), D.paar_zaehlung("ts_mittel", "ucb1_mittel", ("gross",))
beispiel = D.endwahl_zelle("gross", 128, 0.2, 100)["werte"]
st.markdown(
    f"* **UCB1 behalten und am Ende den besten Mittelwert nennen:** in den {sum(u_gl)} Zellen mit höchstens 16 Optionen {T.mal(u_gl[0])} besser als gleichverteilt, "
    f"{T.mal(u_gl[2])} schlechter; bei 32 bis 128 Optionen {T.mal(u_gross[0])} besser, {T.mal(u_gross[2])} schlechter ({sum(u_gross)} Zellen).\n"
    f"* **Sequential Halving gegen UCB1, ohne frühere Runden:** bis 16 Optionen {T.mal(sh_u[0])} besser, {T.mal(sh_u[2])} schlechter; mit vielen Optionen "
    f"{T.mal(sh_u_gross[0])} besser, {T.mal(sh_u_gross[2])} schlechter.\n"
    f"* **Dasselbe mit allen Zügen:** bis 16 Optionen {T.mal(sha_u[0])} besser, {T.mal(sha_u[2])} schlechter; mit vielen Optionen {T.mal(sha_u_gross[0])} besser, "
    f"{T.mal(sha_u_gross[2])} schlechter. Diese Fassung ist in {sha_sh[0]} der {sum(sha_sh)} Zellen besser als die ohne frühere Runden und {T.mal(sha_sh[2])} "
    f"schlechter; schlechter als gleichverteilt ist sie in {sha_gl[2]} {'Zelle' if sha_gl[2] == 1 else 'Zellen'}, die andere in {sh_gl[2]}.\n"
    f"* **Successive Rejects und Thompson gegen UCB1:** bis 16 Optionen meist gleichauf (Successive Rejects {T.mal(sr_u[0])} besser, {T.mal(sr_u[2])} schlechter; "
    f"Thompson {T.mal(ts_u[0])} besser, {T.mal(ts_u[2])} schlechter); mit 32 bis 128 Optionen in {sr_u_gross[0]} bzw. {ts_u_gross[0]} von {sum(sr_u_gross)} Zellen besser.\n"
    f"* **Die Nennregel ist entscheidend:** eine nach den Zuganteilen gewürfelte Option ist in {vert[2]} von {sum(vert)} Zellen schlechter als gleichverteilt. "
    f"Meistgezogen statt bester Mittelwert: {T.mal(meist[0])} besser, {T.mal(meist[2])} schlechter.\n"
    f"* **Wenig Regret unterwegs heißt nicht, am Ende richtig zu liegen** (128 Optionen, Abstand 0,2, 100 Versuche je Option): Sequential Halving hat weniger "
    f"kumulierten Regret als UCB1 ({T.zahl(beispiel['sh'][4], 0)} bzw. mit allen Zügen {T.zahl(beispiel['sh_alle'][4], 0)} gegen "
    f"{T.zahl(beispiel['ucb1_mittel'][4], 0)}) und nennt doch viel öfter die falsche ({T.zahl(beispiel['sh'][0], 3)} bzw. {T.zahl(beispiel['sh_alle'][0], 3)} "
    f"gegen {T.zahl(beispiel['ucb1_mittel'][0], 3)})."
)
st.caption("„Besser“ und „schlechter“: Unterschied der Fehlerwahrscheinlichkeit über zwei Standardfehler der Differenz und mindestens 0,02 "
           "(vorab festgelegt). Je Zelle ein Zufalls-Seed. Sequential Halving: je Runde gleich viele Züge für jede verbliebene Option, die schwächere Hälfte scheidet "
           "aus; entweder werten die Ausscheidungen nur die Züge der Runde (frühere werden verworfen) oder alle bisherigen.")

c1, c2, c3 = st.columns(3)
fam = c1.selectbox("Familie", list(FAMILIEN), format_func=FAMILIEN.get, key="end_familie")
ks = sorted({z["K"] for z in D.endwahl_zellen((fam,))})
k_end = c2.selectbox("Optionen K", ks, index=min(3, len(ks) - 1), key=f"end_k_{fam}")
ds = sorted({z["D"] for z in D.endwahl_zellen((fam,)) if z["K"] == k_end})
d_end = c3.selectbox("Abstand zum Zweiten" if fam != "e" else "Abstand zum nahen Konkurrenten", ds, index=min(1, len(ds) - 1),
                     format_func=lambda x: T.zahl(x, 2), key=f"end_d_{fam}_{k_end}")
zz = sorted((z for z in D.endwahl_zellen((fam,)) if z["K"] == k_end and z["D"] == d_end), key=lambda z: z["c"])
figur = go.Figure()
for name, titel in LINIEN.items():
    figur.add_trace(go.Scatter(x=[z["c"] for z in zz], y=[z["werte"][name][0] for z in zz], name=titel, mode="lines+markers",
                               line=dict(dash="dot" if name in ("ucb1_vert", "ucb1_meist") else "solid")))
figur.update_layout(xaxis=dict(title="Versuche je Option (T = c · K)", type="log", fixedrange=True, tickvals=[z["c"] for z in zz]),
                    yaxis=dict(title="Fehlerwahrscheinlichkeit", fixedrange=True, rangemode="tozero"), height=420, margin=dict(l=10, r=10, t=10, b=10),
                    legend=dict(orientation="h", yanchor="top", y=-0.2))
st.plotly_chart(figur, width="stretch", key="end_chart", config={"displayModeBar": False})
st.dataframe([{"Verfahren": titel, **{f"c={z['c']}": T.zahl(z["werte"][name][0], 3) for z in zz}} for name, titel in LINIEN.items()],
             hide_index=True, width="stretch")
st.caption(f"Fehlerwahrscheinlichkeit, {zz[0]['R']} Läufe je Zelle (Standardfehler höchstens {T.zahl(0.5 / zz[0]['R'] ** 0.5, 3)}).")

# --- Grenzen, Brücken, Mathematik ------------------------------------------------------------------------------------------------------------
st.header("🚧 Wo die Annahmen enden")
st.markdown(
    "* **Nur eine Besonderheit.** Sobald zwei Annahmen verletzt sind (verspätet und die Welt springt), ist nichts gemessen; die Regel sagt das.\n"
    "* **Keine unabhängige Prüfung der Regel.** Regel und Zellen kommen aus derselben Reihe: gleiche Art von Simulatoren, gleiche Familien von Instanzen. „Frisch“ "
    "heißt: neue Zufalls-Seeds, teils neue Parameter. Einige Zellen wiederholen bekannte Fälle: E5 und E6 sind Punkte aus „Nur den Besten finden“, S5 hat eine "
    "bekannte exakte Antwort, C5 und C8 nutzen Welten aus „Wenn das Modell nicht passt“, C6 und C7 liegen beiderseits der geänderten Schwelle. Gewählt hat die Zellen, "
    "wer die Fehlschläge von v1 kannte; sie enthalten gezielt die bekannten Schwachstellen.\n"
    "* **Gezielte Folgen nur gegen UCB1.** Alle Folgen dieser Art zielen auf UCB1; gegen Thompson gerichtete sind nicht gemessen.\n"
    "* **„Trifft“ ist mild.** Eine Empfehlung mit zwei Verfahren trifft leichter; deshalb steht die strenge Zählung daneben.\n"
    "* **Die Größen der Regel kennt man nicht immer.** Was ein Merkmal höchstens bringt, ist in der Simulation bekannt, sonst muss man es schätzen.\n"
    "* **Nur diese Modelle:** Erträge 0 oder 1, Budget mit beta-verteiltem Verbrauch, Duelle nach Bradley-Terry, Tagesmuster als Kosinus. Rechenzeiten spielen keine Rolle."
)
st.header("🧭 Zu den Stücken der Reihe")
st.markdown("\n".join(f"* {T.link(s)}" for s in T.STUECKE))

with st.expander("📐 Mathematische Formulierung"):
    st.markdown("**Verlust** eines Verfahrens in einer Zelle, je Lauf gerechnet und über die Läufe gemittelt (Mittel m, Standardfehler se). Er hängt von der Art "
                "der Zelle ab. Bei gewürfelten Erträgen der **Pseudo-Regret** (bei Duellen über beide verglichenen Optionen summiert):")
    st.latex(r"R_T=\sum_{t=1}^{T}\left(\theta^\star_t-\theta_{a_t,t}\right)")
    st.markdown("Bei gezielten Folgen der **Regret im Rückblick**: die beste feste Option über alle Runden minus die erhaltenen Erträge x.")
    st.latex(r"R_T^{\text{Folge}}=\max_k\sum_{t=1}^{T}x_{k,t}-\sum_{t=1}^{T}x_{a_t,t}")
    st.markdown("Beim Budget der **Abstand zum Orakel** (mittlerer Ertrag G, bis das Budget B verbraucht ist), bei „nur die Wahl am Ende“ der **einfache Regret** "
                "der genannten Option J:")
    st.latex(r"V_B=\overline{G}_{\text{Orakel}}(B)-\overline{G}(B),\qquad r=\theta^\star-\theta_{J}")
    st.markdown("**Auswertregel** (unverändert aus der Datei der eingefrorenen Regel). Kandidat c ist schlechter als der beste b, wenn")
    st.latex(r"m_c-m_b>2\sqrt{se_c^2+se_b^2}\quad\text{und}\quad m_c-m_b>0{,}1\cdot|m_b|.")
    st.markdown(
        "**Beispiel von Hand** (Verlust ± Standardfehler): A = 100 ± 2, B = 108 ± 2, C = 130 ± 16, D = 130 ± 5. Der beste ist A.\n\n"
        "* B: Abstand 8, das sind über zwei Standardfehler (5,7), aber keine zehn Prozent von 100: nicht schlechter.\n"
        "* C: Abstand 30, aber nur 1,9 Standardfehler der Differenz (32,2 wären zwei): nicht schlechter.\n"
        "* D: Abstand 30, über 10,8 und über zehn Prozent: schlechter.\n\n"
        "Unter den besten sind also A, B und C."
    )
    st.markdown(
        f"**Eingefroren.** Regel v1, SHA-256 `{A.soll_v1()}`, festgehalten vor ihrem ersten Lauf. Regel v2, SHA-256 `{A.soll_v2()}`, festgehalten "
        f"am {A.zeit_v2().replace('T', ' um ')} Uhr vor dem ersten Lauf der frischen Zellen und nach Kenntnis der Fehlschläge von v1."
    )

st.caption("Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning "
           "([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).")
