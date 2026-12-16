"""Messreihe 06 (Stück 11, Verfahrenswahl): EINGEFRORENE Entscheidungsregel, Auswertregel und Zellen.

Diese Datei wird VOR dem ersten Lauf mit SHA-256 festgehalten (messreihe_06_pruefsumme.txt); die Läufe prüfen die Summe und brechen bei Abweichung ab.
Reine Python-Datei ohne Zufall. Die Regel kennt nur Antworten auf fünf Fragen und drei Größen (K, T, Sprungrate) plus zwei Kontextgrößen.

FÜNF FRAGEN (Antwortwerte):
  F1 rueckmeldung: 'sofort' | 'verspaetet' | 'vergleich'      (kommt die Rückmeldung sofort als Zahl, verspätet als Zahl, oder sieht man nur Vergleiche?)
  F2 ziel:         'ertrag' | 'endentscheidung'               (zählt der Ertrag während des Lernens, oder nur der am Ende genannte Arm?)
  F3 budget:       'keins' | 'rangfolge_gleich' | 'rangfolge_verschieden'   (verbraucht jede Ziehung ein knappes Budget; ordnen Ertrag je Ziehung und Ertrag je Verbrauch gleich?)
  F4 umwelt:       'stationaer' | 'wandel' | 'feindlich'      (ändert sich die Welt (Sprünge), oder ist die Rückmeldung eine feste, auf das Verfahren zugeschnittene Tabelle?)
  F5 kontext:      'keiner' | 'ja'                            (gibt es ein Merkmal je Runde, das die beste Station wechselt?)
Zusatzgrößen: K (Arme), T (Runden), sprungrate (Sprünge je 1000 Runden, nur bei 'wandel'), kontext_gewinn (= r_fest * T, Regret je Runde des besten festen Arms
gegen die beste Station je Runde mal T), kontext_passt (True, wenn das Merkmal zum Muster passt), gewinner (True, wenn es einen Condorcet-Gewinner gibt).

REGEL: Genau eine verletzte Annahme wird bedient (Kombinationen sind nicht gemessen: Rückgabe None). Schwellen stammen aus den Plänen 01, 03, 04, 05, 07, 10:
  keine Verletzung: K <= 3 und T <= 40 -> gierig (Plan 01); T >= 100 -> thompson (Plan 01, 02); sonst None (Kreuzung nicht gemessen).
  vergleich: ohne Gewinner None (Regret nicht definiert, Plan 10); K >= 8 -> if2, sonst duell_ucb (Plan 10).
  verspaetet: thompson (Plan 08).   endentscheidung: K >= 32 -> {sr, ts_mittel}, sonst {ucb1_mittel, ts_mittel} (Plan 07).
  budget: rangfolge_gleich -> naiv; rangfolge_verschieden -> {quot, erst} (Plan 09).
  wandel: sprungrate <= 1,0 (je 1000 Runden) -> cusum, sonst ucb1 (Plan 05).   feindlich: exp3 (Plan 06).
  kontext: kontext_gewinn < GEWINN_SCHWELLE -> ignorieren; sonst passt -> linucb_passend; sonst zerlegung12 (Plan 03, 04).

AUSWERTREGEL (je Zelle, Verlust = Regret bzw. einfacher Regret, kleiner ist besser, je Kandidat Mittel und Standardfehler):
  Ein Kandidat c ist SCHLECHTER als der beste b, wenn m_c - m_b > 2 * sqrt(se_c^2 + se_b^2) UND m_c - m_b > 0,10 * |m_b|. Die SIEGER-MENGE sind alle nicht schlechteren Kandidaten.
  TREFFER: die Empfehlungsmenge schneidet die Sieger-Menge. VORN: die Sieger-Menge liegt ganz in der Empfehlungsmenge.
  MASSSTAB: 'immer Thompson' trifft, wenn ein Thompson-Kandidat (thompson, ts_mittel, ignorieren) in der Sieger-Menge liegt; 'immer UCB1' mit (ucb1, ucb1_mittel, naiv).
  Zellen ohne Empfehlung (None) werden ausgewiesen, aber nicht gezählt.
"""
import math

GEWINN_SCHWELLE = 171.0      # Plan 03: Mehrkosten von LinUCB gegenüber Thompson bei d = 5, T = 10^4 (kleinere d: 21)
REL = 0.10
NSE = 2.0
THOMPSON_ISH = ("thompson", "ts_mittel", "ignorieren")
UCB1_ISH = ("ucb1", "ucb1_mittel", "naiv")


def empfehle(a):
    """a: dict mit rueckmeldung, ziel, budget, umwelt, kontext und den Zusatzgrößen. Rückgabe (Menge von Verfahrens-IDs oder None, Begründung)."""
    abw = [a["rueckmeldung"] != "sofort", a["ziel"] != "ertrag", a["budget"] != "keins", a["umwelt"] != "stationaer", a["kontext"] != "keiner"]
    n = sum(abw)
    if n > 1:
        return None, "mehrere Annahmen verletzt: Kombination nicht gemessen"
    K, T = a.get("K"), a.get("T")
    if n == 0:
        if K <= 3 and T <= 40:
            return {"gierig"}, "kurzer Horizont, K <= 3"
        if T >= 100:
            return {"thompson"}, "keine Annahme verletzt, T >= 100"
        return None, "Horizont zwischen 40 und 100: Kreuzung nicht gemessen"
    if a["rueckmeldung"] == "vergleich":
        if not a.get("gewinner", True):
            return None, "kein Condorcet-Gewinner: Regret nicht definiert"
        return ({"if2"} if K >= 8 else {"duell_ucb"}), "nur Vergleiche"
    if a["rueckmeldung"] == "verspaetet":
        return {"thompson"}, "verspätete Rückmeldung"
    if a["ziel"] == "endentscheidung":
        return ({"sr", "ts_mittel"} if K >= 32 else {"ucb1_mittel", "ts_mittel"}), "nur die Endentscheidung zählt"
    if a["budget"] == "rangfolge_gleich":
        return {"naiv"}, "Budget, gleiche Rangfolge"
    if a["budget"] == "rangfolge_verschieden":
        return {"quot", "erst"}, "Budget, Rangfolgen verschieden"
    if a["umwelt"] == "wandel":
        return ({"cusum"} if a["sprungrate"] <= 1.0 else {"ucb1"}), "Wandel"
    if a["umwelt"] == "feindlich":
        return {"exp3"}, "feste Tabelle gegen das Verfahren"
    if a["kontext_gewinn"] < GEWINN_SCHWELLE:
        return {"ignorieren"}, "Kontext schwach"
    return ({"linucb_passend"} if a["kontext_passt"] else {"zerlegung12"}), "Kontext stark"


def budget_antwort(theta, c):
    """Frage 3 aus einer Instanz: gleiche Rangfolge heißt argmax theta == argmax theta/c."""
    r = [t / x for t, x in zip(theta, c)]
    return "rangfolge_gleich" if r.index(max(r)) == list(theta).index(max(theta)) else "rangfolge_verschieden"


def sieger_menge(werte):
    """werte: {id: (mittel, se)} (Verlust, kleiner besser). Rückgabe Menge der nicht schlechteren Kandidaten."""
    bid = min(werte, key=lambda k: (werte[k][0], k))
    mb, sb = werte[bid]
    out = set()
    for k, (m, s) in werte.items():
        d = m - mb
        schlechter = d > NSE * math.hypot(s, sb) and d > REL * abs(mb)
        if not schlechter:
            out.add(k)
    return out


def bewerte(emp, werte):
    """emp: Menge der empfohlenen IDs (nur solche, die in werte vorkommen, zählen). Rückgabe dict(treffer, vorn, sieger)."""
    S = sieger_menge(werte)
    e = set(emp) & set(werte)
    return {"treffer": bool(e & S), "vorn": bool(S) and S <= set(emp), "sieger": S}


def massstab(werte):
    S = sieger_menge(werte)
    out = {}
    for name, fam in (("thompson", THOMPSON_ISH), ("ucb1", UCB1_ISH)):
        vorhanden = [k for k in werte if k in fam]
        out[name] = None if not vorhanden else bool(set(vorhanden) & S)
    return out


A0 = dict(rueckmeldung="sofort", ziel="ertrag", budget="keins", umwelt="stationaer", kontext="keiner")


def _a(**kw):
    d = dict(A0)
    d.update(kw)
    return d


# Zellen der Vorhersage (frische Parameter, feste Seeds ab 600000). 'art' wählt den Simulator im Laufskript.
STAT_KAND = ["gierig", "eps", "ucb1", "thompson"]
ZELLEN = [
    dict(name="S1 stationaer K=6 Luecke 0,1 T=2000", art="stat", K=6, gap=0.1, T=2000, R=100, seed=600101, a=_a(K=6, T=2000), kand=STAT_KAND),
    dict(name="S2 Bayes K=3 T=30", art="bayes", K=3, T=30, R=4000, seed=600102, a=_a(K=3, T=30), kand=STAT_KAND),
    dict(name="S3 Bayes K=3 T=150", art="bayes", K=3, T=150, R=2000, seed=600103, a=_a(K=3, T=150), kand=STAT_KAND),
    dict(name="V1 verspaetet K=8 Luecke 0,15 D=100 T=3000", art="verz", K=8, gap=0.15, D=100, T=3000, R=100, seed=600201,
         a=_a(rueckmeldung="verspaetet", K=8, T=3000), kand=["thompson", "ucb1", "qpmd", "ucb1a"]),
    dict(name="V2 verspaetet K=4 Luecke 0,2 D=300 T=1500", art="verz", K=4, gap=0.2, D=300, T=1500, R=100, seed=600202,
         a=_a(rueckmeldung="verspaetet", K=4, T=1500), kand=["thompson", "ucb1", "qpmd", "ucb1a"]),
    dict(name="E1 Endentscheidung K=12 D=0,15 c=40", art="end", K=12, D=0.15, c=40, R=1000, seed=600301,
         a=_a(ziel="endentscheidung", K=12, T=480), kand=["gleich", "sh", "sr", "ucb1_mittel", "ts_mittel"]),
    dict(name="E2 Endentscheidung K=6 D=0,05 c=200", art="end", K=6, D=0.05, c=200, R=1000, seed=600302,
         a=_a(ziel="endentscheidung", K=6, T=1200), kand=["gleich", "sh", "sr", "ucb1_mittel", "ts_mittel"]),
    dict(name="E3 Endentscheidung K=48 D=0,1 c=40", art="end", K=48, D=0.1, c=40, R=400, seed=600303,
         a=_a(ziel="endentscheidung", K=48, T=1920), kand=["gleich", "sh", "sr", "ucb1_mittel", "ts_mittel"]),
    dict(name="W1 Wandel K=5 U=2 T=4000", art="wandel", K=5, U=2, T=4000, S=40, seed=600401,
         a=_a(umwelt="wandel", K=5, T=4000, sprungrate=2 / 4000 * 1000), kand=["ucb1", "thompson", "cusum", "sw_ucb400", "sw_ts400"]),
    dict(name="W2 Wandel K=8 U=4 T=4000", art="wandel", K=8, U=4, T=4000, S=40, seed=600402,
         a=_a(umwelt="wandel", K=8, T=4000, sprungrate=4 / 4000 * 1000), kand=["ucb1", "thompson", "cusum", "sw_ucb400", "sw_ts400"]),
    dict(name="W3 Wandel K=5 U=12 T=4000", art="wandel", K=5, U=12, T=4000, S=40, seed=600403,
         a=_a(umwelt="wandel", K=5, T=4000, sprungrate=12 / 4000 * 1000), kand=["ucb1", "thompson", "cusum", "sw_ucb400", "sw_ts400"]),
    dict(name="W4 Wandel K=5 U=40 T=4000", art="wandel", K=5, U=40, T=4000, S=40, seed=600404,
         a=_a(umwelt="wandel", K=5, T=4000, sprungrate=40 / 4000 * 1000), kand=["ucb1", "thompson", "cusum", "sw_ucb400", "sw_ts400"]),
    dict(name="G1 Gegner K=4 Luecke 0,15 q=0,25 T=5000", art="gegner", K=4, gap=0.15, q=0.25, T=5000, R=40, seed=600501,
         a=_a(umwelt="feindlich", K=4, T=5000), kand=["ucb1", "thompson", "exp3"]),
    dict(name="G2 Gegner K=3 Luecke 0,2 q=0,4 T=3000", art="gegner", K=3, gap=0.2, q=0.4, T=3000, R=40, seed=600502,
         a=_a(umwelt="feindlich", K=3, T=3000), kand=["ucb1", "thompson", "exp3"]),
    dict(name="U1 Budget F3 B=1000", art="budget", theta=(0.85, 0.55, 0.35), cost=(0.8, 0.25, 0.15), B=1000, R=200, seed=600601,
         a=_a(budget=budget_antwort((0.85, 0.55, 0.35), (0.8, 0.25, 0.15)), K=3, T=1000), kand=["naiv", "quot", "erst"]),
    dict(name="U2 Budget K=4 B=300", art="budget", theta=(0.9, 0.7, 0.5, 0.4), cost=(0.9, 0.3, 0.4, 0.1), B=300, R=200, seed=600602,
         a=_a(budget=budget_antwort((0.9, 0.7, 0.5, 0.4), (0.9, 0.3, 0.4, 0.1)), K=4, T=300), kand=["naiv", "quot", "erst"]),
    dict(name="U3 Budget gleiche Rangfolge B=1000", art="budget", theta=(0.8, 0.5, 0.3), cost=(0.6, 0.5, 0.4), B=1000, R=200, seed=600603,
         a=_a(budget=budget_antwort((0.8, 0.5, 0.3), (0.6, 0.5, 0.4)), K=3, T=1000), kand=["naiv", "quot", "erst"]),
    dict(name="D1 Duell K=12 Abstand 0,3 T=20000", art="duell", K=12, spacing=0.3, T=20000, R=60, seed=600701,
         a=_a(rueckmeldung="vergleich", K=12, T=20000, gewinner=True), kand=["if1", "if2", "duell_ucb", "zufall"]),
    dict(name="D2 Duell K=5 Abstand 0,25 T=20000", art="duell", K=5, spacing=0.25, T=20000, R=60, seed=600702,
         a=_a(rueckmeldung="vergleich", K=5, T=20000, gewinner=True), kand=["if1", "if2", "duell_ucb", "zufall"]),
    dict(name="D3 Duell K=8 Abstand 0,15 T=20000", art="duell", K=8, spacing=0.15, T=20000, R=60, seed=600703,
         a=_a(rueckmeldung="vergleich", K=8, T=20000, gewinner=True), kand=["if1", "if2", "duell_ucb", "zufall"]),
    dict(name="C1 Kontext m=2 s=0,3 unbekannt", art="kontext", K=5, m=2, s=0.3, T=5000, S=40, seed=600801, passt=False,
         a=_a(kontext="ja", K=5, T=5000), kand=["ignorieren", "ucb1", "roh", "kreis1", "zerlegung12"]),
    dict(name="C2 Kontext m=1 s=0,3 passt", art="kontext", K=5, m=1, s=0.3, T=5000, S=40, seed=600802, passt=True,
         a=_a(kontext="ja", K=5, T=5000), kand=["ignorieren", "ucb1", "roh", "kreis1", "zerlegung12", "linucb_passend"]),
    dict(name="C3 Kontext m=1 s=0,03 schwach", art="kontext", K=5, m=1, s=0.03, T=5000, S=40, seed=600803, passt=True,
         a=_a(kontext="ja", K=5, T=5000), kand=["ignorieren", "ucb1", "roh", "kreis1", "zerlegung12", "linucb_passend"]),
    dict(name="C4 Kontext m=3 s=0,3 unbekannt", art="kontext", K=5, m=3, s=0.3, T=5000, S=40, seed=600804, passt=False,
         a=_a(kontext="ja", K=5, T=5000), kand=["ignorieren", "ucb1", "roh", "kreis1", "zerlegung12"]),
]
