"""Regel v2: nachträglich aus den Fehlschlägen von v1 und den READMEs der gebauten Demos abgeleitet, VOR dem ersten Lauf der v2-Zellen festgehalten.

Diese Datei wird mit SHA-256 festgehalten (regeln/pruefsumme_v2.txt); ein Test und das Rechenskript prüfen die Summe. Sie enthält die Regel, die Kandidaten je Zelle, alle
Verfahrensparameter und die frischen Zellen (Zufalls-Seeds ab 610000). Die Regel v1 (regeln/messreihe_06_regel.py) bleibt unverändert; die Auswertregel (schlechter, Treffer,
vorn) ist die von v1 und wird aus jener Datei benutzt.

Änderungen gegenüber v1 (alle nachträglich, also kein unabhängiger Beleg auf den alten Zellen):
  1. Kontextschwelle je nach Merkmalszahl: 47 bei höchstens zwei Merkmalen, 176 bei fünf (gemessene Mehrkosten von LinUCB bei s = 0 in der Demo „Kontextuelle Bandits“).
  2. Frequenz unbekannt: Kreis(1,2) oder Zerlegung (v1: nur Zerlegung).
  3. Budget mit gleicher Rangfolge: naiv oder erst erkunden (v1: nur naiv).
  4. Gegner: EXP3 (mit Garantie) oder Thompson (nur gemessen, ohne Garantie); beide Angaben werden getrennt geführt.
  5. Wandel: bis 1 Sprung je 1000 Runden Neustart nach Erkennung (h = 8, Toleranz gleich der halben Sprunggröße), ab 3 Sprüngen UCB1, dazwischen nicht gemessen.
  6. Ohne verletzte Annahme: Gierig (Gleichstand zufällig) nur für 5 bis 40 Runden, Thompson ab 100 Runden und höchstens 16 Armen.
"""

SCHWELLE_WENIGE_MERKMALE = 47.0      # höchstens zwei Merkmale
SCHWELLE_FUENF_MERKMALE = 176.0      # fünf Merkmale
GARANTIE_GEGNER = ("exp3",)          # nur EXP3 hat eine Garantie für vorab festgelegte Folgen; Thompson ist dort nur gemessen

PARAMETER = dict(
    thompson_prior="Beta(1,1)",
    eps=0.1,
    gierig_gleichstand="zufall",
    cusum_h=8.0,
    cusum_delta=0.1,                 # halbe Sprunggröße: die beste Station liegt nach jedem Sprung 0,2 vorn
    cusum_nmin=20,
    sw_tau=400,
    exp3_faktor=1.0,                 # Lernrate aus Satz 11.2 bei bekanntem Horizont
    budget_breite=0.5,
    budget_n0=20,
    duell_alpha=1.0,
    linucb_alpha=1.0,
    linucb_lambda=1.0,
)


def empfehle(a):
    """a: dict mit rueckmeldung, ziel, budget, umwelt, kontext und den Zusatzgrößen. Rückgabe (Menge von Verfahrens-IDs oder None, Begründung)."""
    verletzt = [a["rueckmeldung"] != "sofort", a["ziel"] != "ertrag", a["budget"] != "keins", a["umwelt"] != "stationaer", a["kontext"] != "keiner"]
    n = sum(verletzt)
    if n > 1:
        return None, "Mehrere Annahmen sind verletzt: diese Kombination ist nicht gemessen."
    K, T = a.get("K"), a.get("T")
    if n == 0:
        if K <= 3 and 5 <= T <= 40:
            return {"gierig"}, "Kurzer Horizont bei höchstens drei Armen: Gierig mit zufälligem Gleichstandsbruch."
        if T >= 100 and K <= 16:
            return {"thompson"}, "Keine Annahme verletzt und mindestens 100 Runden: Thompson Sampling."
        return None, "Für diesen Horizont oder diese Armzahl ist die Wahl nicht gemessen."
    if a["rueckmeldung"] == "vergleich":
        if not a.get("gewinner", True):
            return None, "Ohne Condorcet-Gewinner ist der Regret nicht definiert."
        if K >= 8:
            return {"if2"}, "Nur Vergleiche und mindestens acht Arme: Interleaved Filter 2."
        return {"duell_ucb"}, "Nur Vergleiche und höchstens sieben Arme: Duell-UCB (eigener Entwurf)."
    if a["rueckmeldung"] == "verspaetet":
        return {"thompson"}, "Die Rückmeldung kommt verspätet: Thompson Sampling."
    if a["ziel"] == "endentscheidung":
        if K >= 32:
            return {"sr", "ts_mittel"}, "Nur die Endentscheidung zählt, viele Arme: Successive Rejects oder Thompson."
        return {"ucb1_mittel", "ts_mittel"}, "Nur die Endentscheidung zählt: UCB1 oder Thompson, genannt wird der beste Mittelwert."
    if a["budget"] == "rangfolge_gleich":
        return {"naiv", "erst"}, "Ertrag je Ziehung und Ertrag je Verbrauch ordnen gleich: naives UCB1 oder erst erkunden."
    if a["budget"] == "rangfolge_verschieden":
        return {"quot", "erst"}, "Ertrag je Ziehung und Ertrag je Verbrauch ordnen verschieden: ein Verfahren mit dem Quotienten."
    if a["umwelt"] == "wandel":
        if a["sprungrate"] <= 1.0:
            return {"cusum"}, "Seltene Sprünge: Neustart nach Erkennung (h = 8, Toleranz halbe Sprunggröße)."
        if a["sprungrate"] >= 3.0:
            return {"ucb1"}, "Häufige Sprünge: UCB1 ohne Vergessen."
        return None, "Zwischen 1 und 3 Sprüngen je 1000 Runden ist nichts gemessen."
    if a["umwelt"] == "feindlich":
        return {"exp3", "thompson"}, "Vorab festgelegte Folge: EXP3 mit Garantie, Thompson nur gemessen."
    schwelle = SCHWELLE_WENIGE_MERKMALE if a.get("merkmale", 2) <= 2 else SCHWELLE_FUENF_MERKMALE
    if a["kontext_gewinn"] < schwelle:
        return {"ignorieren"}, "Der Kontext bringt weniger, als er zu lernen kostet: ohne Kontext spielen."
    if a["kontext_passt"]:
        return {"linucb_passend"}, "Das Merkmal passt zum Muster: LinUCB."
    return {"kreis12", "zerlegung12"}, "Die Frequenz ist unbekannt: Kreis(1,2) oder Zerlegung in zwölf Gruppen."


def budget_antwort(theta, c):
    """Frage 3 aus einer Instanz: gleiche Rangfolge heißt argmax theta == argmax theta/c."""
    r = [t / x for t, x in zip(theta, c)]
    return "rangfolge_gleich" if r.index(max(r)) == list(theta).index(max(theta)) else "rangfolge_verschieden"


A0 = dict(rueckmeldung="sofort", ziel="ertrag", budget="keins", umwelt="stationaer", kontext="keiner")


def _a(**kw):
    d = dict(A0)
    d.update(kw)
    return d


def _budget(name, theta, cost, B, seed):
    return dict(name=name, art="budget", theta=theta, cost=cost, B=B, R=200, seed=seed,
                a=_a(budget=budget_antwort(theta, cost), K=len(theta), T=B), kand=["naiv", "quot", "erst"])


def _kontext(name, m, s, seed, passt):
    kand = ["ignorieren", "ucb1", "roh", "kreis1", "kreis12", "zerlegung12"] + (["linucb_passend"] if passt else [])
    return dict(name=name, art="kontext", K=5, m=m, s=s, T=5000, S=40, seed=seed, passt=passt,
                a=_a(kontext="ja", K=5, T=5000, merkmale=2), kand=kand)


STAT_KAND = ["gierig", "eps", "ucb1", "thompson"]
END_KAND = ["gleich", "sh", "sr", "ucb1_mittel", "ts_mittel"]
WANDEL_KAND = ["ucb1", "thompson", "cusum", "sw_ucb400", "sw_ts400"]
GEGNER_KAND = ["ucb1", "thompson", "exp3"]
VERZ_KAND = ["thompson", "ucb1", "qpmd", "ucb1a"]
DUELL_KAND = ["if1", "if2", "duell_ucb", "zufall"]

ZELLEN = [
    dict(name="S4 stationär K=4 Lücke 0,15 T=3000", art="stat", K=4, gap=0.15, T=3000, R=100, seed=610101, a=_a(K=4, T=3000), kand=STAT_KAND),
    dict(name="S5 Bayes K=2 T=20", art="bayes", K=2, T=20, R=4000, seed=610102, a=_a(K=2, T=20), kand=STAT_KAND),
    dict(name="S6 Bayes K=3 T=300", art="bayes", K=3, T=300, R=1000, seed=610103, a=_a(K=3, T=300), kand=STAT_KAND),
    dict(name="V3 verspätet K=6 Lücke 0,1 D=150 T=4000", art="verz", K=6, gap=0.1, D=150, T=4000, R=100, seed=610201,
         a=_a(rueckmeldung="verspaetet", K=6, T=4000), kand=VERZ_KAND),
    dict(name="V4 verspätet K=3 Lücke 0,2 D=50 T=2000", art="verz", K=3, gap=0.2, D=50, T=2000, R=100, seed=610202,
         a=_a(rueckmeldung="verspaetet", K=3, T=2000), kand=VERZ_KAND),
    dict(name="E4 Endentscheidung K=10 D=0,1 c=100", art="end", K=10, D=0.1, c=100, R=1000, seed=610301,
         a=_a(ziel="endentscheidung", K=10, T=1000), kand=END_KAND),
    dict(name="E5 Endentscheidung K=4 D=0,1 c=50", art="end", K=4, D=0.1, c=50, R=1000, seed=610302,
         a=_a(ziel="endentscheidung", K=4, T=200), kand=END_KAND),
    dict(name="E6 Endentscheidung K=64 D=0,1 c=20", art="end", K=64, D=0.1, c=20, R=400, seed=610303,
         a=_a(ziel="endentscheidung", K=64, T=1280), kand=END_KAND),
    dict(name="W5 Wandel K=5 U=1 T=5000", art="wandel", K=5, U=1, T=5000, S=40, seed=610401,
         a=_a(umwelt="wandel", K=5, T=5000, sprungrate=1 / 5000 * 1000), kand=WANDEL_KAND),
    dict(name="W6 Wandel K=6 U=3 T=5000", art="wandel", K=6, U=3, T=5000, S=40, seed=610402,
         a=_a(umwelt="wandel", K=6, T=5000, sprungrate=3 / 5000 * 1000), kand=WANDEL_KAND),
    dict(name="W7 Wandel K=5 U=25 T=5000", art="wandel", K=5, U=25, T=5000, S=40, seed=610403,
         a=_a(umwelt="wandel", K=5, T=5000, sprungrate=25 / 5000 * 1000), kand=WANDEL_KAND),
    dict(name="W8 Wandel K=4 U=50 T=5000", art="wandel", K=4, U=50, T=5000, S=40, seed=610404,
         a=_a(umwelt="wandel", K=4, T=5000, sprungrate=50 / 5000 * 1000), kand=WANDEL_KAND),
    dict(name="G3 Gegner Mischung K=5 Lücke 0,1 q=0,3 T=5000", art="gegner", K=5, gap=0.1, q=0.3, T=5000, R=40, seed=610501,
         a=_a(umwelt="feindlich", K=5, T=5000), kand=GEGNER_KAND),
    dict(name="G4 Gegner Falle K=3 T=5000", art="falle", K=3, T=5000, R=40, seed=610502,
         a=_a(umwelt="feindlich", K=3, T=5000), kand=GEGNER_KAND),
    dict(name="G5 Gegner Mischung K=2 Lücke 0,15 q=0,5 T=3000", art="gegner", K=2, gap=0.15, q=0.5, T=3000, R=40, seed=610503,
         a=_a(umwelt="feindlich", K=2, T=3000), kand=GEGNER_KAND),
    _budget("U4 Budget verschiedene Rangfolge K=3 B=600", (0.8, 0.6, 0.5), (0.7, 0.3, 0.45), 600, 610601),
    _budget("U5 Budget verschiedene Rangfolge K=5 B=500", (0.9, 0.75, 0.6, 0.45, 0.3), (0.85, 0.4, 0.3, 0.35, 0.1), 500, 610602),
    _budget("U6 Budget gleiche Rangfolge K=3 B=500", (0.7, 0.6, 0.4), (0.4, 0.5, 0.6), 500, 610603),
    _budget("U7 Budget gleicher Verbrauch K=3 B=300", (0.75, 0.55, 0.45), (0.5, 0.5, 0.5), 300, 610604),
    dict(name="D4 Duell K=10 Abstand 0,4 T=20000", art="duell", K=10, spacing=0.4, T=20000, R=60, seed=610701,
         a=_a(rueckmeldung="vergleich", K=10, T=20000, gewinner=True), kand=DUELL_KAND),
    dict(name="D5 Duell K=4 Abstand 0,2 T=20000", art="duell", K=4, spacing=0.2, T=20000, R=60, seed=610702,
         a=_a(rueckmeldung="vergleich", K=4, T=20000, gewinner=True), kand=DUELL_KAND),
    dict(name="D6 Duell K=14 Abstand 0,2 T=20000", art="duell", K=14, spacing=0.2, T=20000, R=60, seed=610703,
         a=_a(rueckmeldung="vergleich", K=14, T=20000, gewinner=True), kand=DUELL_KAND),
    _kontext("C5 Kontext m=2 s=0,2 Frequenz unbekannt", 2, 0.2, 610801, False),
    _kontext("C6 Kontext m=1 s=0,02 Merkmal passt", 1, 0.02, 610802, True),
    _kontext("C7 Kontext m=1 s=0,01 Merkmal passt", 1, 0.01, 610803, True),
    _kontext("C8 Kontext m=3 s=0,2 Frequenz unbekannt", 3, 0.2, 610804, False),
    _kontext("C9 Kontext m=1 s=0,15 Merkmal passt", 1, 0.15, 610805, True),
]
