"""Regler, Presets und Namen der Verfahren."""

FRAGEN = {
    "rueckmeldung": ("Wie kommt die Rückmeldung?", ("sofort", "verspaetet", "vergleich"),
                     {"sofort": "sofort als Zahl", "verspaetet": "verspätet als Zahl", "vergleich": "nur als Vergleich zweier Optionen"}),
    "ziel": ("Was zählt am Ende?", ("ertrag", "endentscheidung"),
             {"ertrag": "der Ertrag während des Lernens", "endentscheidung": "nur die am Ende genannte Option"}),
    "budget": ("Verbraucht jeder Versuch ein knappes Budget?", ("keins", "rangfolge_gleich", "rangfolge_verschieden"),
               {"keins": "nein", "rangfolge_gleich": "ja, Ertrag je Versuch und je Verbrauch ordnen gleich",
                "rangfolge_verschieden": "ja, die beiden ordnen verschieden"}),
    "umwelt": ("Bleibt die Umwelt gleich?", ("stationaer", "wandel", "feindlich"),
               {"stationaer": "ja", "wandel": "nein, sie springt ab und zu", "feindlich": "nein, die Folge kann gegen das Verfahren gewählt sein"}),
    "kontext": ("Gibt es je Runde ein Merkmal, das die beste Option wechselt?", ("keiner", "ja"), {"keiner": "nein", "ja": "ja"}),
}

K_MIN, K_MAX, K_DEFAULT = 2, 200, 4
T_MIN, T_MAX, T_DEFAULT = 2, 100000, 2000
SPRUNG_MIN, SPRUNG_MAX, SPRUNG_DEFAULT = 0.1, 20.0, 0.5
GEWINN_MIN, GEWINN_MAX, GEWINN_DEFAULT = 0, 2000, 500
MERKMALE = (2, 5)
SEED_MAX = 999999

# Kurznamen für Tabellen, ausführliche für Empfehlungen
KURZ = {
    "gierig": "Gierig", "eps": "ε-gierig (0,1)", "ucb1": "UCB1", "thompson": "Thompson", "qpmd": "QPM-D", "ucb1a": "UCB1 voraus (eigen)",
    "gleich": "Gleichverteilt", "sh": "Sequential Halving (ohne frühere Runden)", "sh_alle": "Sequential Halving (alle Züge)", "sr": "Successive Rejects", "ucb1_mittel": "UCB1, bester Mittelwert",
    "ucb1_meist": "UCB1, meistgezogen", "ucb1_vert": "UCB1, nach Zuganteilen", "ts_mittel": "Thompson, bester Mittelwert",
    "cusum": "Neustart nach Erkennung", "sw_ucb400": "Fenster-UCB (400)", "sw_ts400": "Fenster-Thompson (400)", "exp3": "EXP3",
    "naiv": "naives UCB1", "quot": "Quotienten-UCB (eigen)", "erst": "erst erkunden, dann fest", "if1": "Interleaved Filter 1",
    "if2": "Interleaved Filter 2", "duell_ucb": "Duell-UCB (eigen)", "zufall": "Zufallspaare", "ignorieren": "Kontext ignorieren",
    "roh": "LinUCB, rohe Uhrzeit", "kreis1": "LinUCB, Kreis(1)", "kreis12": "LinUCB, Kreis(1,2)", "zerlegung12": "Thompson je 1/12 Tag",
    "linucb_passend": "LinUCB, passendes Merkmal",
}

PRESETS = {
    "Keine Besonderheit": dict(rueckmeldung="sofort", ziel="ertrag", budget="keins", umwelt="stationaer", kontext="keiner", k=4, t=2000),
    "Kurzer Versuch": dict(k=3, t=30),
    "Antwort kommt spät": dict(rueckmeldung="verspaetet", k=8, t=3000),
    "Nur die Wahl am Ende": dict(ziel="endentscheidung", k=48, t=2000),
    "Nur Vergleiche": dict(rueckmeldung="vergleich", k=12, t=20000),
    "Budget je Versuch": dict(budget="rangfolge_verschieden", k=3, t=1000),
    "Die Welt springt": dict(umwelt="wandel", k=5, t=4000, sprung=0.5),
    "Gezielte Folge": dict(umwelt="feindlich", k=4, t=5000),
    "Tageszeit": dict(kontext="ja", k=5, t=5000, gewinn=500, passt=False),
    "Zwei Besonderheiten": dict(rueckmeldung="verspaetet", umwelt="wandel"),
}
PRESET_HELP = {
    "Keine Besonderheit": "Rückmeldung sofort, Ertrag zählt, kein Budget, Umwelt gleich, kein Merkmal.",
    "Kurzer Versuch": "Drei Optionen, dreißig Runden.",
    "Antwort kommt spät": "Die Zahl kommt erst viele Runden nach dem Versuch.",
    "Nur die Wahl am Ende": "Es zählt, welche Option nach dem Testen genannt wird; viele Optionen.",
    "Nur Vergleiche": "Man sieht nur, welche von zwei Optionen besser gefallen hat.",
    "Budget je Versuch": "Jeder Versuch kostet unterschiedlich viel, das Geld ist begrenzt.",
    "Die Welt springt": "Selten ändert sich sprunghaft, welche Option die beste ist.",
    "Gezielte Folge": "Die Ergebnisse stehen vorher fest und können gegen das Verfahren gewählt sein.",
    "Tageszeit": "Die beste Option wechselt mit der Uhrzeit, deren Muster unbekannt ist.",
    "Zwei Besonderheiten": "Kombinationen sind nicht gemessen.",
}
