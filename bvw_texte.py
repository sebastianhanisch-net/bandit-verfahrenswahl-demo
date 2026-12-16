"""Feste Texte: Stücke der Reihe, Preisschild je Verfahren, Formatierung mit Dezimalkomma."""

import bvw_constants as C


def app_url(name: str) -> str:
    return f"https://sebastianhanisch-{name}.streamlit.app/"


STUECKE = {
    "optimum": ("Das Optimum rechnen", "bandit-optimum-demo"),
    "schranke": ("Wie nah an der Grenze?", "bandit-untere-schranke-demo"),
    "kontext": ("Kontextuelle Bandits", "kontext-bandit-demo"),
    "modellfehler": ("Wenn das Modell nicht passt", "kontext-modellfehler-demo"),
    "wandel": ("Die Welt ändert sich", "bandit-wandel-demo"),
    "gegner": ("Gegner statt Zufall", "bandit-gegner-demo"),
    "verzoegerung": ("Spät kommt die Antwort", "bandit-verzoegerung-demo"),
    "budget": ("Bandits mit Budget", "bandit-budget-demo"),
    "duell": ("Duell statt Zahl", "duell-bandit-demo"),
    "grund": ("Bandit: Exploration gegen Exploitation", "bandit-demo"),
}


def link(stueck: str) -> str:
    titel, name = STUECKE[stueck]
    return f"[{titel}]({app_url(name)})"


# Woher die Regelzeile einer Klasse kommt (Stücke der Reihe; „abschnitt“: der Teil „Nur den Besten finden“ dieser Demo)
HERKUNFT = {
    "keine": ("optimum", "schranke", "grund"),
    "verspaetet": ("verzoegerung",),
    "vergleich": ("duell",),
    "endentscheidung": (),
    "budget": ("budget",),
    "wandel": ("wandel",),
    "feindlich": ("gegner",),
    "kontext": ("kontext", "modellfehler"),
}

# Verfahren -> (was man vorher wissen muss, Garantie laut Quelle: nicht gemessen)
PREIS = {
    "gierig": ("nichts", "keine zitiert; kann an einer schlechten Option hängen bleiben"),
    "thompson": ("ein Vorwissen über die Raten (hier Beta(1,1))",
                 "Agrawal und Goyal (Darstellung wie in „Wie nah an der Grenze?“): obere Schranke mit Hauptterm (1 + ε) c* ln T für gewürfelte Erträge 0/1"),
    "ts_mittel": ("ein Vorwissen über die Raten (hier Beta(1,1))", "für die Wahl am Ende keine zitiert"),
    "ucb1_mittel": ("nur: Erträge zwischen 0 und 1", "für die Wahl am Ende keine zitiert"),
    "ucb1": ("Erträge zwischen 0 und 1", "Auer, Cesa-Bianchi, Fischer 2002, Satz 1: logarithmischer Regret bei unabhängig gewürfelten Erträgen"),
    "sr": ("die Zahl der Versuche T im Voraus", "Audibert, Bubeck, Munos 2010, Satz 2: obere Schranke für die Fehlerwahrscheinlichkeit bei festem Budget"),
    "if2": ("den Horizont T; Totalordnung mit starker stochastischer Transitivität und Dreiecksungleichung",
            "Yue und andere 2009, Satz 2: erwarteter Regret O((K/ε) log T), Konstanten unbekannt"),
    "duell_ucb": ("nichts", "keine (eigener Entwurf)"),
    "naiv": ("nichts", "keine für den Ertrag je Verbrauch"),
    "quot": ("nichts; der Verbrauch wird mitgelernt", "keine (eigene Umsetzung)"),
    "erst": ("die Zahl der Erkundungsversuche je Option (hier 20)", "keine zitiert"),
    "cusum": ("den Abstand zwischen bester und zweitbester Option (für die Toleranz) und die Schwelle des Detektors", "keine (eigener Entwurf)"),
    "exp3": ("den Horizont T für die Lernrate",
             "Lattimore und Szepesvári, Satz 11.2: erwarteter Regret höchstens √(2 T K ln K) bei bekanntem Horizont, für jede vorab festgelegte Folge"),
    "linucb_passend": ("die passenden Merkmale, hier die Frequenz des Tagesmusters", "keine zitiert (Algorithmus 1 ohne bewiesene Schranke)"),
    "kreis12": ("dass das Muster höchstens zwei Schwingungen je Tag hat", "keine zitiert"),
    "zerlegung12": ("nichts über das Muster, aber eine Zahl von Abschnitten", "für stetige Uhrzeit keine zitiert"),
    "ignorieren": ("nichts", "keine für eine Option, die mit dem Merkmal wechselt"),
}


def begruendung(text: str) -> str:
    """Anzeigetext der Regel. Die festgehaltene Datei v2 sagt „halbe Sprunggröße“; gerechnet ist δ = 0,1, die halbe Lücke zwischen bester und zweitbester Option."""
    return text.replace("Toleranz halbe Sprunggröße", "Toleranz: halbe Lücke zwischen bester und zweitbester Option")


# Grenzen, die bei der Empfehlung stehen (Klasse bzw. Verfahren)
HINWEIS_GIERIG = ("Die Gierig-Grenzen stammen aus „Das Optimum rechnen“: Mittel über ein flaches Vorwissen Beta(1,1). Bei anderem Vorwissen oder mehr Optionen "
                  "verschieben sie sich.")
HINWEIS_DETEKTOR = ("Aus „Die Welt ändert sich“ (dort gemessen, nicht hier): Der Detektor prüft nur die gewählte Option, ein Sprung bei einer anderen kann lange "
                    "unbemerkt bleiben. Bei 1, 3 und 10 Sprüngen liegt von den geprüften Toleranzen nur die halbe Lücke klar vor dem besten Verfahren ohne Vergessen.")
HINWEIS_DRIFT = "Allmähliche Drift statt Sprüngen deckt die Regel nicht ab."
HINWEIS_GEGNER = ("Gemessen nur gegen Folgen, die auf UCB1 zielen. Folgen, die gegen Thompson gerichtet sind, sind nicht gemessen; „Thompson unter den besten“ "
                  "sagt darüber nichts.")


def hinweise(klasse: str, emp) -> list:
    """Sätze zu den Grenzen der Empfehlungszeile."""
    if emp is None:
        return []
    if klasse == "keine" and "gierig" in emp:
        return [HINWEIS_GIERIG]
    if klasse == "wandel":
        return ([HINWEIS_DETEKTOR] if "cusum" in emp else []) + [HINWEIS_DRIFT]
    if klasse == "feindlich":
        return [HINWEIS_GEGNER]
    return []


def zahl(x: float, stellen: int = None) -> str:
    """Dezimalkomma; ohne Angabe richtet sich die Stellenzahl nach der Größe."""
    if stellen is None:
        b = abs(x)
        stellen = 0 if b >= 100 else 1 if b >= 10 else 2 if b >= 1 else 4
    s = f"{x:,.{stellen}f}"
    return s.replace(",", " ").replace(".", ",")


def mit_se(m: float, se: float) -> str:
    if abs(m) >= 100:
        return f"{zahl(m, 0)} ± {zahl(se, 0)}"
    if abs(m) >= 10:
        return f"{zahl(m, 1)} ± {zahl(se, 1)}"
    if abs(m) >= 1:
        return f"{zahl(m, 2)} ± {zahl(se, 2)}"
    return f"{zahl(m, 4)} ± {zahl(se, 4)}"


def namen(ids) -> str:
    """Verfahrensnamen in der Reihenfolge von KURZ, mit „oder“."""
    geordnet = [C.KURZ[k] for k in C.KURZ if k in ids]
    return geordnet[0] if len(geordnet) == 1 else ", ".join(geordnet[:-1]) + " oder " + geordnet[-1]


def mal(n: int) -> str:
    return "nie" if n == 0 else f"{n}-mal"


def anzeige(zelle: str) -> str:
    """Zellennamen der Regeldatei v1 sind ohne Umlaute geschrieben; zur Anzeige mit."""
    for alt, neu in (("stationaer", "stationär"), ("Luecke", "Lücke"), ("verspaetet", "verspätet")):
        zelle = zelle.replace(alt, neu)
    return zelle


def liste(ids) -> str:
    return ", ".join(C.KURZ[k] for k in C.KURZ if k in ids)
