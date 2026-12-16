"""Die vorberechneten Tabellen (daten/) lesen und auswerten. Gerechnet werden sie von tools/bvw_tabellen.py mit denselben Funktionen, die die App live benutzt."""

import json
from functools import lru_cache
from pathlib import Path

import bvw_auswertung as A
import bvw_endwahl as EW

ORDNER = Path(__file__).resolve().parent / "daten"
SAETZE = ("v1", "v2")
KLASSEN = {
    "keine": "keine verletzte Annahme", "verspaetet": "verspätete Rückmeldung", "vergleich": "nur Vergleiche", "endentscheidung": "nur die Wahl am Ende",
    "budget": "Budget", "wandel": "die Welt springt", "feindlich": "gezielte Folge", "kontext": "Merkmal je Runde",
}


@lru_cache(maxsize=None)
def lade(name: str):
    return json.loads((ORDNER / name).read_text(encoding="utf-8"))


def regelsatz(satz: str):
    return {"v1": A.V1, "v2": A.V2}[satz]


def zellen(satz: str) -> list:
    return regelsatz(satz).ZELLEN


def werte(satz: str, versatz: int = 0) -> dict:
    """{Zellenname: {"werte": …, "extra": …}}; `versatz` > 0 wählt die Läufe mit verschobenem Zufalls-Seed."""
    if versatz:
        return lade("zellen_seeds.json")[str(versatz)][satz]
    return lade(f"zellen_{satz}.json")["zellen"]


def seed_versaetze() -> list:
    return sorted(int(k) for k in lade("zellen_seeds.json"))


def bilanz(zellensatz: str, regel: str, versatz: int = 0) -> dict:
    return A.bilanz(zellen(zellensatz), werte(zellensatz, versatz), regelsatz(regel))


def zugewinn(versatz: int = 0) -> dict:
    """Frische Zellen, in denen v2 trifft und v1 nicht: „zweite“ = v2 nennt die Empfehlung von v1 und ein Verfahren dazu, „andere“ = v2 nennt etwas anderes."""
    aus = {"zweite": [], "andere": []}
    for x, y in zip(bilanz("v2", "v1", versatz)["zeilen"], bilanz("v2", "v2", versatz)["zeilen"]):
        if y["treffer"] and not x["treffer"]:
            aus["zweite" if x["emp"] < y["emp"] else "andere"].append(x["name"].split()[0])
    return aus


def seed_reihe() -> list:
    """Je Zufalls-Seed (Versatz 0 = Tabelle) die Zählungen beider Regeln auf den frischen Zellen und drei Einzelbefunde."""
    u4 = next(z["name"] for z in zellen("v2") if z["name"].startswith("U4 "))
    aus = []
    for versatz in [0] + seed_versaetze():
        b2, b1 = bilanz("v2", "v2", versatz), bilanz("v2", "v1", versatz)
        sr = [("sr" in A.sieger_menge(werte(s, versatz)[z["name"]]["werte"])) for s in SAETZE for z in zellen(s) if z["art"] == "end"]
        aus.append(dict(versatz=versatz, v2_trifft=b2["treffer"], v2_streng=b2["alle"], v1_trifft=b1["treffer"], v1_streng=b1["alle"],
                        verfehlt=[x["name"].split()[0] for x in b2["zeilen"] if x["treffer"] is False],
                        u4_nur_erst=A.sieger_menge(werte("v2", versatz)[u4]["werte"]) == {"erst"}, sr_ueberall=all(sr)))
    return aus


def groessen_bereich(name: str):
    """(kleinster, größter gemessener Wert) der Zusatzgröße einer Klasse: Sprünge je 1000 Runden bzw. was das Merkmal bringt."""
    if name == "wandel":
        x = [z["a"]["sprungrate"] for _, z, _ in zellen_der_klasse(name)]
    elif name == "kontext":
        x = [e["extra"]["kontext_gewinn"] for _, _, e in zellen_der_klasse(name)]
    else:
        return None
    return min(x), max(x)


def klasse(a: dict) -> str:
    """Welche eine Annahme ist verletzt? „keine“ oder „mehrere“, sonst der Schlüssel aus KLASSEN."""
    verletzt = []
    if a["rueckmeldung"] != "sofort":
        verletzt.append(a["rueckmeldung"])
    if a["ziel"] != "ertrag":
        verletzt.append("endentscheidung")
    if a["budget"] != "keins":
        verletzt.append("budget")
    if a["umwelt"] != "stationaer":
        verletzt.append(a["umwelt"])
    if a["kontext"] != "keiner":
        verletzt.append("kontext")
    if not verletzt:
        return "keine"
    return verletzt[0] if len(verletzt) == 1 else "mehrere"


def zellen_der_klasse(name: str) -> list:
    """[(Zellensatz, Zelle, Eintrag)] aller gemessenen Zellen einer Klasse."""
    return [(s, z, werte(s)[z["name"]]) for s in SAETZE for z in zellen(s) if klasse(z["a"]) == name]


def bereich(name: str):
    """(K_min, K_max, T_min, T_max, Zahl der Zellen) der gemessenen Zellen einer Klasse; None ohne Zellen."""
    zz = zellen_der_klasse(name)
    if not zz:
        return None
    ks = [z["a"]["K"] for _, z, _ in zz]
    ts = [z["a"]["T"] for _, z, _ in zz]
    return min(ks), max(ks), min(ts), max(ts), len(zz)


def verfahren_bilanz() -> dict:
    """Für jedes Verfahren: (Zellen, in denen es in der Sieger-Menge liegt; Zellen, in denen es gemessen wurde), über alle Zellen beider Sätze."""
    aus: dict = {}
    for s in SAETZE:
        for z in zellen(s):
            w = werte(s)[z["name"]]["werte"]
            sieger = A.sieger_menge(w)
            for k in w:
                a, b = aus.get(k, (0, 0))
                aus[k] = (a + (k in sieger), b + 1)
    return aus


def thompson_bilanz() -> tuple:
    """(Zellen mit Thompson-Kandidat in der Sieger-Menge, Zellen mit Thompson-Kandidat) über beide Sätze."""
    treffer = gesamt = 0
    for s in SAETZE:
        for z in zellen(s):
            m = A.massstab(werte(s)[z["name"]]["werte"])["thompson"]
            if m is not None:
                gesamt += 1
                treffer += m
    return treffer, gesamt


# --- Nur den Besten finden ------------------------------------------------------------------------------------------------------------------

def endwahl_zellen(gruppen: tuple = None) -> list:
    alle = lade("endwahl.json")["zellen"]
    return alle if gruppen is None else [z for z in alle if z["gruppe"] in gruppen]


def paar_zaehlung(a: str, b: str, gruppen: tuple = None) -> tuple:
    """(a besser, gleich, a schlechter) als b über die Zellen der Gruppen, nach der Fehlerwahrscheinlichkeit (EW.urteil)."""
    urteile = [EW.urteil(z["werte"][a], z["werte"][b]) for z in endwahl_zellen(gruppen)]
    return urteile.count(1), urteile.count(0), urteile.count(-1)


def endwahl_zelle(gruppe: str, K: int, D: float, c: int) -> dict:
    for z in endwahl_zellen((gruppe,)):
        if z["K"] == K and z["D"] == D and z["c"] == c:
            return z
    raise KeyError((gruppe, K, D, c))
