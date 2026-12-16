"""Die eingefrorenen Regeln laden und auswerten.

Regel v1 liegt unverändert in regeln/messreihe_06_regel.py (Prüfsumme in regeln/messreihe_06_pruefsumme.txt), Regel v2 in bvw_regel_v2.py (regeln/pruefsumme_v2.txt).
Die Auswertregel (schlechter, Sieger-Menge, Treffer, vorn) und die Vergleichsmaßstäbe stammen aus der Datei von v1 und gelten für beide."""

import hashlib
import importlib.util
from pathlib import Path

import bvw_regel_v2 as V2

ORDNER = Path(__file__).resolve().parent
PFAD_V1 = ORDNER / "regeln" / "messreihe_06_regel.py"
PFAD_V2 = ORDNER / "bvw_regel_v2.py"


def pruefsumme(pfad: Path) -> str:
    return hashlib.sha256(pfad.read_bytes()).hexdigest()


def soll_v1() -> str:
    return (ORDNER / "regeln" / "messreihe_06_pruefsumme.txt").read_text(encoding="utf-8").split()[2]


def soll_v2() -> str:
    return (ORDNER / "regeln" / "pruefsumme_v2.txt").read_text(encoding="utf-8").split()[2]


def zeit_v2() -> str:
    return (ORDNER / "regeln" / "pruefsumme_v2.txt").read_text(encoding="utf-8").strip().split()[-1]


def _lade_v1():
    spec = importlib.util.spec_from_file_location("bvw_regel_v1", PFAD_V1)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


V1 = _lade_v1()
REL, NSE = V1.REL, V1.NSE
sieger_menge = V1.sieger_menge
bewerte = V1.bewerte
massstab = V1.massstab


def pruefen() -> None:
    """Bricht ab, wenn eine der beiden Regeldateien nicht mehr zu ihrer Prüfsumme passt."""
    if pruefsumme(PFAD_V1) != soll_v1() or pruefsumme(PFAD_V2) != soll_v2():
        raise RuntimeError("Regeldatei verändert")


def alle_empfohlenen_gut(emp, werte) -> bool:
    """Strengere Zählung: jedes empfohlene (und gemessene) Verfahren liegt in der Sieger-Menge."""
    e = set(emp) & set(werte)
    return bool(e) and e <= sieger_menge(werte)


def bilanz(zellen, werte_je_zelle, regel) -> dict:
    """Zählt Treffer, vorn und die strengere Zählung einer Regel über alle Zellen mit Empfehlung; dazu die Maßstäbe auf denselben Zellen."""
    zeilen = []
    for z in zellen:
        eintrag = werte_je_zelle[z["name"]]
        a = dict(z["a"])
        a.update(eintrag.get("extra", {}))
        emp, grund = regel.empfehle(a)
        werte = eintrag["werte"]
        if emp is None or not (set(emp) & set(werte)):
            zeilen.append(dict(name=z["name"], art=z["art"], emp=None, grund=grund, sieger=sieger_menge(werte), treffer=None, vorn=None, alle=None,
                               massstab=massstab(werte)))
            continue
        b = bewerte(emp, werte)
        zeilen.append(dict(name=z["name"], art=z["art"], emp=set(emp), grund=grund, sieger=b["sieger"], treffer=b["treffer"], vorn=b["vorn"],
                           alle=alle_empfohlenen_gut(emp, werte), massstab=massstab(werte)))
    mit = [x for x in zeilen if x["emp"] is not None]
    aus = dict(zeilen=zeilen, zellen=len(zeilen), mit_empfehlung=len(mit), treffer=sum(x["treffer"] for x in mit), vorn=sum(x["vorn"] for x in mit),
               alle=sum(x["alle"] for x in mit))
    for name in ("thompson", "ucb1"):
        vorhanden = [x for x in mit if x["massstab"][name] is not None]
        aus[name] = dict(treffer=sum(x["massstab"][name] for x in vorhanden), zellen=len(vorhanden), regel=sum(x["treffer"] for x in vorhanden))
    return aus
