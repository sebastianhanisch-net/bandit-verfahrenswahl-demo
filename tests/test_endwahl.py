"""Das gespeicherte Gitter „Nur den Besten finden“: vollständig und in Stichproben mit denselben Funktionen nachgerechnet (kleine Budgets derselben Läufe)."""

import pytest

import bvw_daten as D
import bvw_endwahl as EW
import bvw_gitter as G


def test_das_gitter_ist_vollstaendig():
    assert "stub" not in D.lade("endwahl.json")
    zellen = D.endwahl_zellen()
    soll = [(i["gruppe"], i["K"], i["D"], c, i["R"], i["seed"]) for i in G.instanzen() for c in i["c"]]
    assert [(z["gruppe"], z["K"], z["D"], z["c"], z["R"], z["seed"]) for z in zellen] == soll
    assert len(D.endwahl_zellen(("ga", "e", "z"))) == 203 and len(D.endwahl_zellen(("gross",))) == 30
    for z in zellen:
        assert list(z["werte"]) == list(EW.VERFAHREN)
        for e, se, r, ser, kum in z["werte"].values():
            assert 0.0 <= e <= 1.0 and 0.0 <= r <= 0.5 and se >= 0.0 and ser >= 0.0 and kum >= 0.0


# (Gruppe, K, D, Verfahren, kleine c): die Werte bei kleinem Budget hängen nicht davon ab, wie weit der Lauf weitergeht
STICHPROBE = [
    ("ga", 3, 0.1, "gleich", (10, 20, 50)), ("ga", 3, 0.1, "sh", (10, 20, 50)), ("ga", 4, 0.05, "sr", (10, 50)), ("ga", 8, 0.1, "ucb1", (10, 20, 50)),
    ("e", 4, 0.1, "thompson", (10, 20)), ("z", 8, 0.05, "ucb1", (10, 20)), ("gross", 32, 0.1, "sr", (10, 20)), ("gross", 32, 0.1, "sh", (10,)),
    ("ga", 8, 0.1, "sh_alle", (10, 20, 50)), ("z", 8, 0.05, "sh_alle", (10, 20)),
]


@pytest.mark.parametrize("gruppe, K, D_, verfahren, cs", STICHPROBE, ids=[f"{g}-K{k}-{v}" for g, k, _, v, _ in STICHPROBE])
def test_stichprobe_nachgerechnet(gruppe, K, D_, verfahren, cs):
    inst = next(i for i in G.instanzen() if (i["gruppe"], i["K"], i["D"]) == (gruppe, K, D_))
    theta = EW.welt(inst["familie"], K, D_, inst["R"], inst["seed"])
    erg = EW.messe(verfahren, theta, [c * K for c in cs], inst["seed"])
    for c in cs:
        band = D.endwahl_zelle(gruppe, K, D_, c)["werte"]
        for name, eintrag in erg[c * K].items():
            assert eintrag == pytest.approx(band[name], rel=1e-6, abs=1e-9), (c, name)


def test_paarzaehlung_addiert_sich_und_ist_antisymmetrisch():
    for gruppen in (("ga", "e", "z"), ("gross",)):
        a = D.paar_zaehlung("sh", "ucb1_mittel", gruppen)
        b = D.paar_zaehlung("ucb1_mittel", "sh", gruppen)
        assert sum(a) == len(D.endwahl_zellen(gruppen)) and a == (b[2], b[1], b[0])
