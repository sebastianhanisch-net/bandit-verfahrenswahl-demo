"""Jede Zahl der README und der App-Texte, nachgerechnet mit denselben Funktionen, die die App benutzt."""

from pathlib import Path

import numpy as np
import pytest

import bvw_auswertung as A
import bvw_daten as D
import bvw_endwahl as EW
import bvw_wandel as WA
import bvw_zellen as ZE

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def zeile(satz: str, regel: str, kuerzel: str) -> dict:
    return next(x for x in D.bilanz(satz, regel)["zeilen"] if x["name"].split()[0] == kuerzel)


def verlust(satz: str, kuerzel: str, verfahren: str) -> float:
    name = next(z["name"] for z in D.zellen(satz) if z["name"].split()[0] == kuerzel)
    return D.werte(satz)[name]["werte"][verfahren][0]


def gewinn(satz: str, kuerzel: str) -> float:
    name = next(z["name"] for z in D.zellen(satz) if z["name"].split()[0] == kuerzel)
    return D.werte(satz)[name]["extra"]["kontext_gewinn"]


def mittlere_groesse(satz: str, regel: str) -> float:
    mit = [x for x in D.bilanz(satz, regel)["zeilen"] if x["emp"]]
    return sum(len(x["emp"] & set(D.werte(satz)[x["name"]]["werte"])) for x in mit) / len(mit)


def kurz(b: dict) -> tuple:
    return b["treffer"], b["vorn"], b["alle"], b["mit_empfehlung"]


def test_zaehlungen_der_frischen_zellen():
    assert kurz(D.bilanz("v2", "v2")) == (26, 20, 19, 27)
    assert kurz(D.bilanz("v2", "v1")) == (22, 14, 19, 27)
    assert round(mittlere_groesse("v2", "v2"), 2) == 1.44 and round(mittlere_groesse("v2", "v1"), 2) == 1.19
    for text in ("26 Treffer (vorn 20, streng 19)", "22 (vorn 14, streng 19)", "19 gegen 19", "1,44 statt 1,19"):
        assert text in README


def test_zaehlungen_der_alten_zellen():
    assert kurz(D.bilanz("v1", "v1")) == (22, 15, 18, 24)
    assert kurz(D.bilanz("v1", "v2")) == (24, 17, 18, 24)
    assert "22 Treffer (vorn 15, streng 18)" in README and "24 (vorn 17, streng 18)" in README


def test_massstaebe():
    b1, b2 = D.bilanz("v2", "v1"), D.bilanz("v2", "v2")
    assert (b2["thompson"]["treffer"], b2["thompson"]["zellen"], b2["thompson"]["regel"]) == (9, 20, 19)
    assert (b2["ucb1"]["treffer"], b2["ucb1"]["zellen"], b2["ucb1"]["regel"]) == (4, 24, 23)
    assert b1["thompson"]["treffer"] == 9 and b1["ucb1"]["treffer"] == 4
    assert D.thompson_bilanz() == (17, 38)
    mit = [x for x in b2["zeilen"] if x["emp"] and x["massstab"]["ucb1"] is not None and x["art"] not in ("gegner", "falle")]
    assert (sum(x["massstab"]["ucb1"] for x in mit), len(mit)) == (4, 21) and "ohne sie 4 von 21" in README
    assert "Thompson in 9 von 20, UCB1 in 4 von 24" in README and "Thompson 17 von 38" in README


def test_woher_der_zugewinn_von_v2_kommt():
    assert D.zugewinn() == {"zweite": ["G5", "U6", "C5"], "andere": ["C6"]}
    assert zeile("v2", "v1", "C6")["emp"] == {"ignorieren"} and zeile("v2", "v2", "C6")["emp"] == {"linucb_passend"}
    assert A.V2.SCHWELLE_WENIGE_MERKMALE < gewinn("v2", "C6") < A.V1.GEWINN_SCHWELLE
    paare = list(zip(D.bilanz("v2", "v1")["zeilen"], D.bilanz("v2", "v2")["zeilen"]))
    kuerzel = lambda bedingung: [x["name"].split()[0] for x, y in paare if bedingung(x, y)]
    assert kuerzel(lambda x, y: y["alle"] and not x["alle"]) == ["C6"] and kuerzel(lambda x, y: x["alle"] and not y["alle"]) == ["U7"]
    neu_vorn = kuerzel(lambda x, y: y["vorn"] and not x["vorn"])
    assert len(neu_vorn) == 6 and not kuerzel(lambda x, y: x["vorn"] and not y["vorn"])
    assert all(x["emp"] < y["emp"] for x, y in paare if y["vorn"] and not x["vorn"])
    assert "Drei der vier zusätzlichen Treffer" in README and "Die 6 zusätzlichen „vorn“ kommen alle von zweiten Nennungen" in README


def test_zufallsseeds():
    reihe = D.seed_reihe()
    assert [x["versatz"] for x in reihe] == [i * 1_000_000 for i in range(9)]
    spanne = lambda k: (min(x[k] for x in reihe), max(x[k] for x in reihe))
    assert spanne("v2_trifft") == (26, 27) and spanne("v1_trifft") == (22, 22)
    assert spanne("v2_streng") == (18, 20) and spanne("v1_streng") == (19, 21)
    assert sum(x["v1_streng"] >= x["v2_streng"] for x in reihe) == 8
    assert sum("C7" in x["verfehlt"] for x in reihe) == 8 and all(set(x["verfehlt"]) <= {"C7"} for x in reihe)
    assert sum(x["u4_nur_erst"] for x in reihe) == 7 and sum(x["sr_ueberall"] for x in reihe) == 8
    alt = [D.bilanz("v1", "v1", s)["treffer"] for s in [0] + D.seed_versaetze()]
    assert min(alt) == 21 and max(alt) == 22
    for text in ("v2 26 bis 27 Treffer, v1 jedes Mal 22; streng v2 18 bis 20, v1 19 bis 21", "bei 8 von 9 Zufalls-Seeds ist v1 streng mindestens so gut",
                 "bei 8 von 9 Zufalls-Seeds ein Fehlschlag", "bei 7 von 9 Zufalls-Seeds"):
        assert text in README, text


def test_die_eine_verfehlte_zelle():
    fehl = [x["name"].split()[0] for x in D.bilanz("v2", "v2")["zeilen"] if x["treffer"] is False]
    assert fehl == ["C7"]
    assert zeile("v2", "v2", "C7")["emp"] == {"ignorieren"}
    assert round(gewinn("v2", "C7")) == 39 and gewinn("v2", "C7") < A.V2.SCHWELLE_WENIGE_MERKMALE == 47
    assert "linucb_passend" in zeile("v2", "v2", "C7")["sieger"] and "ignorieren" not in zeile("v2", "v2", "C7")["sieger"]


def test_wo_v1_verfehlt():
    fehl = [x["name"].split()[0] for x in D.bilanz("v2", "v1")["zeilen"] if x["treffer"] is False]
    assert fehl == ["G5", "U6", "C5", "C6", "C7"]
    assert zeile("v2", "v1", "G5")["sieger"] == {"thompson"}
    assert zeile("v2", "v1", "U6")["sieger"] == {"erst"} and zeile("v2", "v1", "U6")["emp"] == {"naiv"}
    assert zeile("v2", "v1", "C5")["sieger"] == {"kreis12"}
    assert verlust("v2", "C5", "zerlegung12") > 2 * verlust("v2", "C5", "kreis12")
    assert round(gewinn("v2", "C6")) == 81 and round(gewinn("v2", "C7")) == 39


def test_successive_rejects_in_den_endzellen():
    assert D.verfahren_bilanz()["sr"] == (6, 6)
    kleine = [(satz, z) for satz in D.SAETZE for z in D.zellen(satz) if z["art"] == "end" and z["K"] < 32]
    assert kleine
    for satz, z in kleine:
        for regel in (A.V1, A.V2):
            assert "sr" not in regel.empfehle(z["a"])[0]
    assert zeile("v2", "v2", "U4")["sieger"] == {"erst"}


def test_kreis12_gegen_zerlegung():
    assert round(verlust("v2", "C5", "kreis12")) == 92 and round(verlust("v2", "C5", "zerlegung12")) == 253
    assert round(verlust("v2", "C8", "kreis12")) == 295 and round(verlust("v2", "C8", "zerlegung12")) == 296


def test_regel_v1_summe_steht_in_der_readme():
    assert A.soll_v1() in README


@pytest.mark.parametrize("a, b, bis16, viele", [
    ("ucb1_mittel", "gleich", (101, 102, 0), (25, 5, 0)),
    ("sh", "ucb1_mittel", (0, 117, 86), (11, 9, 10)),
    ("sh_alle", "ucb1_mittel", (16, 165, 22), (18, 3, 9)),
    ("sr", "ucb1_mittel", (23, 172, 8), (24, 6, 0)),
    ("ts_mittel", "ucb1_mittel", (41, 154, 8), (21, 9, 0)),
    ("ucb1_vert", "gleich", (0, 0, 203), (0, 1, 29)),
    ("ucb1_meist", "ucb1_mittel", (0, 203, 0), (0, 30, 0)),
])
def test_tabelle_nur_den_besten(a, b, bis16, viele):
    assert D.paar_zaehlung(a, b, ("ga", "e", "z")) == bis16
    assert D.paar_zaehlung(a, b, ("gross",)) == viele
    for zahlen in (bis16, viele):
        assert " / ".join(map(str, zahlen)) in README


def test_aussagen_nur_den_besten():
    alle = D.endwahl_zellen()
    assert len(alle) == 233
    assert not [z for z in alle if EW.urteil(z["werte"]["ucb1_mittel"], z["werte"]["gleich"]) < 0]
    sh_schlechter = [z for z in alle if EW.urteil(z["werte"]["sh"], z["werte"]["gleich"]) < 0]
    assert len(sh_schlechter) == 10 and sum(z["K"] == 3 for z in sh_schlechter) == 6
    assert sum(EW.urteil(z["werte"]["sh_alle"], z["werte"]["gleich"]) < 0 for z in alle) == 1
    assert D.paar_zaehlung("sh_alle", "sh") == (102, 131, 0)
    assert D.paar_zaehlung("sh", "ucb1_mittel", ("ga", "e", "z"))[0] == 0
    zwei = [z for z in alle if z["K"] == 2]
    assert len(zwei) == 21
    for v in ("sh", "sh_alle", "sr", "ucb1_mittel"):
        for w in ("gleich", "sh", "sh_alle", "sr", "ucb1_mittel"):
            assert all(EW.urteil(z["werte"][v], z["werte"][w]) == 0 for z in zwei), (v, w)
    assert sum(EW.urteil(z["werte"]["ts_mittel"], z["werte"]["gleich"]) < 0 for z in zwei) == 2
    w = D.endwahl_zelle("gross", 128, 0.2, 100)["werte"]
    assert [round(w[m][4]) for m in ("sh", "sh_alle", "ucb1_mittel")] == [2217, 2212, 2494]
    assert [round(w[m][0], 3) for m in ("sh", "sh_alle", "ucb1_mittel")] == [0.103, 0.089, 0.003]
    for m in ("sh", "sh_alle"):
        assert w[m][4] < w["ucb1_mittel"][4] and EW.urteil(w[m], w["ucb1_mittel"]) < 0
    assert "2 217 bzw. mit allen Zügen 2 212 gegen 2 494" in README and "0,103 bzw. 0,089 gegen 0,003" in README
    for text in ("in 102 der 233 Zellen besser", "die ohne frühere Runden in 10", "mit allen Zügen sind es 16 (22 dahinter)"):
        assert text in README, text


def test_halving_mit_allen_zuegen_in_den_endzellen():
    """In den Zellen der Regelprüfung ist nur die Fassung ohne frühere Runden Kandidat; so sähe es mit der zweiten zusätzlich aus."""
    dazu, unterschiede = [], {}
    for satz in D.SAETZE:
        neue_werte = dict(D.werte(satz))
        for z in D.zellen(satz):
            if z["art"] != "end":
                continue
            theta = EW.welt_ga(z["K"], z["D"], z["R"], z["seed"])
            eintrag = ZE.mittel_se(EW.fehler_und_regret(theta, EW.halving_alle(theta, z["c"] * z["K"], z["seed"]))[1])
            werte = dict(D.werte(satz)[z["name"]]["werte"], sh_alle=eintrag)
            if "sh_alle" in A.sieger_menge(werte):
                dazu.append(z["name"].split()[0])
            neue_werte[z["name"]] = {"werte": werte, "extra": {}}
        for regel in ("v1", "v2"):
            alt, neu = D.bilanz(satz, regel), A.bilanz(D.zellen(satz), neue_werte, D.regelsatz(regel))
            unterschiede[(satz, regel)] = tuple(neu[k] - alt[k] for k in ("treffer", "alle", "vorn"))
    assert dazu == ["E5", "E6"]
    assert unterschiede == {("v1", "v1"): (0, 0, 0), ("v1", "v2"): (0, 0, 0), ("v2", "v1"): (0, 0, -1), ("v2", "v2"): (0, 0, -1)}
    assert "in E5 und E6 zusätzlich unter den besten" in README


@pytest.mark.parametrize("satz, kuerzel, breite, sieger", [
    ("v2", "U4", 1.0, {"erst"}), ("v2", "U5", 1.0, {"erst"}), ("v2", "U6", 1.0, {"erst"}), ("v2", "U7", 1.0, {"erst"}), ("v1", "U1", 0.5, {"quot"}),
])
def test_von_der_budget_breite_haengt_ab_wer_gewinnt(satz, kuerzel, breite, sieger):
    z = next(z for z in D.zellen(satz) if z["name"].split()[0] == kuerzel)
    assert A.sieger_menge(ZE.rechne(z, breite=breite)["werte"]) == sieger
    assert A.sieger_menge(D.werte(satz)[z["name"]]["werte"]) != sieger or kuerzel in ("U4", "U6")


def test_bekannte_faelle_unter_den_frischen_zellen():
    je = {z["name"].split()[0]: z for z in D.zellen("v2")}
    for kuerzel, gruppe in (("E5", "ga"), ("E6", "gross")):
        z = je[kuerzel]
        assert D.endwahl_zelle(gruppe, z["K"], z["D"], z["c"])
    assert gewinn("v2", "C7") < A.V2.SCHWELLE_WENIGE_MERKMALE < gewinn("v2", "C6")
    for text in ("E5 und E6 sind Punkte aus", "C5 und C8 nutzen Welten aus", "C6 und C7 liegen beiderseits"):
        assert text in README, text


def test_toleranz_des_detektors_ist_die_halbe_luecke():
    welt = WA.sprungwelt(1, 2000, 5, 3, K=5)
    theta = np.sort(welt.theta, axis=-1)
    assert np.allclose(theta[..., -1] - theta[..., -2], 2 * A.V2.PARAMETER["cusum_delta"])
    assert "halbe Lücke" in README and "halbe Sprunggröße" in README


def test_gemessene_bereiche():
    assert D.bereich("verspaetet") == (3, 8, 1500, 4000, 4)
    assert "T von 1 500 bis 4 000" in README


def test_schwellen_der_regel():
    assert (A.V2.SCHWELLE_WENIGE_MERKMALE, A.V2.SCHWELLE_FUENF_MERKMALE, A.V1.GEWINN_SCHWELLE) == (47.0, 176.0, 171.0)
    assert "Schwelle 47" in README and "176" in README and "unter 171" in README
    assert all(z["T"] == 5000 for z in A.V2.ZELLEN if z["art"] == "kontext")
