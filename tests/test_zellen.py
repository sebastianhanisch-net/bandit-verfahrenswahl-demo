"""Die gespeicherten Zellen (daten/): vollständig, zur Regeldatei passend, und eine Stichprobe mit denselben Funktionen nachgerechnet."""

import pytest

import bvw_auswertung as A
import bvw_daten as D
import bvw_zellen as Z

# (Zellensatz, Kürzel, Verfahren): eine Stichprobe aus jedem Rechenkern, jeweils in wenigen Sekunden nachzurechnen
STICHPROBE = [
    ("v1", "S2", ["gierig", "eps", "thompson"]), ("v1", "S3", ["ucb1"]), ("v2", "S5", ["gierig", "thompson"]), ("v1", "V2", ["thompson", "ucb1a"]),
    ("v1", "E1", ["gleich", "sh", "sr", "ucb1_mittel"]), ("v2", "E5", ["ts_mittel"]), ("v1", "W1", ["ucb1", "cusum"]), ("v2", "W5", ["sw_ts400", "thompson"]),
    ("v1", "G2", ["thompson", "exp3"]), ("v2", "G4", ["ucb1"]), ("v1", "U2", ["quot", "erst"]), ("v2", "U7", ["naiv"]), ("v1", "D2", ["if2", "duell_ucb", "zufall"]),
    ("v1", "C3", ["ignorieren", "kreis1", "zerlegung12"]), ("v2", "C5", ["kreis12"]),
]


@pytest.mark.parametrize("satz", D.SAETZE)
def test_jede_zelle_hat_jeden_kandidaten(satz):
    werte = D.werte(satz)
    assert list(werte) == [z["name"] for z in D.zellen(satz)]
    for z in D.zellen(satz):
        assert list(werte[z["name"]]["werte"]) == z["kand"]
        for mittel, se in werte[z["name"]]["werte"].values():
            assert mittel >= -1e-9 or z["art"] in ("gegner", "falle", "budget")      # Regret im Rückblick bzw. gegen das Orakel darf negativ sein
            assert se >= 0


def test_die_tabellen_gehoeren_zu_den_eingefrorenen_regeln():
    assert D.lade("zellen_v1.json")["pruefsumme_regel"] == A.soll_v1()
    assert D.lade("zellen_v2.json")["pruefsumme_regel"] == A.soll_v2()
    assert D.seed_versaetze() == [i * 1_000_000 for i in range(1, 9)]
    for versatz in D.seed_versaetze():
        for satz in D.SAETZE:
            assert list(D.werte(satz, versatz)) == [z["name"] for z in D.zellen(satz)]


@pytest.mark.parametrize("satz, kuerzel, namen", STICHPROBE, ids=[f"{s}-{k}" for s, k, _ in STICHPROBE])
def test_stichprobe_nachgerechnet(satz, kuerzel, namen):
    zelle = next(z for z in D.zellen(satz) if z["name"].split()[0] == kuerzel)
    erg = Z.rechne(zelle, namen, breite=1.0 if satz == "v1" else None)
    band = D.werte(satz)[zelle["name"]]
    for n in namen:
        assert erg["werte"][n] == pytest.approx(band["werte"][n], rel=1e-6, abs=1e-9), n
    for k, v in erg["extra"].items():
        assert v == pytest.approx(band["extra"][k], rel=1e-6)


def test_anderer_seed_gibt_andere_zahlen_in_derselben_groessenordnung():
    zelle = dict(next(z for z in D.zellen("v1") if z["name"].startswith("S3")))
    zelle["seed"] += 1_000_000
    mittel, _ = Z.rechne(zelle, ["ucb1"])["werte"]["ucb1"]
    assert mittel == pytest.approx(D.werte("v1", 1_000_000)[zelle["name"]]["werte"]["ucb1"][0], rel=1e-6)
    band, se = D.werte("v1")[zelle["name"]]["werte"]["ucb1"]
    assert mittel != band and abs(mittel - band) < 6 * se


def test_kontextgewinn_ist_bei_null_staerke_null():
    welt = Z.KX.Welt("rang", 2, 0.0)
    gewinn, r_fest = Z.kontext_gewinn(Z.KX.baue_instanzen(welt, 3, 1), 1000)
    assert gewinn == pytest.approx(0.0, abs=1e-9) and r_fest == pytest.approx(0.0, abs=1e-12)
