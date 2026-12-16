"""Die beiden Regeln als reine Funktionen (Handfälle), die Prüfsummen und die Auswertregel an erfundenen Werten."""

import pytest

import bvw_auswertung as A
import bvw_constants as C
import bvw_daten as D
import bvw_texte as T

A0 = dict(rueckmeldung="sofort", ziel="ertrag", budget="keins", umwelt="stationaer", kontext="keiner", K=10, T=2000, sprungrate=0.5, merkmale=2,
          kontext_gewinn=500.0, kontext_passt=False, gewinner=True)


def a(**kw):
    d = dict(A0)
    d.update(kw)
    return d


HANDFAELLE_V2 = [
    (a(), {"thompson"}),
    (a(K=3, T=30), {"gierig"}),
    (a(K=3, T=4), None),
    (a(K=4, T=30), None),
    (a(K=17, T=2000), None),
    (a(K=2, T=100), {"thompson"}),
    (a(rueckmeldung="vergleich", K=8), {"if2"}),
    (a(rueckmeldung="vergleich", K=7), {"duell_ucb"}),
    (a(rueckmeldung="vergleich", gewinner=False), None),
    (a(rueckmeldung="verspaetet"), {"thompson"}),
    (a(ziel="endentscheidung", K=32), {"sr", "ts_mittel"}),
    (a(ziel="endentscheidung", K=31), {"ucb1_mittel", "ts_mittel"}),
    (a(budget="rangfolge_gleich"), {"naiv", "erst"}),
    (a(budget="rangfolge_verschieden"), {"quot", "erst"}),
    (a(umwelt="wandel", sprungrate=1.0), {"cusum"}),
    (a(umwelt="wandel", sprungrate=2.0), None),
    (a(umwelt="wandel", sprungrate=3.0), {"ucb1"}),
    (a(umwelt="feindlich"), {"exp3", "thompson"}),
    (a(kontext="ja", kontext_gewinn=46.0), {"ignorieren"}),
    (a(kontext="ja", kontext_gewinn=47.0, kontext_passt=True), {"linucb_passend"}),
    (a(kontext="ja", kontext_gewinn=47.0), {"kreis12", "zerlegung12"}),
    (a(kontext="ja", merkmale=5, kontext_gewinn=175.0), {"ignorieren"}),
    (a(kontext="ja", merkmale=5, kontext_gewinn=176.0, kontext_passt=True), {"linucb_passend"}),
]


@pytest.mark.parametrize("antwort, erwartet", HANDFAELLE_V2)
def test_regel_v2_handfaelle(antwort, erwartet):
    empfehlung, grund = A.V2.empfehle(antwort)
    assert empfehlung == erwartet
    assert grund


@pytest.mark.parametrize("antwort, erwartet", [
    (a(), {"thompson"}), (a(K=3, T=2), {"gierig"}), (a(K=4, T=60), None), (a(budget="rangfolge_gleich"), {"naiv"}), (a(umwelt="feindlich"), {"exp3"}),
    (a(umwelt="wandel", sprungrate=2.0), {"ucb1"}), (a(kontext="ja", kontext_gewinn=170.0), {"ignorieren"}), (a(kontext="ja", kontext_gewinn=171.0), {"zerlegung12"}),
])
def test_regel_v1_handfaelle(antwort, erwartet):
    assert A.V1.empfehle(antwort)[0] == erwartet


@pytest.mark.parametrize("regel", [A.V1, A.V2])
def test_zwei_verletzte_annahmen_geben_keine_empfehlung(regel):
    abweichungen = [("rueckmeldung", "verspaetet"), ("ziel", "endentscheidung"), ("budget", "rangfolge_gleich"), ("umwelt", "wandel"), ("kontext", "ja")]
    for i, (k1, w1) in enumerate(abweichungen):
        for k2, w2 in abweichungen[i + 1:]:
            assert regel.empfehle(a(**{k1: w1, k2: w2}))[0] is None


@pytest.mark.parametrize("regel", [A.V1, A.V2])
def test_jede_empfehlung_hat_namen_und_preisschild(regel):
    for name, (_, optionen, _texte) in C.FRAGEN.items():
        for wert in optionen:
            for gewinn in (0.0, 1000.0):
                for passt in (False, True):
                    emp = regel.empfehle(a(**{name: wert, "kontext_gewinn": gewinn, "kontext_passt": passt}))[0]
                    if emp:
                        assert emp <= set(C.KURZ)
                        if regel is A.V2:
                            assert emp <= set(T.PREIS)


def test_jede_klasse_hat_eine_herkunft():
    assert set(T.HERKUNFT) == set(D.KLASSEN)
    assert all(s in T.STUECKE for stuecke in T.HERKUNFT.values() for s in stuecke)
    assert D.klasse(a()) == "keine" and D.klasse(a(umwelt="wandel")) == "wandel" and D.klasse(a(umwelt="wandel", kontext="ja")) == "mehrere"
    assert {D.klasse(z["a"]) for satz in D.SAETZE for z in D.zellen(satz)} == set(D.KLASSEN)


def test_budgetfrage_aus_einer_instanz():
    assert A.V2.budget_antwort((0.8, 0.5), (0.6, 0.5)) == "rangfolge_gleich"           # 0,8/0,6 > 0,5/0,5
    assert A.V2.budget_antwort((0.9, 0.5), (0.9, 0.25)) == "rangfolge_verschieden"     # 1,0 < 2,0


def test_pruefsumme_v1_ist_die_der_ersten_messung():
    assert A.pruefsumme(A.PFAD_V1) == "2301a68a408a67014fb76b38b9edf26570b75c5955dccf27d78695b9b543a316" == A.soll_v1()


def test_pruefsumme_v2_stimmt():
    assert A.pruefsumme(A.PFAD_V2) == A.soll_v2()
    A.pruefen()


def test_frische_zellen_haben_frische_seeds_und_namen():
    alt = {z["seed"] for z in A.V1.ZELLEN}
    neu = [z["seed"] for z in A.V2.ZELLEN]
    assert len(set(neu)) == len(neu) and not alt & set(neu) and min(neu) >= 610000
    for zellen in (A.V1.ZELLEN, A.V2.ZELLEN):
        kuerzel = [z["name"].split()[0] for z in zellen]
        assert len(set(kuerzel)) == len(kuerzel)


def test_auswertregel_beispiel_von_hand():
    """Das Beispiel aus dem Abschnitt „Mathematische Formulierung“: beide Bedingungen müssen zutreffen."""
    werte = {"A": (100.0, 2.0), "B": (108.0, 2.0), "C": (130.0, 16.0), "D": (130.0, 5.0)}
    assert A.sieger_menge(werte) == {"A", "B", "C"}


def test_treffer_vorn_und_streng_in_allen_drei_faellen():
    werte = {"A": (10.0, 0.1), "B": (10.5, 0.1), "C": (20.0, 0.1)}       # A und B sind gut
    assert A.bewerte({"A", "B"}, werte) == {"treffer": True, "vorn": True, "sieger": {"A", "B"}}
    assert A.bewerte({"A"}, werte)["vorn"] is False and A.bewerte({"A"}, werte)["treffer"] is True
    assert A.bewerte({"C"}, werte)["treffer"] is False
    assert A.alle_empfohlenen_gut({"A", "B"}, werte) and not A.alle_empfohlenen_gut({"A", "C"}, werte)
    assert not A.alle_empfohlenen_gut(set(), werte)


def test_gleiche_werte_sind_alle_gut():
    assert A.sieger_menge({"A": (0.0, 0.0), "B": (0.0, 0.0)}) == {"A", "B"}
