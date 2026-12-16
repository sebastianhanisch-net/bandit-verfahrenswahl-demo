"""Die App mit AppTest: jedes Preset, jede Antwort, jeder Regler an beiden Enden, die Gegenprobe und die Auswahlfelder."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import bvw_constants as C
import bvw_daten as D
import bvw_presets as P
import bvw_texte as T

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _ohne_fehler(at):
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error


def _empfehlung(at) -> str:
    """Die Empfehlungsbox: success mit „Empfehlung:“ oder warning „Keine Empfehlung“."""
    boxen = [s.value for s in at.success if s.value.startswith("**Empfehlung:")] + [w.value for w in at.warning if w.value.startswith("**Keine Empfehlung")]
    assert len(boxen) == 1, boxen
    return boxen[0]


ERWARTET = {
    "Keine Besonderheit": "Thompson.", "Kurzer Versuch": "Gierig.", "Antwort kommt spät": "Thompson.",
    "Nur die Wahl am Ende": "Successive Rejects oder Thompson, bester Mittelwert.", "Nur Vergleiche": "Interleaved Filter 2.",
    "Budget je Versuch": "Quotienten-UCB (eigen) oder erst erkunden, dann fest.", "Die Welt springt": "Neustart nach Erkennung.",
    "Gezielte Folge": "Thompson oder EXP3.", "Tageszeit": "LinUCB, Kreis(1,2) oder Thompson je 1/12 Tag.", "Zwei Besonderheiten": None,
}


def test_jedes_preset_hat_eine_erwartung():
    assert set(ERWARTET) == set(C.PRESETS)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_seine_empfehlung(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    _ohne_fehler(at)
    box = _empfehlung(at)
    if ERWARTET[name] is None:
        assert box.startswith("**Keine Empfehlung: nicht gemessen.**")
    else:
        assert box.startswith(f"**Empfehlung: {ERWARTET[name]}**"), box


@pytest.mark.parametrize("frage", list(C.FRAGEN))
def test_jede_antwort_jeder_frage(frage):
    at = _app()
    for wert in C.FRAGEN[frage][1]:
        at.sidebar.radio(key=f"{frage}_wahl").set_value(wert).run()
        _ohne_fehler(at)
        _empfehlung(at)


@pytest.mark.parametrize("state_key", ["k_input", "t_input", "sprung_slider", "gewinn_slider", "merkmale_wahl", "passt_toggle", "gewinner_toggle"])
def test_jeder_regler_an_beiden_enden_in_jeder_passenden_klasse(state_key):
    spec = P.SETTING_SPECS[state_key]
    antworten = {"k_input": [("umwelt", "stationaer"), ("rueckmeldung", "vergleich"), ("ziel", "endentscheidung")], "t_input": [("umwelt", "stationaer"), ("budget", "rangfolge_gleich")],
                 "sprung_slider": [("umwelt", "wandel")], "gewinn_slider": [("kontext", "ja")], "merkmale_wahl": [("kontext", "ja")],
                 "passt_toggle": [("kontext", "ja")], "gewinner_toggle": [("rueckmeldung", "vergleich")]}[state_key]
    for frage, wert in antworten:
        at = _app()
        at.sidebar.radio(key=f"{frage}_wahl").set_value(wert).run()
        for ende in (spec.lo, spec.hi):
            art = "number_input" if state_key.endswith("_input") else "slider" if state_key.endswith("_slider") else "toggle" if state_key.endswith("_toggle") else "radio"
            getattr(at.sidebar, art)(key=state_key).set_value(ende).run()
            _ohne_fehler(at)
            _empfehlung(at)


def test_alle_regler_auf_maximum():
    at = _app()
    for state_key, spec in P.SETTING_SPECS.items():
        for art in ("number_input", "slider", "radio", "toggle"):
            try:
                getattr(at.sidebar, art)(key=state_key).set_value(spec.hi)
                break
            except KeyError:
                continue
    at.run()
    _ohne_fehler(at)
    assert _empfehlung(at).startswith("**Keine Empfehlung")


def test_ausserhalb_des_gemessenen_wird_gesagt():
    at = _app()
    assert not [w for w in at.warning if "außerhalb des Gemessenen" in w.value]
    at.sidebar.number_input(key="k_input").set_value(16).run()
    at.sidebar.number_input(key="t_input").set_value(100000).run()
    assert [w for w in at.warning if "außerhalb des Gemessenen" in w.value]


def _warnung_ausserhalb(at) -> list:
    return [w.value for w in at.warning if "außerhalb des Gemessenen" in w.value]


@pytest.mark.parametrize("frage, wert, regler, key, innen, aussen", [
    ("umwelt", "wandel", "slider", "sprung_slider", 10.0, 20.0), ("umwelt", "wandel", "slider", "sprung_slider", 0.2, 0.1),
    ("kontext", "ja", "slider", "gewinn_slider", 1100, 2000), ("kontext", "ja", "slider", "gewinn_slider", 50, 0),
])
def test_bereichswarnung_prueft_auch_spruenge_und_merkmalsgewinn(frage, wert, regler, key, innen, aussen):
    at = _app()
    at.sidebar.radio(key=f"{frage}_wahl").set_value(wert).run()
    at.sidebar.number_input(key="k_input").set_value(5).run()
    at.sidebar.number_input(key="t_input").set_value(5000).run()
    getattr(at.sidebar, regler)(key=key).set_value(innen).run()
    assert not _warnung_ausserhalb(at)
    getattr(at.sidebar, regler)(key=key).set_value(aussen).run()
    assert len(_warnung_ausserhalb(at)) == 1
    assert "Fortschreibung" in _warnung_ausserhalb(at)[0]


def test_ohne_empfehlung_keine_fortschreibung_und_kein_k_bis_k():
    at = _app()
    at.sidebar.number_input(key="k_input").set_value(2).run()
    at.sidebar.number_input(key="t_input").set_value(2).run()
    assert _empfehlung(at).startswith("**Keine Empfehlung")
    assert _warnung_ausserhalb(at) and "Fortschreibung" not in _warnung_ausserhalb(at)[0]
    at.sidebar.radio(key="kontext_wahl").set_value("ja").run()
    texte = [c.value for c in at.caption] + _warnung_ausserhalb(at)
    assert any("mit K = 5 und T = 5000" in t for t in texte) and not any("5 bis 5" in t or "5000 bis 5000" in t for t in texte)


def test_fuenf_merkmale_geben_keine_empfehlung():
    at = _app()
    at.sidebar.radio(key="kontext_wahl").set_value("ja").run()
    at.sidebar.radio(key="merkmale_wahl").set_value(5).run()
    assert _empfehlung(at).startswith("**Keine Empfehlung: nicht gemessen.** Für fünf Merkmale")


@pytest.mark.parametrize("frage, wert, stueck", [
    ("umwelt", "feindlich", "Gemessen nur gegen Folgen, die auf UCB1 zielen"), ("umwelt", "wandel", "prüft nur die gewählte Option"),
    ("umwelt", "wandel", "Allmähliche Drift"),
])
def test_grenzen_stehen_bei_der_empfehlung(frage, wert, stueck):
    at = _app()
    at.sidebar.radio(key=f"{frage}_wahl").set_value(wert).run()
    assert [c for c in at.caption if stueck in c.value]


def test_toleranz_wird_als_halbe_luecke_angezeigt():
    at = _app()
    at.sidebar.radio(key="umwelt_wahl").set_value("wandel").run()
    texte = [x.value for x in list(at.success) + list(at.caption) + list(at.markdown)]
    assert "halbe Lücke zwischen bester und zweitbester Option" in _empfehlung(at)
    assert not [t for t in texte if "halbe Sprunggröße" in t]


def test_permalink_wird_uebernommen_und_begrenzt():
    at = AppTest.from_file(APP, default_timeout=600)
    at.query_params["umwelt"] = "wandel"
    at.query_params["k"] = "100000"
    at.query_params["budget"] = "unsinn"
    at.query_params["sprung"] = "nan"
    at.run()
    _ohne_fehler(at)
    assert at.sidebar.radio(key="umwelt_wahl").value == "wandel"
    assert at.sidebar.number_input(key="k_input").value == C.K_MAX
    assert at.sidebar.radio(key="budget_wahl").value == "keins"
    assert at.sidebar.slider(key="sprung_slider").value == C.SPRUNG_DEFAULT


@pytest.mark.parametrize("kuerzel", ["S3", "W1", "E1", "U2"])
def test_gegenprobe_mit_dem_seed_der_tabelle_gibt_dieselben_zahlen(kuerzel):
    at = _app()
    at.selectbox(key="live_zelle").set_value(kuerzel).run()
    at.button(key="live_knopf").click().run()
    _ohne_fehler(at)
    assert [s for s in at.success if s.value == "Dieselben Zahlen wie in der Tabelle."]


def test_gegenprobe_mit_anderem_seed_urteilt_neu():
    at = _app()
    at.number_input(key="live_seed_S3").set_value(5).run()
    at.button(key="live_knopf").click().run()
    _ohne_fehler(at)
    texte = [s.value for s in at.success] + [w.value for w in at.warning]
    assert [t for t in texte if t.startswith("Andere Zufallszahlen") or t.startswith("Mit diesem Zufalls-Seed")]


def test_jede_auswahl_bei_nur_den_besten():
    at = _app()
    for familie in ("ga", "e", "z", "gross"):
        at.selectbox(key="end_familie").set_value(familie).run()
        _ohne_fehler(at)
        for k in at.selectbox(key=f"end_k_{familie}").options:
            at.selectbox(key=f"end_k_{familie}").set_value(int(k)).run()
            _ohne_fehler(at)
            assert at.get("plotly_chart")


def test_kurzfassung_zeigt_die_gerechneten_zaehlungen():
    at = _app()
    kurz = [i.value for i in at.info if i.value.startswith("**Kurz.**")][0]
    b2, b1 = D.bilanz("v2", "v2"), D.bilanz("v2", "v1")
    assert f"in {b2['treffer']} Fällen" in kurz and f"Regel v1 in {b1['treffer']}" in kurz and f"{b2['alle']} gegen {b1['alle']}" in kurz
    assert "Von den 4 zusätzlichen Treffern kommen 3 von einem zweiten genannten Verfahren und 1 (C6)" in kurz
    assert "bei 8 von 9 Zufalls-Seeds ist v1 streng mindestens so gut" in kurz


def test_empfohlene_namen_sind_lesbar():
    assert T.namen({"exp3", "thompson"}) == "Thompson oder EXP3"
    assert T.namen({"thompson"}) == "Thompson"
    assert T.zahl(1234.5) == "1 234" or T.zahl(1234.5) == "1 235"
    assert T.mit_se(0.02345, 0.001) == "0,0234 ± 0,0010" or T.mit_se(0.02345, 0.001) == "0,0235 ± 0,0010"


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_kein_preset_liegt_ausserhalb_des_gemessenen(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not [w for w in at.warning if "außerhalb des Gemessenen" in w.value]
