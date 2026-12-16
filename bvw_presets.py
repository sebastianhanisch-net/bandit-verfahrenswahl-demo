"""Permalink (begrenzt) und Presets (Standardmuster aus dem Demo-Portfolio)."""

from dataclasses import dataclass

import streamlit as st

import bvw_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object = None
    hi: object = None
    optionen: tuple = ()


def _auswahl(param, optionen):
    return SettingSpec(param, str, optionen[0], optionen[0], optionen[-1], tuple(optionen))


def _bool(wert: str) -> bool:
    return str(wert).lower() in ("1", "true", "ja")


SETTING_SPECS = {
    **{f"{name}_wahl": _auswahl(name, C.FRAGEN[name][1]) for name in C.FRAGEN},
    "k_input": SettingSpec("k", int, C.K_DEFAULT, C.K_MIN, C.K_MAX),
    "t_input": SettingSpec("t", int, C.T_DEFAULT, C.T_MIN, C.T_MAX),
    "sprung_slider": SettingSpec("sprung", float, C.SPRUNG_DEFAULT, C.SPRUNG_MIN, C.SPRUNG_MAX),
    "gewinn_slider": SettingSpec("gewinn", int, C.GEWINN_DEFAULT, C.GEWINN_MIN, C.GEWINN_MAX),
    "merkmale_wahl": SettingSpec("merkmale", int, C.MERKMALE[0], C.MERKMALE[0], C.MERKMALE[-1], C.MERKMALE),
    "passt_toggle": SettingSpec("passt", _bool, False, False, True),
    "gewinner_toggle": SettingSpec("gewinner", _bool, True, False, True),
}
PRESET_KEYS = {"rueckmeldung": "rueckmeldung_wahl", "ziel": "ziel_wahl", "budget": "budget_wahl", "umwelt": "umwelt_wahl", "kontext": "kontext_wahl",
               "k": "k_input", "t": "t_input", "sprung": "sprung_slider", "gewinn": "gewinn_slider", "merkmale": "merkmale_wahl", "passt": "passt_toggle",
               "gewinner": "gewinner_toggle"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def begrenzt(spec: SettingSpec, roh):
    """Wert aus der Adresszeile: falscher Typ oder unbekannte Auswahl ergibt None, Zahlen werden auf die Grenzen begrenzt."""
    try:
        wert = spec.caster(roh)
    except (ValueError, TypeError):
        return None
    if spec.optionen:
        return wert if wert in spec.optionen else None
    if isinstance(wert, float) and wert != wert:
        return None
    if spec.lo is not None:
        wert = max(spec.lo, wert)
    if spec.hi is not None:
        wert = min(spec.hi, wert)
    return wert


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = begrenzt(spec, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte genau den aktuellen Einstellungen entsprechen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
               for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")
