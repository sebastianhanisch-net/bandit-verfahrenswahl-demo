"""Die eigenen Rechenkerne gegen unabhängige Gegenrechnungen: Zufallsquelle, Thompson-Abkürzung, UCB1 skalar, Pläne von Hand, exakte Fehlerwahrscheinlichkeiten."""

import math
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest
from scipy.special import betaincinv

import bvw_endwahl as EW
import bvw_rng as R
import bvw_stationaer as ST


def test_splitmix_gegen_skalare_fassung():
    for seed in (0, 1, 2 ** 40 + 7):
        idx = [0, 1, 2, 12345, 2 ** 33]
        assert [int(x) for x in R.splitmix_u64(seed, idx)] == [R.splitmix_skalar(seed, i) for i in idx]


def test_uniform_liegt_offen_zwischen_null_und_eins_und_laeufe_sind_praefixe():
    u = R.uniform(3, R.ERGEBNIS, np.arange(100)[:, None], np.arange(5)[None, :], 2)
    assert u.min() > 0.0 and u.max() < 1.0
    assert np.array_equal(u[:7], R.uniform(3, R.ERGEBNIS, np.arange(7)[:, None], np.arange(5)[None, :], 2))


def test_thompson_abkuerzung_waehlt_wie_das_argmax_aller_ziehungen():
    rng = np.random.default_rng(1)
    for hoch in (1, 3, 40, 2000):
        zuege = rng.integers(0, hoch + 1, size=(400, 6))
        erfolge = rng.binomial(zuege, rng.random((400, 6))).astype(float)
        u = R.uniform(11, R.THOMPSON, np.arange(400)[:, None], np.arange(6)[None, :], hoch)
        alle = betaincinv(1.0 + erfolge, 1.0 + zuege - erfolge, u).argmax(axis=1)
        assert np.array_equal(R.thompson_argmax(erfolge, zuege, u), alle)


def _ucb1_skalar(theta, T, seed, lauf):
    """UCB1 ohne Vektorisierung, mit denselben Ziehungen wie die App: Station mit größtem Mittel + Wurzel(2 ln t / n), nie gezogene zuerst, kleinste Nummer."""
    K = len(theta)
    n, s = [0] * K, [0] * K
    regret = 0.0
    for t in range(T):
        werte = [float("inf") if n[i] == 0 else s[i] / n[i] + math.sqrt(2.0 * math.log(max(t, 1)) / n[i]) for i in range(K)]
        arm = werte.index(max(werte))
        u = float(R.uniform(seed, R.ERGEBNIS, lauf, arm, n[arm]))
        s[arm] += u < theta[arm]
        n[arm] += 1
        regret += max(theta) - theta[arm]
    return regret


def test_ucb1_stationaer_gegen_skalare_fassung():
    theta = ST.welt_bayes(3, 5, 42)
    vek = ST.simuliere("ucb1", theta, 60, 42)
    for lauf in range(5):
        assert vek[lauf] == pytest.approx(_ucb1_skalar(list(theta[lauf]), 60, 42, lauf), abs=1e-9)


def test_stationaere_welt_hat_die_vorgegebene_luecke():
    theta = ST.welt_stationaer(6, 0.1, 50, 5)
    geordnet = np.sort(theta, axis=1)
    assert np.allclose(geordnet[:, -1] - geordnet[:, -2], 0.1)
    assert theta.min() >= 0.02 and theta.max() <= 0.98


@pytest.mark.parametrize("verfahren", ST.VERFAHREN)
def test_sichere_und_nie_zahlende_station(verfahren):
    """theta = (1, 0): jedes Verfahren zieht die schlechte Station höchstens wenige Male; Regret zwischen 0 und T."""
    theta = np.tile(np.array([1.0, 0.0]), (20, 1))
    regret = ST.simuliere(verfahren, theta, 50, 9, eps=0.1)
    assert ((regret >= 0) & (regret <= 50)).all()
    if verfahren == "gierig":
        assert (regret <= 1).all()


def test_plaene_von_halving_und_rejects_von_hand():
    assert EW.halving_plan(8, 240) == [(8, 10), (4, 20), (2, 40)]
    assert EW.halving_plan(3, 6) == [(3, 1), (2, 1)]
    assert EW.rejects_plan(4, 100) == [16, 21, 31]


def _exakt_halving_k3(theta):
    """Sequential Halving mit K = 3 und T = 6 (ein Zug je Station und Runde) über alle Ausgänge, mit Brüchen."""
    gewinn = [F(0)] * 3
    for o1 in product((0, 1), repeat=3):
        p1 = F(1)
        for i, o in enumerate(o1):
            p1 *= theta[i] if o else 1 - theta[i]
        rest = sorted(range(3), key=lambda i: (-o1[i], i))[:2]
        for o2 in product((0, 1), repeat=2):
            p2 = F(1)
            for j, i in enumerate(rest):
                p2 *= theta[i] if o2[j] else 1 - theta[i]
            erster = sorted(range(2), key=lambda j: (-o2[j], rest[j]))[0]
            gewinn[rest[erster]] += p1 * p2
    return gewinn


def test_halving_gegen_exakte_aufzaehlung():
    theta = [F(1, 4), F(1, 4), F(1, 2)]
    exakt = 1 - float(_exakt_halving_k3(theta)[2])
    welt = np.tile(np.array([0.25, 0.25, 0.5]), (40000, 1))
    fehler = float((EW.halving(welt, 6, 3) != 2).mean())
    assert fehler == pytest.approx(exakt, abs=4 * math.sqrt(exakt * (1 - exakt) / 40000))


def _halving_skalar(theta_zeile, T, seed, lauf, alle):
    """Sequential Halving Zug für Zug nachgebaut: (genannte Station, kumulierter Regret)."""
    K = len(theta_zeile)
    rest, gezogen, erfolge = list(range(K)), [0] * K, [0] * K
    regret = 0.0
    for _, zuege in EW.halving_plan(K, T):
        runde = {}
        for i in rest:
            x = R.uniform(seed, R.ERGEBNIS, lauf, i, np.arange(gezogen[i], gezogen[i] + zuege)) < theta_zeile[i]
            runde[i] = (int(x.sum()), zuege)
            erfolge[i] += int(x.sum())
            gezogen[i] += zuege
            regret += zuege * (max(theta_zeile) - theta_zeile[i])
        quote = {i: (erfolge[i] / gezogen[i]) if alle else runde[i][0] / runde[i][1] for i in rest}
        rest = sorted(rest, key=lambda i: (-quote[i], i))[:math.ceil(len(rest) / 2)]
    return rest[0], regret


@pytest.mark.parametrize("alle", [False, True], ids=["ohne_fruehere", "alle_zuege"])
def test_halving_beide_fassungen_gegen_skalaren_nachbau(alle):
    theta = EW.welt_ga(6, 0.1, 30, 8)
    f = EW.halving_alle if alle else EW.halving
    genannt = f(theta, 180, 8)
    regret = EW.kumuliert_fest("sh_alle" if alle else "sh", theta, 180, 8)
    for lauf in range(30):
        soll, r = _halving_skalar(list(theta[lauf]), 180, 8, lauf, alle)
        assert genannt[lauf] == soll and regret[lauf] == pytest.approx(r)


def test_halving_fassungen_sind_bei_zwei_stationen_gleich_und_sonst_nicht():
    zwei = EW.welt_ga(2, 0.1, 500, 3)
    assert np.array_equal(EW.halving(zwei, 100, 3), EW.halving_alle(zwei, 100, 3))
    acht = EW.welt_ga(8, 0.1, 500, 3)
    assert not np.array_equal(EW.halving(acht, 400, 3), EW.halving_alle(acht, 400, 3))


def test_gleichverteilt_gegen_binomialformel():
    """Zwei Stationen, je 20 Züge; die beste steht zuletzt und verliert bei Gleichstand (kleinste Nummer gewinnt)."""
    m, p1, p2 = 20, 0.4, 0.5
    pmf = lambda p: [math.comb(m, s) * p ** s * (1 - p) ** (m - s) for s in range(m + 1)]
    exakt = 1 - sum(pmf(p2)[s] * sum(pmf(p1)[:s]) for s in range(m + 1))
    welt = np.tile(np.array([p1, p2]), (40000, 1))
    fehler = float((EW.gleichverteilt(welt, 2 * m, 4) != 1).mean())
    assert fehler == pytest.approx(exakt, abs=4 * math.sqrt(exakt * (1 - exakt) / 40000))


def test_summen_zaehlt_die_ersten_ziehungen_jeder_station():
    theta = EW.welt_ga(3, 0.1, 4, 6)
    s = EW.summen(theta, 6, [5, 600])
    for lauf in range(4):
        for k in range(3):
            u = R.uniform(6, R.ERGEBNIS, lauf, k, np.arange(600))
            assert s[5][lauf, k] == (u[:5] < theta[lauf, k]).sum()
            assert s[600][lauf, k] == (u < theta[lauf, k]).sum()


@pytest.mark.parametrize("verfahren", ["gleich", "sh", "sr", "ucb1", "thompson"])
def test_bloecke_von_laeufen_aendern_die_zahlen_nicht(verfahren):
    theta = EW.welt_e(4, 0.1, 30, 8)
    ganz = EW.messe(verfahren, theta, [80, 160], 8)
    teile = [EW.messe_roh(verfahren, theta[ab:ab + 12], [80, 160], 8, ab) for ab in range(0, 30, 12)]
    zusammen = EW.fasse_zusammen(teile)
    for budget, je_name in ganz.items():
        for name, eintrag in je_name.items():
            assert zusammen[budget][name] == pytest.approx(eintrag, rel=1e-12, abs=1e-15)


def test_zugverteilung_hat_den_kumulierten_regret_als_einfachen_regret():
    """Für die Nennregel „nach Zuganteilen“ gilt T · r = kumulierter Pseudo-Regret (Lattimore und Szepesvári, Kapitel 33)."""
    theta = EW.welt_ga(4, 0.1, 50, 2)
    zuege, erfolge = EW.sequentiell("ucb1", theta, [200], 2)[200]
    _, _, _, regret = EW.empfehlungen(zuege, erfolge, theta)
    luecke = theta.max(axis=1, keepdims=True) - theta
    assert 200 * regret == pytest.approx((zuege * luecke).sum(axis=1))


def test_kein_verfahren_zieht_mehr_als_das_budget():
    theta = EW.welt_ga(5, 0.1, 10, 3)
    for K, T in ((5, 100), (5, 17), (8, 63)):
        assert sum(g * z for g, z in EW.halving_plan(K, T)) <= T
        nk = EW.rejects_plan(K, T)
        assert nk[0] * K + sum((nk[i] - nk[i - 1]) * (K - i) for i in range(1, K - 1)) <= T
    zuege, _ = EW.sequentiell("thompson", theta, [37], 3)[37]
    assert (zuege.sum(axis=1) == 37).all()


def test_urteil_braucht_beide_bedingungen():
    assert EW.urteil([0.10, 0.005], [0.15, 0.005]) == 1
    assert EW.urteil([0.15, 0.005], [0.10, 0.005]) == -1
    assert EW.urteil([0.100, 0.001], [0.115, 0.001]) == 0        # unter 0,02
    assert EW.urteil([0.10, 0.03], [0.15, 0.03]) == 0            # unter zwei Standardfehlern
