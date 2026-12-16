"""Eine Zelle rechnen: je Kandidat Mittel und Standardfehler des Verlusts (Pseudo-Regret bzw. einfacher Regret; kleiner ist besser).

Zellen stehen in den beiden Regeldateien (regeln/messreihe_06_regel.py und bvw_regel_v2.py). Die Rechenkerne sind Kopien aus den Demos der Linie
(Module bvw_wandel, bvw_verzoegerung, bvw_gegner, bvw_budget, bvw_duell, bvw_kontext) sowie die eigenen Kerne bvw_stationaer und bvw_endwahl; jeder mit
zählerbasierter Zufallsquelle. Unterschiede zur ersten Messung (NumPy-Zufall): Gierig und ε-gierig brechen Gleichstände zufällig, das Budget-UCB hat in den Zellen von v1
die Breite 1 (wie damals), in den Zellen von v2 die Breite 0,5 (Vorgabe der Budget-Demo)."""

import math

import numpy as np

import bvw_budget as BU
import bvw_duell as DU
import bvw_endwahl as EW
import bvw_gegner as GE
import bvw_kontext as KX
import bvw_regel_v2 as V2
import bvw_stationaer as ST
import bvw_verzoegerung as VZ
import bvw_wandel as WA

GLEICH_WINKEL = 4096     # Stützstellen für den Verlust des besten festen Arms (Kontext)


def mittel_se(x) -> list:
    x = np.asarray(x, dtype=float)
    return [float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))]


def stationaer(z, namen):
    if z["art"] == "stat":
        theta = ST.welt_stationaer(z["K"], z["gap"], z["R"], z["seed"])
    else:
        theta = ST.welt_bayes(z["K"], z["R"], z["seed"])
    return {n: mittel_se(ST.simuliere(n, theta, z["T"], z["seed"], eps=V2.PARAMETER["eps"])) for n in namen}, {}


def verzoegert(z, namen):
    theta = VZ.welt(z["K"], z["gap"], z["R"], z["seed"])
    D = min(z["D"], z["T"] // 2)
    kurz = dict(thompson="ts", ucb1="ucb1v", qpmd="qpmd", ucb1a="ucb1a")
    aus = {}
    for n in namen:
        erg = VZ.simuliere(kurz[n], theta, z["T"], z["seed"], "const", D, checkpoints=(z["T"],))
        aus[n] = mittel_se(erg["cp"][z["T"]]["regret"])
    return aus, {}


def endentscheidung(z, namen):
    K, T, seed = z["K"], z["c"] * z["K"], z["seed"]
    theta = EW.welt_ga(K, z["D"], z["R"], seed)
    aus = {}
    for n in namen:
        if n == "gleich":
            genannt = EW.gleichverteilt(theta, T, seed)
        elif n == "sh":
            genannt = EW.halving(theta, T, seed)
        elif n == "sr":
            genannt = EW.rejects(theta, T, seed)
        else:
            zuege, erfolge = EW.sequentiell(dict(ucb1_mittel="ucb1", ts_mittel="thompson")[n], theta, [T], seed)[T]
            genannt = EW.empfehlungen(zuege, erfolge, theta)[0]
        aus[n] = mittel_se(EW.fehler_und_regret(theta, genannt)[1])
    return aus, {}


def wandel(z, namen):
    welt = WA.sprungwelt(z["seed"], z["T"], z["S"], z["U"], K=z["K"])
    P = V2.PARAMETER
    verf = dict(ucb1=WA.Verfahren("ucb1"), thompson=WA.Verfahren("ts"), cusum=WA.Verfahren("rs_cusum", h=P["cusum_h"], delta=P["cusum_delta"]),
                sw_ucb400=WA.Verfahren("sw_ucb", tau=P["sw_tau"]), sw_ts400=WA.Verfahren("sw_ts", tau=P["sw_tau"]))
    return {n: mittel_se(WA.simuliere(verf[n], welt, z["seed"]).dyn) for n in namen}, {}


def gegner(z, namen):
    K, T, R, seed = z["K"], z["T"], z["R"], z["seed"]
    if z["art"] == "falle":
        tab = GE.falle(T, K)
        R_tab = 1
    else:
        tab = GE.mischung(seed, R, T, K, z["gap"], z["q"])
        R_tab = R
    tab = np.broadcast_to(tab, (R, T, K)) if R_tab == 1 else tab
    zeilen = np.arange(R)
    bester = tab.sum(axis=1).max(axis=1).astype(float)
    aus = {}
    for n in namen:
        if n == "ucb1":
            alg = GE.UCB1(R, K, "min", seed)
        elif n == "thompson":
            alg = GE.Thompson(R, K, seed)
        else:
            alg = GE.EXP3(R, K, GE.exp3_eta(K, T, V2.PARAMETER["exp3_faktor"]), seed)
        summe = np.zeros(R)
        for t in range(T):
            a = alg.choose(t)
            x = tab[zeilen, t, a].astype(float)
            alg.update(a, x)
            summe += x
        aus[n] = mittel_se(bester - summe)
    return aus, {}


def budget(z, namen, breite):
    inst = BU.instanz(z["name"], z["theta"], z["cost"])
    B, R, seed = z["B"], z["R"], z["seed"]
    orakel = BU.oracle(inst, (B,), R, seed)[B].yields
    mo, so = mittel_se(orakel)
    aus = {}
    for n in namen:
        y = BU.simulate(n, inst, (B,), R, width=breite, seed=seed, explore_n0=V2.PARAMETER["budget_n0"])[B].yields
        my, sy = mittel_se(y)
        aus[n] = [mo - my, math.hypot(so, sy)]
    return aus, {}


def duell(z, namen):
    K, T, R, seed = z["K"], z["T"], z["R"], z["seed"]
    P = DU.bradley_terry(K, z["spacing"])
    ueber = P[0] - 0.5                       # Vorsprung des besten Arms gegen jeden
    punkte = np.array([T])
    aus = {}
    for n in namen:
        if n in ("if1", "if2"):
            version = int(n[2])
            z_ = [DU.interleaved_filter(P, version, T, seed, lauf=r, punkte=punkte)["zaehler"][0] for r in range(R)]
            aus[n] = mittel_se([float(ueber @ c) for c in z_])
        elif n == "duell_ucb":
            zaehler = DU.duell_ucb(P, T, seed, laeufe=np.arange(R), punkte=punkte)["zaehler"]
            aus[n] = mittel_se(zaehler[:, 0, :] @ ueber)
        else:                                # Zufallspaare: Erwartungswert, ohne Streuung
            aus[n] = [float(2.0 * T * ueber.mean()), 0.0]
    return aus, {}


def kontext_gewinn(inst: "KX.Instanzen", T: int) -> tuple:
    """(r_fest · T, r_fest): was die beste feste Station je Runde gegen die beste Station zur jeweiligen Uhrzeit verschenkt, über Läufe gemittelt."""
    phi = 2.0 * np.pi * (np.arange(GLEICH_WINKEL) + 0.5) / GLEICH_WINKEL
    je_lauf = []
    for lauf in range(inst.laeufe):
        p = inst.probs_punkte(lauf, phi)
        je_lauf.append(p.max(axis=1).mean() - p.mean(axis=0).max())
    r = float(np.mean(je_lauf))
    return r * T, r


def kontext(z, namen):
    welt = KX.Welt("rang", z["m"], z["s"])
    inst = KX.baue_instanzen(welt, z["S"], z["seed"])
    methode = dict(ignorieren="thompson", ucb1="ucb1", zerlegung12="z12", roh="lin_roh", kreis1="lin_k1", kreis12="lin_k12", linucb_passend="lin_pass")
    aus = {}
    for n in namen:
        aus[n] = mittel_se(KX.simuliere(inst, methode[n], z["T"], marken=[z["T"]]).regret[-1])
    gewinn, r_fest = kontext_gewinn(inst, z["T"])
    return aus, {"kontext_gewinn": gewinn, "r_fest": r_fest, "kontext_passt": bool(z["passt"])}


RECHNER = {"stat": stationaer, "bayes": stationaer, "verz": verzoegert, "end": endentscheidung, "wandel": wandel, "gegner": gegner, "falle": gegner,
           "duell": duell, "kontext": kontext}


def rechne(z: dict, namen=None, breite: float = None) -> dict:
    """Die Kandidaten `namen` (Vorgabe: alle der Zelle) rechnen. `breite` gilt nur für Budget-Zellen."""
    namen = list(z["kand"]) if namen is None else list(namen)
    if z["art"] == "budget":
        werte, extra = budget(z, namen, V2.PARAMETER["budget_breite"] if breite is None else breite)
    else:
        werte, extra = RECHNER[z["art"]](z, namen)
    return {"werte": werte, "extra": extra}
