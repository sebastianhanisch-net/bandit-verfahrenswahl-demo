"""Stationäre Verfahren ohne verletzte Annahme: Gierig, ε-gierig, UCB1, Thompson Sampling, Läufe parallel.

Welten: „stationär“ ist das Vehikel der Demo „Bandit“ (die anderen Stationen um 0,5 gestreut, die beste genau um die Lücke darüber, je Lauf neu gezogen),
„Bayes“ zieht jede Rate gleichverteilt (Vorwissen Beta(1, 1)). Gemessen wird der Pseudo-Regret (Summe der Abstände zur besten Station).

Gleichstände: Gierig und ε-gierig lösen sie zufällig auf (eigener Strom), UCB1 nimmt die kleinste Stationsnummer."""

import numpy as np

import bvw_rng as R

GLEICH_TOL = 1e-12
VERFAHREN = ("gierig", "eps", "ucb1", "thompson")


def welt_stationaer(K: int, gap: float, laeufe: int, seed: int) -> np.ndarray:
    """(laeufe, K) Raten: Grundwert 0,5 mit Streuung 0,05, die beste Station genau `gap` über dem Maximum der übrigen (Kopie der Konstruktion in bandit-demo)."""
    lauf = np.arange(laeufe)
    u = R.uniform(seed, R.WELT, lauf[:, None], np.arange(K)[None, :], 0)
    theta = np.clip(0.5 + 0.05 * R.normal(u), 0.02, 0.98)
    beste = np.minimum((R.uniform(seed, R.WELT, lauf, 0, 1) * K).astype(np.int64), K - 1)
    rest = theta.copy()
    rest[lauf, beste] = -1.0
    hoch = rest.max(axis=1)
    schieben = np.maximum(hoch + gap - 0.98, 0.0)
    if schieben.any():
        theta = np.where(schieben[:, None] > 0, np.clip(theta - schieben[:, None], 0.02, 0.98), theta)
        rest = theta.copy()
        rest[lauf, beste] = -1.0
        hoch = rest.max(axis=1)
    theta[lauf, beste] = np.clip(hoch + gap, 0.02, 0.98)
    return theta


def welt_bayes(K: int, laeufe: int, seed: int) -> np.ndarray:
    lauf = np.arange(laeufe)
    return R.uniform(seed, R.WELT, lauf[:, None], np.arange(K)[None, :], 0)


def _zufall_unter_gleichen(werte: np.ndarray, u: np.ndarray) -> np.ndarray:
    gleich = werte >= werte.max(axis=1, keepdims=True) - GLEICH_TOL
    return np.where(gleich, u, -1.0).argmax(axis=1)


def simuliere(verfahren: str, theta: np.ndarray, T: int, seed: int, eps: float = 0.1) -> np.ndarray:
    """Pseudo-Regret je Lauf nach T Runden."""
    if verfahren not in VERFAHREN:
        raise ValueError(verfahren)
    laeufe, K = theta.shape
    zeilen = np.arange(laeufe)
    spalten = np.arange(K)
    basis_erg = R.index(R.ERGEBNIS, zeilen[:, None], spalten[None, :])
    basis_gl = R.index(R.GLEICHSTAND, zeilen[:, None], spalten[None, :])
    basis_th = R.index(R.THOMPSON, zeilen[:, None], spalten[None, :])
    basis_erk = R.index(R.ERKUNDEN, zeilen)
    basis_arm = R.index(R.ERKUNDEN_ARM, zeilen)
    zuege = np.zeros((laeufe, K), dtype=np.int64)
    erfolge = np.zeros((laeufe, K))
    hoch = theta.max(axis=1)
    regret = np.zeros(laeufe)
    for t in range(T):
        if verfahren in ("gierig", "eps"):
            werte = np.where(zuege > 0, erfolge / np.maximum(zuege, 1), np.inf)
            a = _zufall_unter_gleichen(werte, R.uniform_bei(seed, basis_gl + np.uint64(t)))
            if verfahren == "eps":
                erkunden = R.uniform_bei(seed, basis_erk + np.uint64(t)) < eps
                zufall = np.minimum((R.uniform_bei(seed, basis_arm + np.uint64(t)) * K).astype(np.int64), K - 1)
                a = np.where(erkunden, zufall, a)
        elif verfahren == "ucb1":
            n = np.maximum(zuege, 1)
            werte = np.where(zuege > 0, erfolge / n + np.sqrt(2.0 * np.log(max(t, 1)) / n), np.inf)
            a = werte.argmax(axis=1)
        else:
            a = R.thompson_argmax(erfolge, zuege, R.uniform_bei(seed, basis_th + np.uint64(t)))
        x = R.uniform_bei(seed, basis_erg[zeilen, a] + zuege[zeilen, a].astype(np.uint64)) < theta[zeilen, a]
        erfolge[zeilen, a] += x
        zuege[zeilen, a] += 1
        regret += hoch - theta[zeilen, a]
    return regret
