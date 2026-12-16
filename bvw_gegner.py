"""Vorab festgelegte Folgen: Kopie aus der Demo „Gegner statt Zufall“ (bge_algorithms.py, bge_tables.py): UCB1, Thompson, EXP3, Mischung und Falle."""

import math

import numpy as np

import bvw_rng_gegner as R_


TIE_REGELN = ("min", "max", "zufall")
_BLOCK = 256


class _Zufall:
    """Die Gleichverteilten eines Verfahrens, blockweise für viele Runden auf einmal erzeugt (dieselben Werte wie einzeln, nur schneller)."""

    def __init__(self, seed: int, basis):
        self.seed, self.basis = seed, np.asarray(basis)
        self.anfang, self.block = 0, None

    def __call__(self, t: int) -> np.ndarray:
        if self.block is None or not self.anfang <= t < self.anfang + _BLOCK:
            runden = np.arange(t, t + _BLOCK, dtype=np.int64).reshape((_BLOCK,) + (1,) * self.basis.ndim)
            self.anfang, self.block = t, R_.uniform(self.seed, self.basis[None] + runden)
        return self.block[t - self.anfang]


class UCB1:
    def __init__(self, runs: int, K: int, tie: str = "min", seed: int = 0):
        if tie not in TIE_REGELN:
            raise ValueError(tie)
        self.runs, self.K, self.tie, self.seed = runs, K, tie, seed
        self.counts = np.zeros((runs, K), dtype=np.int64)
        self.sums = np.zeros((runs, K), dtype=np.float64)
        self._idx = np.arange(runs)
        if tie == "zufall":
            self._u = _Zufall(seed, R_.schluessel(R_.GLEICHSTAND, np.arange(runs)[:, None], np.arange(K)[None, :]))

    def index(self, t: int) -> np.ndarray:
        n = np.maximum(self.counts, 1)
        bonus = np.sqrt(2.0 * math.log(max(t, 1)) / n)
        return np.where(self.counts > 0, self.sums / n + bonus, np.inf)

    def choose(self, t: int) -> np.ndarray:
        v = self.index(t)
        if self.tie == "min":
            return np.argmax(v, axis=1)
        if self.tie == "max":
            return self.K - 1 - np.argmax(v[:, ::-1], axis=1)
        oben = v == v.max(axis=1, keepdims=True)
        los = np.where(oben, self._u(t), -1.0)
        return np.argmax(los, axis=1)

    def update(self, a: np.ndarray, x: np.ndarray) -> None:
        self.counts[self._idx, a] += 1
        self.sums[self._idx, a] += x


class Thompson:
    def __init__(self, runs: int, K: int, seed: int = 0):
        self.runs, self.K, self.seed = runs, K, seed
        self.counts = np.zeros((runs, K), dtype=np.int64)
        self.sums = np.zeros((runs, K), dtype=np.float64)
        self._idx = np.arange(runs)
        self._u = _Zufall(seed, R_.schluessel(R_.THOMPSON, np.arange(runs)[:, None], np.arange(K)[None, :]))

    def choose(self, t: int) -> np.ndarray:
        ziehung = R_.beta(self.sums + 1.0, self.counts - self.sums + 1.0, self._u(t))
        return np.argmax(ziehung, axis=1)

    def update(self, a: np.ndarray, x: np.ndarray) -> None:
        self.counts[self._idx, a] += 1
        self.sums[self._idx, a] += x


def exp3_eta(K: int, T: int, faktor: float = 1.0) -> float:
    """Lernrate aus Satz 11.2, mit Faktor; T ist der angenommene Horizont."""
    return faktor * math.sqrt(2.0 * math.log(K) / (T * K))


class EXP3:
    def __init__(self, runs: int, K: int, eta: float, seed: int = 0):
        self.runs, self.K, self.eta, self.seed = runs, K, eta, seed
        self.L = np.zeros((runs, K))
        self._idx = np.arange(runs)
        self._u = _Zufall(seed, R_.schluessel(R_.EXP3, np.arange(runs)))
        self.P = None

    def probs(self) -> np.ndarray:
        w = np.exp(-self.eta * (self.L - self.L.min(axis=1, keepdims=True)))
        return w / w.sum(axis=1, keepdims=True)

    def choose(self, t: int) -> np.ndarray:
        self.P = self.probs()
        u = self._u(t)
        a = np.minimum((u[:, None] > np.cumsum(self.P, axis=1)).sum(axis=1), self.K - 1)
        leer = self.P[self._idx, a] <= 0.0                       # Rundungsrand: nie eine Station mit Wahrscheinlichkeit 0 ziehen
        if leer.any():
            a = np.where(leer, np.argmax(self.P, axis=1), a)
        return a

    def update(self, a: np.ndarray, x: np.ndarray) -> None:
        self.L[self._idx, a] += (1.0 - x) / self.P[self._idx, a]


_BLOCK = 4096


def theta_vektor(K: int, delta: float) -> np.ndarray:
    th = np.full(K, 0.5 - delta)
    th[0] = 0.5
    return th


def zufallstabelle(seed: int, runs: int, T: int, K: int, delta: float) -> np.ndarray:
    th = theta_vektor(K, delta)
    tab = np.empty((runs, T, K), dtype=np.uint8)
    basis = R_.schluessel(R_.TABELLE, np.arange(runs)[:, None, None], np.arange(K)[None, None, :])
    for t0 in range(0, T, _BLOCK):
        t1 = min(T, t0 + _BLOCK)
        tab[:, t0:t1, :] = R_.uniform(seed, basis + np.arange(t0, t1, dtype=np.int64)[None, :, None]) < th
    return tab


def falle(T: int, K: int) -> np.ndarray:
    """Die aus UCB1 (kleinster Index) berechnete Folge: UCB1 gegen eine Tabelle, in der er nie etwas bekommt."""
    alg = UCB1(1, K, "min")
    tab = np.ones((1, T, K), dtype=np.uint8)
    for t in range(T):
        a = alg.choose(t)
        tab[0, t, a[0]] = 0
        alg.update(a, np.zeros(1))
    return tab


def mischung(seed: int, runs: int, T: int, K: int, delta: float, q: float) -> np.ndarray:
    tab = zufallstabelle(seed, runs, T, K, delta)
    basis = R_.schluessel(R_.GEZIELT, np.arange(runs)[:, None])
    gezielt = R_.uniform(seed, basis + np.arange(T, dtype=np.int64)[None, :]) < q
    alg = UCB1(runs, K, "min")
    idx = np.arange(runs)
    for t in range(T):
        a = alg.choose(t)
        z = gezielt[:, t]
        if z.any():
            tab[z, t, :] = 1
            tab[idx[z], t, a[z]] = 0
        alg.update(a, tab[idx, t, a].astype(np.float64))
    return tab
