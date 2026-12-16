"""Zufall: zählerbasiertes, vektorisiertes SplitMix64 für die eigenen Kerne (stationär, Bayes, Endentscheidung).

Der i-te Ausgabewert hängt nur von (Zufalls-Seed, Strom, Lauf, Arm, Zähler) ab, nicht von der Reihenfolge der Abrufe: die ersten k Läufe eines großen Aufrufs gleichen
einem Aufruf mit k Läufen, und die j-te Ziehung an einer Station liefert in jedem Verfahren dasselbe Ergebnis. Die Gleichverteilten sind auf jeder Plattform gleich; die
Umkehrfunktionen (Beta, Normal) kommen aus SciPy und können in der letzten Stelle abweichen. Kein numpy.random."""

import numpy as np
from scipy.special import betainc, betaincinv, ndtri

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
_G = np.uint64(GAMMA)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)

# Ströme: jeder Zweck hat seinen eigenen Indexbereich
WELT, ERGEBNIS, GLEICHSTAND, ERKUNDEN, ERKUNDEN_ARM, THOMPSON = 1, 2, 3, 4, 5, 6


def splitmix_u64(seed: int, idx) -> np.ndarray:
    """Der (idx)-te Ausgabewert von SplitMix64 mit Start-Zustand `seed` (vektorisiert)."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK) + (np.asarray(idx, dtype=np.uint64) + np.uint64(1)) * _G
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def splitmix_skalar(seed: int, i: int) -> int:
    """Referenz ohne numpy (nur für Tests)."""
    z = (seed + (i + 1) * GAMMA) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def index(strom: int, lauf, arm=0, nummer=0):
    """Index aus Strom (unter 256), Lauf (unter 65536), Arm (unter 256) und Nummer (unter 2^32); die Argumente werden gegeneinander ausgestrahlt."""
    return ((np.uint64(strom) << np.uint64(56)) | (np.asarray(lauf, dtype=np.uint64) << np.uint64(40))
            | (np.asarray(arm, dtype=np.uint64) << np.uint64(32))) + np.asarray(nummer, dtype=np.uint64)


def uniform_bei(seed: int, idx) -> np.ndarray:
    """Gleichverteilt in (0, 1): 53 Bit plus halbe Schrittweite, die Ränder kommen nie vor."""
    return ((splitmix_u64(seed, idx) >> _S11).astype(np.float64) + 0.5) / float(1 << 53)


def uniform(seed: int, strom: int, lauf, arm=0, nummer=0) -> np.ndarray:
    return uniform_bei(seed, index(strom, lauf, arm, nummer))


def normal(u):
    """Standardnormalverteilt über die Umkehrfunktion."""
    return ndtri(u)


def thompson_argmax(erfolge: np.ndarray, zuege: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Argmax je Zeile der Ziehungen betaincinv(1 + Erfolge, 1 + Misserfolge, u), ohne die meisten Umkehrfunktionen auszurechnen.

    Zuerst wird die Ziehung x der Station mit dem größten Posteriormittel gerechnet. Eine andere Station übertrifft x genau dann, wenn u größer ist als ihre
    Verteilungsfunktion an der Stelle x. Liegt x über ihrem Mittel und ist 1 - u größer als die sichere Schranke exp(-2 (a+b+1) (x - Mittel)^2) für den
    oberen Schwanz einer Betaverteilung, kann sie x nicht übertreffen und wird ohne Rechnung aussortiert. Nur für die übrigen wird gerechnet. Das Ergebnis ist
    dasselbe wie beim Argmax über alle Umkehrfunktionen (ein Test vergleicht beides)."""
    n_laeufe, K = zuege.shape
    zeilen = np.arange(n_laeufe)
    a = 1.0 + erfolge
    b = 1.0 + zuege - erfolge
    mittel = a / (a + b)
    fuehrt = mittel.argmax(axis=1)
    x = betaincinv(a[zeilen, fuehrt], b[zeilen, fuehrt], u[zeilen, fuehrt])
    d = x[:, None] - mittel
    pruefen = (d <= 0.0) | ((1.0 - u) <= np.exp(-2.0 * (a + b + 1.0) * d * d))
    pruefen[zeilen, fuehrt] = False
    wahl = fuehrt.copy()
    r, k = np.nonzero(pruefen)
    if r.size:
        drueber = u[r, k] > betainc(a[r, k], b[r, k], x[r])
        r, k = r[drueber], k[drueber]
        if r.size:
            wert = betaincinv(a[r, k], b[r, k], u[r, k])
            beste = np.full(n_laeufe, -1.0)
            np.maximum.at(beste, r, wert)
            treffer = wert >= beste[r]
            wahl[r[treffer]] = k[treffer]
    return wahl
