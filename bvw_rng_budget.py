"""Zufall: zählerbasiertes, vektorisiertes SplitMix64.

Der i-te Ausgabewert hängt nur von (Zufalls-Seed, Strom, Lauf, Arm, Zähler) ab, nicht davon, in welcher Reihenfolge die Werte abgerufen werden. Die j-te Ziehung an einer
Station liefert deshalb in jedem Verfahren denselben Ertrag und denselben Verbrauch (gekoppelte Läufe). Gleichverteilte sind auf jeder Plattform bitgleich; Beta-Werte
entstehen über die Umkehrfunktion `scipy.special.betaincinv`, die je SciPy-Version in der letzten Stelle abweichen kann (die Tests vergleichen sie mit Toleranz)."""

import numpy as np
from scipy.special import betaincinv

MASK = (1 << 64) - 1
_G = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)

# Ströme: Ertrag, Verbrauch und Thompson-Stichprobe sind unabhängig voneinander.
STREAM_REWARD, STREAM_COST, STREAM_THOMPSON = 1, 2, 3


def splitmix_u64(seed: int, idx) -> np.ndarray:
    """i-ter Ausgabewert (i = idx, ab 0) der SplitMix64-Folge mit Startwert `seed`; `idx` ganzzahliges Array oder Skalar."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK) + (np.asarray(idx, dtype=np.uint64) + np.uint64(1)) * _G
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def index(stream: int, run, arm, counter) -> np.ndarray:
    """Zusammengesetzter Zähler: Strom (unter 2^15), Lauf (unter 2^16), Arm (unter 2^8), Zähler (unter 2^24); vektorisiert."""
    return ((np.uint64(stream) << np.uint64(48)) | (np.asarray(run, dtype=np.uint64) << np.uint64(32))
            | (np.asarray(arm, dtype=np.uint64) << np.uint64(24)) | np.asarray(counter, dtype=np.uint64))


def uniform(seed: int, stream: int, run, arm, counter) -> np.ndarray:
    """Gleichverteilt in (0, 1)."""
    z = splitmix_u64(seed, index(stream, run, arm, counter))
    return ((z >> _S11).astype(np.float64) + 0.5) / float(1 << 53)


def beta(a, b, u) -> np.ndarray:
    """Beta(a, b)-Wert zur Gleichverteilten u über die Umkehrfunktion."""
    return betaincinv(a, b, u)
