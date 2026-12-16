"""Zufallsquelle: SplitMix64, zählerbasiert und vektorisiert. Der i-te Wert ist eine Funktion von (Seed, Index), und der Index kodiert (Strom, Lauf, Station, Nummer).

Damit hängt jede Zahl nur vom Zufalls-Seed ab, nicht davon, in welcher Reihenfolge oder wie viele Läufe gleichzeitig gerechnet werden: alle Verfahren und alle Verzögerungen sehen
dieselbe Welt und dieselben Belohnungsfolgen (die n-te Ziehung einer Station in einem Lauf liefert immer denselben Wert), und die ersten k Läufe eines großen Aufrufs gleichen den
Läufen eines Aufrufs mit k Läufen. Die Gleichverteilten sind auf jeder Plattform bitgleich; die Beta-Werte entstehen aus ihnen über die Umkehrfunktion (scipy.special.betaincinv)
und können zwischen SciPy-Versionen in der letzten Stelle abweichen. Kein numpy.random."""

import numpy as np

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15

# Ströme: jede Art von Zufall hat einen eigenen Indexbereich
LAGE = 0          # welche Station in einem Lauf die beste ist
BELOHNUNG = 1     # Münzwurf der n-ten Ziehung einer Station (Belohnung 1, wenn der Wurf unter der Rate liegt)
THOMPSON = 2      # Beta-Ziehung je Station und Runde
VERZOEGERUNG = 3  # zufällige Verzögerung der Antwort aus Runde t
GLEICHSTAND = 4   # Gleichstände (nur für den Versuch mit zufälligem Bruch)

_G = np.uint64(GAMMA)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)


def splitmix_u64(seed: int, idx) -> np.ndarray:
    """Der (idx)-te Ausgabewert von SplitMix64 mit Start-Zustand `seed` (vektorisiert)."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK) + (np.asarray(idx).astype(np.uint64) + np.uint64(1)) * _G
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def splitmix_skalar(seed: int, i: int) -> int:
    """Referenz ohne numpy: der i-te Wert, wie ihn der Standard-Generator nach i + 1 Schritten ausgibt (nur für Tests)."""
    z = (seed + (i + 1) * GAMMA) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def uniform(seed: int, idx) -> np.ndarray:
    """Gleichverteilt in (0, 1): 53 Bit plus halbe Schrittweite, die Ränder kommen nie vor."""
    return ((splitmix_u64(seed, idx) >> _S11).astype(np.float64) + 0.5) / float(1 << 53)


def schluessel(strom: int, lauf, station):
    """Fester Teil des Index: Strom (0 bis 7), Lauf (unter 2^20), Station (unter 256); die Nummer (unter 2^32) wird addiert."""
    return ((np.int64(strom) << 28) | (np.asarray(lauf, dtype=np.int64) << 8) | np.asarray(station, dtype=np.int64)) << 32
