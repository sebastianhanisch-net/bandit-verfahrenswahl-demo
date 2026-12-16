"""Zufallsquelle: SplitMix64, zählerbasiert und vektorisiert. Der i-te Wert ist eine Funktion von (Seed, Index), und der Index kodiert (Strom, Lauf, Arm, Nummer).

Damit hängt jede Zahl nur vom Zufalls-Seed ab, nicht davon, in welcher Reihenfolge oder wie viele Läufe gleichzeitig gerechnet werden: alle Verfahren sehen dieselbe Welt und dieselben Münzwürfe, und
die ersten k Läufe eines großen Aufrufs gleichen den Läufen eines Aufrufs mit k Läufen. Die Gleichverteilten sind auf jeder Plattform bitgleich; Beta- und Normalwerte entstehen aus ihnen über die
Umkehrfunktion (scipy.special) und können zwischen SciPy-Versionen in der letzten Stelle abweichen. Kein numpy.random."""

import numpy as np
from scipy.special import betaincinv, ndtri

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15

# Ströme (höchstens 8): jede Art von Zufall hat einen eigenen Indexbereich
WELT = 0          # Raten der Stationen beim Start und bei jedem Sprung
SPRUNGZEIT = 1    # Zeitpunkte der Sprünge
MUENZE = 2        # Münzwurf je Runde (Belohnung: Münze < Rate der gewählten Station)
THOMPSON = 3      # Beta-Ziehungen je Station und Runde
DRIFT = 4         # Schritte der Irrfahrt
ERKUNDEN = 5      # ob in dieser Runde gleichverteilt erkundet wird
ERKUNDEN_ARM = 6  # welche Station dann
VERSUCH = 7       # Versuche mit einem einzelnen verdeckten bzw. sichtbaren Sprung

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
    zustand = (seed + (i + 1) * GAMMA) & MASK
    z = zustand
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def uniform(seed: int, idx) -> np.ndarray:
    """Gleichverteilt in (0, 1): 53 Bit plus halbe Schrittweite, die Ränder kommen nie vor."""
    return ((splitmix_u64(seed, idx) >> _S11).astype(np.float64) + 0.5) / float(1 << 53)


def schluessel(strom: int, lauf, arm):
    """Fester Teil des Index: Strom (0 bis 7), Lauf (unter 2^20), Arm (unter 256); die Nummer (unter 2^32) wird addiert."""
    return ((np.int64(strom) << 28) | (np.asarray(lauf, dtype=np.int64) << 8) | np.asarray(arm, dtype=np.int64)) << 32


def beta(a, b, u):
    """Beta(a, b) über die Umkehrfunktion der Verteilungsfunktion."""
    return betaincinv(a, b, u)


def normal(u):
    """Standardnormalverteilt über die Umkehrfunktion."""
    return ndtri(u)
