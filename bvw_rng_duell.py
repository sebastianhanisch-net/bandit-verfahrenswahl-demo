"""Zufallsquelle SplitMix64, zählerbasiert und vektorisiert: der i-te Wert ist eine Funktion von (Seed, Strom, Lauf, Arm, Nummer).

Gleichverteilte entstehen nur aus Ganzzahlen, sie sind also auf jeder Plattform gleich. Verteilungen über Umkehrfunktionen (Beta, Normal) braucht diese Demo nicht,
ein Duell ist ein Vergleich „Gleichverteilte kleiner als Siegwahrscheinlichkeit“."""

import numpy as np

_G = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)

# Ströme: jede Art von Zufall hat ihren eigenen, damit Verfahren mit gemeinsamen Zufallszahlen verglichen werden
SIEG, KANDIDAT, HERAUSFORDERER, START, PAAR_A, ORDNUNG, PAAR_B = 0, 1, 2, 3, 4, 5, 6


def splitmix_u64(seed, idx):
    """i-ter Ausgabewert von SplitMix64 mit Start-Seed; idx ist ein ganzzahliges Array."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + (np.asarray(idx).astype(np.uint64) + np.uint64(1)) * _G
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def uniform(seed, idx):
    """Gleichverteilte in (0, 1) zu den Indizes."""
    return ((splitmix_u64(seed, idx) >> _S11).astype(np.float64) + 0.5) / float(1 << 53)


def key(strom, lauf, arm=0):
    """Fester Teil des Index: Strom (bis 7), Lauf (bis 2^20), Arm (bis 255); die Nummer (unter 2^32) wird addiert."""
    return ((np.int64(strom) << 28) | (np.asarray(lauf, dtype=np.int64) << 8) | np.asarray(arm, dtype=np.int64)) << 32


def permutation(seed, lauf, k):
    """Zufällige Reihenfolge der Arme 0 bis k-1 für einen Lauf."""
    return np.argsort(uniform(seed, key(ORDNUNG, lauf) + np.arange(k)), kind="stable")
