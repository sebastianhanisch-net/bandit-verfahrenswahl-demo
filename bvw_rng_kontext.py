"""Zufall: SplitMix64, zählerbasiert und vektorisiert.

Der i-te Ausgabewert zu einem Start-Seed ist eine reine Funktion von (Seed, i); der Index i kodiert (Strom, Lauf, Arm, Nummer). Dadurch bekommen alle Verfahren dieselben Kontexte und
dieselben Ergebniszahlen (gekoppelte Läufe), ein Lauf hängt nicht davon ab, wie viele Läufe zugleich gerechnet werden, und ein Lauf r ist bei jeder Zahl von Läufen derselbe.
Die Gleichverteilten sind auf jeder Plattform bitgleich; die Umkehrfunktionen (Normal, Beta) kommen aus SciPy und können in der letzten Binärstelle abweichen."""

import numpy as np

_G = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)

# Ströme (< 256): jeder Zweck hat seinen eigenen, damit sich nichts gegenseitig verschiebt
INSTANZ = 1
KONTEXT = 2
ERGEBNIS = 3
GLEICHSTAND = 4
THOMPSON = 5
LINTS = 6
ZENTREN = 7
RATEN = 8


def splitmix_u64(seed, idx):
    """i-ter Ausgabewert von SplitMix64 zum Start-Seed; idx ganzzahlig (Array)."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + (np.asarray(idx, dtype=np.uint64) + np.uint64(1)) * _G
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def index(stream: int, run, arm, number):
    """Index aus Strom (< 256), Lauf (< 65536), Arm (< 256) und Nummer (< 2^32); die Argumente werden gegeneinander ausgestrahlt."""
    run = np.asarray(run, dtype=np.uint64)
    arm = np.asarray(arm, dtype=np.uint64)
    number = np.asarray(number, dtype=np.uint64)
    return (np.uint64(stream) << np.uint64(56)) | (run << np.uint64(40)) | (arm << np.uint64(32)) | number


def uniform(seed, stream: int, run, arm, number):
    """Gleichverteilt in (0, 1), 53 Bit; Ränder 0 und 1 kommen nicht vor."""
    return ((splitmix_u64(seed, index(stream, run, arm, number)) >> _S11).astype(np.float64) + 0.5) / float(1 << 53)
