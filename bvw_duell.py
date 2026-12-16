"""Duelle: Kopie aus der Demo „Duell statt Zahl“ (dub_vehicle.py, dub_algorithms.py): Interleaved Filter 1 und 2 (Yue, Broder, Kleinberg, Joachims 2009),
Duell-UCB (eigener Entwurf, ohne Beleg) und Zufallspaare."""

import math

import numpy as np

import bvw_rng_duell as R


BT, CW_ZYKLUS, SSP, ZYKLUS5 = 0, 1, 2, 3
INSTANZEN = (BT, CW_ZYKLUS, SSP, ZYKLUS5)
NAMEN = ("Bradley-Terry: klare Rangfolge", "Gewinner und Viererzyklus (5 Stationen)", "Schere-Stein-Papier (3 Stationen)", "Zyklus ohne Gewinner (5 Stationen)")
BUCHSTABEN = "ABCDEFGHIJKLMNOP"


def bradley_terry(k, abstand):
    """Bradley-Terry-Stärken s_i = -abstand * i: Station 0 ist die stärkste, Sieg mit 1 / (1 + exp(-(s_i - s_j)))."""
    s = -abstand * np.arange(k)
    return 1.0 / (1.0 + np.exp(-(s[:, None] - s[None, :])))


def gewinner_mit_viererzyklus():
    """Station 0 schlägt jede andere mit 0,6; die übrigen vier bilden einen Kreis (1 schlägt 2, 2 schlägt 3, 3 schlägt 4, 4 schlägt 1) mit 0,7."""
    p = np.full((5, 5), 0.5)
    for j in range(1, 5):
        p[0, j], p[j, 0] = 0.6, 0.4
    for i, j in ((1, 2), (2, 3), (3, 4), (4, 1)):
        p[i, j], p[j, i] = 0.7, 0.3
    return p


def schere_stein_papier():
    p = np.full((3, 3), 0.5)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p[i, j], p[j, i] = 0.6, 0.4
    return p


def zyklus_fuenf():
    """Regulärer Kreis: jede Station schlägt die beiden nächsten mit 0,6 und verliert gegen die beiden vorigen."""
    p = np.full((5, 5), 0.5)
    for i in range(5):
        for d in (1, 2):
            j = (i + d) % 5
            p[i, j], p[j, i] = 0.6, 0.4
    return p


def matrix(instanz, k=6, abstand=0.5):
    if instanz == BT:
        return bradley_terry(int(k), float(abstand))
    if instanz == CW_ZYKLUS:
        return gewinner_mit_viererzyklus()
    if instanz == SSP:
        return schere_stein_papier()
    if instanz == ZYKLUS5:
        return zyklus_fuenf()
    raise ValueError(f"unbekannte Instanz: {instanz}")


def condorcet(p):
    """Index des Condorcet-Gewinners oder None."""
    k = len(p)
    for i in range(k):
        if all(p[i, j] > 0.5 for j in range(k) if j != i):
            return i
    return None


def name(i):
    return f"Station {BUCHSTABEN[i]}"


def annahmen_erfuellt(p, toleranz=1e-12):
    """Starke stochastische Transitivität und stochastische Dreiecksungleichung (Yue et al., Abschn. 3.1) für die Rangfolge, in der jede Station die späteren schlägt.

    Liefert (transitiv, dreieck). Gibt es keine solche Totalordnung, sind beide False."""
    k = len(p)
    rang = sorted(range(k), key=lambda i: -sum(p[i, j] > 0.5 for j in range(k)))
    if any(p[rang[a], rang[b]] <= 0.5 for a in range(k) for b in range(a + 1, k)):
        return False, False
    eps = p - 0.5
    transitiv = dreieck = True
    for a in range(k):
        for b in range(a + 1, k):
            for c in range(b + 1, k):
                i, j, m = rang[a], rang[b], rang[c]
                transitiv &= bool(eps[i, m] >= max(eps[i, j], eps[j, m]) - toleranz)
                dreieck &= bool(eps[i, m] <= eps[i, j] + eps[j, m] + toleranz)
    return transitiv, dreieck


IF1, IF2, DUELL_UCB, ZUFALL = 0, 1, 2, 3
VERFAHREN = (IF1, IF2, DUELL_UCB, ZUFALL)
NAMEN = ("Interleaved Filter 1", "Interleaved Filter 2", "Duell-UCB (eigener Entwurf)", "Zufallspaare")
ALPHA = 1.0                 # Breite der Konfidenzobergrenze des Duell-UCB (nicht abgestimmt)
TOLERANZ = 1e-9             # Gleichstand beim Herausforderer
_BLOCK = 4096


def pruefpunkte(t, n=81):
    """Ungefähr logarithmisch verteilte Zeitpunkte von 1 bis t, dazu 90 % von t und t."""
    punkte = {int(round(x)) for x in np.geomspace(1, t, n)}
    punkte |= {max(1, (9 * t) // 10), t}
    return np.array(sorted(p for p in punkte if 1 <= p <= t), dtype=np.int64)


class _Strom:
    """Gleichverteilte eines Laufs nach und nach (nur so viele, wie gebraucht werden)."""

    def __init__(self, seed, strom, lauf):
        self.seed, self.basis = seed, R.key(strom, lauf)
        self.werte, self.start = [], 0

    def __call__(self, t):
        i = t - self.start
        if i >= len(self.werte):
            self.start = t - t % _BLOCK
            self.werte = R.uniform(self.seed, self.basis + np.arange(self.start, self.start + _BLOCK)).tolist()
            i = t - self.start
        return self.werte[i]


def interleaved_filter(p, version, t_max, seed, lauf=0, punkte=None, mischen=True):
    """Ein Lauf des Interleaved Filters mit Horizont t_max (delta = 1/(t_max K^2), Breite c_n = sqrt(ln(1/delta) / n)).

    Die Entscheidungen „P > 1/2 und 1/2 nicht im Intervall“ werden als Ganzzahlvergleich geschrieben: mit d = 2 * Siege - n gilt sie genau dann, wenn
    d > 0 und d^2 > 4 * ln(1/delta) * n. Nach der Erkundung spielt der Kandidat gegen sich selbst (Algorithmus 1).

    Liefert ein dict: zaehler (Prüfpunkte x K, Plätze je Station), kandidat (Station am Ende), t_erkundung, fertig (nur noch ein Arm), paare (K x K), verlauf [(t, Kandidat)]."""
    k = len(p)
    punkte = pruefpunkte(t_max) if punkte is None else np.asarray(punkte, dtype=np.int64)
    ordnung = R.permutation(seed, lauf, k) if mischen else np.arange(k)
    pl = p[np.ix_(ordnung, ordnung)].tolist()
    l_ = 4.0 * math.log(t_max * k * k)
    u = _Strom(seed, R.SIEG, lauf)
    kand = int(float(R.uniform(seed, R.key(R.START, lauf))) * k)
    w = [j for j in range(k) if j != kand]
    siege, n = [0] * k, [0] * k
    zaehler = [0] * k
    paare = [[0] * k for _ in range(k)]
    cp = punkte.tolist()
    fest = []
    ci = 0
    t = 0
    verlauf = [(1, kand)]
    while w and t < t_max:
        for b in w:
            if t >= t_max:
                break
            siege[b] += u(t) < pl[kand][b]
            n[b] += 1
            zaehler[kand] += 1
            zaehler[b] += 1
            paare[kand][b] += 1
            t += 1
            if ci < len(cp) and cp[ci] == t:
                fest.append(zaehler.copy())
                ci += 1
        if t >= t_max:
            break
        # Zeilen 12 bis 14: empirisch unterlegene Arme mit Konfidenz entfernen
        w = [b for b in w if not (2 * siege[b] > n[b] and (2 * siege[b] - n[b]) ** 2 > l_ * n[b])]
        # Zeile 15: ein Arm schlägt den Kandidaten mit Konfidenz
        neu = next((b for b in w if 2 * siege[b] < n[b] and (2 * siege[b] - n[b]) ** 2 > l_ * n[b]), None)
        if neu is not None:
            if version == 2:                                         # Zeilen 16 bis 18 in Algorithmus 3: „Beschneiden“
                w = [b for b in w if not 2 * siege[b] > n[b]]
            kand = neu
            w = [b for b in w if b != neu]
            siege, n = [0] * k, [0] * k
            verlauf.append((t + 1, kand))
    fertig = not w
    ende = t
    for c in cp[ci:]:                                               # Ausnutzen: (Kandidat, Kandidat), zwei Plätze je Runde
        z = zaehler.copy()
        z[kand] += 2 * (c - ende)
        fest.append(z)
    paare[kand][kand] += t_max - ende
    z_orig = np.zeros((len(cp), k), dtype=np.int64)
    z_orig[:, ordnung] = np.array(fest, dtype=np.int64)
    paare_orig = np.zeros((k, k), dtype=np.int64)
    paare_orig[np.ix_(ordnung, ordnung)] = np.array(paare, dtype=np.int64)
    paare_orig = np.triu(paare_orig) + np.tril(paare_orig, -1).T          # ungeordnetes Paar: nur oberes Dreieck
    return {
        "punkte": punkte, "zaehler": z_orig, "kandidat": int(ordnung[kand]), "t_erkundung": ende, "fertig": fertig, "paare": paare_orig,
        "verlauf": [(tt, int(ordnung[a])) for tt, a in verlauf],
    }


def _duell_ucb_einzeln(p, t_max, seed, lauf, punkte, selbstduell, index, mischen, paare):
    """Dasselbe Verfahren für genau einen Lauf in reinem Python (bei einem Lauf ist das um ein Vielfaches schneller als numpy je Schritt).

    Gleiche Zufallszahlen, gleiche Gleitkommaoperationen, gleiche Gleichstandsregel wie der vektorisierte Kern; tests/test_oracle_duell.py prüft die Gleichheit der Zählungen."""
    k = len(p)
    ordnung = R.permutation(seed, lauf, k) if mischen else np.arange(k)
    pl = p[np.ix_(ordnung, ordnung)].tolist()
    o = ordnung.tolist()
    # quote_s[c][j] und wurzel_s[c][j] gehören zu U[j, c]; tau[i][j] zu U[i, j]
    quote_s = [[0.5 if i == j else 1.0 for j in range(k)] for i in range(k)]
    wurzel_s = [[0.0] * k for _ in range(k)]
    tau = [[-math.inf] * k for _ in range(k)]
    schwelle = [-math.inf] * k
    siege = [[0.0] * k for _ in range(k)]
    anzahl = [[0] * k for _ in range(k)]
    zaehler = [0] * k
    pm = [[0] * k for _ in range(k)]
    fest = np.zeros((len(punkte), k), dtype=np.int64)
    marken = punkte.tolist()
    bk, bh, bs = R.key(R.KANDIDAT, lauf), R.key(R.HERAUSFORDERER, lauf), R.key(R.SIEG, lauf)
    ci = 0
    for t0 in range(0, t_max, 1000):
        schritte = np.arange(t0, min(t0 + 1000, t_max))
        uk, uh, us = (R.uniform(seed, b + schritte).tolist() for b in (bk, bh, bs))
        for s in range(len(uk)):
            t = t0 + s + 1
            a_ln = ALPHA * math.log(t)
            wl = math.sqrt(a_ln)
            kand = [i for i, x in enumerate(schwelle) if x <= a_ln]
            if index:
                c = kand[0] if kand else 0
            else:
                c = kand[int(uk[s] * len(kand))] if kand else int(uk[s] * k)
            u = [x if (x := w * wl + q) < 1.0 else 1.0 for q, w in zip(quote_s[c], wurzel_s[c])]
            u[c] = -math.inf
            grenze = max(u) - TOLERANZ
            gleich = [j for j, x in enumerate(u) if x >= grenze]
            d = gleich[0] if index else gleich[int(uh[s] * len(gleich))]
            if selbstduell and u[d] < 0.5:
                d = c
            zaehler[c] += 1
            zaehler[d] += 1
            if paare:
                i, j = o[c], o[d]
                pm[min(i, j)][max(i, j)] += 1
            if c != d:
                sieg = 1.0 if us[s] < pl[c][d] else 0.0
                m = anzahl[c][d] + 1
                anzahl[c][d] = anzahl[d][c] = m
                siege[c][d] += sieg
                siege[d][c] = m - siege[c][d]
                q = siege[c][d] / m
                q_u = 1.0 - q
                wz = 1.0 / math.sqrt(m)
                quote_s[d][c], quote_s[c][d] = q, q_u
                wurzel_s[d][c] = wurzel_s[c][d] = wz
                tau[c][d] = m * ((0.5 - q) * (0.5 - q)) if q < 0.5 else -math.inf
                tau[d][c] = m * ((0.5 - q_u) * (0.5 - q_u)) if q_u < 0.5 else -math.inf
                schwelle[c] = max(tau[c])
                schwelle[d] = max(tau[d])
            if ci < len(marken) and marken[ci] == t:
                fest[ci] = zaehler
                ci += 1
    orig = np.zeros((1, len(marken), k), dtype=np.int64)
    orig[0][:, ordnung] = fest
    return {"punkte": punkte, "zaehler": orig, "paare": np.array([pm], dtype=np.int64) if paare else None}


def duell_ucb(p, t_max, seed, laeufe=(0,), punkte=None, selbstduell=True, gleichstand="zufall", mischen=True, paare=False):
    """Duell-UCB für mehrere Läufe parallel (eigener Entwurf in der Art von RUCB, ohne Beleg).

    Obergrenze U[i, j] = min(1, Siegquote + sqrt(alpha * ln t / n_ij)), ohne Duelle 1; Diagonale 1/2. Kandidaten sind die Arme, deren Obergrenze gegen jeden mindestens 1/2 ist
    (gibt es keinen, alle); der Kandidat c wird gleichverteilt daraus gezogen. Herausforderer d ist das größte U[j, c] mit j != c (Gleichstand zufällig). Liegt selbst
    U[d, c] unter 1/2, spielt c gegen sich selbst (selbstduell=False schaltet das ab). gleichstand="index" wählt überall den kleinsten Index (nur für den Vergleich in der README).

    Liefert: zaehler (Läufe x Prüfpunkte x K) und, mit paare=True, paare (Läufe x K x K, oberes Dreieck)."""
    k = len(p)
    laeufe = np.asarray(laeufe, dtype=np.int64)
    r = len(laeufe)
    punkte = pruefpunkte(t_max) if punkte is None else np.asarray(punkte, dtype=np.int64)
    if r == 1:
        return _duell_ucb_einzeln(p, t_max, seed, int(laeufe[0]), punkte, selbstduell, gleichstand == "index", mischen, paare)
    ordnung = np.array([R.permutation(seed, int(x), k) if mischen else np.arange(k) for x in laeufe])
    pl = p[ordnung[:, :, None], ordnung[:, None, :]]                  # (r, k, k) in der Reihenfolge des Laufs
    zeilen = np.arange(r)
    zk = zeilen * k
    # Alle Felder sind nach Spalte bzw. Zeile als (r * k, k) abgelegt, damit je Schritt nur ganze Zeilen herausgegriffen werden (np.take) statt drei Indizes.
    # quote_s[r * k + c, j] und wurzel_s[r * k + c, j] gehören zu U[j, c]; tau[r * k + i, j] gehört zu U[i, j].
    quote_s = np.ones((r * k, k))                                     # n = 0: Quote 1, Kehrwert 0 -> U = 1
    wurzel_s = np.zeros((r * k, k))                                   # 1 / sqrt(n)
    tau = np.full((r * k, k), -np.inf)                                # Arm i ist Kandidat gegen j, wenn alpha ln t >= tau[i, j]
    schwelle = np.full(r * k, -np.inf)                                # größtes tau[i, :]
    schwelle_2d = schwelle.reshape(r, k)
    siege = np.zeros(r * k * k)
    anzahl = np.zeros(r * k * k)
    for x in range(k):
        quote_s[x::k, x] = 0.5
    zaehler = np.zeros(r * k, dtype=np.int64)
    zaehler_2d = zaehler.reshape(r, k)
    fest = np.zeros((r, len(punkte), k), dtype=np.int64)
    pm = np.zeros((r, k, k), dtype=np.int64) if paare else None
    pl_flach = pl.reshape(r * k, k).ravel()
    bk = R.key(R.KANDIDAT, laeufe)[:, None]
    bh = R.key(R.HERAUSFORDERER, laeufe)[:, None]
    bs = R.key(R.SIEG, laeufe)[:, None]
    ci = 0
    block = 1000
    index = gleichstand == "index"
    for t0 in range(0, t_max, block):
        schritte = np.arange(t0, min(t0 + block, t_max))
        uk, uh, us = R.uniform(seed, bk + schritte).T, R.uniform(seed, bh + schritte).T, R.uniform(seed, bs + schritte).T
        for s in range(len(schritte)):
            t = t0 + s + 1
            a_ln = ALPHA * math.log(t)
            kand = schwelle_2d <= a_ln
            if index:
                c = kand.argmax(axis=1)
            else:
                summe = kand.cumsum(axis=1, dtype=np.float64)
                c = (summe > (uk[s] * summe[:, -1])[:, None]).argmax(axis=1)
            leer = ~kand[zeilen, c]                                   # kein Kandidat: alle Arme zählen
            if leer.any():
                c[leer] = 0 if index else (uk[s][leer] * k).astype(np.int64)
            zc = zk + c
            spalte = wurzel_s.take(zc, axis=0)
            spalte *= math.sqrt(a_ln)
            spalte += quote_s.take(zc, axis=0)
            np.minimum(spalte, 1.0, out=spalte)                       # U[j, c]
            spalte.put(zk + c, -np.inf)
            gleich = spalte >= (spalte.max(axis=1) - TOLERANZ)[:, None]
            if index:
                d = gleich.argmax(axis=1)
            else:
                summe = gleich.cumsum(axis=1, dtype=np.float64)
                d = (summe > (uh[s] * summe[:, -1])[:, None]).argmax(axis=1)
            zd = zk + d
            if selbstduell:
                selbst = spalte.take(zd) < 0.5
                if selbst.any():
                    d = np.where(selbst, c, d)
                    zd = zk + d
            sieg = us[s] < pl_flach.take(zc * k + d)
            zaehler[zc] += 1
            zaehler[zd] += 1
            if paare:
                oc, od = ordnung[zeilen, c], ordnung[zeilen, d]
                pm[zeilen, np.minimum(oc, od), np.maximum(oc, od)] += 1
            echt = np.nonzero(c != d)[0]
            if len(echt):
                zi, zj, i, j, w = zc.take(echt), zd.take(echt), c.take(echt), d.take(echt), sieg.take(echt)
                ij, ji = zi * k + j, zj * k + i
                m = anzahl.take(ij) + 1.0
                anzahl[ij] = m
                anzahl[ji] = m
                s_ij = siege.take(ij) + w
                siege[ij] = s_ij
                siege[ji] = m - s_ij
                q = s_ij / m
                wz = 1.0 / np.sqrt(m)
                q_u = 1.0 - q
                # U[i, j] steht in Spalte j an Position i, U[j, i] in Spalte i an Position j
                quote_s.put(zj * k + i, q)
                quote_s.put(zi * k + j, q_u)
                wurzel_s.put(zj * k + i, wz)
                wurzel_s.put(zi * k + j, wz)
                tau.put(ij, np.where(q < 0.5, m * (0.5 - q) ** 2, -np.inf))
                tau.put(ji, np.where(q_u < 0.5, m * (0.5 - q_u) ** 2, -np.inf))
                schwelle[zi] = tau.take(zi, axis=0).max(axis=1)
                schwelle[zj] = tau.take(zj, axis=0).max(axis=1)
            if ci < len(punkte) and punkte[ci] == t:
                fest[:, ci] = zaehler_2d
                ci += 1
    orig = np.zeros_like(fest)
    for x in range(r):
        orig[x][:, ordnung[x]] = fest[x]
    return {"punkte": punkte, "zaehler": orig, "paare": pm}


def zufallspaare(p, t_max, seed, lauf=0, punkte=None):
    """Zwei unabhängig gleichverteilt gezogene Stationen je Runde (der Vergleichsmaßstab, der nichts lernt)."""
    k = len(p)
    punkte = pruefpunkte(t_max) if punkte is None else np.asarray(punkte, dtype=np.int64)
    schritte = np.arange(t_max)
    a = (R.uniform(seed, R.key(R.PAAR_A, lauf) + schritte) * k).astype(np.int64)
    b = (R.uniform(seed, R.key(R.PAAR_B, lauf) + schritte) * k).astype(np.int64)
    zaehler = np.zeros((len(punkte), k), dtype=np.int64)
    stand = np.zeros(k, dtype=np.int64)
    vorher = 0
    for i, c in enumerate(punkte.tolist()):
        stand += np.bincount(a[vorher:c], minlength=k) + np.bincount(b[vorher:c], minlength=k)
        zaehler[i] = stand
        vorher = c
    paare = np.zeros((k, k), dtype=np.int64)
    np.add.at(paare, (np.minimum(a, b), np.maximum(a, b)), 1)
    return {"punkte": punkte, "zaehler": zaehler, "paare": paare}
