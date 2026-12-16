"""Kontext: Kopie aus der Demo „Wenn das Modell nicht passt“ (kmf_context.py, kmf_bandit.py, kmf_linear.py, kmf_algorithms.py).

Die Welt: fünf Stationen, deren Erfolgswahrscheinlichkeit periodisch mit der Uhrzeit schwankt. LinUCB ist Algorithmus 1 „disjunkt“ aus Li, Chu, Langford, Schapire (2010)."""

from dataclasses import dataclass

import numpy as np
from scipy.special import betaincinv

import bvw_rng_kontext as R

FAELLE = {'rang': 5, 'vorsprung': 5, 'tagnacht': 2, 'naht': 2}
VORSPRUNG = 0.1
GLEICH_TOL = 1e-12
ALPHA = 1.0
LAMBDA = 1.0
BLOCK = 500


@dataclass(frozen=True)
class Welt:
    fall: str         # "rang", "vorsprung", "tagnacht" oder "naht"
    m: int            # Spitzen pro Tag
    s: float          # Stärke der Tageszeit-Abhängigkeit

    @property
    def K(self) -> int:
        return FAELLE[self.fall]

    @property
    def name(self) -> str:
        return f"{self.fall}_m{self.m}_s{self.s:g}"


@dataclass(frozen=True)
class Instanzen:
    welt: Welt
    seed: int
    phase: np.ndarray     # (Läufe, K)
    mu: np.ndarray        # (Läufe, K)

    @property
    def laeufe(self) -> int:
        return self.phase.shape[0]

    def probs(self, phi: np.ndarray) -> np.ndarray:
        """phi (Läufe,) -> Erfolgswahrscheinlichkeiten (Läufe, K)."""
        return self.mu + self.welt.s * np.cos(self.welt.m * (phi[:, None] - self.phase))

    def probs_punkte(self, lauf: int, phi: np.ndarray) -> np.ndarray:
        """Viele Uhrzeiten für EINEN Lauf: phi (N,) -> (N, K)."""
        return self.mu[lauf][None, :] + self.welt.s * np.cos(self.welt.m * (phi[:, None] - self.phase[lauf][None, :]))


def baue_instanzen(welt: Welt, laeufe: int, seed: int) -> Instanzen:
    K = welt.K
    if welt.fall in ("tagnacht", "naht"):
        verschiebung = 0.0 if welt.fall == "tagnacht" else np.pi / 2.0
        phase = np.tile(np.array([np.pi + verschiebung, verschiebung]), (laeufe, 1))
    else:
        phase = 2.0 * np.pi * R.uniform(seed, R.INSTANZ, np.arange(laeufe)[:, None], np.arange(K)[None, :], 0)
    mu = np.full((laeufe, K), 0.5)
    if welt.fall == "vorsprung":
        mu[:, 0] = 0.5 + VORSPRUNG
    return Instanzen(welt, int(seed), phase, mu)


def merkmale(art: str, phi: np.ndarray, m: int) -> np.ndarray:
    """Merkmalsvektor des linearen Modells zur Uhrzeit phi (beliebige Form) -> (..., D). "roh": (1, 2h-1) mit h = phi/2pi; "k1": (1, cos, sin);
    "k12": (1, cos, sin, cos 2, sin 2); "pass": (1, cos m phi, sin m phi)."""
    eins = np.ones_like(phi)
    if art == "roh":
        return np.stack([eins, 2.0 * phi / (2.0 * np.pi) - 1.0], axis=-1)
    if art == "k1":
        return np.stack([eins, np.cos(phi), np.sin(phi)], axis=-1)
    if art == "k12":
        return np.stack([eins, np.cos(phi), np.sin(phi), np.cos(2 * phi), np.sin(2 * phi)], axis=-1)
    if art == "pass":
        return np.stack([eins, np.cos(m * phi), np.sin(m * phi)], axis=-1)
    raise ValueError(art)


def dimension(art: str) -> int:
    return int(merkmale(art, np.zeros(1), 1).shape[-1])


def kontexte(seed: int, laeufe: int, t: np.ndarray) -> np.ndarray:
    """Uhrzeiten (als Winkel) der Runden t für alle Läufe: (len(t), Läufe), gleichverteilt."""
    run = np.arange(laeufe)[None, :]
    t = np.asarray(t, dtype=np.uint64)[:, None]
    return 2.0 * np.pi * R.uniform(seed, R.KONTEXT, run, 0, t * np.uint64(16))


def ergebnis_zahlen(seed: int, laeufe: int, t: np.ndarray) -> np.ndarray:
    """Eine Zufallszahl je Runde und Lauf: die Station liefert Erfolg, wenn die Zahl kleiner als p ist (für alle Verfahren dieselbe Zahl)."""
    return R.uniform(seed, R.ERGEBNIS, np.arange(laeufe)[None, :], 0, np.asarray(t, dtype=np.uint64)[:, None])


def gruppen(phi: np.ndarray, G: int) -> np.ndarray:
    """Zerlegung: G gleich breite Abschnitte ab 0 Uhr."""
    return np.minimum((phi / (2.0 * np.pi) * G).astype(np.int64), G - 1)


def argmax_zufall(werte: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Index des größten Werts je Zeile; Werte innerhalb von GLEICH_TOL unter dem Maximum gelten als gleich und unter ihnen wird zufällig gewählt
    (die Station mit der größten Zahl aus dem Gleichstands-Strom). Nie „kleinster Index“: im Fall "vorsprung" trägt Station A den Vorsprung."""
    hoch = werte.max(axis=1, keepdims=True)
    schluessel = np.where(werte >= hoch - GLEICH_TOL, u, -1.0)
    return schluessel.argmax(axis=1)


class Verfahren:
    """Gemeinsame Gleichstandsregel: je Runde und Station eine Zahl aus dem Gleichstands-Strom."""

    def __init__(self, seed: int, laeufe: int, K: int):
        self.seed = seed
        self.laeufe = laeufe
        self.K = K
        self.zeilen = np.arange(laeufe)

    def zahlen(self, stream: int, t: np.ndarray) -> np.ndarray:
        """(len(t), Läufe, K) Gleichverteilte."""
        t = np.asarray(t, dtype=np.uint64)[:, None, None]
        return R.uniform(self.seed, stream, self.zeilen[None, :, None], np.arange(self.K)[None, None, :], t)

    def bereite_vor(self, t: np.ndarray) -> None:
        self._gleich = self.zahlen(R.GLEICHSTAND, t)


class UCB1(Verfahren):
    """Mittelwert + sqrt(2 ln t / n); eine nie gezogene Station gilt als unendlich gut. Ignoriert die Tageszeit."""

    def __init__(self, seed: int, laeufe: int, K: int):
        super().__init__(seed, laeufe, K)
        self.summe = np.zeros((laeufe, K))
        self.anzahl = np.zeros((laeufe, K))

    def waehle(self, i: int, t: int, ctx) -> np.ndarray:
        n = self.anzahl
        mittel = self.summe / np.maximum(n, 1.0)
        bonus = np.where(n > 0, np.sqrt(2.0 * np.log(max(t, 1)) / np.maximum(n, 1.0)), np.inf)
        return argmax_zufall(mittel + bonus, self._gleich[i])

    def lerne(self, a: np.ndarray, r: np.ndarray) -> None:
        self.summe[self.zeilen, a] += r
        self.anzahl[self.zeilen, a] += 1.0


class Thompson(Verfahren):
    """Eine Ziehung aus Beta(Erfolge + 1, Misserfolge + 1) je Station. `G > 1`: je Gruppe des Tages ein eigener Satz von Zählern (Zerlegung).
    `G = 1` ignoriert die Tageszeit."""

    def __init__(self, seed: int, laeufe: int, K: int, G: int = 1):
        super().__init__(seed, laeufe, K)
        self.G = G
        self.erfolg = np.zeros((laeufe, G, K))
        self.anzahl = np.zeros((laeufe, G, K))
        self._g = np.zeros(laeufe, dtype=np.int64)

    def bereite_vor(self, t: np.ndarray) -> None:
        super().bereite_vor(t)
        self._u = self.zahlen(R.THOMPSON, t)

    def waehle(self, i: int, t: int, ctx) -> np.ndarray:
        self._g = np.zeros(self.laeufe, dtype=np.int64) if self.G == 1 else ctx.gruppe(self.G)
        s = self.erfolg[self.zeilen, self._g]
        n = self.anzahl[self.zeilen, self._g]
        ziehung = betaincinv(1.0 + s, 1.0 + n - s, self._u[i])
        return argmax_zufall(ziehung, self._gleich[i])

    def lerne(self, a: np.ndarray, r: np.ndarray) -> None:
        self.erfolg[self.zeilen, self._g, a] += r
        self.anzahl[self.zeilen, self._g, a] += 1.0


def ridge(phis: np.ndarray, rewards: np.ndarray, lam: float = LAMBDA):
    """Ridge-Schätzer aus allen Beobachtungen einer Station: (A^{-1}, theta). Für Handbeispiele und Gegenproben."""
    D = phis.shape[1]
    A = lam * np.eye(D) + phis.T @ phis
    Ainv = np.linalg.inv(A)
    return Ainv, Ainv @ (phis.T @ rewards)


def sherman_morrison(Ainv: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """(A + phi phi^T)^{-1} aus A^{-1}; Ainv (n, D, D), phi (n, D)."""
    Ap = np.einsum("sde,se->sd", Ainv, phi)
    den = 1.0 + np.einsum("sd,sd->s", Ap, phi)
    return Ainv - Ap[:, :, None] * Ap[:, None, :] / den[:, None, None]


class _Linear(Verfahren):
    def __init__(self, seed: int, laeufe: int, K: int, D: int, art: str, lam: float = LAMBDA):
        super().__init__(seed, laeufe, K)
        self.D = D
        self.art = art
        self.Ainv = np.broadcast_to(np.eye(D) / lam, (laeufe, K, D, D)).copy()
        self.b = np.zeros((laeufe, K, D))
        self.theta = np.zeros((laeufe, K, D))
        self._phi = np.zeros((laeufe, D))

    def lerne(self, a: np.ndarray, r: np.ndarray) -> None:
        z = self.zeilen
        neu = sherman_morrison(self.Ainv[z, a], self._phi)
        self.Ainv[z, a] = neu
        self.b[z, a] += r[:, None] * self._phi
        self.theta[z, a] = np.einsum("sde,se->sd", neu, self.b[z, a])


class LinUCB(_Linear):
    def __init__(self, seed: int, laeufe: int, K: int, D: int, art: str, alpha: float = ALPHA, lam: float = LAMBDA):
        super().__init__(seed, laeufe, K, D, art, lam)
        self.alpha = alpha

    def indizes(self, phi: np.ndarray) -> np.ndarray:
        """phi (Läufe, D) -> (Läufe, K)."""
        schaetzung = np.einsum("skd,sd->sk", self.theta, phi)
        weite2 = np.einsum("skd,sd->sk", np.einsum("skde,se->skd", self.Ainv, phi), phi)
        return schaetzung + self.alpha * np.sqrt(np.maximum(weite2, 0.0))

    def waehle(self, i: int, t: int, ctx) -> np.ndarray:
        self._phi = ctx.merkmal(self.art)
        return argmax_zufall(self.indizes(self._phi), self._gleich[i])


def baue_verfahren(methode: str, seed: int, laeufe: int, welt: Welt) -> Verfahren:
    """"ucb1", "thompson" (ohne Tageszeit), "z<G>" (Thompson je Gruppe), "lin_<art>" (LinUCB, art in roh, k1, k12, pass)."""
    K = welt.K
    if methode == "ucb1":
        return UCB1(seed, laeufe, K)
    if methode == "thompson":
        return Thompson(seed, laeufe, K)
    if methode.startswith("z"):
        return Thompson(seed, laeufe, K, int(methode[1:]))
    merkmal = methode.split("_")[1]
    return LinUCB(seed, laeufe, K, dimension(merkmal), merkmal, ALPHA)


class _Kontext:
    """Was ein Verfahren in Runde i eines Blocks sehen darf: Uhrzeit (als Merkmale oder Gruppe), nicht die Wahrscheinlichkeiten."""

    __slots__ = ("m", "phi")

    def __init__(self, m: int):
        self.m = m
        self.phi = None

    def merkmal(self, art: str) -> np.ndarray:
        return merkmale(art, self.phi, self.m)

    def gruppe(self, G: int) -> np.ndarray:
        return gruppen(self.phi, G)


@dataclass(frozen=True)
class Lauf:
    methode: str
    marken: np.ndarray          # Runden, zu denen der Regret gemerkt wurde
    regret: np.ndarray          # (len(marken), Läufe), kumuliert
    wahlen: np.ndarray | None   # (T, Läufe) gewählte Station, nur auf Wunsch


def schritt_fuer(T: int) -> int:
    """Abstand der gemerkten Werte: T/2 und 3T/4 sind immer dabei (T durch 4 teilbar)."""
    return max(25, T // 200)


def simuliere(inst: Instanzen, methode: str, T: int, seed: int | None = None, marken=None, mit_wahlen: bool = False, block: int = BLOCK) -> Lauf:
    """T Runden eines Verfahrens auf allen Läufen der Instanzen. Zufall aus `seed` (Vorgabe: Seed der Instanzen). `marken`: Runden, zu denen der Regret gemerkt wird."""
    seed = inst.seed if seed is None else int(seed)
    welt, S = inst.welt, inst.laeufe
    if marken is None:
        schritt = schritt_fuer(T)
        marken = sorted(set(range(schritt, T + 1, schritt)) | {T})
    merken = set(int(x) for x in marken)
    verfahren = baue_verfahren(methode, seed, S, welt)
    ctx = _Kontext(welt.m)
    zeilen = np.arange(S)
    kumuliert = np.zeros(S)
    gemerkt, kurve = [], []
    wahlen = np.empty((T, S), dtype=np.int8) if mit_wahlen else None
    for start in range(0, T, block):
        runden = np.arange(start, min(start + block, T))
        phis = kontexte(seed, S, runden)
        u = ergebnis_zahlen(seed, S, runden)
        verfahren.bereite_vor(runden)
        for i, t in enumerate(range(runden[0], runden[-1] + 1)):
            ctx.phi = phis[i]
            a = verfahren.waehle(i, t, ctx)
            p = inst.probs(phis[i])
            pa = p[zeilen, a]
            verfahren.lerne(a, (u[i] < pa).astype(np.float64))
            kumuliert += p.max(axis=1) - pa
            if mit_wahlen:
                wahlen[t] = a
            if (t + 1) in merken:
                gemerkt.append(t + 1)
                kurve.append(kumuliert.copy())
    return Lauf(methode, np.array(gemerkt), np.array(kurve), wahlen)
