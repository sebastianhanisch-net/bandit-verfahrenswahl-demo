"""Nur den Besten finden: nach T Zügen eine Station nennen. Gleichverteilt, Sequential Halving, Successive Rejects, UCB1 und Thompson.

Sequential Halving: Karnin, Koren, Somekh (2013); ⌈log₂ K⌉ Runden, je Runde gleich viele Züge für jede verbliebene Station, die bessere Hälfte bleibt. Zwei Fassungen:
„sh“ wertet jede Runde nur mit den Zügen dieser Runde (frühere werden verworfen), „sh_alle“ mit allen bisherigen Zügen der Station. Die Züge sind in beiden gleich verteilt.
Successive Rejects: Audibert, Bubeck, Munos (2010), Abb. 3. UCB1 wie in der Demo „Bandit“, Thompson mit Beta(1, 1).

Maße: Fehlerwahrscheinlichkeit e = Anteil der Läufe, in denen nicht die beste Station genannt wird; einfacher Regret r = Abstand der genannten Station zur besten.
Empfehlung bei UCB1 und Thompson: „Mittel“ (größte Erfolgsquote), „meist“ (meistgezogen) oder „Verteilung“ (Station nach den Anteilen der Züge gewürfelt, exakt gerechnet).

Die j-te Ziehung an einer Station liefert in jedem Verfahren dasselbe Ergebnis (gemeinsame Zufallszahlen). Gleichstand beim Nennen: kleinste Stationsnummer (die beste
Station liegt je Lauf an zufälliger Stelle). `lauf_ab` verschiebt die Laufnummern, damit man eine Zelle in Teilen rechnen kann, ohne die Zahlen zu ändern."""

import math

import numpy as np

import bvw_rng as R
from bvw_stationaer import welt_stationaer

BLOCK = 256
Z_INSTANZEN = 30
Z_SEED_BASIS = 700


def welt_ga(K: int, D: float, laeufe: int, seed: int, lauf_ab: int = 0) -> np.ndarray:
    """Familie „GA“: eine Station mit 0,5, alle anderen mit 0,5 - D; die Lage der besten je Lauf zufällig."""
    basis = np.array([0.5] + [0.5 - D] * (K - 1))
    return _mischen(basis, laeufe, seed, lauf_ab)


def welt_e(K: int, D: float, laeufe: int, seed: int, lauf_ab: int = 0) -> np.ndarray:
    """Familie „E“: 0,6 und 0,6 - D, die übrigen 0,3 (ein naher Konkurrent); Lage je Lauf zufällig."""
    basis = np.array([0.6, 0.6 - D] + [0.3] * (K - 2))
    return _mischen(basis, laeufe, seed, lauf_ab)


def _mischen(basis: np.ndarray, laeufe: int, seed: int, lauf_ab: int) -> np.ndarray:
    lauf = np.arange(lauf_ab, lauf_ab + laeufe)
    u = R.uniform(seed, R.WELT, lauf[:, None], np.arange(len(basis))[None, :], 2)
    return basis[np.argsort(u, axis=1, kind="stable")]


def welt_z(K: int, gap: float, laeufe: int, lauf_ab: int = 0) -> np.ndarray:
    """Familie „Z“: 30 Instanzen des Ladestationen-Vehikels, jede für ein Dreißigstel der Läufe (`laeufe` und `lauf_ab` Vielfache davon)."""
    je = 100
    erste, letzte = lauf_ab // je, (lauf_ab + laeufe + je - 1) // je
    theta = np.concatenate([np.tile(welt_stationaer(K, gap, 1, Z_SEED_BASIS + i), (je, 1)) for i in range(erste, letzte)], axis=0)
    return theta[lauf_ab - erste * je: lauf_ab - erste * je + laeufe]


def summen(theta: np.ndarray, seed: int, ns, lauf_ab: int = 0) -> dict:
    """Für jede Zugzahl n in `ns`: (Läufe, K) Erfolge unter den ersten n Ziehungen jeder Station."""
    laeufe, K = theta.shape
    basis = R.index(R.ERGEBNIS, np.arange(lauf_ab, lauf_ab + laeufe)[:, None], np.arange(K)[None, :])
    stand = np.zeros((laeufe, K), dtype=np.int64)
    aus = {}
    vorher = 0
    for n in sorted(set(int(x) for x in ns)):
        for a in range(vorher, n, BLOCK):
            nummern = np.arange(a, min(a + BLOCK, n), dtype=np.uint64)
            stand = stand + (R.uniform_bei(seed, basis[:, :, None] + nummern) < theta[:, :, None]).sum(axis=2)
        aus[n] = stand
        vorher = n
    return aus


def gleichverteilt(theta: np.ndarray, T: int, seed: int, lauf_ab: int = 0) -> np.ndarray:
    """T // K Züge je Station, dann die mit den meisten Erfolgen."""
    m = T // theta.shape[1]
    return summen(theta, seed, [m], lauf_ab)[m].argmax(axis=1)


def halving_plan(K: int, T: int) -> list:
    """Je Runde (Größe der Menge, Züge je Station in dieser Runde)."""
    L = math.ceil(math.log2(K))
    plan, groesse = [], K
    for _ in range(L):
        plan.append((groesse, T // (groesse * L)))
        groesse = math.ceil(groesse / 2)
    return plan


def _halbieren(theta: np.ndarray, T: int, seed: int, lauf_ab: int, alle: bool):
    """Genannte Station und kumulierter Pseudo-Regret je Lauf."""
    laeufe, K = theta.shape
    plan = halving_plan(K, T)
    grenzen = np.cumsum([0] + [z for _, z in plan])
    s = summen(theta, seed, grenzen, lauf_ab)
    lebt = np.ones((laeufe, K), dtype=bool)
    zeilen = np.arange(laeufe)[:, None]
    luecke = theta.max(axis=1, keepdims=True) - theta
    summe = np.zeros(laeufe)
    for r, (groesse, zuege) in enumerate(plan):
        summe += zuege * (luecke * lebt).sum(axis=1)
        von, bis = (0, int(grenzen[r + 1])) if alle else (int(grenzen[r]), int(grenzen[r + 1]))
        quote = (s[bis] - s[von]) / max(bis - von, 1)
        rang = np.argsort(np.where(lebt, -quote, np.inf), axis=1, kind="stable")[:, : math.ceil(groesse / 2)]
        lebt = np.zeros((laeufe, K), dtype=bool)
        lebt[zeilen, rang] = True
    return lebt.argmax(axis=1), summe


def halving(theta: np.ndarray, T: int, seed: int, lauf_ab: int = 0) -> np.ndarray:
    """Sequential Halving ohne frühere Runden."""
    return _halbieren(theta, T, seed, lauf_ab, alle=False)[0]


def halving_alle(theta: np.ndarray, T: int, seed: int, lauf_ab: int = 0) -> np.ndarray:
    """Sequential Halving, das beim Ausscheiden alle bisherigen Züge wertet."""
    return _halbieren(theta, T, seed, lauf_ab, alle=True)[0]


def rejects_plan(K: int, T: int) -> list:
    """Kumulierte Zugzahlen n_k der K - 1 Phasen von Successive Rejects."""
    lbar = 0.5 + sum(1.0 / i for i in range(2, K + 1))
    return [math.ceil((T - K) / (lbar * (K + 1 - k))) for k in range(1, K)]


def rejects(theta: np.ndarray, T: int, seed: int, lauf_ab: int = 0) -> np.ndarray:
    laeufe, K = theta.shape
    nk = rejects_plan(K, T)
    s = summen(theta, seed, nk, lauf_ab)
    lebt = np.ones((laeufe, K), dtype=bool)
    zeilen = np.arange(laeufe)
    for n in nk:
        quote = np.where(lebt, s[n] / n, np.inf)
        raus = K - 1 - np.argmin(quote[:, ::-1], axis=1)          # Gleichstand: die größte Nummer fliegt raus
        lebt[zeilen, raus] = False
    return lebt.argmax(axis=1)


def sequentiell(verfahren: str, theta: np.ndarray, pruefpunkte, seed: int, lauf_ab: int = 0) -> dict:
    """UCB1 oder Thompson bis zum größten Prüfpunkt; an jedem Prüfpunkt T: (Zugzahlen, Erfolge)."""
    if verfahren not in ("ucb1", "thompson"):
        raise ValueError(verfahren)
    laeufe, K = theta.shape
    zeilen = np.arange(laeufe)
    lauf = np.arange(lauf_ab, lauf_ab + laeufe)
    basis_erg = R.index(R.ERGEBNIS, lauf[:, None], np.arange(K)[None, :])
    basis_th = R.index(R.THOMPSON, lauf[:, None], np.arange(K)[None, :])
    zuege = np.zeros((laeufe, K), dtype=np.int64)
    erfolge = np.zeros((laeufe, K))
    punkte = sorted(set(int(p) for p in pruefpunkte))
    aus = {}
    for t in range(punkte[-1]):
        if verfahren == "ucb1":
            n = np.maximum(zuege, 1)
            a = np.where(zuege > 0, erfolge / n + np.sqrt(2.0 * np.log(max(t, 1)) / n), np.inf).argmax(axis=1)
        else:
            a = R.thompson_argmax(erfolge, zuege, R.uniform_bei(seed, basis_th + np.uint64(t)))
        x = R.uniform_bei(seed, basis_erg[zeilen, a] + zuege[zeilen, a].astype(np.uint64)) < theta[zeilen, a]
        erfolge[zeilen, a] += x
        zuege[zeilen, a] += 1
        if (t + 1) in punkte:
            aus[t + 1] = (zuege.copy(), erfolge.copy())
    return aus


def empfehlungen(zuege: np.ndarray, erfolge: np.ndarray, theta: np.ndarray):
    """(genannte Station nach Mittel, meistgezogene, Fehlerwahrscheinlichkeit der Verteilungsregel je Lauf, einfacher Regret der Verteilungsregel je Lauf)."""
    mittel = (erfolge / np.maximum(zuege, 1)).argmax(axis=1)
    meist = zuege.argmax(axis=1)
    zeilen = np.arange(len(theta))
    T = zuege.sum(axis=1)
    fehler = 1.0 - zuege[zeilen, theta.argmax(axis=1)] / T
    regret = (zuege * (theta.max(axis=1, keepdims=True) - theta)).sum(axis=1) / T
    return mittel, meist, fehler, regret


def fehler_und_regret(theta: np.ndarray, genannt: np.ndarray):
    """Je Lauf: (1 bei falscher Station, Abstand zur besten)."""
    zeilen = np.arange(len(theta))
    return (genannt != theta.argmax(axis=1)).astype(float), theta.max(axis=1) - theta[zeilen, genannt]


VERFAHREN = ("gleich", "sh", "sh_alle", "sr", "ucb1_mittel", "ucb1_meist", "ucb1_vert", "ts_mittel")
FAMILIEN = ("ga", "e", "z")


def welt(familie: str, K: int, D: float, laeufe: int, seed: int, lauf_ab: int = 0) -> np.ndarray:
    if familie == "ga":
        return welt_ga(K, D, laeufe, seed, lauf_ab)
    if familie == "e":
        return welt_e(K, D, laeufe, seed, lauf_ab)
    if familie == "z":
        return welt_z(K, D, laeufe, lauf_ab)
    raise ValueError(familie)


def _eintrag(fehler: np.ndarray, regret: np.ndarray) -> list:
    """[Fehlerwahrscheinlichkeit, Standardfehler, einfacher Regret, Standardfehler]."""
    wurzel = math.sqrt(len(fehler))
    return [float(fehler.mean()), float(fehler.std(ddof=1) / wurzel), float(regret.mean()), float(regret.std(ddof=1) / wurzel)]


def messe_roh(verfahren: str, theta: np.ndarray, budgets, seed: int, lauf_ab: int = 0) -> dict:
    """Ein Verfahren (gleich, sh, sh_alle, sr, ucb1 oder thompson) für alle Budgets `budgets`: {T: {Name: (Fehler, einfacher Regret, kumulierter Regret)}} mit je einem
    Wert je Lauf. „ucb1“ liefert drei Empfehlungsregeln, „thompson“ nur den besten Mittelwert. Blöcke mit verschiedenem `lauf_ab` lassen sich aneinanderhängen."""
    luecke = theta.max(axis=1, keepdims=True) - theta
    if verfahren in ("gleich", "sh", "sh_alle", "sr"):
        f = {"gleich": gleichverteilt, "sh": halving, "sh_alle": halving_alle, "sr": rejects}[verfahren]
        return {T: {verfahren: (*fehler_und_regret(theta, f(theta, T, seed, lauf_ab)), kumuliert_fest(verfahren, theta, T, seed, lauf_ab))} for T in budgets}
    aus = {}
    for T, (zuege, erfolge) in sequentiell(verfahren, theta, budgets, seed, lauf_ab).items():
        mittel, meist, fehler, regret = empfehlungen(zuege, erfolge, theta)
        kum = (zuege * luecke).sum(axis=1)
        if verfahren == "ucb1":
            aus[T] = {"ucb1_mittel": (*fehler_und_regret(theta, mittel), kum), "ucb1_meist": (*fehler_und_regret(theta, meist), kum),
                      "ucb1_vert": (fehler, regret, kum)}
        else:
            aus[T] = {"ts_mittel": (*fehler_und_regret(theta, mittel), kum)}
    return aus


def fasse_zusammen(bloecke: list) -> dict:
    """Die Ergebnisse von `messe_roh` in Laufreihenfolge aneinanderhängen: {T: {Name: [e, se_e, r, se_r, kumulierter Regret]}}."""
    aus: dict = {}
    for T in bloecke[0]:
        aus[T] = {}
        for name in bloecke[0][T]:
            fehler, regret, kum = (np.concatenate([b[T][name][i] for b in bloecke]) for i in range(3))
            aus[T][name] = _eintrag(fehler, regret) + [float(kum.mean())]
    return aus


def messe(verfahren: str, theta: np.ndarray, budgets, seed: int, lauf_ab: int = 0) -> dict:
    return fasse_zusammen([messe_roh(verfahren, theta, budgets, seed, lauf_ab)])


def kumuliert_fest(verfahren: str, theta: np.ndarray, T: int, seed: int, lauf_ab: int = 0) -> np.ndarray:
    """Kumulierter Pseudo-Regret der Züge von Gleichverteilt, Sequential Halving (beide Fassungen) oder Successive Rejects je Lauf."""
    laeufe, K = theta.shape
    luecke = theta.max(axis=1, keepdims=True) - theta
    if verfahren == "gleich":
        return (T // K) * luecke.sum(axis=1)
    if verfahren in ("sh", "sh_alle"):
        return _halbieren(theta, T, seed, lauf_ab, verfahren == "sh_alle")[1]
    nk = rejects_plan(K, T)
    s = summen(theta, seed, nk, lauf_ab)
    lebt = np.ones((laeufe, K), dtype=bool)
    zeilen = np.arange(laeufe)
    summe = np.zeros(laeufe)
    vorher = 0
    for n in nk:
        summe += (n - vorher) * (luecke * lebt).sum(axis=1)
        quote = np.where(lebt, s[n] / n, np.inf)
        lebt[zeilen, K - 1 - np.argmin(quote[:, ::-1], axis=1)] = False
        vorher = n
    return summe


def urteil(a: list, b: list, abstand: float = 0.02) -> int:
    """Vergleich zweier Einträge nach der Fehlerwahrscheinlichkeit: +1, wenn a besser ist als b (mehr als 2 Standardfehler der Differenz und mindestens `abstand`),
    -1, wenn schlechter, sonst 0 (vorab festgelegt)."""
    d = b[0] - a[0]
    se = math.hypot(a[1], b[1])
    if d > 2 * se and d >= abstand:
        return 1
    if -d > 2 * se and -d >= abstand:
        return -1
    return 0
