"""Nichtstationäre Verfahren: Kopie aus der Demo „Die Welt ändert sich“ (bwa_welt.py, bwa_verfahren.py), hier mit beliebiger Armzahl K. Nur Sprung-Welten.

Eigene Übertragungen (kein Satz aus der Literatur): Thompson-Fenster, CUSUM-Neustart."""

from dataclasses import dataclass

import numpy as np

import bvw_konstanten_wandel as C
import bvw_rng_wandel as R


@dataclass(frozen=True)
class Welt:
    theta: np.ndarray    # (T, Läufe, K) Erfolgswahrscheinlichkeit je Runde
    wechsel: np.ndarray  # (T, Läufe) bool: in dieser Runde ist ein Sprung (nur Sprung-Szenarien, Nachbau, verdeckt, sichtbar)
    sprungwelt: bool     # True, wenn die Sprungzeiten feststehen (für den Orakel-Neustart); bei Drift False

    @property
    def T(self):
        return self.theta.shape[0]

    @property
    def laeufe(self):
        return self.theta.shape[1]

    @property
    def K(self):
        return self.theta.shape[2]


def ziehe_stationen(seed: int, laeufe: np.ndarray, nummer: np.ndarray, vorher: np.ndarray | None = None, K: int = C.K):
    """Je Eintrag eine Instanz (Raten (n, K), beste Station (n,)): die übrigen Stationen um BASIS gestreut, die beste genau ABSTAND über dem Maximum der übrigen.
    `nummer` unterscheidet die Ziehungen eines Laufs (0 = Start, j = j-ter Sprung); mit `vorher` ist die neue beste Station immer eine andere."""
    laeufe = np.asarray(laeufe)
    nummer = np.asarray(nummer, dtype=np.int64)
    arme = np.arange(K)
    u = R.uniform(seed, R.schluessel(R.WELT, laeufe[:, None], arme[None, :]) + nummer[:, None])
    theta = np.clip(C.BASIS + C.STREUUNG * R.normal(u), C.KLEMME_LO, C.KLEMME_HI)
    w = R.uniform(seed, R.schluessel(R.WELT, laeufe, K) + nummer)
    if vorher is None:
        beste = np.minimum((w * K).astype(np.int64), K - 1)
    else:
        beste = (np.asarray(vorher) + 1 + np.minimum((w * (K - 1)).astype(np.int64), K - 2)) % K
    reihen = np.arange(len(laeufe))
    rest = theta.copy()
    rest[reihen, beste] = -1.0
    theta[reihen, beste] = np.clip(rest.max(axis=1) + C.ABSTAND, C.KLEMME_LO, C.KLEMME_HI)
    return theta, beste


def sprungzeiten(seed: int, T: int, laeufe: int, U: int) -> np.ndarray:
    """(Läufe, U) verschiedene Runden aus 1 .. T-1, aufsteigend. Die Mengen für verschiedene U sind ineinander geschachtelt (U kleinste von T-1 Gleichverteilten)."""
    if U <= 0:
        return np.zeros((laeufe, 0), dtype=np.int64)
    u = R.uniform(seed, R.schluessel(R.SPRUNGZEIT, np.arange(laeufe)[:, None], 0) + np.arange(1, T)[None, :])
    kleinste = np.argsort(u, axis=1, kind="stable")[:, : min(U, T - 1)]
    return np.sort(kleinste + 1, axis=1)


def sprungwelt(seed: int, T: int, laeufe: int, U: int, K: int = C.K) -> Welt:
    idx = np.arange(laeufe)
    theta0, beste = ziehe_stationen(seed, idx, np.zeros(laeufe, dtype=np.int64), K=K)
    zeiten = sprungzeiten(seed, T, laeufe, U)
    THETA = np.empty((T, laeufe, K))
    W = np.zeros((T, laeufe), dtype=bool)
    stand, start = theta0, 0
    naechster = np.zeros(laeufe, dtype=np.int64)
    U = zeiten.shape[1]
    for t in range(T):
        if U > 0:
            trifft = (naechster < U) & (zeiten[idx, np.minimum(naechster, U - 1)] == t)
            if trifft.any():
                THETA[start:t] = stand
                start = t
                welche = idx[trifft]
                neu, nb = ziehe_stationen(seed, welche, naechster[trifft] + 1, vorher=beste[trifft], K=K)
                stand = stand.copy()
                stand[trifft] = neu
                beste = beste.copy()
                beste[trifft] = nb
                W[t] = trifft
                naechster[trifft] += 1
    THETA[start:T] = stand
    return Welt(THETA, W, True)


@dataclass(frozen=True)
class Verfahren:
    art: str                  # ts, ucb1, sw_ucb, d_ucb, sw_ts, d_ts, rs_per, rs_cusum, rs_orakel
    tau: int | None = None    # Gedächtnislänge (Fenster, 1 - 1/tau, Periode); None = unendlich
    h: float = 8.0            # Schwelle des Detektors
    delta: float = 0.1        # Toleranz des Detektors
    erkunden: float = 0.0     # Anteil gleichverteilter Zwangserkundung beim Detektor


@dataclass(frozen=True)
class Ergebnis:
    dyn: np.ndarray           # (Läufe,) dynamisches Pseudo-Regret bei T
    fest: np.ndarray          # (Läufe,) statisches Pseudo-Regret bei T (kann negativ sein)
    neustarts: np.ndarray     # (Läufe,) Zahl der Neustarts
    zeiten: np.ndarray        # Runden der Zwischenstände
    kurve: np.ndarray         # (len(zeiten), Läufe) dynamisches Regret an diesen Runden
    aktionen: np.ndarray | None  # (T, Läufe) gewählte Station, nur mit record=True


def pruefzeiten(T: int) -> np.ndarray:
    schritt = max(1, T // 100)
    z = np.arange(schritt, T + 1, schritt)
    return z if len(z) and z[-1] == T else np.append(z, T)


def index_ucb1(cnt, sm, t):
    """UCB1: Mittel + sqrt(2 ln t / n), t = Zahl der bisher gespielten Runden."""
    n = np.maximum(cnt, 1)
    return np.where(cnt > 0, sm / n + np.sqrt(2.0 * np.log(max(t, 1)) / n), np.inf)


def index_sw_ucb(cnt, sm, t, tau):
    """SW-UCB: Fenstermittel + sqrt(ξ ln(min(t, τ)) / N_τ)."""
    lt = np.log(max(min(t, tau) if tau is not None else t, 1))
    n = np.maximum(cnt, 1)
    return np.where(cnt > 0.5, sm / n + np.sqrt(C.XI * lt / n), np.inf)


def index_d_ucb(cnt, sm):
    """D-UCB: abgezinstes Mittel + 2 sqrt(ξ ln n / N), n = Summe der abgezinsten Zählungen."""
    n = np.maximum(cnt.sum(axis=-1, keepdims=True), 1.0)
    z = np.maximum(cnt, C.D_UCB_NULL)
    return np.where(cnt > C.D_UCB_NULL, sm / z + 2.0 * np.sqrt(C.XI * np.log(n) / z), np.inf)


def simuliere(v: Verfahren, welt: Welt, seed: int, record: bool = False) -> Ergebnis:
    """T Runden des Verfahrens auf allen Läufen der Welt."""
    T, n, K = welt.theta.shape
    zeilen = np.arange(n)
    lauf = np.arange(n)
    coin_key = R.schluessel(R.MUENZE, lauf, 0)
    ts_key = R.schluessel(R.THOMPSON, lauf[:, None], np.arange(K)[None, :])
    erk_key = R.schluessel(R.ERKUNDEN, lauf, 0)
    arm_key = R.schluessel(R.ERKUNDEN_ARM, lauf, 0)
    art, tau = v.art, v.tau
    gamma = None
    if art in ("d_ucb", "d_ts"):
        gamma = 1.0 if tau is None else 1.0 - 1.0 / tau
    fenster = art in ("sw_ucb", "sw_ts") and tau is not None
    cnt = np.zeros((n, K))
    sm = np.zeros((n, K))
    up = np.zeros((n, K))
    dn = np.zeros((n, K))
    hist_a = np.zeros((T, n), dtype=np.int8) if fenster else None
    hist_r = np.zeros((T, n), dtype=np.int8) if fenster else None
    aktionen = np.zeros((T, n), dtype=np.int8) if record else None
    neustarts = np.zeros(n, dtype=np.int64)
    dyn = np.zeros(n)
    ertrag = np.zeros(n)
    zeiten = pruefzeiten(T)
    kurve = np.empty((len(zeiten), n))
    j = 0
    for t in range(T):
        th = welt.theta[t]
        if fenster and t >= tau + 1:
            a_alt = hist_a[t - tau - 1]
            cnt[zeilen, a_alt] -= 1
            sm[zeilen, a_alt] -= hist_r[t - tau - 1]
        if art == "rs_per" and tau is not None and t > 0 and t % tau == 0:
            cnt[:] = 0
            sm[:] = 0
            neustarts += 1
        if art == "rs_orakel" and welt.wechsel[t].any():
            m = welt.wechsel[t]
            cnt[m] = 0
            sm[m] = 0
            neustarts[m] += 1
        # Auswahl
        if art == "ucb1":
            a = np.argmax(index_ucb1(cnt, sm, t), axis=1)
        elif art == "sw_ucb":
            a = np.argmax(index_sw_ucb(cnt, sm, t, tau), axis=1)
        elif art == "d_ucb":
            a = np.argmax(index_d_ucb(cnt, sm), axis=1)
        else:  # alle Thompson-Varianten
            erfolg = np.maximum(sm, 0.0)
            misserfolg = np.maximum(cnt - sm, 0.0)
            werte = R.beta(1.0 + erfolg, 1.0 + misserfolg, R.uniform(seed, ts_key + t))
            a = np.argmax(werte, axis=1)
            if art == "rs_cusum" and v.erkunden > 0:
                ex = R.uniform(seed, erk_key + t) < v.erkunden
                if ex.any():
                    a = np.where(ex, np.minimum((R.uniform(seed, arm_key + t) * K).astype(np.int64), K - 1), a)
        pa = th[zeilen, a]
        r = (R.uniform(seed, coin_key + t) < pa).astype(float)
        dyn += th.max(axis=1) - pa
        ertrag += pa
        if record:
            aktionen[t] = a
        # Fortschreiben
        if gamma is not None:
            cnt *= gamma
            sm *= gamma
        if art == "rs_cusum":
            na = cnt[zeilen, a]
            ok = na >= C.CUSUM_NMIN
            mittel = np.where(ok, sm[zeilen, a] / np.maximum(na, 1), 0.0)
            x = r - mittel
            neu_up = np.where(ok, np.maximum(0.0, up[zeilen, a] + x - v.delta), 0.0)
            neu_dn = np.where(ok, np.maximum(0.0, dn[zeilen, a] - x - v.delta), 0.0)
            up[zeilen, a] = neu_up
            dn[zeilen, a] = neu_dn
        cnt[zeilen, a] += 1
        sm[zeilen, a] += r
        if fenster:
            hist_a[t] = a
            hist_r[t] = r
        if art == "rs_cusum":
            alarm = (neu_up > v.h) | (neu_dn > v.h)
            if alarm.any():
                cnt[alarm] = 0
                sm[alarm] = 0
                up[alarm] = 0
                dn[alarm] = 0
                neustarts[alarm] += 1
        if t + 1 == zeiten[j]:
            kurve[j] = dyn
            j += 1
    bester_fester = welt.theta.sum(axis=0).max(axis=1)
    return Ergebnis(dyn, bester_fester - ertrag, neustarts, zeiten, kurve, aktionen)
