"""Verzögerte Rückmeldung: Kopie aus der Demo „Spät kommt die Antwort“ (bvz_vehicle.py, bvz_algorithms.py).

`ucb1a` (Voraus-Zählung) ist ein eigener Entwurf, kein Verfahren aus der Literatur."""

import numpy as np
from scipy.special import betaincinv

import bvw_rng_verz as R

THETA_BASIS = 0.4
GLEICHSTAND_TOL = 1e-12


def welt(K: int, luecke: float, laeufe: int, seed: int) -> np.ndarray:
    """(laeufe, K) wahre Raten; `luecke` als Zahl zwischen 0 und 1."""
    theta = np.full((laeufe, K), THETA_BASIS)
    u = R.uniform(seed, R.schluessel(R.LAGE, np.arange(laeufe), 0) + K)
    beste = np.minimum((u * K).astype(np.int64), K - 1)
    theta[np.arange(laeufe), beste] = THETA_BASIS + luecke
    return theta


def _argmax(ix: np.ndarray, rausch: np.ndarray | None = None) -> np.ndarray:
    """Zeilenweise größter Index mit fester Toleranz; Gleichstände: kleinste Nummer, oder die mit dem größten Zufallswert."""
    gut = ix >= ix.max(axis=1, keepdims=True) - GLEICHSTAND_TOL
    if rausch is None:
        return np.argmax(gut, axis=1)
    return np.argmax(np.where(gut, rausch, -1.0), axis=1)


def simuliere(verfahren: str, theta: np.ndarray, T: int, seed: int, modus: str = "const", wert: int = 0, checkpoints: tuple = (), tie: str = "min",
              verlauf: bool = False) -> dict:
    """Ein Verfahren auf allen Welten in `theta` (Läufe × Stationen) über T Runden.

    `wert`: D (modus const), mittlere Verzögerung (geom) oder B (batch). `checkpoints`: Runden, an denen Kennzahlen festgehalten werden (Standard: nur T).
    Ergebnis: {"cp": {t: {"regret", "sumdg", "gtot", "pulls"}}}, je ein Wert je Lauf; "sumdg" = Σ Δ_i · G*_i (G*_i = größte Zahl gleichzeitig fehlender Antworten der Station i bis t),
    "gtot" = größte Gesamtzahl fehlender Antworten bis t. Mit `verlauf=True` zusätzlich für den ersten Lauf die gezogenen Stationen, die fehlenden Antworten und den Regret je Runde."""
    if modus == "geom" and wert == 0:
        modus = "const"                                              # Mittel 0 heißt: jede Verzögerung ist 0
    if modus == "batch" and wert < 1:
        raise ValueError("Stapelgröße muss mindestens 1 sein")
    laeufe, K = theta.shape
    zeilen = np.arange(laeufe)
    basis = zeilen * K
    th = theta.ravel()
    gap = (theta.max(axis=1, keepdims=True) - theta).ravel()
    bel_key = R.schluessel(R.BELOHNUNG, zeilen[:, None], np.arange(K)[None, :]).ravel()
    ts_key = R.schluessel(R.THOMPSON, zeilen[:, None], np.arange(K)[None, :]).ravel()
    gleich_key = R.schluessel(R.GLEICHSTAND, zeilen[:, None], np.arange(K)[None, :])
    gezogen = np.zeros(laeufe * K, dtype=np.int64)                    # alle Ziehungen
    da_n = np.zeros(laeufe * K, dtype=np.int64)                       # eingetroffene Antworten
    da_s = np.zeros(laeufe * K, dtype=np.int64)                       # eingetroffene Belohnungen
    b_n = np.zeros(laeufe * K, dtype=np.int64)                        # nur qpmd: Zustand der Basis
    b_s = np.zeros(laeufe * K, dtype=np.int64)
    gmax = np.zeros(laeufe * K, dtype=np.int64)
    gmax_ges = np.zeros(laeufe, dtype=np.int64)
    b_t = np.zeros(laeufe, dtype=np.int64)                            # nur qpmd: Schritte der Basis
    reg = np.zeros(laeufe)
    a_hist = np.zeros((T, laeufe), dtype=np.int8)
    r_hist = np.zeros((T, laeufe), dtype=np.int8)
    cps = set(checkpoints) | {T}
    ergebnis: dict = {"cp": {}}
    if verlauf:
        ergebnis.update(arme=np.zeros(T, dtype=np.int64), fehlend=np.zeros(T, dtype=np.int64), regret_pfad=np.zeros(T))
    schlange = None
    if modus == "geom":
        p = 1.0 / (1.0 + wert)
        u = R.uniform(seed, R.schluessel(R.VERZOEGERUNG, zeilen[None, :], 0) + np.arange(T)[:, None])
        tau = np.floor(np.log1p(-u) / np.log1p(-p)).astype(np.int64)
        ankunft = (np.arange(T)[:, None] + 1 + tau).ravel()
        gueltig = np.nonzero(ankunft < T)[0]
        nach_zeit = gueltig[np.argsort(ankunft[gueltig], kind="stable")]
        grenze = np.searchsorted(ankunft[nach_zeit], np.arange(T + 1))
        if verfahren == "qpmd":
            schlange = np.zeros((laeufe * K, T), dtype=np.int8)

    for t in range(T):
        # --- Antworten, die zu Beginn der Runde t sichtbar werden ---
        if modus == "const":
            q = t - 1 - wert
            quellen = (q,) if q >= 0 else ()
        elif modus == "batch":
            quellen = range(t - wert, t) if (t > 0 and t % wert == 0) else ()
        else:
            quellen = ()
            blk = nach_zeit[grenze[t]:grenze[t + 1]]
            if blk.size:
                s_, l_ = blk // laeufe, blk % laeufe
                flach = l_ * K + a_hist[s_, l_]
                werte = r_hist[s_, l_]
                if schlange is not None:
                    for f, v in zip(flach.tolist(), werte.tolist()):
                        schlange[f, da_n[f]] = v
                        da_n[f] += 1
                else:
                    np.add.at(da_n, flach, 1)
                    np.add.at(da_s, flach, werte.astype(np.int64))
        for q in quellen:
            flach = basis + a_hist[q]
            da_n[flach] += 1
            da_s[flach] += r_hist[q]
        fehlt = gezogen - da_n
        np.maximum(gmax, fehlt, out=gmax)
        fehlt_ges = fehlt.reshape(laeufe, K).sum(axis=1)
        np.maximum(gmax_ges, fehlt_ges, out=gmax_ges)
        lt = np.log(max(t, 1))
        # --- Wahl ---
        if verfahren == "ucb1v":
            d = np.maximum(da_n, 1)
            ix = np.where(da_n > 0, da_s / d + np.sqrt(2.0 * lt / d), np.inf).reshape(laeufe, K)
            akt = _argmax(ix, R.uniform(seed, gleich_key + t) if tie == "random" else None)
        elif verfahren == "ucb1a":
            mittel = np.where(da_n > 0, da_s / np.maximum(da_n, 1), 1.0)
            ix = np.where(gezogen > 0, mittel + np.sqrt(2.0 * lt / np.maximum(gezogen, 1)), np.inf).reshape(laeufe, K)
            akt = _argmax(ix, R.uniform(seed, gleich_key + t) if tie == "random" else None)
        elif verfahren == "ts":
            zug = betaincinv(1.0 + da_s, 1.0 + da_n - da_s, R.uniform(seed, ts_key + t))
            akt = _argmax(zug.reshape(laeufe, K))
        elif verfahren == "qpmd":
            akt = np.zeros(laeufe, dtype=np.int64)
            offen = zeilen
            while offen.size:
                sl = basis[offen][:, None] + np.arange(K)
                nn = b_n[sl]
                d = np.maximum(nn, 1)
                lv = np.log(np.maximum(b_t[offen], 1))[:, None]
                ix = np.where(nn > 0, b_s[sl] / d + np.sqrt(2.0 * lv / d), np.inf)
                wahl = _argmax(ix)
                flach = basis[offen] + wahl
                liegt = da_n[flach] > b_n[flach]                      # wartet für diese Station eine noch nicht verwendete Belohnung?
                if liegt.any():
                    f = flach[liegt]
                    if schlange is not None:
                        rw = schlange[f, b_n[f]].astype(np.int64)     # tatsächlich eingetroffene Belohnungen in Ankunftsreihenfolge
                    else:
                        rw = (R.uniform(seed, bel_key[f] + b_n[f]) < th[f]).astype(np.int64)   # konstant/Stapel: Ankunft in Ziehungsreihenfolge
                    b_n[f] += 1
                    b_s[f] += rw
                    b_t[offen[liegt]] += 1
                akt[offen[~liegt]] = wahl[~liegt]
                offen = offen[liegt]
        else:
            raise ValueError(f"unbekanntes Verfahren {verfahren!r}")
        flach = basis + akt
        bel = (R.uniform(seed, bel_key[flach] + gezogen[flach]) < th[flach]).astype(np.int8)
        a_hist[t] = akt
        r_hist[t] = bel
        gezogen[flach] += 1
        reg += gap[flach]
        if verlauf:
            ergebnis["arme"][t] = akt[0]
            ergebnis["fehlend"][t] = fehlt_ges[0]
            ergebnis["regret_pfad"][t] = reg[0]
        if (t + 1) in cps:
            ergebnis["cp"][t + 1] = {
                "regret": reg.copy(),
                "sumdg": (gap * gmax).reshape(laeufe, K).sum(axis=1),
                "gtot": gmax_ges.astype(float),
                "pulls": gezogen.reshape(laeufe, K).copy(),
            }
    return ergebnis
