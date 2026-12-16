"""Rechnet die vorberechneten Tabellen der App und der README in daten/.

Aufruf im Demo-Ordner:  python tools/bvw_tabellen.py zellen     (Zellen von Regel v1 und v2)
                        python tools/bvw_tabellen.py endwahl    (Gitter „Nur den Besten finden“)
                        python tools/bvw_tabellen.py seeds      (alle Zellen mit acht weiteren Zufalls-Seeds)
                        python tools/bvw_tabellen.py alle
Die Rechnungen laufen in mehreren Prozessen; die Zahlen hängen nicht von der Zahl der Prozesse ab. Die Testsuite rechnet Stichproben nach."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ORDNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ORDNER))

import bvw_auswertung as A  # noqa: E402
import bvw_endwahl as EW  # noqa: E402
import bvw_gitter as G  # noqa: E402
import bvw_zellen as Z  # noqa: E402

DATEN = ORDNER / "daten"
BREITE_V1 = 1.0      # Budget-UCB in den Zellen von v1: wie bei der ersten Messung
SEED_VERSATZ = tuple(i * 1_000_000 for i in range(1, 9))   # acht weitere Zufalls-Seeds: Seed der Zelle plus Versatz
BLOCK_LAEUFE, BLOCK_GROSS = 500, 250    # Läufe je Auftrag im Gitter „Nur den Besten finden“
ENDWAHL_AUFTRAEGE = ("thompson", "ucb1", "gleich", "sh", "sh_alle", "sr")


def _zelle(auftrag):
    satz, i, name, versatz = auftrag
    zelle = dict((A.V1 if satz == "v1" else A.V2).ZELLEN[i])
    zelle["seed"] += versatz
    t = time.perf_counter()
    erg = Z.rechne(zelle, [name], breite=BREITE_V1 if satz == "v1" else None)
    return auftrag, erg, time.perf_counter() - t


def _rechne_alle(pool, versatz: int) -> dict:
    auftraege = [(satz, i, name, versatz) for satz, mod in (("v1", A.V1), ("v2", A.V2)) for i, z in enumerate(mod.ZELLEN) for name in z["kand"]]
    aus = {"v1": {}, "v2": {}}
    for (satz, i, name, _), erg, dauer in pool.map(_zelle, auftraege):
        zelle = (A.V1 if satz == "v1" else A.V2).ZELLEN[i]
        eintrag = aus[satz].setdefault(zelle["name"], {"werte": {}, "extra": {}})
        eintrag["werte"][name] = erg["werte"][name]
        eintrag["extra"].update(erg["extra"])
        print(f"{satz}+{versatz} {zelle['name']} {name}: {dauer:.1f} s", flush=True)
    return aus


def zellen(pool) -> None:
    A.pruefen()
    aus = _rechne_alle(pool, 0)
    for satz in ("v1", "v2"):
        pruef = A.pruefsumme(A.PFAD_V1 if satz == "v1" else A.PFAD_V2)
        schreibe(f"zellen_{satz}.json", {"pruefsumme_regel": pruef, "zellen": aus[satz]})


def seeds(pool) -> None:
    A.pruefen()
    schreibe("zellen_seeds.json", {str(v): _rechne_alle(pool, v) for v in SEED_VERSATZ})


def _endwahl(auftrag):
    i, verfahren, lauf_ab, laeufe = auftrag
    inst = G.instanzen()[i]
    theta = EW.welt(inst["familie"], inst["K"], inst["D"], laeufe, inst["seed"], lauf_ab)
    budgets = [c * inst["K"] for c in inst["c"]]
    t = time.perf_counter()
    erg = EW.messe_roh(verfahren, theta, budgets, inst["seed"], lauf_ab)
    return auftrag, erg, time.perf_counter() - t


def endwahl(pool) -> None:
    """Jede Instanz und jedes Verfahren in Blöcken von Läufen: die Zahlen hängen nicht von der Blockgröße ab (Zufall je Lauf)."""
    instanzen = G.instanzen()
    auftraege = []
    for v in ENDWAHL_AUFTRAEGE:
        for i, inst in enumerate(instanzen):
            block = BLOCK_GROSS if inst["gruppe"] == "gross" else BLOCK_LAEUFE
            auftraege += [(i, v, ab, min(block, inst["R"] - ab)) for ab in range(0, inst["R"], block)]
    auftraege.sort(key=lambda x: (x[1] != "thompson", -instanzen[x[0]]["K"] * max(instanzen[x[0]]["c"])))
    bloecke = {}
    futures = [pool.submit(_endwahl, x) for x in auftraege]
    for n, fertig in enumerate(as_completed(futures), 1):
        (i, v, ab, laeufe), erg, dauer = fertig.result()
        bloecke.setdefault((i, v), {})[ab] = erg
        inst = instanzen[i]
        print(f"[{n}/{len(auftraege)}] {inst['gruppe']} K={inst['K']} D={inst['D']} {v} ab Lauf {ab}: {dauer:.1f} s", flush=True)
    liste = []
    for i, inst in enumerate(instanzen):
        werte = {}
        for v in ENDWAHL_AUFTRAEGE:
            for T, je_name in EW.fasse_zusammen([bloecke[(i, v)][ab] for ab in sorted(bloecke[(i, v)])]).items():
                werte.setdefault(T, {}).update(je_name)
        for c in inst["c"]:
            liste.append(dict(gruppe=inst["gruppe"], familie=inst["familie"], K=inst["K"], D=inst["D"], c=c, R=inst["R"], seed=inst["seed"],
                              werte={v: werte[c * inst["K"]][v] for v in EW.VERFAHREN}))
    schreibe("endwahl.json", {"zellen": liste})


def schreibe(name: str, inhalt: dict) -> None:
    DATEN.mkdir(exist_ok=True)

    def runde(x):
        if isinstance(x, float):
            return float(f"{x:.10g}")
        if isinstance(x, dict):
            return {k: runde(v) for k, v in x.items()}
        if isinstance(x, list):
            return [runde(v) for v in x]
        return x

    (DATEN / name).write_text(json.dumps(runde(inhalt), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print("geschrieben:", name)


def main() -> None:
    teil = sys.argv[1] if len(sys.argv) > 1 else "alle"
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, (os.cpu_count() or 2) - 2)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if teil in ("zellen", "alle"):
            zellen(pool)
        if teil in ("seeds", "alle"):
            seeds(pool)
        if teil in ("endwahl", "alle"):
            endwahl(pool)
    print(f"fertig in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
