"""Budget: Kopie aus der Demo „Bandits mit Budget“ (bbu_vehicle.py, bbu_algorithms.py). Quotienten-UCB und Thompson-Quotient sind eigene Umsetzungen."""

from dataclasses import dataclass

import numpy as np

import bvw_rng_budget as R

KAPPA = 10.0
COST_FLOOR = 0.05
EXPLORE_N0 = 20
TABELLEN_SEED = 20261216
METHODEN = ('naiv', 'quot', 'quotk', 'thompson', 'erst')
INSTANZEN = {'F1': ((0.9, 0.5, 0.3), (0.9, 0.2, 0.25)), 'F2': ((0.9, 0.7, 0.5, 0.4, 0.3), (0.8, 0.5, 0.2, 0.4, 0.25)), 'N1': ((0.7, 0.5, 0.4), (0.5, 0.5, 0.5)), 'N2': ((0.9, 0.6, 0.3), (0.3, 0.4, 0.5)), 'S1': ((0.9, 0.6), (0.7, 0.45))}


@dataclass(frozen=True)
class Instance:
    name: str
    theta: np.ndarray       # Erfolgswahrscheinlichkeit je Station
    cost: np.ndarray        # mittlerer Verbrauch je Station

    @property
    def K(self) -> int:
        return len(self.theta)

    @property
    def ratio(self) -> np.ndarray:
        """Ertrag je Verbrauch."""
        return self.theta / self.cost

    @property
    def best_draw(self) -> int:
        """Station mit dem höchsten Ertrag je Ziehung (kleinster Index bei Gleichstand)."""
        return int(np.argmax(self.theta))

    @property
    def best_ratio(self) -> int:
        """Station mit dem höchsten Ertrag je Verbrauch (das Orakel)."""
        return int(np.argmax(self.ratio))


def instanz(name: str, theta, cost) -> Instance:
    return Instance(name, np.asarray(theta, dtype=float), np.asarray(cost, dtype=float))


def costs(inst: Instance, seed: int, run, arm, counter) -> np.ndarray:
    """Verbrauch der (counter+1)-ten Ziehung an Station `arm` im Lauf `run` (vektorisiert)."""
    mean = inst.cost[arm]
    return R.beta(KAPPA * mean, KAPPA * (1.0 - mean), R.uniform(seed, R.STREAM_COST, run, arm, counter))


def rewards(inst: Instance, seed: int, run, arm, counter) -> np.ndarray:
    """Ertrag 0 oder 1 der (counter+1)-ten Ziehung."""
    return (R.uniform(seed, R.STREAM_REWARD, run, arm, counter) < inst.theta[arm]).astype(float)


TIE_TOL = 1e-9


@dataclass(frozen=True)
class Outcome:
    """Ergebnis bei einem Budget: je Lauf der Pseudo-Ertrag (Summe der theta der gezogenen Stationen) und die Ziehungen je Station."""
    yields: np.ndarray      # (runs,)
    pulls: np.ndarray       # (runs, K)


@dataclass(frozen=True)
class Record:
    """Verlauf eines einzelnen Laufs bis zum größten Budget (nur gewertete Ziehungen)."""
    arms: np.ndarray        # (N,)
    spent: np.ndarray       # (N,) Verbrauch nach jeder Ziehung
    yields: np.ndarray      # (N,) Pseudo-Ertrag nach jeder Ziehung


def first_max(values: np.ndarray) -> np.ndarray:
    """Je Zeile der kleinste Index, dessen Wert höchstens TIE_TOL unter dem Maximum liegt (nie ein Vergleich auf Gleitkomma-Gleichheit)."""
    top = values.max(axis=1, keepdims=True)
    return np.argmax(values >= top - TIE_TOL, axis=1)


class Draws:
    """Verbrauch und Ertrag je (Lauf, Station, Zähler), blockweise vorab erzeugt.

    Die Werte hängen nur von (Zufalls-Seed, Lauf, Station, Zähler) ab; der Vorrat ändert also nichts am Ergebnis, nur an der Laufzeit (ein Aufruf der Umkehrfunktion
    für 512 Werte statt 512 Aufrufe für je einen)."""

    BLOCK = 512

    def __init__(self, inst: Instance, seed: int, runs: int):
        self.inst, self.seed = inst, seed
        self.start = np.full((inst.K, runs), -self.BLOCK, dtype=np.int64)
        self.cost = np.zeros((inst.K, runs, self.BLOCK))
        self.reward = np.zeros((inst.K, runs, self.BLOCK))

    def get(self, rows, arm, counter):
        """Verbrauch und Ertrag der (counter+1)-ten Ziehung je Lauf an der gewählten Station."""
        offset = counter - self.start[arm, rows]
        refill = np.flatnonzero(offset >= self.BLOCK)
        if refill.size:
            a, r, first = arm[refill], rows[refill], counter[refill]
            count = first[:, None] + np.arange(self.BLOCK)[None, :]
            self.cost[a, r] = costs(self.inst, self.seed, r[:, None], a[:, None], count)
            self.reward[a, r] = rewards(self.inst, self.seed, r[:, None], a[:, None], count)
            self.start[a, r] = first
            offset[refill] = 0
        return self.cost[arm, rows, offset], self.reward[arm, rows, offset]


class ThompsonUniforms:
    """Gleichverteilte für die Thompson-Stichproben, blockweise je 256 Runden (Zähler = Runde)."""

    BLOCK = 256

    def __init__(self, seed: int, runs: int, K: int):
        self.seed, self.runs, self.K, self.first, self.values = seed, runs, K, -self.BLOCK, None

    def get(self, t: int) -> np.ndarray:
        if t - self.first >= self.BLOCK:
            self.first = t
            counter = t + np.arange(self.BLOCK)[None, None, :]
            self.values = R.uniform(self.seed, R.STREAM_THOMPSON, np.arange(self.runs)[:, None, None], np.arange(self.K)[None, :, None], counter)
        return self.values[:, :, t - self.first]


def index_values(method: str, n, s, v, t: int, inst: Instance, width: float, cost_width: float, cap: bool) -> np.ndarray:
    """Index je Lauf und Station (runs, K) für naiv, quot und quotk; nie gezogene Stationen haben +unendlich."""
    nn = np.maximum(n, 1.0)
    radius = np.sqrt(2.0 * np.log(max(t, 1)) / nn)
    upper = s / nn + width * radius
    if method == "naiv":
        values = upper
    elif method == "quot":
        lower = np.maximum(v / nn - cost_width * radius, COST_FLOOR)
        values = (np.minimum(1.0, upper) if cap else upper) / lower
    elif method == "quotk":
        values = (np.minimum(1.0, upper) if cap else upper) / inst.cost
    else:
        raise ValueError(method)
    return np.where(n > 0, values, np.inf)


def estimated_ratio(n, s, v) -> np.ndarray:
    """Geschätzter Ertrag je Verbrauch (für `erst`)."""
    nn = np.maximum(n, 1.0)
    return (s / nn) / np.maximum(v / nn, COST_FLOOR)


def simulate(method: str, inst: Instance, budgets, runs: int, width: float = 0.5, seed: int = TABELLEN_SEED, *, cost_width=None, cap: bool = True,
             fixed_cost: bool = False, fixed_rewards=None, record: bool = False, explore_n0: int = EXPLORE_N0):
    """`runs` unabhängige Läufe parallel. Rückgabe: {B: Outcome}; bei `record=True` zusätzlich der Verlauf von Lauf 0 als Record.

    fixed_cost: jede Ziehung verbraucht genau den Mittelwert c (für die Handrechnung). fixed_rewards: Ertrag je Station fest vorgegeben statt gelost.
    cost_width: Breite der unteren Verbrauchsgrenze von `quot` (Vorgabe: width)."""
    if method not in (*METHODEN, "orakel"):
        raise ValueError(method)
    K = inst.K
    cost_width = width if cost_width is None else cost_width
    budgets = tuple(sorted(set(budgets)))
    rows = np.arange(runs)
    n = np.zeros((runs, K))
    s = np.zeros((runs, K))
    v = np.zeros((runs, K))
    pulls = np.zeros((runs, K), dtype=np.int64)
    spent = np.zeros(runs)
    yld = np.zeros(runs)
    res_y = {B: np.zeros(runs) for B in budgets}
    res_p = {B: np.zeros((runs, K), dtype=np.int64) for B in budgets}
    crossed = {B: np.zeros(runs, dtype=bool) for B in budgets}
    open_budgets = list(budgets)
    chosen = None
    draws = Draws(inst, seed, runs)
    uniforms = ThompsonUniforms(seed, runs, K) if method == "thompson" else None
    log_arm, log_spent, log_yield = [], [], []
    t = 0
    while open_budgets:
        if method == "orakel":
            arm = np.full(runs, inst.best_ratio)
        elif method == "erst":
            if t < explore_n0 * K:
                arm = np.full(runs, t % K)
            else:
                if chosen is None:
                    chosen = first_max(estimated_ratio(n, s, v))
                arm = chosen
        elif method == "thompson":
            sample = R.beta(1.0 + s, 1.0 + n - s, uniforms.get(t))
            arm = first_max(sample / inst.cost)
        else:
            arm = first_max(index_values(method, n, s, v, t, inst, width, cost_width, cap))
        counter = pulls[rows, arm]
        cost, reward = draws.get(rows, arm, counter)
        if fixed_cost:
            cost = inst.cost[arm]
        if fixed_rewards is not None:
            reward = np.asarray(fixed_rewards, dtype=float)[arm]
        total = spent + cost
        for B in list(open_budgets):
            newly = (~crossed[B]) & (total > B)
            if newly.any():
                res_y[B][newly] = yld[newly]
                res_p[B][newly] = pulls[newly]
                crossed[B] |= newly
                if crossed[B].all():
                    open_budgets.remove(B)
        if record and open_budgets and not crossed[budgets[-1]][0]:
            log_arm.append(int(arm[0]))
            log_spent.append(float(total[0]))
            log_yield.append(float(yld[0] + inst.theta[arm[0]]))
        n[rows, arm] += 1
        s[rows, arm] += reward
        v[rows, arm] += cost
        pulls[rows, arm] += 1
        yld += inst.theta[arm]
        spent = total
        t += 1
    out = {B: Outcome(res_y[B], res_p[B]) for B in budgets}
    if record:
        return out, Record(np.asarray(log_arm, dtype=np.int64), np.asarray(log_spent), np.asarray(log_yield))
    return out


def oracle(inst: Instance, budgets, runs: int, seed: int = TABELLEN_SEED, *, fixed_cost: bool = False) -> dict:
    """Wie `simulate("orakel", ...)`, aber ohne Zeitschleife: das Orakel zieht immer dieselbe Station, also genügt die Summe der Verbräuche."""
    budgets = tuple(sorted(set(budgets)))
    arm = inst.best_ratio
    top = budgets[-1]
    block = min(4096, int(top / inst.cost[arm] * 1.05) + 32)      # etwa so viele Ziehungen, wie gebraucht werden, höchstens 4096 je Schritt
    counts = {B: np.zeros(runs, dtype=np.int64) for B in budgets}
    spent = np.zeros(runs)
    start = 0
    while (spent <= top).any():
        if fixed_cost:
            cost = np.full((runs, block), inst.cost[arm])
        else:
            cost = costs(inst, seed, np.arange(runs)[:, None], arm, start + np.arange(block)[None, :])
        total = np.cumsum(np.concatenate([spent[:, None], cost], axis=1), axis=1)[:, 1:]
        for B in budgets:
            counts[B] += (total <= B).sum(axis=1)         # die erste Überschreitung zählt nicht
        spent = total[:, -1]
        start += block
    out = {}
    for B in budgets:
        pulls = np.zeros((runs, inst.K), dtype=np.int64)
        pulls[:, arm] = counts[B]
        out[B] = Outcome(counts[B] * float(inst.theta[arm]), pulls)
    return out
