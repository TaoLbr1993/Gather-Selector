"""Reference-free candidate construction and selection. No model initialization."""
from dataclasses import dataclass
import math

from .chem import components, reaction_key, retain, similarity

METHODS = (
    "v2", "forward", "retro", "v1", "forward_ll", "retro_ll",
    "both_ll", "forward_side", "retro_side", "roundtrip",
)


@dataclass
class Candidate:
    rxn: str
    source: str
    side: str
    sim: float
    lf: float | None = None
    lr: float | None = None
    exact: bool = False
    cycle: float | None = None

    def likelihood(self, method):
        if method in ("forward_ll", "forward_side"):
            return self.lf
        if method in ("retro_ll", "retro_side"):
            return self.lr
        if self.lf is None or self.lr is None:
            return None
        return math.exp((self.lf + self.lr) / 2)


def gather(raw, forward, retro):
    """Use only the first raw beam per direction, even if it is invalid."""
    original = reaction_key(raw)
    sides = raw.split(">>")
    pool = {}

    def add(index, value, source):
        if not value or value in original:
            return
        pair = sides.copy()
        pair[index] = value
        rxn = ">>".join(pair)
        if rxn not in pool:
            pool[rxn] = Candidate(rxn, source, ("reactants", "products")[index],
                                  similarity(sides[index], value))

    for index, value, source in ((1, forward, "forward"), (0, retro, "retro")):
        try:
            proposed = components(value, generated=True)
        except (ValueError, RuntimeError):
            continue
        add(index, proposed, source)
        if index == 0:
            add(index, retain(sides[0], proposed), "retain")
    return list(pool.values())


def select(pool, method="v2"):
    """Return one candidate or None. Ties are stable in generation order."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if not pool:
        return None
    if method in ("forward", "retro"):
        return next((c for c in pool if c.source == method), None)
    if method == "roundtrip":
        return max(pool, key=lambda c: (c.exact, -1 if c.cycle is None else c.cycle, c.sim))
    best_sim = max(pool, key=lambda c: c.sim)
    if method == "v1":
        return best_sim
    scores = [c.likelihood(method) for c in pool]
    if any(score is None or not math.isfinite(score) for score in scores):
        return best_sim
    winner = max(zip(scores, pool), key=lambda p: (p[0], p[1].sim))[1]
    if method in ("v2", "forward_side", "retro_side"):
        return max((c for c in pool if c.side == winner.side), key=lambda c: c.sim)
    return winner
