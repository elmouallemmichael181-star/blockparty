"""Strategy definitions and the persistent, versioned champion store."""
import dataclasses, hashlib, json, os, time
from dataclasses import dataclass, field
import numpy as np
from . import native as nt
from .paths import DATA
from .rules import HYPOTHESES

STORE = DATA / "strategies"
CHAMPION = DATA / "champion.json"
HAND = dict(filled=-4, edges=-3, holes=-4, dead_ends=-1, no_3x3=-15, no_line5=-8, no_2x3=-8, no_bigL=-3, p_stuck=-60, mobility=10)


@dataclass
class Strategy:
    name: str
    kind: int = 4
    eval: int = 0                     # 0 points only, 1 linear, 2 value network
    K: int = 0
    M: int = 0
    beam: int = 0
    time_aware: bool = False
    gamma: float = .97
    death: float = 500.
    combo_bonus: float = 0.
    weights: dict = field(default_factory=dict)
    network: str = ""                 # file in STORE
    training: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    created: float = 0.
    parent: str = ""

    @property
    def id(self):
        d = {k: v for k, v in dataclasses.asdict(self).items() if k not in ("stats", "created", "parent", "training")}
        return f"{self.name}-{hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]}"

    def compile(self):
        """-> engine struct; loads the network when needed (the engine holds one at a time)."""
        if self.eval == 2:
            nt.set_ntuple(np.load(STORE / self.network)["w"])
        w = (nt.ct.c_double * 16)(*[self.weights.get(f, 0.) for f in nt.FEATURES])
        return nt.Strat(self.kind, self.eval, self.K, self.M, self.beam, int(self.time_aware), self.gamma, self.death, self.combo_bonus, w)

    def but(self, **kw):
        return dataclasses.replace(self, stats={}, created=0., parent=self.id, **kw)


def baselines():
    return [Strategy("random", kind=0), Strategy("first-fit", kind=1), Strategy("greedy-lines", kind=2), Strategy("basic-heuristic", kind=3)]


def hand_strategies():
    surv = {k: v * 3 for k, v in HAND.items()}
    return [Strategy("greedy-tray"), Strategy("survival-first", eval=1, weights=surv, death=3000),
            Strategy("combo-focused", eval=1, weights={**HAND, "near_full_lines": 3}, combo_bonus=15),
            Strategy("balanced", eval=1, weights=HAND)]


def save_network(w, tag):
    STORE.mkdir(parents=True, exist_ok=True)
    f = f"{tag}-{hashlib.sha1(w.tobytes()).hexdigest()[:8]}.npz"
    np.savez_compressed(STORE / f, w=w)
    return f


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def save(s):
    s.created = s.created or time.time()
    _write(STORE / f"{s.id}.json", {"id": s.id, **dataclasses.asdict(s)})
    return s.id


def load(sid):
    d = json.loads((STORE / f"{sid}.json").read_text())
    d.pop("id")
    return Strategy(**d)


def versions():
    return sorted((load(p.stem) for p in STORE.glob("*.json")), key=lambda s: s.created)


def _champ():
    return json.loads(CHAMPION.read_text()) if CHAMPION.exists() else {"current": None, "history": [], "trials": 0}


def champion():
    c = _champ()["current"]
    return load(c) if c else hand_strategies()[-1]


def next_trial():
    """Every promotion attempt gets fresh held-out seeds, so repeated attempts can't overfit one set."""
    c = _champ(); c["trials"] += 1; _write(CHAMPION, c)
    return c["trials"]


def promote(s, evidence):
    save(s); c = _champ()
    c["history"].append({"from": c["current"], "to": s.id, "at": time.time(), "evidence": evidence})
    c["current"] = s.id; _write(CHAMPION, c)


def rollback():
    c = _champ()
    prev = next((h["from"] for h in reversed(c["history"]) if h["to"] == c["current"] and h["from"]), None)
    if not prev:
        return None
    c["history"].append({"from": c["current"], "to": prev, "at": time.time(), "evidence": "manual rollback"})
    c["current"] = prev; _write(CHAMPION, c)
    return prev


def scoring():
    """Active scoring model. Clear bonuses stay a hypothesis until `bp analyze` confirms them."""
    f = DATA / "scoring.json"
    if f.exists():
        from .rules import Scoring
        return Scoring(**json.loads(f.read_text()))
    return HYPOTHESES["quadratic"]          # 10 for one line and 90 for three were seen in the first live game; also the default of rules.Scoring and engine/bp.cpp


nt.set_rules(scoring())
