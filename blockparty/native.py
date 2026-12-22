"""ctypes bridge to the compiled engine (built on demand)."""
import ctypes as ct, hashlib, os, platform, subprocess
import numpy as np
from .paths import DATA, HOME, ROOT
from .rules import Scoring
from .shapes import MASKS, belief

SRC = ROOT / "engine" / "bp.cpp"
LIB = (DATA if HOME else ROOT / "engine") / f"libbp-{platform.system().lower()}-{platform.machine()}-{hashlib.sha1(SRC.read_bytes()).hexdigest()[:8]}.so"
FEATURES = ["filled", "edges", "holes", "dead_ends", "regions", "largest_region", "no_3x3", "n_3x3", "no_line5",
            "n_line5", "no_2x3", "no_bigL", "near_full_lines", "line_fill_sq", "mobility", "p_stuck"]


class Strat(ct.Structure):
    _fields_ = [("kind", ct.c_int32), ("eval", ct.c_int32), ("K", ct.c_int32), ("M", ct.c_int32), ("beam", ct.c_int32),
                ("timeAware", ct.c_int32), ("gamma", ct.c_double), ("death", ct.c_double), ("comboBonus", ct.c_double),
                ("w", ct.c_double * 16)]


class Plan(ct.Structure):
    _fields_ = [("board", ct.c_uint64), ("pts", ct.c_double), ("value", ct.c_double), ("total", ct.c_double),
                ("n", ct.c_int32), ("lines", ct.c_int32), ("dead", ct.c_int32), ("slot", ct.c_int8 * 3), ("pos", ct.c_int8 * 3)]

    @property
    def moves(self):
        return [(self.slot[i], self.pos[i]) for i in range(self.n)]


class Result(ct.Structure):
    _fields_ = [("score", ct.c_double), ("meanMs", ct.c_double), ("maxMs", ct.c_double), ("pieces", ct.c_int32),
                ("lines", ct.c_int32), ("multi", ct.c_int32), ("dead", ct.c_int32)]


def build(force=False):
    if not force and LIB.exists():
        return LIB
    cxx = os.environ.get("CXX", "clang++" if platform.system() == "Darwin" else "g++")
    tmp = LIB.with_suffix(f".{os.getpid()}.tmp")
    subprocess.run([cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden", "-pthread",
                    "-mcpu=native" if platform.machine() == "arm64" else "-march=native", str(SRC), "-o", str(tmp)], check=True)
    os.replace(tmp, LIB)
    return LIB


_lib = ct.CDLL(str(build()))
P = ct.POINTER
_u64p, _dp, _fp = P(ct.c_uint64), P(ct.c_double), P(ct.c_float)
for _n, _r, _a in [
    ("bp_nf", ct.c_int, []), ("bp_nt", ct.c_int, []), ("bp_set_rules", None, [ct.c_double, _dp]),
    ("bp_set_catalog", ct.c_int, [_u64p, _dp, ct.c_int]), ("bp_set_ntuple", None, [_fp]), ("bp_get_ntuple", None, [_fp]),
    ("bp_td_state", None, [_fp, _fp, ct.c_int]), ("bp_fits", ct.c_uint64, [ct.c_uint64, ct.c_uint64]), ("bp_apply", ct.c_uint64, [ct.c_uint64, ct.c_uint64, ct.c_int, P(ct.c_int)]),
    ("bp_features", None, [ct.c_uint64, _dp]), ("bp_eval", ct.c_double, [P(Strat), ct.c_uint64]),
    ("bp_solve", ct.c_int, [P(Strat), ct.c_uint64, _u64p, ct.c_int, ct.c_int, ct.c_uint64, ct.c_double, P(Plan), ct.c_int, _u64p]),
    ("bp_play", None, [P(Strat), _u64p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, P(Result)]),
    ("bp_td_train", ct.c_double, [P(Strat), ct.c_uint64, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_double])]:
    getattr(_lib, _n).restype, getattr(_lib, _n).argtypes = _r, _a
assert _lib.bp_nf() == 16
NT = _lib.bp_nt()
PROFILES = {"belief": 0, "uniform": 1, "large": 2, "mixed": 3}
THREADS = os.cpu_count() or 4


def set_rules(s: Scoring):
    _lib.bp_set_rules(s.per_cell, (ct.c_double * 17)(*s.line))


def set_catalog(masks=None, weights=None):
    masks, weights = masks or MASKS, weights or belief()
    assert _lib.bp_set_catalog((ct.c_uint64 * len(masks))(*masks), (ct.c_double * len(masks))(*weights), len(masks)) == 0


def set_ntuple(a):
    a = np.ascontiguousarray(a, np.float32)
    assert a.size == NT, "value network size mismatch"
    _lib.bp_set_ntuple(a.ctypes.data_as(_fp))


def get_ntuple():
    a = np.zeros(NT, np.float32)
    _lib.bp_get_ntuple(a.ctypes.data_as(_fp))
    return a


def fits(board, mask):
    return _lib.bp_fits(mask, board)


def apply(board, mask, pos):
    n = ct.c_int()
    return _lib.bp_apply(board, mask, pos, n), n.value


def features(board):
    f = (ct.c_double * 16)()
    _lib.bp_features(board, f)
    return list(f)


def solve(strat, board, masks, moves_left=10**6, seed=1, budget_ms=0.0, cap=8):
    """-> (plans best first, leaves examined). masks may contain only pieces still in the tray."""
    out, nodes = (Plan * cap)(), ct.c_uint64()
    k = _lib.bp_solve(strat, board, (ct.c_uint64 * len(masks))(*masks), len(masks), moves_left, seed, budget_ms, out, cap, nodes)
    if k < 0:
        raise ValueError(f"solver rejected input ({k})")
    return list(out[:k]), nodes.value


def play(strat, seeds, profile="mixed", max_moves=300, threads=None):
    n = len(seeds)
    out = (Result * n)()
    _lib.bp_play(strat, (ct.c_uint64 * n)(*seeds), n, PROFILES[profile], max_moves, threads or THREADS, out)
    if any(r.dead < 0 for r in out):
        raise AssertionError("engine generated an illegal move")
    return np.array([(r.score, r.pieces, r.lines, r.multi, r.dead, r.meanMs, r.maxMs) for r in out],
                    dtype=[(k, float) for k in ("score", "pieces", "lines", "multi", "dead", "ms", "max_ms")])


def td_train(strat, seed0, rounds, per_round, profile="mixed", max_moves=300, alpha=1.0, threads=None):
    return _lib.bp_td_train(strat, seed0, rounds, per_round, PROFILES[profile], max_moves, threads or THREADS, alpha)



def td_state(e=None, a=None):
    """Read (no arguments) or restore the per-weight step-size memory of td_train."""
    put = e is not None
    e, a = (np.ascontiguousarray(x, np.float32).copy() if put else np.zeros(NT, np.float32) for x in (e, a))
    assert e.size == a.size == NT
    _lib.bp_td_state(e.ctypes.data_as(_fp), a.ctypes.data_as(_fp), int(put))
    return e, a


set_catalog()
