"""Paired evaluation on disjoint seed ranges. A seed fixes the hidden piece distribution and
every tray, so all strategies face identical games."""
import json, time
import numpy as np
from . import native as nt

TRAIN, VALID, TEST = 10**6, 2 * 10**9, 3 * 10**9


def seeds(split, n, block=0):
    return list(range(split + block * 10**6, split + block * 10**6 + n))


def evaluate(s, sd, profile="mixed", max_moves=300, threads=None):
    t = time.time(); r = nt.play(s.compile(), sd, profile, max_moves, threads)
    x = r["score"]
    stats = dict(games=len(sd), profile=profile, max_moves=max_moves, mean=x.mean(), median=np.median(x), p10=np.percentile(x, 10),
                 high=x.max(), pieces=r["pieces"].mean(), lines=r["lines"].mean(), multi_clears=r["multi"].mean(),
                 board_locked_rate=r["dead"].mean(), decision_ms_mean=r["ms"].mean(), decision_ms_max=r["max_ms"].max(), wall_s=time.time() - t)
    return r, {k: round(float(v), 3) if not isinstance(v, (str, int)) else v for k, v in stats.items()}


def paired(a, b, reps=4000, seed=0):
    """Bootstrap 95% CIs for b-a over identical games."""
    rng = np.random.default_rng(seed); n = len(a["score"]); i = rng.integers(0, n, (reps, n))
    A, B = a["score"][i], b["score"][i]
    ci = lambda d: [round(float(v), 1) for v in np.percentile(d, [2.5, 97.5])]
    return dict(mean_diff=round(float((b["score"] - a["score"]).mean()), 1), mean_ci=ci(B.mean(1) - A.mean(1)),
                median_ci=ci(np.median(B, 1) - np.median(A, 1)), p10_ci=ci(np.percentile(B, 10, axis=1) - np.percentile(A, 10, axis=1)),
                win_rate=round(float((b["score"] > a["score"]).mean()), 3), locked_diff=round(float((b["dead"] - a["dead"]).mean()), 4))


def verdict(d, ms, max_ms=400):
    """Promotion rule: mean CI above 0, median and 10th percentile not credibly worse, fast enough for live play."""
    return bool(d["mean_ci"][0] > 0 and d["median_ci"][1] >= 0 and d["p10_ci"][1] >= 0 and ms <= max_ms)


def table(rows):
    cols = ["mean", "median", "p10", "high", "pieces", "lines", "multi_clears", "board_locked_rate", "decision_ms_mean", "decision_ms_max"]
    head = "| strategy | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1)
    return head + "\n" + "\n".join(f"| {n} | " + " | ".join(f"{s[c]:.2f}" if s[c] < 10 else f"{s[c]:.0f}" for c in cols) + " |" for n, s in rows)


def compare(strats, n=1000, split=TEST, block=0, profile="mixed", max_moves=300, log=print):
    out = []
    for s in strats:
        r, st = evaluate(s, seeds(split, n, block), profile, max_moves)
        out.append((s, r, st)); log(f"{s.name:18} mean {st['mean']:.0f} median {st['median']:.0f} p10 {st['p10']:.0f} locked {st['board_locked_rate']:.3f} ms {st['decision_ms_mean']:.1f}")
    return out


def try_promote(cand, n=1000, max_ms=400, log=print):
    """Champion vs challenger on fresh held-out games, judged by verdict()."""
    from . import strategies as S
    champ, block = S.champion(), S.next_trial()
    ra, sa = evaluate(champ, seeds(TEST, n, block)); rb, sb = evaluate(cand, seeds(TEST, n, block))
    d = paired(ra, rb)
    ok = verdict(d, sb["decision_ms_mean"], max_ms)
    champ.stats, cand.stats = sa, sb
    S.save(cand)
    if S._champ()["current"]:
        S.save(champ)
    ev = {"block": block, "champion": sa, "challenger": sb, "paired": d}
    log(json.dumps({"champion": champ.id, "challenger": cand.id, "promoted": bool(ok), **d}))
    if ok:
        S.promote(cand, ev)
    return ok, ev
