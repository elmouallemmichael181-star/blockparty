"""Offline learning. Both learners change real parameters and are judged on validation games."""
import time
import numpy as np
from . import native as nt, strategies as S
from .bench import TRAIN, VALID, evaluate, seeds


def cem(minutes=8, pop=24, games=32, threads=None, seed=0, log=print):
    """Cross-entropy (evolutionary) optimisation of the linear evaluation weights."""
    rng = np.random.default_rng(seed); end = time.time() + 60 * minutes
    mu = np.array([S.HAND.get(f, 0.) for f in nt.FEATURES]); sd = np.maximum(np.abs(mu) * .5, 2.)
    mk = lambda w, death=300.: S.Strategy("balanced-cem", eval=1, weights={k: round(float(v), 3) for k, v in zip(nt.FEATURES, w)}, death=death)
    vs, g = seeds(VALID, 200), 0
    best = (evaluate(mk(mu), vs, threads=threads)[1]["mean"], mu.copy()); log(f"start validation mean {best[0]:.0f}")
    while time.time() < end:
        sd_ = seeds(TRAIN, games, 100 + g)
        W = rng.normal(mu, sd, (pop, len(mu))); W[0] = mu
        f = [nt.play(mk(w).compile(), sd_, threads=threads)["score"].mean() for w in W]
        el = W[np.argsort(f)[::-1][:pop // 4]]
        mu, sd = .3 * mu + .7 * el.mean(0), .3 * sd + .7 * el.std(0) + .3 / (1 + g / 5); g += 1
        if g % 4 == 0 or time.time() >= end:
            v = evaluate(mk(mu), vs, threads=threads)[1]["mean"]
            log(f"gen {g} train {np.mean(sorted(f)[-6:]):.0f} validation {v:.0f}")
            if v > best[0]:
                best = (v, mu.copy())
    s = mk(best[1]); s.training = dict(method="cem", generations=g, pop=pop, games=games, validation_mean=best[0], scoring=S.scoring().name)
    S.save(s); log("saved " + s.id)
    return s


def td(minutes=8, gamma=.97, warm=None, threads=None, seed_block=0, alpha=1., name="value-net", profile="mixed", log=print):
    """Self-play TD learning of an n-tuple value network (76 table look-ups per board)."""
    end = time.time() + 60 * minutes; nt.set_ntuple(np.load(S.STORE / warm)["w"] if warm else np.zeros(nt.NT, np.float32))
    st = nt.Strat(4, 2, 0, 0, 0, 0, gamma, 0., 0.); best, games, avg, k = (-1, None), 0, None, 0
    vs = seeds(VALID, 200)
    while time.time() < end:
        tr = nt.td_train(st, TRAIN + 10**8 * (1 + seed_block) + games, 16, 32, profile, alpha=alpha, threads=threads); games += 512; k += 1
        w = nt.get_ntuple(); avg = w.copy() if avg is None else .7 * avg + .3 * w      # weight averaging damps TD noise
        if k % 4 == 0 or time.time() >= end:
            for tag, x in (("last", w), ("avg", avg)):
                nt.set_ntuple(x); v = nt.play(st, vs, threads=threads)["score"].mean()
                log(f"games {games} train {tr:.0f} validation[{tag}] {v:.0f}")
                if v > best[0]:
                    best = (v, x.astype(np.float32).copy())
            nt.set_ntuple(w)
    s = S.Strategy(name, eval=2, gamma=gamma, death=0., network=S.save_network(best[1], name),
                   training=dict(method="td-ntuple", games=games, gamma=gamma, warm=warm, validation_mean=round(float(best[0]), 1), scoring=S.scoring().name))
    S.save(s); log("saved " + s.id)
    return s
