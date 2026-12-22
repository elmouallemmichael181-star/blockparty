"""Self-improvement without anyone typing a command. Runs as a low-priority process next to GamePilot:

1. every finished real game is read once: which pieces came, what each clear really paid;
2. each such game earns one training round: the value network keeps training by self-play on those pieces and points;
3. the new version replaces the champion only if it wins on fresh held-out games (bench.verdict).

It works only while no game is being played, saves its progress between steps, and ends with GamePilot."""
import fcntl, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from .paths import DATA, HOME, RUNS

PLAYING, STATE, TRAINER = DATA / "playing", DATA / "learning.json", DATA / "trainer.npz"
THREADS = max(1, (os.cpu_count() or 2) // 2)
TRAIN_S, GAMES, CHUNK = 360, 600, 4 * THREADS


def state():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return dict(games=0, moves=0, rounds=0, improved=0, pending=0, status="no real games yet")


def touch_playing():
    PLAYING.touch()


def spawn():
    """Start the learner unless one is running (it holds a lock)."""
    if not HOME:
        return None
    top = Path(__file__).resolve().parents[len(__package__.split("."))]
    log = open(DATA / "learner.log", "a")
    return subprocess.Popen([sys.executable, "-m", __package__ + ".learner", str(os.getpid())], cwd=top, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                            env={**os.environ, "PYTHONPATH": str(top)})


class Learner:
    def __init__(self, alive=lambda: True, train_s=TRAIN_S, games=GAMES, chunk=CHUNK, idle_s=10., quick=600, log=print):
        from . import strategies as S
        self.S, self.alive, self.train_s, self.games, self.chunk, self.idle_s, self.quick, self.log = S, alive, train_s, games, chunk, idle_s, quick, log
        self.st = state()

    def save(self, status=None):
        if status and status != self.st.get("status"):
            self.st["status"] = status; self.log(time.strftime("%F %T ") + status, flush=True)
        self.S._write(STATE, self.st)

    def wait_turn(self):
        """Never compete with a game for the processor."""
        while self.alive():
            if not PLAYING.exists() or time.time() - PLAYING.stat().st_mtime > self.idle_s:
                return True
            time.sleep(.5)
        return False

    def read_games(self):
        from .analyze import apply_learning, session_moves, session_trays
        from .recorder import events, sessions
        seen = set(self.st.setdefault("sessions", [])); new = 0
        for d in sessions():
            if d.name in seen:
                continue
            evs = events(d)
            if not any(e["kind"] == "end" for e in evs) and time.time() - (d / "events.jsonl").stat().st_mtime < 60:
                continue                                      # still being written
            mv = session_moves(evs); good = sum(m["ok"] for m in mv)
            if mv and apply_learning(dict(moves=mv, trays=session_trays(evs)), d.name, lambda *a: None) and good >= 10:
                new += 1; self.st["games"] += 1; self.st["moves"] += good
            self.st["sessions"].append(d.name)
        if new:
            self.st["pending"] = min(3, self.st["pending"] + new); self.save(f"learned from {self.st['games']} real game(s), training next")
        return new

    def rules(self):
        from . import native as nt, shapes
        nt.set_rules(self.S.scoring()); nt.set_catalog()
        return "belief" if sum(shapes.observed().values()) >= 300 else "mixed"      # enough real pieces: train on their real mix

    def train(self):
        """One round of self-play training. Rounds build on each other (trainer.npz), whether or not the last one was
        promoted. -> id of the challenger, or None if a quick check shows no gain."""
        from . import native as nt
        from .bench import TRAIN, VALID, seeds
        S, champ, prof = self.S, self.S.champion(), self.rules()
        if champ.eval != 2:
            return None
        g = nt.Strat(4, 2, 0, 0, 0, 0, champ.gamma, 0., 0.); vs = seeds(VALID, self.quick, self.st["rounds"] % 900)

        def check(w):
            nt.set_ntuple(w); r = []
            for i in range(0, len(vs), 50):
                if not self.wait_turn():
                    raise InterruptedError
                r.append(nt.play(g, vs[i:i + 50], prof, threads=THREADS)["score"])
            return float(np.concatenate(r).mean())
        if TRAINER.exists():
            with np.load(TRAINER) as z:
                w, avg, n = z["w"], z["avg"], int(z["n"]); nt.td_state(z["e"], z["a"])
        else:                                                  # step sizes start near 0 and grow where updates agree: a strong net is not shaken up
            w = np.load(S.STORE / champ.network)["w"]; avg, n = w.copy(), 0; nt.td_state(np.zeros(nt.NT), np.full(nt.NT, 3.))
        used, n0 = 0., n; nt.set_ntuple(w)
        while used < self.train_s:
            if not self.wait_turn():
                break
            t = time.time(); nt.td_train(g, TRAIN + 10**7 + n % 10**9, 4, 32, prof, alpha=.3, threads=THREADS); n += 128
            w = nt.get_ntuple(); avg = .95 * avg + .05 * w; used += time.time() - t      # averaging removes most of the noise of the latest updates
        e, a = nt.td_state(); tmp = TRAINER.with_name("trainer.tmp.npz"); np.savez(tmp, w=w, avg=avg.astype(np.float32), e=e, a=a, n=n); os.replace(tmp, TRAINER)
        if not self.alive():
            raise InterruptedError
        base, v = check(np.load(S.STORE / champ.network)["w"]), check(avg)
        self.log(f"trained on {n - n0} more self-play games ({n} in total, {prof}): quick check {base:.0f} -> {v:.0f}", flush=True)
        if v <= base:
            return None
        net = S.save_network(avg.astype(np.float32), "value-net")
        c = champ.but(network=net, training=dict(method="td-ntuple, self-learned", games=n, warm=champ.network, profile=prof, real_games=self.st["games"], scoring=S.scoring().name))
        S.save(c); return c.id

    def step(self):
        """One resumable piece of work. -> True if there was any."""
        from . import bench
        from . import native as nt
        S, st = self.S, self.st
        if self.read_games():
            return True
        t = st.get("trial")
        if not t:
            if not st["pending"]:
                return False
            self.save("training a new version"); cid = self.train(); st["pending"] -= 1; st["rounds"] += 1
            if cid:
                st["trial"] = dict(cand=cid, champ=S.champion().id, block=S.next_trial(), a=[], b=[])
                self.save("testing the new version against the current one")
            else:
                self.save("last training round was not an improvement, kept the current version")
            return True
        prof = self.rules(); basis = [prof, S.scoring().__dict__]
        if t.setdefault("basis", basis) != basis or t["champ"] != S.champion().id:            # what we know changed: the comparison starts over
            t.update(a=[], b=[], basis=basis, champ=S.champion().id, block=S.next_trial())
        k = len(t["a"]); sd = bench.seeds(bench.TEST, self.games, t["block"])[k:k + self.chunk]
        for key, sid in (("a", t["champ"]), ("b", t["cand"])):
            r = nt.play(S.load(sid).compile(), sd, prof, threads=THREADS); t[key] += [[float(x) for x in g] for g in r.tolist()]
        if len(t["a"]) >= self.games:
            ra, rb = (np.array([tuple(g) for g in t[x]], dtype=r.dtype) for x in "ab"); d = bench.paired(ra, rb); ok = bench.verdict(d, rb["ms"].mean())
            if ok:
                S.promote(S.load(t["cand"]), dict(block=t["block"], games=len(ra), profile=prof, champion_mean=float(ra["score"].mean()), challenger_mean=float(rb["score"].mean()), paired=d))
                st["improved"] += 1
            del st["trial"]
            self.save(f"new version is better, now in use: {ra['score'].mean():.0f} -> {rb['score'].mean():.0f} points in {len(ra)} test games" if ok
                      else "new version did not beat the current one, kept the current version")
        else:
            self.save(f"testing a new version: {len(t['a'])}/{self.games} games")
        return True

    def run(self):
        while self.wait_turn():
            try:
                busy = self.step()
            except InterruptedError:
                return
            if not busy:
                time.sleep(3)


def main():
    parent = int(sys.argv[1]); lock = open(DATA / "learner.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return
    os.nice(15)
    Learner(alive=lambda: os.getppid() == parent).run()


if __name__ == "__main__":
    main()
