"""bp <command>"""
import argparse, json, sys, time
from pathlib import Path


def device(a):
    if getattr(a, "sim", False):
        from .device import SimPhone
        from .strategies import scoring
        return SimPhone(int(time.time()) if a.seed is None else a.seed, scoring=scoring())
    if sys.platform != "darwin":
        raise SystemExit("Controlling iPhone Mirroring needs macOS. Use --sim for the simulated phone.")
    from .mac import MacPhone
    return MacPhone()


def cmd_doctor(a):
    from . import native as nt, strategies as S
    ok = True

    def line(name, good, fix=""):
        nonlocal ok; ok &= bool(good); print(("ok    " if good else "FAIL  ") + name + ("" if good else f"  -> {fix}"))
    line(f"solver library {nt.LIB.name}", True)
    s = S.champion(); t = time.perf_counter(); nt.solve(s.compile(), 0, [1, 3, 7], budget_ms=120); print(f"      champion {s.id}: {1000 * (time.perf_counter() - t):.0f} ms for a cold plan")
    if sys.platform != "darwin":
        print("skip  macOS checks (not on a Mac)"); return
    try:
        from . import mac
        pr = mac.permissions()
    except ImportError as e:
        line("pyobjc", False, f"run ./install.sh ({e})"); raise SystemExit(1)
    line("Screen Recording permission", pr["screen_recording"], "System Settings > Privacy & Security > Screen Recording: enable your terminal, then restart it")
    line("Accessibility permission", pr["accessibility"], "System Settings > Privacy & Security > Accessibility: enable your terminal, then restart it")
    if not all(pr.values()):
        mac.request_permissions()
    w = mac.find_window(); line("iPhone Mirroring window", w, "open iPhone Mirroring and keep it visible")
    if w and pr["screen_recording"]:
        import cv2
        from . import vision as V
        from .paths import RUNS
        d = mac.MacPhone(); ts = []
        for _ in range(10):
            t = time.perf_counter(); img = d.grab(); ts.append(1000 * (time.perf_counter() - t) )
        print(f"      capture {img.shape[1]}x{img.shape[0]} px of {w['w']:.0f}x{w['h']:.0f} pt, median {sorted(ts)[5]:.0f} ms, backend {'ScreenCaptureKit' if d.cap else 'screencapture (slow)'}")
        r = V.read(img); RUNS.mkdir(exist_ok=True); cv2.imwrite(str(RUNS / "doctor.png"), V.annotate(img, r))
        line("board recognised", r.ok, f"start a game first; saw: {r.issues} (see runs/doctor.png)")
    raise SystemExit(0 if ok else 1)


def cmd_play(a):
    from . import strategies as S
    from .bot import Bot
    from .recorder import Recorder
    s = S.load(a.strategy) if a.strategy else S.champion(); rec = Recorder(dict(strategy=s.id, sim=a.sim, observe=a.observe, scoring=S.scoring().__dict__), video=not a.no_video)
    b = Bot(device(a), s, rec, observe=a.observe, budget_ms=a.budget, max_moves=a.moves, wait_s=600, say=lambda m: print(m, flush=True))
    print(f"Bot is running with {s.id}.", flush=True)
    try:
        why = b.run()
    except KeyboardInterrupt:
        why = "Ctrl-C"; rec.close(why)
    print(f"{why}. score {b.st.score}, placed {b.st.placed}, failed {b.st.failed}. Recording: {rec.dir}")


def cmd_calibrate(a):
    """Real placements, reporting measured control accuracy."""
    from .bot import Bot
    from .recorder import Recorder, events
    rec = Recorder(dict(calibration=True, sim=a.sim)); b = Bot(device(a), None, rec, max_moves=a.moves, wait_s=600, say=lambda m: print(m, flush=True)); why = b.run()
    mv = [e for e in events(rec.dir) if e["kind"] == "move"]; good = sum(e["ok"] for e in mv); print(why)
    print(f"placements verified: {good}/{len(mv)}   learned piece-minus-cursor offset (cells): dx {b.cal.dx:+.2f} dy {b.cal.dy:+.2f} gain {b.cal.gain:.2f}")
    if mv:
        print(f"median move time {sorted(e['move_s'] for e in mv)[len(mv) // 2]:.2f} s, median servo steps {sorted(e['drag']['iterations'] for e in mv)[len(mv) // 2]}")
    print("control target (>=99/100): " + ("MET" if good >= 99 and good >= .99 * len(mv) else f"not shown yet; run ./bp calibrate --moves 100 over several games"))


def cmd_coach(a):
    from .analyze import Coach, apply_learning
    from .recorder import Recorder
    d = device(a); rec = Recorder(dict(coach=True)); c = Coach(); print("Watching you play. Ctrl-C to finish.")
    try:
        while not d.stop_requested() and c.final is None:
            img = d.grab(); rec.frame(img, d.now()); c.push(img, d.now()); d.sleep(.03)
    except KeyboardInterrupt:
        pass
    finally:
        r = c.report(); (rec.dir / "coach.json").write_text(json.dumps(r)); rec.close("coach finished")
    print(f"{len(r['moves'])} moves reconstructed, {r['gaps']} gaps. {rec.dir}"); a.no_learn or apply_learning(r, rec.dir.name)


def cmd_replay(a):
    from .analyze import apply_learning, replay_video
    from .rules import show
    r = replay_video(a.video, a.step, annotate=a.annotate)
    for m in r["moves"]:
        print(f"{show(m['shape'], True):14} row {m['pos'] // 8 + 1} col {m['pos'] % 8 + 1}  lines {m['predicted_lines']}  score {m['score_before']} -> {m['score_after']}")
    if a.learn:
        apply_learning(r, Path(a.video).name)


def cmd_analyze(a):
    from .analyze import apply_learning, fit_scoring, session_moves, session_trays
    from .recorder import events, sessions
    for d in [Path(p) for p in a.sessions] or sessions():
        evs = events(d); mv = session_moves(evs); meta = json.loads((d / "meta.json").read_text())
        if (d / "coach.json").exists() or meta.get("sim") and not a.include_sim:
            print(f"{d.name}: {'coach data, learned when recorded' if (d / 'coach.json').exists() else 'simulated, never used for learning'}"); continue
        bad = [e for e in mv if not e["ok"]]; print(f"{d.name}: {len(mv)} moves, {len(bad)} failed {dict((w, sum(e['failure'] == w for e in bad)) for w in {e['failure'] for e in bad})}")
        apply_learning(dict(moves=mv, trays=session_trays(evs)), d.name)
    from .paths import DATA
    f = DATA / "scoring_evidence.json"
    for n, v in (fit_scoring(json.loads(f.read_text())) if f.exists() else {}).items():
        print(f"  {n} line(s): bonus {v['bonus']} from {v['observations']} observation(s) {'CONFIRMED' if v['confirmed'] else 'unconfirmed ' + str(v['seen'])}")


def cmd_train(a):
    from . import bench, strategies as S, train
    c = S.champion()
    if a.method == "cem":
        s = train.cem(a.minutes)
    else:
        block = 1 + S._champ()["trials"]
        s = train.td(a.minutes, warm=None if a.fresh or c.eval != 2 else c.network, seed_block=block, alpha=1. if a.fresh or c.eval != 2 else .3)
        if c.eval == 2:
            s = c.but(network=s.network, training=s.training)
    bench.try_promote(s, a.games)


def cmd_bench(a):
    from . import bench, strategies as S
    ss = S.baselines() + S.hand_strategies() + [S.champion()] if not a.strategies else [S.load(x) for x in a.strategies]
    out = bench.compare(ss, a.games, profile=a.profile, max_moves=a.moves); print("\n" + bench.table([(s.name, st) for s, _, st in out]))
    for s, r, _ in out[:-1]:
        print(f"{out[-1][0].name} vs {s.name}: {bench.paired(r, out[-1][1])}")


def cmd_versions(a):
    from . import strategies as S
    if a.rollback:
        print("champion is now", S.rollback() or "unchanged (nothing to roll back to)")
    c = S.champion().id
    for s in S.versions():
        print("*" if s.id == c else " ", s.id, s.training.get("method", "hand"), {k: s.stats[k] for k in ("games", "mean", "median", "p10", "high", "decision_ms_mean") if k in s.stats})


def cmd_export(a):
    from .paths import RUNS
    from .recorder import export, sessions
    d = [Path(p) for p in a.sessions] or sessions()[-a.last:]
    RUNS.mkdir(exist_ok=True); print(export(d, a.out or RUNS / f"claude-review-{time.strftime('%Y%m%d-%H%M%S')}.zip"))


def cmd_panel(a):
    from .panel import serve
    serve(lambda: device(a), a.port).serve_forever()


def main():
    p = argparse.ArgumentParser(prog="bp"); sp = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help, sim=False):
        q = sp.add_parser(name, help=help); q.set_defaults(fn=fn)
        if sim:
            q.add_argument("--sim", action="store_true", help="simulated phone"); q.add_argument("--seed", type=int)
        return q
    add("doctor", cmd_doctor, "check solver, permissions, window, recognition")
    add("panel", cmd_panel, "control panel", True).add_argument("--port", type=int, default=8765)
    q = add("play", cmd_play, "play one game", True); q.add_argument("--observe", action="store_true"); q.add_argument("--strategy"); q.add_argument("--budget", type=float, default=120); q.add_argument("--moves", type=int); q.add_argument("--no-video", action="store_true")
    add("calibrate", cmd_calibrate, "measure drag accuracy with real placements", True).add_argument("--moves", type=int, default=10)
    add("coach", cmd_coach, "learn from your own play", True).add_argument("--no-learn", action="store_true")
    q = add("replay", cmd_replay, "read a gameplay video"); q.add_argument("video"); q.add_argument("--step", type=int, default=1); q.add_argument("--annotate"); q.add_argument("--learn", action="store_true")
    q = add("analyze", cmd_analyze, "learn from recorded sessions"); q.add_argument("sessions", nargs="*"); q.add_argument("--include-sim", action="store_true")
    q = add("train", cmd_train, "offline training, then champion challenge"); q.add_argument("--minutes", type=float, default=15); q.add_argument("--method", choices=["td", "cem"], default="td"); q.add_argument("--fresh", action="store_true"); q.add_argument("--games", type=int, default=1000)
    q = add("bench", cmd_bench, "compare strategies on held-out games"); q.add_argument("strategies", nargs="*"); q.add_argument("--games", type=int, default=1000); q.add_argument("--moves", type=int, default=200); q.add_argument("--profile", default="mixed", choices=["mixed", "belief", "uniform", "large"])
    add("versions", cmd_versions, "list strategy versions").add_argument("--rollback", action="store_true")
    q = add("export", cmd_export, "Claude Review ZIP"); q.add_argument("sessions", nargs="*"); q.add_argument("--last", type=int, default=3); q.add_argument("--out")
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
