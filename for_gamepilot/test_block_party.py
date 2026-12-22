"""Block Party inside the real engine (practice simulator), and its self-learning."""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

os.environ["BP_HOME"] = tempfile.mkdtemp(prefix="bp_test_")        # never the user's learned data

from gamepilot.config import Settings  # noqa: E402
from gamepilot.db import Database  # noqa: E402
from gamepilot.engine import Engine  # noqa: E402
from gamepilot.games import registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def engine(data_dir):
    db = Database()
    e = Engine(db, Settings(), registry.GameRegistry(db))
    yield e
    if e.status_name in ("running", "paused"):
        e.stop("teardown")


def until(f, s):
    t = time.time()
    while time.time() - t < s:
        if f(): return True
        time.sleep(.05)
    return False


def test_listed_next_to_the_other_games_and_plays(engine):
    ids = {p["id"] for p in engine.registry.profiles()}; assert {"block_party", "brick_breaker", "tap_basketball"} <= ids
    engine.select_game("block_party"); engine.start("autonomous", "simulator")
    assert until(lambda: engine.strategy.stats.get("placed", 0) >= 8, 40), (engine.status()["strategy_stats"], [x["msg"] for x in list(engine.logs)[-15:]])
    st = engine.status(); assert engine.strategy.stats["failed"] == 0 and st["observation"]["score"] and not st["guard"]["blocked"]
    # pause in the middle, resume, keep playing
    engine.pause(); time.sleep(1.2); n = engine.strategy.stats["placed"]; assert not engine.input_worker.pressed
    engine.resume(); assert until(lambda: engine.strategy.stats["placed"] >= n + 4, 25), [x["msg"] for x in list(engine.logs)[-15:]]
    sid = engine.session_id; engine.stop(); s = engine.db.session(sid); assert s["score"] and s["taps"] >= 12
    ev = [json.loads(l) for l in (Path(s["recording_dir"]) / "events.jsonl").read_text().splitlines()]
    assert sum("block_party" in (e.get("info") or {}) for e in ev) >= 8 and not [e for e in engine.logs if e["level"] == "error"]


def test_emergency_stop_mid_drag(engine):
    engine.select_game("block_party"); engine.start("autonomous", "simulator")
    assert until(lambda: engine.input_worker and engine.input_worker.pressed, 20)
    engine.emergency_stop(); assert until(lambda: engine.input_worker is None, 6) and engine.status_name == "emergency"


def test_dry_run_sends_nothing(engine):
    engine.select_game("block_party"); engine.start("dry_run", "simulator"); time.sleep(3)
    assert "advice" in engine.strategy.bot.st.move and engine.source.sim.d.presses == 0


def test_game_over_ends_the_round(engine):
    engine.select_game("block_party"); engine.profile["simulator"]["game_seconds"] = 8; engine.start("autonomous", "simulator")
    assert until(lambda: any("game over detected" in x["msg"] for x in engine.logs), 25)
    assert until(lambda: engine.rounds_this_run >= 2 and engine.strategy.stats["placed"] > 6, 25)        # next game is picked up by itself


def _fake_game(folder, n=12):
    """A recorded live game: every score is the sum of cells placed, one-line clears pay 25."""
    from gamepilot.games.block_party.blockparty import rules as R
    folder.mkdir(parents=True)
    ev, board, score, mono, row = [], 0, 0, R.parse("X"), R.parse("XXXXX")
    three = R.parse("XXX")
    k = 0
    while k < n:
        for m, pos in ((row, 0), (three, 5)):
            nb, lines = R.apply(board, m, pos)
            ev.append(dict(kind="move", board=board, tray=[m, mono, mono], slot=0, pos=pos, actual=nb, ok=True,
                           predicted_lines=lines, drag=dict(score=score)))
            score += bin(m).count("1") + (25 if lines else 0)
            board = nb
            k += 1
    ev += [dict(kind="game_over", score=score), dict(kind="end")]
    (folder / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
    (folder / "meta.json").write_text("{}")


def test_learns_from_a_real_game_and_keeps_only_winners():
    from gamepilot.games.block_party.blockparty import learner, paths, strategies as S
    _fake_game(paths.RUNS / "20260101-000000-1")
    ln = learner.Learner(train_s=.5, games=8, chunk=4, idle_s=.2, quick=8, log=lambda *a, **k: None)
    before = S.champion().id
    assert ln.step() and ln.st["games"] == 1 and ln.st["pending"] == 1
    assert S.scoring().line[1] == 25                               # what a clear really paid replaced the assumption
    for _ in range(12):
        if not ln.step():
            break
    assert ln.st["rounds"] == 1 and "trial" not in ln.st and not ln.step()
    assert (S.champion().id != before) == (ln.st["improved"] == 1)
    assert learner.state()["games"] == 1                            # survives a restart
    # not while a game is on
    learner.touch_playing()
    ln.idle_s, t = 1.5, time.time()
    assert ln.wait_turn() and time.time() - t > 1


def test_learner_process_ends_with_gamepilot():
    code = ("import os,time;from gamepilot.games.block_party.blockparty import learner;"
            "p=learner.spawn();time.sleep(3);print(p.pid, p.poll(), flush=True)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.split()
    assert out[1] == "None", "learner should still be running while its parent is"
    assert until(lambda: not _alive(int(out[0])), 15)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] != "Z"
    except OSError:
        return True
