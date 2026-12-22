"""Block Party inside the real GamePilot engine. Needs its source: GAMEPILOT_SRC=/path/to/brickbreaker"""
import json, os, sys, time
from pathlib import Path
import pytest

SRC = os.environ.get("GAMEPILOT_SRC")
pytestmark = pytest.mark.skipif(not SRC, reason="set GAMEPILOT_SRC to the GamePilot source folder")
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("GAMEPILOT_DATA", str(tmp_path)); monkeypatch.syspath_prepend(SRC)
    from gamepilot.config import Settings
    from gamepilot.db import Database
    from gamepilot.engine import Engine
    from gamepilot.games import registry
    registry._PLUGIN_CACHE.clear()
    p = tmp_path / "plugins" / "block_party"; p.mkdir(parents=True); (p / "__init__.py").write_text("from blockparty.gamepilot_plugin import Plugin\n")
    g = tmp_path / "games" / "block_party"; g.mkdir(parents=True); (g / "profile.json").write_text((ROOT / "gamepilot_profile" / "profile.json").read_text())
    db = Database(); e = Engine(db, Settings(), registry.GameRegistry(db)); yield e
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
