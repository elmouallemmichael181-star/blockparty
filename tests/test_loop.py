"""Whole closed loop on the simulated phone (virtual time), including faults."""
import json
import numpy as np
import pytest
from blockparty import rules as R, strategies as S
from blockparty.analyze import Coach, fit_scoring, reconstruct, session_moves
from blockparty.bot import Bot
from blockparty.device import SimPhone
from blockparty.drag import Calibration
from blockparty.recorder import Recorder, events, export

HAND = S.hand_strategies()[-1]


def play(dev, tmp_path=None, **kw):
    rec = Recorder({}, video=kw.pop("video", False), root=tmp_path) if tmp_path else None
    b = Bot(dev, HAND, rec, **kw); return b, b.run(), rec


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("lift,gain,lag,width", [(1.7, 1., .05, 640), (0., 1., .01, 480), (2.6, 1.5, .08, 720)])
def test_hundred_percent_placement(seed, lift, gain, lag, width):
    """12 configurations x 10 = 120 drops with unknown offsets, gains, lags and window sizes."""
    d = SimPhone(seed, width, lift, gain, lag); b, why, _ = play(d, max_moves=10)
    assert why in ("move limit", "game over") and b.st.failed == 0 and d.rejects == 0
    assert abs(b.cal.dy + lift) < .2 and abs(b.cal.gain - gain) < .12          # hidden physics recovered


def test_full_game_to_clock(tmp_path):
    d = SimPhone(5, duration=20); b, why, rec = play(d, tmp_path, video=True)
    assert why == "game over" and b.final == int(d.game.score) and b.st.failed == 0
    ev = events(rec.dir); assert ev[-1]["kind"] == "end" and (rec.dir / "video.mp4").stat().st_size > 1000
    fit = fit_scoring(session_moves(ev)); assert fit                          # bonuses are read only once the score stopped counting
    for n, v in fit.items():
        assert v["bonus"] == d.game.scoring.line[n] and v["consistent"]
    z = export([rec.dir], tmp_path / "x.zip"); assert z.stat().st_size > 1000


def test_lost_drops_are_detected_and_retried():
    d = SimPhone(2, faults=["lost_drop"]); b, why, _ = play(d, max_moves=8)
    assert why == "move limit" and b.st.failed == d.rejects >= 2 and "drop rejected" in " ".join(b.st.log)


def test_unexpected_screen_stops_without_clicking():
    d = SimPhone(3, faults=["popup"]); b, why, _ = play(d)
    n = d.presses; assert "perception unreliable" in why and n == 5


def test_window_disappears():
    b, why, _ = play(SimPhone(3, faults=["vanish"])); assert "device lost" in why


def test_emergency_stop_mid_drag_releases_button():
    d = SimPhone(4); real, n = d.move, [0]

    def move(x, y):
        n[0] += 1; d.stop = n[0] > 4 or d.stop; real(x, y)
    d.move = move; b, why, _ = play(d)
    assert "emergency stop" in why and d.held is None and d.presses <= 2


def test_piece_not_picked_up_never_drops():
    d = SimPhone(4); d.down = lambda x, y: setattr(d, "presses", d.presses + 1)
    b, why, _ = play(d); assert "failures" in why and 2 <= d.presses <= 5 and d.game.score == 0


def test_resize_during_session():
    d = SimPhone(6); b = Bot(d, HAND, max_moves=3); assert b.run() == "move limit"
    e = SimPhone(6, width=500); e.game, e.cells, e.tray_col = d.game, d.cells, d.tray_col
    b.dev = e; b.max_moves = 6; b.stop = False; assert b.run() == "move limit" and b.st.failed == 0


def test_observe_only_never_touches():
    d = SimPhone(1); b = Bot(d, HAND, observe=True); slow = d.sleep

    def sleep(s):
        slow(s); b.stop = d.t > 2
    d.sleep = sleep; b.run(); assert d.presses == 0 and "advice" in b.st.move


def test_reconstruct_and_coach():
    a = (0, (1, 3, None)); assert reconstruct(a, (0b110, (1, None, None))) == (1, 1, 0)
    assert reconstruct(a, a) is None and reconstruct(a, (0b1, (1, None, None))) == "gap"
    d = SimPhone(7); c = Coach(); b = Bot(d, HAND, max_moves=6); g = d.grab; b.expected = lambda *a: None      # a person waits for the board to settle

    def grab():
        im = g(); c.push(im, d.t); return im
    d.grab = grab; b.run(); r = c.report(); assert len(r["moves"]) >= 5 and r["gaps"] == 0


def test_panel_requires_token():
    import threading, urllib.error, urllib.request
    from blockparty.panel import serve
    s = serve(lambda: SimPhone(1), 0, False); threading.Thread(target=s.serve_forever, daemon=True).start()
    base, tok = s.url.split("#"); req = lambda p, t, m="GET": urllib.request.urlopen(urllib.request.Request(base + p, headers={"X-Token": t}, method=m))
    with pytest.raises(urllib.error.HTTPError):
        req("do/start", "x", "POST")
    assert "Score" in str(json.load(req("status", tok))) and json.load(req("do/estop", tok, "POST"))["message"] == "nothing running"
    s.shutdown()


def test_strategy_store_promote_and_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "STORE", tmp_path / "s"); monkeypatch.setattr(S, "CHAMPION", tmp_path / "c.json")
    from blockparty import bench
    q = lambda m: None
    S.promote(S.hand_strategies()[0], "seed"); first = S.champion().id
    assert bench.try_promote(HAND, 150, log=q)[0] and S.champion().id == HAND.id        # clearly better: promoted
    assert not bench.try_promote(S.baselines()[0], 150, log=q)[0] and S.champion().id == HAND.id
    assert S.rollback() == first and len(S.versions()) >= 2


def test_learning_updates_model_once(tmp_path, monkeypatch):
    """Learning changes parameters, needs 3 agreeing observations, and ignores a renamed duplicate."""
    from blockparty import analyze as A
    monkeypatch.setattr(A, "DATA", tmp_path); monkeypatch.setattr(A, "OBS_FILE", tmp_path / "o.json"); (tmp_path / "o.json").write_text('{"counts":{}}')
    mv = lambda i, n, d: dict(shape=3, pos=i, board=i, predicted_lines=n, score_before=0, score_after=2 + d, ok=True)
    r = dict(moves=[mv(0, 1, 7), mv(1, 1, 7), mv(2, 2, 25)], trays=[[1, 3, 3]]); q = lambda m: None
    assert A.apply_learning(r, "a.mov", q) and not (tmp_path / "scoring.json").exists()
    assert json.loads((tmp_path / "o.json").read_text())["counts"] == {"X": 1, "XX": 2}
    assert not A.apply_learning(r, "renamed.mov", q)
    A.apply_learning(dict(moves=[mv(5, 1, 7), mv(6, 2, 25), mv(7, 2, 25)], trays=[]), "b.mov", q)
    assert json.loads((tmp_path / "scoring.json").read_text())["line"][:3] == [0, 7, 25]
    assert not A.fit_scoring([mv(0, 1, 7), mv(1, 1, 7), mv(2, 1, 9)])[1]["confirmed"]             # streak-like disagreement


def test_waits_for_game_without_touching():
    d = SimPhone(1); d.popup = True; slow, said = d.sleep, []

    def sleep(s):
        slow(s); assert d.presses == 0 or not d.popup
        if d.t > 15: d.popup = False
    d.sleep = sleep; b = Bot(d, HAND, max_moves=2, wait_s=60, say=said.append)
    assert b.run() == "move limit" and "Waiting" in said[0] and "Board found" in " ".join(said) and "ok" in said[-1]
    e = SimPhone(1); e.popup = True; assert Bot(e, HAND, wait_s=3).run() == "no game board appeared" and e.presses == 0


@pytest.mark.parametrize("seed", [0, 3])
def test_plays_fast_without_misplacing(seed, monkeypatch):
    """Real-phone physics with lit-up lines, once all bonuses are known: no waiting for animations."""
    sc = R.Scoring("q", 1., [10. * n * n for n in range(17)], known=list(range(1, 17))); monkeypatch.setattr(S, "scoring", lambda: sc)
    d = SimPhone(seed, 590, scoring=sc, duration=25); b, why, _ = play(d)
    assert b.st.failed == 0 == d.rejects and b.st.placed > 40, (b.st.placed, b.st.log)


def test_unreadable_moment_is_waited_out():
    d = SimPhone(3); real, t = d.grab, [0]

    def grab():
        t[0] += 1
        im = real()
        if 40 < t[0] < 300:                                 # something covers a tray piece for a while
            q = im[int(d.g.y + 9.2 * d.g.p):int(d.g.y + 10.5 * d.g.p), int(d.g.x + 5.6 * d.g.p):int(d.g.x + 7.4 * d.g.p)]
            q[:] = np.random.default_rng(1).integers(0, 255, q.shape)
        return im
    d.grab = grab; b, why, _ = play(d, max_moves=8)
    assert why == "move limit" and b.st.placed == 8
