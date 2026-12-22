"""Block Party as a GamePilot game. GamePilot owns the window, capture, recording, dashboard, emergency
stop and every mouse event (all pass its SafetyGuard); this module supplies vision and decisions.

The bot (bot.py / drag.py) is written as straight-line code. Here it runs as a coroutine on its own
thread, in lockstep: it only executes inside `decide()`, and its clock is the capture time of the frames."""
import threading
from gamepilot.games import base
from gamepilot.vision.types import Detection, Observation

if not hasattr(base, "DragAction"):
    raise RuntimeError("This GamePilot version cannot drag. Use the newer one from the brickbreaker project.")

from . import rules as R, strategies as S, vision as V      # noqa: E402
from .bot import Bot                                         # noqa: E402
from .device import SimPhone                                 # noqa: E402
from .paths import RUNS                                      # noqa: E402
from .recorder import Recorder                               # noqa: E402

GAP = .8            # seconds without a frame: GamePilot was paused or lost the window; plan afresh


class Vision:
    def __init__(self):
        self.geom = self.size = None; self.good = self.state_t = -1e9; self.state = "unknown"

    def start(self): pass
    def stop(self): pass
    def reset_round(self): pass
    def set_physics(self, p): pass

    def process(self, img, t, frame_index, hires=None):
        full = img if hires is None else hires
        obs = Observation(t=t, frame_index=frame_index, width=img.shape[1], height=img.shape[0]); obs.image = full
        if full.shape != self.size or (self.geom is None) or t - self.good > 1.:
            self.size, self.geom = full.shape, V.find_board(full) or (self.geom if full.shape == self.size else None)
        rd = V.read(full, self.geom) if self.geom else V.Reading()
        state = {"play": "playing", "game_over": "game_over"}.get(rd.screen, "unknown")
        if state != "unknown":
            self.state, self.state_t = state, t
            if rd.ok or state == "game_over":
                self.good = t
        elif t - self.state_t < .5:
            state = self.state                                # one unreadable frame is not a change of screen
        obs.state, obs.reading = state, rd
        obs.confidence = obs.state_confidence = 0. if state == "unknown" else 1. if rd.ok else .7
        if rd.score is not None:
            obs.score, obs.score_confidence = rd.score, .9
        if rd.time_left is not None:
            obs.timer, obs.timer_confidence = float(rd.time_left), .9
        k = img.shape[1] / full.shape[1]
        for i, p in enumerate(rd.tray):
            if p:
                obs.detections.append(Detection(f"piece {i + 1}", p.center[0] * k, p.center[1] * k, 1.3 * rd.geom.p * k, 1.3 * rd.geom.p * k, 1., {"grey": p.grey, "shape": R.show(p.mask, True)}))
        obs.extra["board"] = R.show(rd.board)
        return obs


class _LockstepDevice:
    """What bot.py sees as the phone. sleep()/grab() hand control back until the next frame."""

    def __init__(self, simulated):
        self.cv, self.turn, self.killed, self.simulated = threading.Condition(), "engine", False, simulated
        self.img, self.t, self.fresh, self.out, self.last = None, 0., False, [], (0, 0)

    def _yield(self):
        self.fresh = False
        with self.cv:
            self.turn = "engine"; self.cv.notify_all()
            if not self.cv.wait_for(lambda: self.turn == "bot" or self.killed, timeout=20):
                self.killed = True
        if self.killed:
            raise InterruptedError("stopped")

    def resume(self, img, t, timeout=2.):
        """engine side: run the bot until it needs another frame -> its input steps"""
        self.img, self.t, self.fresh, self.out = img, t, True, []
        with self.cv:
            self.turn = "bot"; self.cv.notify_all()
            self.cv.wait_for(lambda: self.turn == "engine", timeout)
        return self.out

    def kill(self):
        with self.cv:
            self.killed = True; self.cv.notify_all()

    def now(self): return self.t
    def size(self): return self.img.shape[1], self.img.shape[0]
    def alive(self): return not self.killed
    def stop_requested(self): return self.killed

    def sleep(self, s):
        end = self.t + s
        while self.t < end - 1e-6:
            self._yield()

    def grab(self):
        if not self.fresh:
            self._yield()
        self.fresh = False
        return self.img

    def _put(self, action, x, y):
        w, h = self.size(); self.last = (x, y)
        self.out.append((action, min(max(x / w, .012), .988), min(max(y / h, .012), .988)))

    def down(self, x, y): self._put("press", x, y)
    def move(self, x, y): self._put("move", x, y)
    def up(self): self._put("release", *self.last)


class Strategy:
    def __init__(self, params, simulated):
        self.params, self.simulated, self.dry_run = params, simulated, False
        self.score_est, self.stats, self.dev, self.th, self.bot, self.last_t = None, {}, None, None, None, -1e9
        self.gesture, self.msgs, self.ended, self.total = 0, [], None, dict(placed=0, failed=0)

    def set_params(self, params): self.params = params

    def _start(self):
        self._kill(); dev = _LockstepDevice(self.simulated); champ = S.champion()
        rec = None if self.simulated else Recorder(dict(strategy=champ.id, via="GamePilot", observe=self.dry_run, scoring=S.scoring().__dict__), video=False)
        self.dev, self.ended, self.msgs = dev, None, []
        self.bot = Bot(dev, champ, rec, observe=self.dry_run, budget_ms=float(self.params.get("think_ms", 120)), say=self.msgs.append)

        def run():
            with dev.cv:
                dev.cv.wait_for(lambda: dev.turn == "bot" or dev.killed, timeout=20)
            try:
                why = self_bot.run()
            except Exception as e:                               # noqa: BLE001 - shown in GamePilot, input stops
                why = f"{type(e).__name__}: {e}"
            if self.dev is dev:
                self.ended = why
            with dev.cv:
                dev.turn = "engine"; dev.cv.notify_all()
        self_bot = self.bot; self.th = threading.Thread(target=run, name="blockparty-bot", daemon=True); self.th.start()

    def _kill(self):
        if self.dev:
            self.dev.kill()
            if self.th.is_alive():
                self.th.join(1)

    def decide(self, obs, now, pending_taps):
        if obs.state == "game_over" and (self.dev is None or self.ended):
            self.last_t = obs.t; return base.Decision(reason="game over", confidence=1.)
        if self.dev is None or self.ended is not None or obs.t - self.last_t > GAP or obs.t < self.last_t:
            self._start()
        self.last_t = obs.t; n = len(self.msgs); before = (self.bot.st.placed, self.bot.st.failed)
        steps = self.dev.resume(obs.image, obs.t); st = self.bot.st
        d = base.Decision(confidence=1., reason=self.msgs[-1] if len(self.msgs) > n else st.move and f"{st.state}: {st.move}" or st.state)
        for a, u, v in steps:
            self.gesture += a == "press"
            d.gestures.append(base.DragAction(a, u, v, self.gesture, st.move))
        self.total["placed"] += st.placed - before[0]; self.total["failed"] += st.failed - before[1]
        self.score_est = self.bot.final or st.score or self.score_est
        self.stats = dict(self.total, decision_ms=round(st.decision_ms, 1), last_move_ms=round(st.move_ms), strategy=st.strategy)
        if len(self.msgs) > n:
            d.info["block_party"] = dict(message=self.msgs[-1], placed=st.placed, failed=st.failed, decision_ms=round(st.decision_ms, 1), board=R.show(st.board))
        if self.ended and self.ended != "game over":
            d.info["request_pause"] = self.ended; d.reason = self.ended
        return d


class Simulator:
    """GamePilot practice mode: the original primitive-drawn phone, restarted after each game."""
    max_step = .1

    def __init__(self, seed, seconds=300):
        self.seed, self.seconds, self.over_t = seed, seconds, None; self._new()

    def _new(self):
        self.d = SimPhone(self.seed, scoring=S.scoring(), duration=self.seconds); self.seed += 1; self.over_t = None; self.lock = threading.Lock()

    @property
    def state(self):
        return type("St", (), dict(phase="over" if self.d.over() else "play", score=int(self.d.game.score), time_left=max(0., self.d.duration - self.d.t)))

    def step(self, dt):
        with self.lock:
            self.d.sleep(dt)
            if self.d.over():
                self.over_t = self.over_t or self.d.t
        if self.over_t and self.d.t - self.over_t > 4:
            self._new()

    def render(self):
        with self.lock:
            return self.d.grab()

    def tap(self, u, v): pass

    def gesture(self, action, u, v):
        with self.lock:
            x, y = u * self.d.w, v * self.d.h
            if action == "press": self.d.down(x, y)
            elif action == "move": self.d.move(x, y)
            else: self.d.up()


class Plugin(base.GamePlugin):
    name = "block_party"
    description = "8x8 block puzzle: exhaustive tray search, learned board evaluation and look-ahead."
    input_kind = "drag"
    rollback_metric = "score_per_min"
    _sim = False

    def param_specs(self, profile):
        return [base.ParamSpec("think_ms", 120, 20, 400, "Longest planning time per move", optimize=False)]

    def canonical_size(self, profile):
        w = int(profile.get("vision", {}).get("canonical_width", 360))
        return w, round(w * float(profile.get("viewport", {}).get("aspect", 2.1727)))

    def create_vision(self, profile, physics, ocr_backend=None):
        return Vision()

    def create_strategy(self, profile, params, physics, frame_size):
        sim, self._sim = self._sim, False                     # set by create_simulator when GamePilot starts practice mode
        return Strategy(params, sim)

    def create_simulator(self, profile, physics, seed=0, randomize=True):
        self._sim = True
        return Simulator(seed, float(profile.get("simulator", {}).get("game_seconds", 300)))
