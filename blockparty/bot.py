"""Closed loop: read -> plan -> check -> drag -> verify -> replan. One placement at a time."""
import time
from dataclasses import dataclass, field
from . import native as nt, rules as R, strategies as S, vision as V
from .device import DeviceLost
from .drag import Calibration, drag


@dataclass
class Status:
    state: str = "idle"; score: int = None; time_left: int = None; board: int = 0; move: str = ""
    strategy: str = ""; recording: str = ""; placed: int = 0; failed: int = 0; mismatches: int = 0
    decision_ms: float = 0; move_ms: float = 0; reason: str = ""; log: list = field(default_factory=list)


class Bot:
    def __init__(self, dev, strategy=None, recorder=None, observe=False, budget_ms=120, cal=None, status=None, max_moves=None, wait_s=0, say=None):
        self.wait_s, self.say = wait_s, say or (lambda m: None)
        self.dev, self.rec, self.observe, self.budget = dev, recorder, observe, budget_ms
        self.strategy = strategy or S.champion(); self.engine = self.strategy.compile()
        sim = getattr(dev, "simulated", False); self.keep_cal = cal is None and not sim and not observe
        self.cal = cal or (Calibration() if sim else Calibration.load()); self.st = status or Status(); self.st.strategy = self.strategy.id
        self.stop = False; self.max_moves = max_moves; self.move_s = .8; self.geom = self.size = None; self.final = None

    # -- perception
    def _stopping(self):
        return self.stop or self.dev.stop_requested()

    @staticmethod
    def expected(rd, exp):
        """After a drop: does everything readable match the predicted position, although the drop animation still runs?
        -> a reading with the predicted board, or None"""
        if rd.screen != "play" or any(not i.startswith("unsettled") and "grey/fit" not in i for i in rd.issues):
            return None
        bad = set(rd.bad)
        if any(q not in exp["pop"] for q in bad) and not exp["lines"]:
            return None
        if any((rd.board ^ exp["board"]) >> (r * 8 + c) & 1 for r in range(8) for c in range(8) if (r, c) not in bad):
            return None
        if exp["tray"] is None and not all(rd.tray) or exp["tray"] is not None and [p and p.mask for p in rd.tray] != exp["tray"]:
            return None
        if any(p and p.grey != (not R.placements(exp["board"], p.mask)) for p in rd.tray):
            return None
        return V.Reading("play", rd.geom, exp["board"], rd.tray, rd.score, rd.time_left, [], rd.confidence)

    def look(self, timeout=6., need=3, exp=None):
        """Wait for a settled, self-consistent screen. -> (img, reading) ; reading.ok may be False on timeout.
        exp: the predicted result of the last drop; as soon as two frames (one if the tray stays the same) agree with it, play on."""
        t0, stab, last, quick = self.dev.now(), V.Stabilizer(need), (None, V.Reading()), V.Stabilizer(1 if exp and exp["tray"] is not None else 2)
        while True:
            if self._stopping():
                raise InterruptedError("stopped")
            if self.dev.size() != self.size:
                self.geom, self.size = None, self.dev.size()     # window resized: recalibrate
            img = self.dev.grab()
            if self.geom is None:
                self.geom = V.find_board(img)
            rd = V.read(img, self.geom) if self.geom else V.Reading(issues=["board not found"])
            if self.rec:
                self.rec.frame(img, self.dev.now())
            if not rd.ok and rd.screen != "game_over" and stab.run == 0 and self.dev.now() - t0 > 1.:
                self.geom = V.find_board(img) or self.geom         # maybe the content moved
            e = self.expected(rd, exp) if exp else None
            if exp and quick.push(e or V.Reading(geom=rd.geom)):
                self.st.score, self.st.time_left, self.st.board = rd.score if rd.score is not None else self.st.score, rd.time_left, e.board
                return img, e
            last = (img, rd)
            if stab.push(rd):
                self.st.score = rd.score if rd.score is not None else self.st.score
                self.st.time_left, self.st.board = rd.time_left, rd.board
                return last
            if self.dev.now() - t0 > timeout:
                rd.issues.append("no stable frame"); return last
            self.dev.sleep(.03)

    # -- planning
    def plan(self, rd, banned=()):
        slots = [i for i, p in enumerate(rd.tray) if p]
        left = 10**6 if rd.time_left is None else max(1, int(rd.time_left / self.move_s))
        t = time.perf_counter()
        plans, nodes = nt.solve(self.engine, rd.board, [rd.tray[i].mask for i in slots], left, seed=rd.board & 0xFFFFFFFF, budget_ms=self.budget)
        ms = 1000 * (time.perf_counter() - t); self.st.decision_ms = ms
        for p in plans:
            if p.n:
                s, pos = p.moves[0]; s = slots[s]
                # second, independent legality check (pure Python rules)
                if (s, pos) not in banned and R.can_place(rd.board, rd.tray[s].mask, pos):
                    return s, pos, p, [dict(moves=[(slots[a], b) for a, b in q.moves], total=q.total, points=q.pts, board=q.board) for q in plans[:5]], ms, nodes
        return None

    def run(self):
        reason = "error"
        try:
            reason = self._run()
        except InterruptedError as e:
            reason = str(e)
        except DeviceLost as e:
            reason = f"device lost: {e}"
        finally:
            self.st.state, self.st.reason = "stopped", reason
            if self.cal.n and self.keep_cal:
                self.cal.save()
            if self.rec:
                self.rec.close(reason)
        return reason

    def _wait_for_game(self):
        """Look, never touch, until a playable board shows up."""
        t0, told = self.dev.now(), -1e9
        while True:
            if self._stopping():
                raise InterruptedError("stopped")
            img = self.dev.grab(); rd = V.read(img)
            if rd.screen == "play":
                self.geom, self.size = rd.geom, self.dev.size(); self.say("Board found. Playing now: hands off the mouse, Esc stops."); return True
            if self.dev.now() - told > 10:
                told = self.dev.now(); self.st.state = "waiting for a game"
                self.say("Waiting: I can see the phone window but no game board yet. Start a game (Esc stops).")
                if self.rec:
                    self.rec.snapshot("waiting", img)
            if self.dev.now() - t0 > self.wait_s:
                return False
            self.dev.sleep(.2)

    def _run(self):
        fails, banned, prev, ready, blind, quiet, at = 0, set(), None, None, 0, -9., None
        if self.wait_s and not self._wait_for_game():
            return "no game board appeared"
        while True:
            self.st.state = "reading"; img, rd = ready or self.look(); fresh, ready = ready is not None, None
            if rd.screen == "game_over":
                self.final = rd.score
                if self.rec:
                    self.rec.event("game_over", score=rd.score); self.rec.snapshot("game_over", img)
                return "game over"
            if not rd.ok and blind < 5 and rd.geom:             # hands off and keep watching: an animation or a menu may pass
                blind += 1; self.say("cannot read the board yet, waiting: " + "; ".join(rd.issues[:2])); continue
            if not rd.ok:
                if self.rec:
                    self.rec.event("perception_failed", issues=rd.issues); self.rec.snapshot("unreadable", V.annotate(img, rd) if rd.geom else img)
                return "perception unreliable: " + "; ".join(rd.issues[:3])
            blind = 0
            if self.observe:
                k = rd.key()
                if k != prev and self.rec:
                    self.rec.event("state", t=self.dev.now(), board=rd.board, tray=[p and p.mask for p in rd.tray], score=rd.score, time_left=rd.time_left)
                if k != prev:
                    b = self.plan(rd); self.st.move = f"advice: slot {b[0] + 1} -> row {b[1] // 8 + 1}, col {b[1] % 8 + 1}" if b else ""
                prev = k; self.dev.sleep(.05); continue
            if rd.time_left is not None and rd.time_left < 1:
                self.dev.sleep(.3); continue
            if self.max_moves is not None and self.st.placed >= self.max_moves:
                return "move limit"
            if banned and rd.key() != at:
                banned = set()                              # those failures belonged to another position
            at = rd.key(); self.st.state = "planning"; choice = self.plan(rd, banned)
            if choice is None:
                banned = set(); self.dev.sleep(.3); fails += 1       # spots that failed earlier get another chance
                if fails > 10:
                    return "no move works: board locked without a game-over screen, or every drop was refused"
                continue
            slot, pos, plan, alts, ms, nodes = choice; pc = rd.tray[slot]; want, lines = R.apply(rd.board, pc.mask, pos)
            self.st.state = "dragging"; self.st.move = f"slot {slot + 1} -> row {pos // 8 + 1}, col {pos % 8 + 1}"; t0 = self.dev.now()
            # the board may have changed while planning: act only on a fresh identical frame
            if not fresh:
                img = self.dev.grab(); chk = V.read(img, self.geom)
                if not chk.ok or chk.key() != rd.key():
                    continue
            if lines and lines not in S.scoring().known and self.dev.now() < quiet:
                self.dev.sleep(quiet - self.dev.now())          # first clears of a size: let the score stop counting so the bonus is read exactly
            res = drag(self.dev, img, rd, slot, pos, self.cal)
            drop = self.dev.now(); score0 = res.score if drop > quiet else None
            single = sum(p is not None for p in rd.tray) == 1; r0, c0 = divmod(pos, 8); exp = None
            if res.released and (not lines or lines in S.scoring().known):         # until a clear's points are known, wait and read them
                exp = dict(board=want, lines=lines, tray=None if single else [p and p.mask if i != slot else None for i, p in enumerate(rd.tray)],
                           pop={(r0 + r + a, c0 + c + b) for r, c in R.cells_of(pc.mask) for a in (-1, 0, 1) for b in (-1, 0, 1)})
            self.st.state = "verifying"; self.dev.sleep(.12); img2, after = self.look(exp=exp)
            quiet = drop + (1.2 if lines else .5) if exp else -9.             # the score counts up for this long after a drop
            settled = (score0, after.score if not exp else None)
            now, why = after.board, ""
            others = all((a and a.mask) == (b and b.mask) for i, (a, b) in enumerate(zip(rd.tray, after.tray)) if i != slot)
            last = sum(p is not None for p in rd.tray) == 1
            consumed = after.ok and (last or (after.tray[slot] is None and others))
            done = after.screen == "game_over" or (consumed and now == want)
            if not res.released:
                why = res.reason
            elif not done:
                why = "drop rejected" if after.ok and now == rd.board else "unreadable after drop" if not after.ok else "unexpected board"
            took = self.dev.now() - t0; self.st.move_ms = 1000 * took
            if done and after.ok:
                ready = img2, after                       # this verified reading is the start of the next move
            if done:
                self.st.placed += 1; fails = 0; banned = set(); self.move_s += .2 * (took + ms / 1000 - self.move_s)
            else:
                fails += 1; self.st.failed += 1; self.st.mismatches += why == "unexpected board"
                if fails >= 2:
                    banned.add((slot, pos))                 # same drag failed twice: try something else
            if self.rec:
                self.rec.event("move", t=self.dev.now(), board=rd.board, tray=[p and p.mask for p in rd.tray], greyed=[bool(p and p.grey) for p in rd.tray],
                               slot=slot, pos=pos, alternatives=alts, predicted=want, actual=now if after.ok else None, predicted_lines=lines,
                               score_before=rd.score, score_after=after.score, predicted_score=None if rd.score is None else rd.score + S.scoring().points(pc.mask, lines),
                               time_left=rd.time_left, decision_ms=ms, leaves=nodes, move_s=took, confidence=rd.confidence, drag=res.__dict__, settled=settled, ok=done, failure=why)
                if not done:
                    self.rec.snapshot("failed-" + why.replace(" ", "_"), V.annotate(img2, after, (pc.mask, pos)))
                elif self.st.placed % 10 == 1:
                    self.rec.snapshot("move", V.annotate(img, rd, (pc.mask, pos)))
            self.say(f"{self.st.placed:3} placed  score {after.score if after.score is not None else '?'}  {self.st.move}: {'ok' if done else 'FAILED, ' + why}")
            self.st.log = (self.st.log + [f"{self.st.move}: {'ok' if done else why}"])[-8:]
            if why == "unexpected board" and self.st.mismatches >= 3:
                return "stopped: board repeatedly differs from prediction"
            if fails >= 5:
                return f"stopped: {fails} consecutive failures ({why})"
