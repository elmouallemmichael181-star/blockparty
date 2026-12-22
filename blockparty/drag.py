"""Visually servoed drag. The cursor->piece relation is never assumed: it is measured on every
drag, and the learned offset only provides the first guess."""
from dataclasses import dataclass, field
import json, os
import numpy as np
from . import rules as R, vision as V
from .paths import DATA

CAL = DATA / "drag_calibration.json"
TOL = .22                 # release when closer than this many cells (the game snaps at < .5; .46 was observed to work)


@dataclass
class Calibration:
    dx: float = 0.        # piece centre minus cursor, in cells, extrapolated to the board
    dy: float = 0.
    gain: float = 1.
    n: int = 0
    samples: list = field(default_factory=list)

    @classmethod
    def load(cls):
        try:
            return cls(**json.loads(CAL.read_text()))
        except (OSError, ValueError, TypeError):
            return cls()

    def save(self):
        tmp = CAL.with_suffix(".tmp"); tmp.write_text(json.dumps(self.__dict__)); os.replace(tmp, CAL)

    def learn(self, pairs):
        """pairs of (cursor travel, piece travel) in cells: piece = gain * cursor + (dx, dy), joint least squares."""
        self.samples = (self.samples + [[float(v) for v in (*c, *p)] for c, p in pairs])[-60:]; self.n += 1
        q = np.array(self.samples); c, p = q[:, :2], q[:, 2:]; cm, pm = c.mean(0), p.mean(0); var = ((c - cm) ** 2).sum()
        if var > 4:
            self.gain = float(np.clip(((c - cm) * (p - pm)).sum() / var, .5, 3))
        self.dx, self.dy = (float(v) for v in pm - self.gain * cm)


@dataclass
class DragResult:
    released: bool = False
    reason: str = ""
    error: tuple = None            # last measured (row, col) misalignment in cells
    preview: float = 0.
    iterations: int = 0
    seconds: float = 0.
    score: int = None             # HUD score just before release: the settled value of the previous move
    path: list = field(default_factory=list)


def _glide(dev, a, b, dur=.09, steps=6):
    for i in range(1, steps + 1):
        if dev.stop_requested():
            raise InterruptedError("emergency stop")
        f = i / steps; dev.move(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f); dev.sleep(dur / steps)


def drag(dev, before, rd, slot, pos, cal, max_iter=9, settle=.05, release=True):
    """Pick up tray `slot`, steer until the piece really hovers over `pos`, verify, release.
    Whenever that cannot be verified the piece is carried back to the tray instead."""
    g, pc, res, t0 = rd.geom, rd.tray[slot], DragResult(), dev.now()
    cs = R.cells_of(pc.mask); h, w = 1 + max(r for r, _ in cs), 1 + max(c for _, c in cs)
    r0, c0 = divmod(pos, 8); goal = np.array([g.x + (c0 + w / 2) * g.p, g.y + (r0 + h / 2) * g.p])
    home = np.array(pc.center); W, H = dev.size(); clip = lambda q: np.clip(q, [4, 4], [W - 5, H - 5])
    dev.down(*home); cur = home; ok = False; samples = []
    try:
        dev.sleep(.04)
        nxt = clip(home + (goal - home - np.array([cal.dx, cal.dy]) * g.p) / cal.gain)
        if cal.n == 0:
            nxt = home + .5 * (nxt - home)               # unknown offset/gain: do not overshoot off-screen
        gain, miss = cal.gain, 0
        for k in range(max_iter):
            res.iterations = k + 1
            _glide(dev, cur, nxt, dur=.10 if k == 0 else .04, steps=8 if k == 0 else 3); cur = nxt; dev.sleep(settle)
            img = dev.grab(); f = V.find_float(img, before, g, pc.mask, pc.color)
            if f is None:
                miss += 1
                if miss >= 4:
                    res.reason = "piece not visible while dragging"; break
                if k and miss > 1 or cal.n == 0:
                    nxt = home + .5 * (cur - home)       # it may have left the screen: come back towards the tray
                continue
            f2 = f
            for _ in range(14):                          # easing/lag must not be mistaken for an offset: wait until still
                dev.sleep(.03); img = dev.grab(); f, f2 = f2, V.find_float(img, before, g, pc.mask, pc.color)
                if f2 is None or abs(f2[0] - f[0]) + abs(f2[1] - f[1]) < .03:
                    break
            if f2 is None:
                continue
            at = np.array([g.x + (f2[1] + w / 2) * g.p, g.y + (f2[0] + h / 2) * g.p]); samples.append((cur.copy(), at))
            res.error = (float(f2[0] - r0), float(f2[1] - c0)); res.path.append([*map(float, cur), *map(float, at)])
            if max(map(abs, res.error)) <= TOL:
                res.preview = float(V.preview_visible(img, before, g, pc.mask, pos, pc.color)); res.score = V.read_hud(img, g)[0]; ok = True; break
            if len(samples) > 1:                         # secant estimate of cursor gain
                dc, da = samples[-1][0] - samples[0][0], samples[-1][1] - samples[0][1]
                if np.linalg.norm(dc) > .5 * g.p:
                    gain = float(np.clip(dc @ da / (dc @ dc), .5, 3))
            step = clip(cur + (goal - at) / gain)
            if np.linalg.norm(step - cur) < .5:
                res.reason = "target unreachable inside window"; break
            nxt = step
        if not ok and not res.reason:
            res.reason = "alignment did not converge"
        if ok and samples:
            cal.learn([((c - home) / g.p, (at - home) / g.p) for c, at in samples])
        if ok and release:
            if dev.stop_requested():
                raise InterruptedError("emergency stop")
            dev.up(); res.released = True
        else:
            _glide(dev, cur, home); dev.up()             # dropping on the tray returns the piece
    except BaseException:
        try:
            dev.move(*home); dev.up()                     # never leave the button pressed
        except Exception:
            pass
        raise
    finally:
        res.seconds = dev.now() - t0
    return res
