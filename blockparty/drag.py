"""Direct, visually confirmed drag.

Measured in the first live game: the held piece follows the cursor 1:1, its bottom edge stays 1.17 cells above it and its
centre .1 cell to the right (plus the shape's own drawing offset, visible in the tray). So one straight move lands on the
target; the screen is then checked, corrected if needed, and the piece is released only when it really is there."""
from dataclasses import dataclass, field
import json, os
import numpy as np
from . import rules as R, vision as V
from .paths import DATA

CAL = DATA / "drag_model.json"
TOL = .30                 # release when closer than this many cells (the game snaps at < .5; .46 was observed to work)


@dataclass
class Calibration:
    dx: float = .10       # piece centre minus cursor, in cells
    dy: float = -1.17     # piece bottom edge minus cursor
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
        """pairs of (cursor travel, piece travel) in cells, shape offsets removed: piece = gain * cursor + (dx, dy), joint least squares."""
        self.samples = (self.samples + [[float(v) for v in (*c, *p)] for c, p in pairs])[-60:]; self.n += 1
        q = np.array(self.samples); c, p = q[:, :2], q[:, 2:]; cm, pm = c.mean(0), p.mean(0); var = ((c - cm) ** 2).sum()
        if var > 4:
            self.gain = float(np.clip(((c - cm) * (p - pm)).sum() / var, .5, 3))
            if abs(self.gain - 1) < .03:
                self.gain = 1.
        self.dx, self.dy = (float(v) for v in pm - self.gain * cm)


@dataclass
class DragResult:
    released: bool = False
    reason: str = ""
    error: tuple = None            # last measured (row, col) misalignment in cells
    confirmed: str = ""            # "position" measured, or "lines": the game itself lit up exactly the lines this drop clears
    iterations: int = 0
    seconds: float = 0.
    score: int = None              # HUD score just before release
    path: list = field(default_factory=list)


def _glide(dev, a, b, steps=3):
    for i in range(1, steps + 1):
        if dev.stop_requested():
            raise InterruptedError("emergency stop")
        f = i / steps; dev.move(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f); dev.sleep(.02)


def drag(dev, before, rd, slot, pos, cal, max_iter=9, release=True):
    """Pick up tray `slot`, steer until the piece really hovers over `pos`, verify, release.
    Whenever that cannot be verified the piece is carried back to the tray instead."""
    g, pc, res, t0 = rd.geom, rd.tray[slot], DragResult(), dev.now()
    cs = R.cells_of(pc.mask); h, w = 1 + max(r for r, _ in cs), 1 + max(c for _, c in cs)
    r0, c0 = divmod(pos, 8); goal = np.array([g.x + (c0 + w / 2) * g.p, g.y + (r0 + h / 2) * g.p])
    home = np.array(pc.center); W, H = dev.size(); clip = lambda q: np.clip(q, [4, 4], [W - 5, H - 5])
    shape = np.array([(home[0] - g.x) / g.p - V.SLOTS[slot], 0.]) / V.TRAY_CELL              # how far off-centre the game draws this shape
    if abs(shape[0]) < .25:
        shape[0] = 0.
    shape[1] = -h / 2; off = (np.array([cal.dx, cal.dy]) + shape) * g.p; gain = cal.gain
    lines = R.apply(rd.board, pc.mask, pos)[1]
    at_cell = lambda f: np.array([g.x + (f[1] + w / 2) * g.p, g.y + (f[0] + h / 2) * g.p])
    where = lambda cur: ((home + gain * (cur - home) + off - (g.x, g.y)) / g.p - (w / 2, h / 2))[::-1]      # model: (row, col) of the piece for a cursor position

    def see(cur):
        """-> ('position', (row, col)), ('lines', model position) or None"""
        img = dev.grab(); see.img = img; m = where(cur)
        if lines and max(abs(m[0] - r0), abs(m[1] - c0)) < .45 and V.lines_lit(img, before, g, rd.board, pc.mask, pos, pc.color):
            return "lines", m
        f = V.find_float(img, before, g, pc.mask, pc.color)
        if f is not None and max(abs(f[0] - m[0]), abs(f[1] - m[1])) > .8:                 # lit-up lines look like the piece: trust the model's neighbourhood
            f = V.find_float(img, before, g, pc.mask, pc.color, near=m) or (f if cal.n < 3 else None)
        return f and ("position", f)
    dev.down(*home); cur = home; ok = False; samples, miss = [], 0
    try:
        dev.sleep(.02); nxt = clip(home + (goal - home - off) / gain)
        for k in range(max_iter):
            res.iterations = k + 1; _glide(dev, cur, nxt, 3 if k == 0 else 1); cur = nxt; dev.sleep(.04)
            s = see(cur)
            for _ in range(14):                          # lag must not be mistaken for an offset: wait until still
                if s and s[0] == "lines":
                    break
                dev.sleep(.02); p, s = s, see(cur)
                if s and (s[0] == "lines" or p and max(abs(s[1][0] - p[1][0]), abs(s[1][1] - p[1][1])) < .05):
                    break
                if p is None and s is None and _ > 5:
                    break
            if s is None:
                miss += 1
                if miss >= 4:
                    res.reason = "piece not visible while dragging"; break
                if miss > 1:
                    nxt = home + .5 * (cur - home)       # it may have left the screen: come back towards the tray
                continue
            at = at_cell(s[1]); res.error = (float(s[1][0] - r0), float(s[1][1] - c0)); res.path.append([*map(float, cur), *map(float, at)])
            if s[0] == "position":
                samples.append((cur.copy(), at))
            if s[0] == "lines" or max(map(abs, res.error)) <= TOL:
                res.confirmed = s[0]; res.score = V.read_hud(see.img, g)[0]; ok = True; break
            if len(samples) > 1:                         # secant estimate of cursor gain
                dc, da = samples[-1][0] - samples[0][0], samples[-1][1] - samples[0][1]
                if np.linalg.norm(dc) > 1.5 * g.p:
                    gain = float(np.clip(dc @ da / (dc @ dc), .5, 3))
            step = clip(cur + (goal - at) / gain); off = at - home - gain * (cur - home)      # the model follows what was seen
            if np.linalg.norm(step - cur) < .5:
                res.reason = "target unreachable inside window"; break
            nxt = step
        if not ok and not res.reason:
            res.reason = "alignment did not converge"
        if ok and samples:
            cal.learn([((c - home) / g.p, (at - home) / g.p - shape) for c, at in samples])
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
