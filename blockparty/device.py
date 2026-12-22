"""Phone surfaces. A device offers: grab() BGR image, down/move/up in image pixels, now/sleep,
size(), alive() and stop_requested(). SimPhone (virtual time) and MacPhone implement it."""
import random
import cv2
import numpy as np
from . import rules as R, vision as V
from .shapes import MASKS, belief


SHIFT = {R.parse("XX/X."): .5, R.parse("XXX/X../X.."): 1.}      # shapes the real game draws off-centre (cells)


class DeviceLost(RuntimeError):
    pass


class SimPhone:
    """Test double with its own primitive renderer: pops, drag lag, finger offset, gain, faults."""
    simulated = True
    COL = [(60, 180, 240), (60, 125, 230), (50, 40, 200), (215, 175, 80), (215, 65, 50), (200, 55, 120)]

    def __init__(self, seed=0, width=640, lift=1.17, gain=1.0, lag=.05, duration=300, scoring=None, faults=(), weights=None):
        self.rng = random.Random(seed); self.w, self.h = width, int(width * 2868 / 1320); k = width / 1320
        self.g = V.Geometry(58.5 * k, 719 * k, 150.25 * k); self.k = k
        self.t, self.start, self.duration = 0., 0., duration
        self.lift, self.gain, self.lag, self.faults = lift, gain, lag, set(faults)
        w = weights or belief(); self.colors = {}
        self.game = R.Game(lambda: self.rng.choices(MASKS, w, k=3), scoring)
        self.cells = np.zeros((8, 8), int); self.tray_col = [self.rng.randrange(6) for _ in range(3)]
        self.held, self.pos, self.vis, self.changed, self.shown, self.drops, self.rejects, self.presses = None, (0, 0), None, -9., 0, 0, 0, 0
        self.popup = self.dead = self.stop = False

    # -- time
    def now(self): return self.t
    def size(self): return self.w, self.h
    def alive(self): return not self.dead
    def stop_requested(self): return self.stop

    def sleep(self, s):
        self.t += s
        if self.held is not None:
            a = 1 - np.exp(-s / max(self.lag, 1e-3)); tgt = self._target()
            self.vis = tuple(v + (u - v) * a for v, u in zip(self.vis, tgt))

    def over(self): return self.game.over() or self.t - self.start >= self.duration

    # -- touch
    def slot_xy(self, i): return self.g.x + V.SLOTS[i] * self.g.p, self.g.y + V.SLOT_Y * self.g.p

    def _target(self):                                    # centre of the enlarged piece
        ax, ay = self.anchor
        m = self.game.tray[self.held]
        return (ax + (self.pos[0] - ax) * self.gain + (.1 + SHIFT.get(m, 0)) * self.g.p, ay + (self.pos[1] - ay) * self.gain - (self.lift + _hw(m)[0] / 2) * self.g.p)

    def down(self, x, y):
        if self.dead: raise DeviceLost("window gone")
        self.presses += 1; self.pos = (x, y); self.held = None
        if self.over() or self.popup: return
        for i in range(3):
            sx, sy = self.slot_xy(i); m = self.game.tray[i]
            if m and abs(x - sx) < 1.2 * self.g.p and abs(y - sy) < 1.2 * self.g.p and R.placements(self.game.board, m):
                self.held, self.anchor, self.vis = i, (x, y), (sx + SHIFT.get(m, 0) * V.TRAY_CELL * self.g.p, sy)

    def move(self, x, y):
        if self.dead: raise DeviceLost("window gone")
        self.pos = (x, y)

    def _snap(self):
        m = self.game.tray[self.held]; h, w = _hw(m)
        c, r = (self.vis[0] - self.g.x) / self.g.p - w / 2, (self.vis[1] - self.g.y) / self.g.p - h / 2
        r, c = round(r), round(c)
        ok = 0 <= r <= 8 - h and 0 <= c <= 8 - w and R.can_place(self.game.board, m, r * 8 + c)
        return r * 8 + c if ok else None

    def up(self):
        i, self.held = self.held, self.held
        if i is None: return
        pos = self._snap(); m = self.game.tray[i]; self.held = None; self.changed = self.t; self.drops += 1
        if "lost_drop" in self.faults and self.drops % 4 == 0: pos = None
        if pos is None: self.rejects += 1; return
        for r, c in R.cells_of(m): self.cells[pos // 8 + r, pos % 8 + c] = 1 + self.tray_col[i]
        had = sum(x is not None for x in self.game.tray); self.game.place(i, pos)
        for r in range(8):
            for c in range(8):
                if not self.game.board >> (r * 8 + c) & 1: self.cells[r, c] = 0
        if had == 1: self.tray_col = [self.rng.randrange(6) for _ in range(3)]
        if "popup" in self.faults and self.drops == 5: self.popup = True
        if "vanish" in self.faults and self.drops == 5: self.dead = True

    # -- drawing
    def _block(self, im, x, y, s, col):
        col = np.array(col, float); q = lambda a: tuple(int(v) for v in np.clip(a, 0, 255))
        R_ = lambda a, b, c, d, k: cv2.rectangle(im, (int(x + a * s), int(y + b * s)), (int(x + c * s) - 1, int(y + d * s) - 1), q(k), -1)
        R_(.01, .01, .99, .99, col * .72); R_(.01, .02, .99, .13, col * .6 + 100); R_(.02, .86, .98, .98, col * .5); R_(.13, .13, .87, .86, col)

    def _text(self, im, txt, cx, cy, h):
        d = np.load(V.TPL); gl = []
        for ch in txt:
            i = np.where(d["y"] == int(ch))[0][0]; a = d["x"][i]; w = max(3, int(h * a[-1]))
            gl.append(cv2.resize((a[:-1].reshape(24, 16) > 0).astype(np.float32), (w, int(h)), interpolation=cv2.INTER_LINEAR) > .5)
        x = int(cx - sum(g.shape[1] + h * .14 for g in gl) / 2)
        for g in gl:
            y = int(cy - h / 2); im[y:y + g.shape[0], x:x + g.shape[1]][g] = (250, 245, 245); x += int(g.shape[1] + h * .14)

    def grab(self):
        if self.dead: raise DeviceLost("window gone")
        g, p = self.g, self.g.p; im = np.full((self.h, self.w, 3), (43, 30, 28), np.uint8)
        if self.popup:
            cv2.rectangle(im, (40, 300), (self.w - 40, 900), (240, 240, 240), -1); return im
        x0, y0, x1, y1 = g.box(-.3, -2.2, 8.3, 11.6); cv2.rectangle(im, (x0, y0), (x1, y1), (148, 65, 73), -1)
        x0, y0, x1, y1 = g.box(.0, 8.4, 8, 11.3); cv2.rectangle(im, (x0, y0), (x1, y1), (115, 50, 54), -1)
        e = (1 / V.PITCH - 8) / 2; x0, y0, x1, y1 = g.box(-e, -e, 8 + e, 8 + e); cv2.rectangle(im, (x0, y0), (x1 - 1, y1 - 1), (31, 19, 19), -1)
        x0, y0, x1, y1 = g.box(0, 0, 8, 8); cv2.rectangle(im, (x0, y0), (x1, y1), (58, 30, 29), -1)
        pop = max(0., 1 - (self.t - self.changed) / .25)
        for r in range(8):
            for c in range(8):
                if self.cells[r, c]:
                    s = p * (1 - .3 * pop); x, y = g.cell(r, c); self._block(im, x - s / 2, y - s / 2, s, self.COL[self.cells[r, c] - 1])
        for i, m in enumerate(self.game.tray):
            if m and i != self.held:
                grey = not R.placements(self.game.board, m); s = V.TRAY_CELL * p * (1 + .2 * pop); h, w = _hw(m); x, y = self.slot_xy(i); x += SHIFT.get(m, 0) * s
                for r, c in R.cells_of(m): self._block(im, x + (c - w / 2) * s, y + (r - h / 2) * s, s, (118, 118, 118) if grey else self.COL[self.tray_col[i]])
        if self.held is not None:
            m = self.game.tray[self.held]; h, w = _hw(m); col = self.COL[self.tray_col[self.held]]; pos = self._snap()
            if pos is not None:
                full = self.game.board | m << pos                  # lines this drop would clear light up in the piece's colour
                for r in range(8):
                    for c in range(8):
                        if self.cells[r, c] and (full >> 8 * r & 255 == 255 or all(full >> (8 * a + c) & 1 for a in range(8))): self._block(im, *(v - p / 2 for v in g.cell(r, c)), p, col)
                for r, c in R.cells_of(m):
                    a, b, d, e = g.box(pos % 8 + c + .02, pos // 8 + r + .02, pos % 8 + c + .97, pos // 8 + r + .97)
                    cv2.rectangle(im, (a, b), (d, e), tuple(int(v * .7) for v in col), max(1, int(p * .03)))
            for r, c in R.cells_of(m): self._block(im, self.vis[0] + (c - w / 2) * p, self.vis[1] + (r - h / 2) * p, p, col)
        left = max(0, int(self.duration - (self.t - self.start)))
        a, b, c, d = V.score_box(g); self._text(im, str(int(self.game.score)), (a + c) / 2, (b + d) / 2, .85 * p)
        a, b, c, d = V.timer_box(g); self._text(im, f"{left // 60}{left % 60:02d}", (a + c) / 2, (b + d) / 2, .55 * p)
        if self.over() and self.t - self.changed > .5:
            im = (im * .08).astype(np.uint8); a, b, c, d = g.box(.3, 1, 7.7, 1.5)
            for i in range(9): cv2.rectangle(im, (int(a + i * (c - a) / 9), b), (int(a + (i + .5) * (c - a) / 9), d), (250, 245, 245), -1)
            self._text(im, str(int(self.game.score)), self.w / 2, g.y + 3.35 * p, 1.2 * p)
        return im


def _hw(m):
    cs = R.cells_of(m)
    return 1 + max(r for r, _ in cs), 1 + max(c for _, c in cs)
