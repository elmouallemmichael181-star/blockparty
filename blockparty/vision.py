"""Classical (OpenCV) recognition. All geometry is relative to the board's cell pitch, so any
mirrored window size works. Every reading carries the reasons it should NOT be trusted."""
from dataclasses import dataclass, field
import cv2
import numpy as np
from . import rules as R
from .paths import DATA

TRAY_CELL = 0.434          # tray cell size / board pitch (measured, recording 2026-12-22)
SLOTS, SLOT_Y = (1.49, 4.04, 6.58), 9.94     # resting centres of tray pieces, in cells from the board's corner
TPL = DATA / "digits.npz"


@dataclass
class Geometry:
    x: float; y: float; p: float                     # top-left of cell (0,0) and cell pitch, in image pixels

    def cell(self, r, c):
        """centre of (possibly fractional) cell"""
        return self.x + (c + .5) * self.p, self.y + (r + .5) * self.p

    def box(self, c0, r0, c1, r1):
        return [int(round(v)) for v in (self.x + c0 * self.p, self.y + r0 * self.p, self.x + c1 * self.p, self.y + r1 * self.p)]


@dataclass
class Piece:
    mask: int; grey: bool; center: tuple; color: tuple


@dataclass
class Reading:
    screen: str = "unknown"                          # play | game_over | unknown
    geom: Geometry = None
    board: int = 0
    tray: list = field(default_factory=lambda: [None] * 3)
    score: int = None
    time_left: int = None
    issues: list = field(default_factory=list)
    confidence: float = 0.
    bad: list = field(default_factory=list)             # cells that do not look settled

    @property
    def ok(self):
        return self.screen == "play" and not self.issues

    def key(self):
        return self.board, tuple(p and (p.mask, p.grey) for p in self.tray)


def find_board(img):
    """Locate the dark board well inside the purple panel. -> Geometry or None"""
    H, W = img.shape[:2]
    k = 480 / W; s = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(h, (108, 90, 70), (134, 255, 190))
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for i, c in enumerate(cs):
        if hier[0][i][3] < 0:
            continue
        x, y, w, hh = cv2.boundingRect(c)
        if w > .3 * 480 and .93 < w / hh < 1.07 and cv2.contourArea(c) > .9 * w * hh and (not best or w > best[2]):
            best = (x, y, w, hh)
    if not best:
        return None
    x, y, w, hh = [v / k for v in best]
    # refine at full resolution on the well's edges (purple -> dark), median over several scan lines
    g = img.astype(np.int16); lum = g.max(2); q = w * .03

    def edge(line, at, sign):
        a, b = int(max(at - q, 0)), int(at + q)
        d = np.diff(line[a:b].astype(int)) * sign
        return a + int(np.argmax(d)) + 1 if len(d) else at
    ys = [int(y + hh * f) for f in np.linspace(.08, .92, 15)]; xs = [int(x + w * f) for f in np.linspace(.08, .92, 15)]
    x0 = np.median([edge(lum[v], x, -1) for v in ys]); x1 = np.median([edge(lum[v], x + w, 1) for v in ys])
    y0 = np.median([edge(lum[:, v], y, -1) for v in xs]); y1 = np.median([edge(lum[:, v], y + hh, 1) for v in xs])
    if not .95 < (x1 - x0) / max(y1 - y0, 1) < 1.05:
        return None
    side = (x1 - x0 + y1 - y0) / 2; p = side * PITCH
    return Geometry((x0 + x1) / 2 - 4 * p, (y0 + y1) / 2 - 4 * p, p)


PITCH = 0.12132            # cell pitch / well width (measured)


def _patch(img, g, r, c, y0, y1, x0, x1):
    a, b, d, e = g.box(c + x0, r + y0, c + x1, r + y1)
    q = img[max(b, 0):max(e, b + 1), max(a, 0):max(d, a + 1)]
    return q.reshape(-1, 3).mean(0) if q.size else np.zeros(3)


def read_board(img, g):
    """-> (occupancy, issues, min margin). A settled block must show its bevel (bright top, dark
    bottom) aligned with the cell; floating pieces, shadows and pop animations break that."""
    b, bad, margin = 0, [], 1.
    for r in range(8):
        for c in range(8):
            mid = _patch(img, g, r, c, .3, .7, .3, .7); v = mid.max()
            m = min(abs(v - 95) / 50, 1.)
            if v > 95:
                b |= 1 << (r * 8 + c)
                top, bot = _patch(img, g, r, c, .05, .11, .25, .75).max(), _patch(img, g, r, c, .87, .93, .25, .75).max()
                lft, rgt = _patch(img, g, r, c, .25, .75, .05, .10).max(), _patch(img, g, r, c, .25, .75, .88, .93).max()
                if not (top > v * 1.01 and bot < v * .88 and lft > v * .70 and rgt > v * .60):
                    m = 0
            else:
                full = [_patch(img, g, r, c, *q).max() for q in ((.08, .2, .1, .9), (.8, .92, .1, .9), (.1, .9, .08, .2), (.1, .9, .8, .92))]
                if max(full) > 85 or v < 40:
                    m = 0                               # something pokes into the cell / screen is dimmed
            if m < .25:
                bad.append((r, c))
            margin = min(margin, m)
    return b, bad, margin


def read_tray(img, g):
    """-> ([Piece|None]*3, issues)"""
    x0, y0, x1, y1 = g.box(.15, 8.45, 7.85, 11.15)
    roi = img[y0:y1, x0:x1].astype(np.int16)
    if roi.size == 0 or roi.shape[0] < 2 * g.p:
        return [None] * 3, ["tray outside image"]
    m0, m1 = max(1, int(.03 * g.p)), max(3, int(.17 * g.p))          # piece-free margins; pieces may fill most of a row
    bg = np.median(np.concatenate([roi[:, m0:m1], roi[:, -m1:-m0]], 1), 1, keepdims=True)
    diff = roi - bg
    fg = ((diff.max(2) > 24)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out, issues, s, w3 = [None] * 3, [], TRAY_CELL * g.p, (x1 - x0) / 3
    n, lab, st, ct = cv2.connectedComponentsWithStats(cv2.dilate(fg, np.ones((3, 3), np.uint8)))
    groups = [[], [], []]
    for i in range(1, n):
        if st[i][4] < .12 * s * s:
            continue
        groups[min(2, max(0, int(ct[i][0] / w3)))].append(i)
    for k, ids in enumerate(groups):
        if not ids:
            continue
        m = np.isin(lab, ids) & (fg > 0)
        ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
        ax, bx, ay, by = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
        nc, nr = max(1, round((bx - ax) / s)), max(1, round((by - ay) / s))
        # width is reliable; the dark bottom bevel may fall below threshold, so only width + top are used for scale
        if abs(bx - ax - nc * s) > max(.10 * nc * s, 2.6) or abs(by - ay - nr * s) > max(.22 * nr * s, 2.6) or nc > 5 or nr > 5:
            issues.append(f"tray {k} scale"); continue
        cx, cy = x0 + ax + nc * s / 2, y0 + ay + nr * s / 2
        # some shapes are drawn up to one tray cell off-centre (live game: XX/X. by a half, XXX/X../X.. by one)
        if abs(cx - g.x - SLOTS[k] * g.p) > .62 * g.p or abs(cy - g.y - SLOT_Y * g.p) > .28 * g.p:
            issues.append(f"tray {k} moving"); continue
        cells, px = [], []
        for r in range(nr):
            for c in range(nc):
                q = np.s_[int(ay + (r + .3) * s):int(ay + (r + .7) * s) + 1, int(ax + (c + .3) * s):int(ax + (c + .7) * s) + 1]
                f = m[q].mean() if m[q].size else 0
                if f > .8:
                    cells.append((r, c)); px.append(roi[q].reshape(-1, 3).mean(0))
                elif f > .2:
                    issues.append(f"tray {k} cell")
        if not cells or {r for r, _ in cells} != set(range(nr)) or {c for _, c in cells} != set(range(nc)):
            issues.append(f"tray {k} shape"); continue
        col = np.mean(px, 0)
        out[k] = Piece(R.mask_of(cells), bool(col.max() - col.min() < .18 * col.max()),
                       (cx, cy), tuple(float(v) for v in col))
    return out, issues


# ---- digits ----
def _glyphs(img, box, frac=.45):
    x0, y0, x1, y1 = box; roi = img[max(y0, 0):y1, max(x0, 0):x1]
    if roi.size == 0:
        return []
    k = 160 / roi.shape[0]; roi = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    lo = roi.min(2)
    if lo.max() < 150:
        return []
    m = (lo > max(135, lo.max() * .62)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return []
    H = max(s[3] for s in st[1:])
    gl = [(s[0], s[1], (lab[s[1]:s[1] + s[3], s[0]:s[0] + s[2]] == i).astype(np.uint8), s) for i, s in enumerate(st) if i and s[3] > .8 * H and s[4] > 60]
    return [(x, y, g, s) for x, y, g, s in sorted(gl, key=lambda t: t[0])]


def _norm(g):
    h, w = g.shape; v = cv2.resize(g.astype(np.float32), (16, 24), interpolation=cv2.INTER_AREA).ravel()
    return np.append((v - v.mean()) / (v.std() + 1e-6) / np.sqrt(384), min(w / h, 1.) * 1.0)


_tpl = None


def read_number(img, box):
    """-> digit string or None when any glyph is uncertain"""
    global _tpl
    if _tpl is None:
        d = np.load(TPL); _tpl = (d["x"], d["y"])
    out = ""
    for *_, g, _s in _glyphs(img, box):
        v = _norm(g); sim = _tpl[0][:, :-1] @ v[:-1] - 1.2 * np.abs(_tpl[0][:, -1] - v[-1])
        by = {d: sim[_tpl[1] == d].max() for d in set(_tpl[1])}
        top = sorted(by.values())[::-1]
        if top[0] < .70 or top[0] - top[1] < .03:
            return None
        out += str(max(by, key=by.get))
    return out or None


def score_box(g): return g.box(2.4, -1.45, 5.6, -.30)
def timer_box(g): return g.box(.05, -1.68, 1.75, -.82)
def final_box(g): return g.box(1.5, 2.3, 6.5, 4.4)


def read_hud(img, g):
    s, t = read_number(img, score_box(g)), read_number(img, timer_box(g))
    left = int(t[:-2]) * 60 + int(t[-2:]) if t and len(t) >= 3 and int(t[-2:]) < 60 else None
    return (int(s) if s else None), left


def is_dimmed(img, g):
    """Overlay: the purple header strip next to the score has gone dark."""
    return max(_patch(img, g, -.7, .2, 0, .4, 0, 1).max(), _patch(img, g, -.7, 6, 0, .4, -.4, .4).max()) < 70


def read(img, geom=None):
    rd = Reading(); g = geom or find_board(img); rd.geom = g
    if g is None or min(g.box(0, 0, 8, 8)[:2]) < 0 or g.box(0, 0, 8, 8)[2] > img.shape[1] or g.box(0, 0, 8, 8)[3] > img.shape[0]:
        rd.issues.append("board not found"); return rd
    if is_dimmed(img, g):
        x0, y0, x1, y1 = g.box(0, .8, 8, 1.7)
        white = img[y0:y1, x0:x1].min(2) > 170
        rd.score = (lambda v: int(v) if v else None)(read_number(img, final_box(g)))
        rd.screen = "game_over" if .10 < white.mean() < .75 and rd.score is not None else "unknown"
        if rd.screen == "unknown":
            rd.issues.append("dimmed screen")
        return rd
    # purple header left or right of the score; a dragged piece can cover one side, not both
    if not any(90 < q[0] < 220 for q in (_patch(img, g, -.7, .2, 0, .4, 0, 1), _patch(img, g, -.7, 6, 0, .4, -.4, .4))):
        rd.issues.append("header colour"); return rd
    rd.screen = "play"
    rd.board, bad, rd.confidence = read_board(img, g)
    rd.bad = bad
    if bad:
        rd.issues.append(f"unsettled cells {bad[:6]}")
    rd.tray, ti = read_tray(img, g); rd.issues += ti
    rd.score, rd.time_left = read_hud(img, g)
    for i, pc in enumerate(rd.tray):                      # physics check: grey <=> cannot be placed
        if pc and pc.grey != (not R.placements(rd.board, pc.mask)):
            rd.issues.append(f"tray {i} grey/fit mismatch")
    if not any(rd.tray):
        rd.issues.append("tray empty")
    return rd


# ---- dragging ----
def find_float(img, before, g, mask, color, near=None):
    """Top-left (in fractional cells: row, col) of the dragged piece, or None.
    Uses only pixels that changed since `before` and have the piece's own hue. near=(row, col): look only within .8 cell of it."""
    k = 14 / g.p                                           # 14 px per cell is plenty for +-0.05 cell after interpolation
    M = np.float32([[k, 0, -(g.x - g.p * 1.5) * k], [0, k, -(g.y - g.p * 3) * k]]); size = (14 * 11, 14 * 16)
    a, b = [cv2.warpAffine(cv2.GaussianBlur(q, (0, 0), max(.4 / k, .3)), M, size).astype(np.float32) for q in (img, before)]
    col = np.array(color, np.float32); u = col / np.linalg.norm(col)
    na = np.linalg.norm(a, axis=2) + 1e-3
    hue = (a @ u) / na
    like = ((hue > .965) & (na > .55 * np.linalg.norm(col)) & (np.abs(a - b).max(2) > 14)).astype(np.float32)
    cs = R.cells_of(mask); h, w = 1 + max(r for r, _ in cs), 1 + max(c for _, c in cs)
    ker = np.full((h * 14 + 8, w * 14 + 8), -.35, np.float32)
    for r, c in cs:
        ker[4 + r * 14:4 + (r + 1) * 14, 4 + c * 14:4 + (c + 1) * 14] = 1
    pad = 60
    res = cv2.matchTemplate(cv2.copyMakeBorder(like, pad, pad, pad, pad, cv2.BORDER_CONSTANT), ker, cv2.TM_CCORR) / (len(cs) * 196)
    if near is not None:
        cy, cx = (near[0] + 3) * 14 + pad - 4, (near[1] + 1.5) * 14 + pad - 4; lim = np.zeros(res.shape, np.uint8)
        lim[max(0, int(cy - 11)):max(0, int(cy + 12)), max(0, int(cx - 11)):max(0, int(cx + 12))] = 1
        if not lim.any():
            return None
    _, v, _, (mx, my) = cv2.minMaxLoc(res, None if near is None else lim)
    if v < .45:
        return None

    def sub(line, i):
        if 0 < i < len(line) - 1:
            l, m, r = line[i - 1], line[i], line[i + 1]; d = l - 2 * m + r
            return i + (.5 * (l - r) / d if d < -1e-6 else 0)
        return i
    y, x = sub(res[:, mx], my), sub(res[my], mx)
    return (y - pad + 4) / 14 - 3, (x - pad + 4) / 14 - 1.5


def lines_lit(img, before, g, board, mask, pos, color):
    """While a piece hovers where it would clear lines, the game paints those whole lines in the piece's colour.
    True if exactly the lines that dropping `mask` at `pos` clears are lit: the game's own confirmation of the target."""
    u = np.array(color) / np.linalg.norm(color); r0, c0 = divmod(pos, 8); like = lambda q: q @ u > .985 * np.linalg.norm(q) and np.linalg.norm(q) > .6 * np.linalg.norm(color)
    near = {(r0 + r + a, c0 + c + b) for r, c in R.cells_of(mask) for a in (-1, 0, 1) for b in (-1, 0, 1)}          # may be covered by the piece or its shadow
    tell = [(r, c) for r in range(8) for c in range(8) if board >> (r * 8 + c) & 1 and (r, c) not in near and not like(_patch(before, g, r, c, .3, .7, .3, .7))]

    def lit(p):
        full = board | mask << p; rows = {i for i in range(8) if full >> 8 * i & 255 == 255}; cols = {i for i in range(8) if all(full >> (8 * r + i) & 1 for r in range(8))}
        return {(r, c) for r, c in tell if r in rows or c in cols}
    want = lit(pos)
    if len(want) < 2 or any(lit(p) == want for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc) and 0 <= r0 + dr < 8 and 0 <= c0 + dc < 8
                            for p in [(r0 + dr) * 8 + c0 + dc] if R.can_place(board, mask, p)):
        return False                                       # a neighbouring drop would look the same: this proves nothing
    return {q for q in tell if like(_patch(img, g, *q, .3, .7, .3, .7))} == want


def annotate(img, rd, target=None):
    o = img.copy(); g = rd.geom
    if not g:
        return o
    t = max(1, int(g.p / 40))
    for r in range(8):
        for c in range(8):
            x0, y0, x1, y1 = g.box(c + .06, r + .06, c + .94, r + .94)
            cv2.rectangle(o, (x0, y0), (x1, y1), (0, 255, 0) if rd.board >> (r * 8 + c) & 1 else (110, 110, 110), t)
    for pc in rd.tray:
        if pc:
            x, y = pc.center; cs = R.cells_of(pc.mask); s = TRAY_CELL * g.p
            h, w = 1 + max(r for r, _ in cs), 1 + max(c for _, c in cs)
            for r, c in cs:
                p = (int(x + (c - w / 2) * s), int(y + (r - h / 2) * s))
                cv2.rectangle(o, p, (int(p[0] + s), int(p[1] + s)), (160, 160, 160) if pc.grey else (255, 255, 255), t)
    if target:
        m, pos = target
        for r, c in R.cells_of(m):
            x0, y0, x1, y1 = g.box(pos % 8 + c + .2, pos // 8 + r + .2, pos % 8 + c + .8, pos // 8 + r + .8)
            cv2.rectangle(o, (x0, y0), (x1, y1), (0, 200, 255), t * 2)
    txt = f"{rd.screen} score={rd.score} t={rd.time_left} {'OK' if rd.ok else ';'.join(rd.issues)[:60]}"
    cv2.putText(o, txt, (10, int(max(20, g.y - 2.9 * g.p))), 0, g.p / 130, (0, 255, 255), t)
    return o


class Stabilizer:
    """Temporal consistency: a reading counts only after `need` consecutive identical good frames."""

    def __init__(self, need=3):
        self.need, self.prev, self.run, self.at = need, None, 0, []

    def push(self, rd):
        k = rd.key() if rd.ok else rd.screen if rd.screen == "game_over" else None
        at = [p.center for p in rd.tray if p]              # pieces must also have stopped moving
        still = len(at) == len(self.at) and all(abs(a - b) < .06 * rd.geom.p for p, q in zip(at, self.at) for a, b in zip(p, q))
        self.run = self.run + 1 if k is not None and k == self.prev and still else int(k is not None)
        self.prev, self.at = k, at
        return self.run >= self.need
