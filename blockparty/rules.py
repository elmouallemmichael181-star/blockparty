"""Reference rules in plain Python. Deliberately independent of the C++ engine: it is
the oracle the engine is tested against, and the live loop's second legality check."""
from dataclasses import dataclass, field

N = 8
FULL = (1 << 64) - 1


def mask_of(cells):
    r0, c0 = min(r for r, _ in cells), min(c for _, c in cells)
    return sum(1 << ((r - r0) * 8 + c - c0) for r, c in set(cells))


def cells_of(mask):
    return [(i // 8, i % 8) for i in range(64) if mask >> i & 1]


def parse(text):
    """'X./XX' -> normalised mask"""
    return mask_of([(r, c) for r, row in enumerate(text.split("/")) for c, x in enumerate(row) if x == "X"])


def show(mask, box=False):
    cs = cells_of(mask)
    h, w = (max(r for r, _ in cs) + 1, max(c for _, c in cs) + 1) if box and cs else (8, 8)
    return "/".join("".join("X" if mask >> (r * 8 + c) & 1 else "." for c in range(w)) for r in range(h))


def can_place(board, mask, pos):
    r0, c0 = divmod(pos, 8)
    return all(r0 + r < 8 and c0 + c < 8 and not board >> ((r0 + r) * 8 + c0 + c) & 1 for r, c in cells_of(mask))


def placements(board, mask):
    return [p for p in range(64) if can_place(board, mask, p)]


def apply(board, mask, pos):
    """-> (board after simultaneous row+column clears, lines cleared)"""
    if not can_place(board, mask, pos):
        raise ValueError("illegal placement")
    r0, c0 = divmod(pos, 8)
    g = [[board >> (r * 8 + c) & 1 for c in range(8)] for r in range(8)]
    for r, c in cells_of(mask):
        g[r0 + r][c0 + c] = 1
    rows = [r for r in range(8) if all(g[r])]
    cols = [c for c in range(8) if all(g[r][c] for r in range(8))]
    out = sum(1 << (r * 8 + c) for r in range(8) for c in range(8) if g[r][c] and r not in rows and c not in cols)
    return out, len(rows) + len(cols)


@dataclass
class Scoring:
    """per_cell is CONFIRMED (docs/MECHANICS.md). The default line[n] = 10 n^2 fits the two clears seen live (n = 1 and 3); other sizes are extrapolated."""
    name: str = "quadratic"
    per_cell: float = 1.0
    line: list = field(default_factory=lambda: [10.0 * n * n for n in range(17)])
    confirmed: bool = False
    known: list = field(default_factory=list)        # line counts whose bonus was confirmed in real games

    def points(self, mask, lines):
        return self.per_cell * bin(mask).count("1") + self.line[lines]


HYPOTHESES = {
    "triangular": Scoring("triangular", 1.0, [10 * n * (n + 1) / 2 for n in range(17)]),
    "flat": Scoring("flat", 1.0, [10.0 * n for n in range(17)]),
    "quadratic": Scoring(),
    "cells_only": Scoring("cells_only", 1.0, [0.0] * 17),
}


class Game:
    """Minimal stateful game used by tests and the simulated phone."""

    def __init__(self, dealer, scoring=None):
        self.dealer, self.scoring = dealer, scoring or Scoring()
        self.board, self.score, self.lines = 0, 0.0, 0
        self.tray = list(dealer())

    def over(self):
        return not any(m and placements(self.board, m) for m in self.tray)

    def place(self, slot, pos):
        m = self.tray[slot]
        if not m or not can_place(self.board, m, pos):
            return False
        self.board, n = apply(self.board, m, pos)
        self.score += self.scoring.points(m, n)
        self.lines += n
        self.tray[slot] = None
        if not any(self.tray):
            self.tray = list(self.dealer())
        return True
