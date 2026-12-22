"""Hand-verified transcript of the supplied recording: shape, row, col, score shown afterwards."""
RECORDED_GAME = [
    ("X./X./XX", 4, 0, 4), ("X./XX", 2, 0, 7), ("X", 4, 3, 8),
    ("XX", 5, 3, 10), (".X/XX", 3, 1, 13), ("X/X/X", 0, 3, 16),
    ("X", 2, 1, 17), ("XX/X.", 6, 2, 20), ("XX/XX", 3, 4, 24),
    (".X/XX", 5, 4, 27), ("XX", 0, 4, 29), ("X./XX", 0, 1, 32),
    ("X/X/X", 5, 7, 35), ("XX/.X", 2, 5, 38),
]
RECORDED_FINAL = ".X.XXX../.XXX..../XX.X.XX./XXX.XXX./XXXXXX../X..XXX.X/XXXXXX.X/..X....X"  # read from pixels, frame 1602

# Trays in order of appearance and the (tray, slot) each placement used, also hand verified.
TRAYS = [["X./X./XX", "X./XX", "X"], [".X/XX", "XX", "X/X/X"], ["XX/X.", "X", "XX/XX"],
         ["X./XX", ".X/XX", "XX"], ["X../X../XXX", "X/X/X", "XX/.X"]]
SLOTS_USED = [0, 1, 2, 1, 0, 2, 1, 0, 2, 1, 2, 0, 1, 2]


def recorded_states():
    """Every resting state of the recording: [(board, (mask|None)*3)], state k = after k placements."""
    from . import rules as R
    b, tray, t = 0, [R.parse(p) for p in TRAYS[0]], 0
    out = [(b, tuple(tray))]
    for (pat, r, c, _), slot in zip(RECORDED_GAME, SLOTS_USED):
        assert tray[slot] == R.parse(pat)
        b, _n = R.apply(b, tray[slot], r * 8 + c); tray[slot] = None
        if not any(tray) and t + 1 < len(TRAYS):
            t += 1; tray = [R.parse(p) for p in TRAYS[t]]
        out.append((b, tuple(tray)))
    return out
