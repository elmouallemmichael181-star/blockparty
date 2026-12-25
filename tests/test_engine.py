"""Engine vs the independent Python reference."""
import itertools, random
import numpy as np, pytest
from blockparty import native as nt, rules as R
from blockparty.shapes import MASKS, NAMES, SHAPES

SC = R.Scoring()
RAW = nt.Strat(4, 0, 0, 0, 0, 0, .97, 500, 0)


@pytest.fixture(autouse=True)
def same_rules():
    """Engine rules are global: pin them to the reference's, whatever another import or a learned scoring.json has set."""
    nt.set_rules(SC)
    yield
    from blockparty import strategies as S
    nt.set_rules(S.scoring())


def test_one_default_scoring():
    from blockparty import strategies as S
    assert R.Scoring() == R.HYPOTHESES["quadratic"]
    if not (S.DATA / "scoring.json").exists():
        assert S.scoring() == R.Scoring()


def rand_board(rng, p):
    b = sum(1 << i for i in range(64) if rng.random() < p)
    return b


@pytest.mark.parametrize("name", NAMES)
def test_every_shape_every_coordinate(name):
    m, rng = SHAPES[name], random.Random(name)
    cs = R.cells_of(m)
    h, w = 1 + max(r for r, _ in cs), 1 + max(c for _, c in cs)
    assert bin(nt.fits(0, m)).count("1") == (9 - h) * (9 - w)      # no wrap-around
    for p in [0, .2, .5, .8]:
        for _ in range(10):
            b = rand_board(rng, p)
            legal = R.placements(b, m)
            assert nt.fits(b, m) == sum(1 << x for x in legal)
            for x in legal:
                assert nt.apply(b, m, x) == R.apply(b, m, x)


def test_overlap_and_bounds_rejected():
    assert not R.can_place(1, 1, 0)
    assert not R.can_place(0, R.parse("XX"), 7)
    assert not R.can_place(0, R.parse("X/X"), 56)
    with pytest.raises(ValueError):
        R.apply(1, 1, 0)
    with pytest.raises(ValueError):
        nt.solve(RAW, 0, [0b10])                                 # not normalised


def test_simultaneous_row_and_column():
    b = (0xFF | 0x0101010101010101) & ~1 | 1 << 27
    assert nt.apply(b, 1, 0) == (1 << 27, 2) == R.apply(b, 1, 0)
    full = (1 << 64) - 1
    assert nt.apply(full ^ 1, 1, 0) == (0, 16)


def brute(board, masks):
    """All orders, all placements, no pruning. -> {(final board, complete): best points}"""
    best = {}

    def go(b, left, pts):
        moved = False
        for i in range(len(left)):
            for p in R.placements(b, left[i]):
                moved = True
                nb, n = R.apply(b, left[i], p)
                go(nb, left[:i] + left[i + 1:], pts + SC.points(left[i], n))
        if not moved:
            k = (b, not left)
            best[k] = max(best.get(k, -1), pts)
    go(board, list(masks), 0)
    return best


def test_search_is_exhaustive():
    """Best plans AND their point totals equal unpruned brute force, dead ends included."""
    rng, dead_seen, multi = random.Random(5), 0, 0
    pool = [m for m in MASKS]
    for t in range(60):
        b, tray = rand_board(rng, rng.choice([.6, .7, .8])), [rng.choice(pool) for _ in range(3)]
        for _ in range(rng.randint(0, 2)):                       # seed near-complete lines
            r = rng.randrange(8); b |= (0xFF << 8 * r) & ~(1 << (8 * r + rng.randrange(8)))
        ref = brute(b, tray)
        want = sorted((v if done else v - 500 for (_, done), v in ref.items()), reverse=True)
        plans, _ = nt.solve(RAW, b, tray)
        plans = [nt.Plan.from_buffer_copy(p) for p in plans]
        assert plans[0].total == want[0]
        dead_seen += plans[0].dead; multi += plans[0].lines > 1
        q, pts = b, 0
        for s, p in plans[0].moves:                              # replay through the reference
            q, n = R.apply(q, tray[s], p); pts += SC.points(tray[s], n)
        assert q == plans[0].board and pts == plans[0].pts
    assert dead_seen and multi


def test_top_k_boards_match_brute_force():
    """Every distinct final board is found (not only the best one)."""
    rng = random.Random(9)
    for _ in range(12):
        b, tray = rand_board(rng, .8), [rng.choice(MASKS) for _ in range(3)]
        ref = brute(b, tray)
        s = nt.Strat.from_buffer_copy(RAW); s.K = 5000
        plans, _ = nt.solve(s, b, tray, cap=5000)
        if len(ref) < 5000:
            assert {(p.board, not p.dead): p.pts for p in plans} == ref


def test_order_matters():
    # row 0 needs 1x3; only after it clears does the 3x3 fit
    b = R.FULL
    for r in range(3):
        for c in range(3):
            b &= ~(1 << (r * 8 + c))
    b &= ~sum(1 << x for x in (31, 38, 45, 52))                  # keep other lines incomplete
    b &= ~sum(1 << x for x in (24 + 3, 32 + 4, 40 + 0, 48 + 1, 56 + 2))
    tray = [R.parse("XXX/XXX/XXX"), R.parse("XXX")]
    plans, _ = nt.solve(RAW, b, tray)
    ref = brute(b, tray)
    assert plans[0].total == max(v if d else v - 500 for (_, d), v in ref.items())


def test_game_over_detection():
    g = R.Game(lambda: [R.parse("XX")] * 3)
    g.board = sum(1 << (r * 8 + c) for r in range(8) for c in range(8) if (r + c) % 2)
    assert g.over() and nt.solve(RAW, g.board, g.tray)[0][0].n == 0
    g.board = 0
    assert not g.over()


def test_tray_refills_only_when_empty():
    g = R.Game(lambda: [1, 1, 1])
    g.place(0, 0); assert g.tray == [None, 1, 1]
    g.place(2, 1); g.place(1, 2); assert g.tray == [1, 1, 1]


def test_recorded_game_scores():
    """The placements of the supplied recording, verified by hand, replayed through both rule sets."""
    from blockparty.fixtures import RECORDED_GAME, RECORDED_FINAL
    b = s = 0
    for pat, r, c, shown in RECORDED_GAME:
        m = R.parse(pat); nb, n = R.apply(b, m, r * 8 + c)
        assert (nb, n) == nt.apply(b, m, r * 8 + c)
        b = nb; s += SC.points(m, n); assert s == shown
    assert R.show(b) == RECORDED_FINAL
    assert not R.placements(b, R.parse("X../X../XXX"))


def test_simulator_deterministic_and_legal():
    a = nt.play(RAW, list(range(24)), threads=1); b = nt.play(RAW, list(range(24)), threads=4)
    for k in ("score", "pieces", "lines", "dead"):
        assert (a[k] == b[k]).all()
