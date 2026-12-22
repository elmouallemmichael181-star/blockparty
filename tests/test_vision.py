"""Recognition on hand-labelled frames of the real recording (tests/frames), at several window sizes."""
import json
from pathlib import Path
import cv2, numpy as np, pytest
from blockparty import rules as R, vision as V
from blockparty.device import SimPhone
from blockparty.fixtures import recorded_states

D = Path(__file__).parent / "frames"
LAB = json.loads((D / "labels.json").read_text()); ST = recorded_states()


def load(n, w=640):
    im = cv2.imread(str(D / f"{n}.jpg"))
    return im if w == 640 else cv2.resize(im, None, fx=w / 640, fy=w / 640, interpolation=cv2.INTER_AREA if w < 640 else cv2.INTER_CUBIC)


def geom(w=640):
    g = V.find_board(load("00016", w)); assert g; return g


def key(rd): return rd.board, tuple(p and p.mask for p in rd.tray)


@pytest.mark.parametrize("w", [360, 480, 640, 900])
def test_resting_frames(w):
    g, names = geom(w), [n for n, l in LAB.items() if l["kind"] == "rest"]
    bad = {}
    for n in names:
        rd = V.read(load(n, w), g); l = LAB[n]
        if not rd.ok or key(rd) != ST[l["state"]] or (rd.score != l["score"]):
            bad[n] = (rd.issues, rd.score, R.show(rd.board))
    assert not bad and len(names) >= 40


@pytest.mark.parametrize("w", [360, 640])
def test_moving_frames_are_never_accepted_as_settled(w):
    """1290 is a piece held exactly on the grid: one frame can look settled, which is why three are required."""
    g = geom(w); acc = [n for n, l in LAB.items() if l["kind"] == "motion" and V.read(load(n, w), g).ok]
    assert set(acc) <= {"01290"}


@pytest.mark.parametrize("w", [360, 640])
def test_settling_frames_refused_or_correct(w):
    g = geom(w)
    for n, l in LAB.items():
        if l["kind"] == "settling":
            rd = V.read(load(n, w), g); assert not rd.ok or key(rd) == ST[l["state"]]


def test_game_over_and_timer():
    g = geom()
    for n in ("01628", "01641", "01654"):
        rd = V.read(load(n), g); assert rd.screen == "game_over" and rd.score == 38
    assert [V.read(load(n), g).time_left for n in ("00016", "00391", "00706", "01173")] == [297, 291, 285, 278]


def test_board_found_without_help():
    g = geom()
    for n, l in LAB.items():
        if l["kind"] == "rest":
            q = V.find_board(load(n)); assert q and abs(q.x - g.x) < 3 and abs(q.y - g.y) < 3 and abs(q.p - g.p) < .5


def test_grey_piece_is_a_piece():
    rd = V.read(load("01147"), geom()); assert rd.tray[0].grey and rd.tray[0].mask == R.parse("X../X../XXX") and not rd.tray[1].grey


def test_dragged_piece_and_preview_located():
    g = geom(); before = load("00301"); pc = V.read(before, g).tray[2]
    r, c = V.find_float(load("00361"), before, g, pc.mask, pc.color)
    assert abs(r - .43) < .12 and abs(c - 3.07) < .12                  # measured by hand on the full-size frame
    assert V.find_float(before, before, g, pc.mask, pc.color) is None


@pytest.mark.parametrize("junk", ["black", "noise", "white", "tiny"])
def test_unexpected_screens(junk):
    rng = np.random.default_rng(0)
    im = dict(black=np.zeros((1390, 640, 3), np.uint8), white=np.full((1390, 640, 3), 255, np.uint8), tiny=np.zeros((20, 10, 3), np.uint8),
              noise=rng.integers(0, 255, (1390, 640, 3), dtype=np.uint8))[junk]
    assert not V.read(im).ok and not V.read(im, V.Geometry(28, 348, 73)).ok


def test_every_shape_in_tray():
    from blockparty.shapes import MASKS
    for i in range(0, len(MASKS), 3):
        d = SimPhone(1); d.game.tray = (MASKS[i:i + 3] + [1, 1])[:3]
        rd = V.read(d.grab(), V.find_board(d.grab())); assert rd.ok, rd.issues
        assert [p.mask for p in rd.tray] == d.game.tray


@pytest.mark.parametrize("w", [360, 500, 640])
@pytest.mark.parametrize("col", range(6))
def test_every_shape_colour_and_size(w, col):
    """Includes three identical wide pieces, which fill most of a tray row."""
    from blockparty.shapes import MASKS
    d = SimPhone(1, w); g = V.find_board(d.grab()); d.tray_col = [col] * 3
    for m in MASKS:
        d.game.tray = [m] * 3; rd = V.read(d.grab(), g)
        assert rd.ok and [p.mask for p in rd.tray] == [m] * 3, (R.show(m, True), rd.issues)


def test_random_boards():
    import random
    rng = random.Random(3); g = V.find_board(SimPhone(1).grab())
    for _ in range(40):
        d = SimPhone(1); b = sum(1 << i for i in range(64) if rng.random() < rng.choice([.2, .5, .8])); d.game.board = b
        for i in range(64):
            d.cells[i // 8, i % 8] = rng.randint(1, 6) if b >> i & 1 else 0
        if not d.over():
            assert V.read(d.grab(), g).board == b


def test_live_lines_light_up_before_a_clear():
    """First live game: the hovering piece turned three whole columns red, which used to derail the tracking."""
    before = cv2.imread(str(D / "live_before3.jpg")); g = V.find_board(before); rd = V.read(before, g); pc = rd.tray[2]
    assert rd.ok and rd.score == 24 and R.show(pc.mask, True) == "XXX/..X"
    lit, off = (cv2.imread(str(D / f"live_{n}.jpg")) for n in ("lit3", "hover_off")); pos = 2 * 8 + 5
    assert R.apply(rd.board, pc.mask, pos)[1] == 3
    assert V.lines_lit(lit, before, g, rd.board, pc.mask, pos, pc.color) and not V.lines_lit(off, before, g, rd.board, pc.mask, pos, pc.color)
    r, c = V.find_float(lit, before, g, pc.mask, pc.color, near=(2.1, 5.)); assert abs(r - 2.2) < .4 and abs(c - 5) < .2


def test_live_tray_with_off_centre_piece():
    """This tray stopped the first live game."""
    rd = V.read(cv2.imread(str(D / "live_tray_offset.jpg")))
    assert rd.ok and [R.show(p.mask, True) for p in rd.tray] == ["XX/X.", "X", "XXX/X../X.."] and rd.score == 146
