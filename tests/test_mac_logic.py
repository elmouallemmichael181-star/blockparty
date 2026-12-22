"""mac.py against a fake Quartz/AppKit. Checks our logic only; real macOS behaviour needs ./bp doctor on a Mac."""
import sys, types
import numpy as np, pytest


class Ev:
    def __init__(s, kind=None, pos=(500, 500)): s.kind, s.pos = kind, pos


@pytest.fixture
def fake(monkeypatch):
    st = types.SimpleNamespace(posted=[], esc=False, cursor=(500, 500), wins=[
        {"kCGWindowOwnerPID": 7, "kCGWindowOwnerName": "iPhone Mirroring", "kCGWindowLayer": 0, "kCGWindowNumber": 42, "kCGWindowBounds": dict(X=100, Y=50, Width=320, Height=700)}])
    q = types.ModuleType("Quartz")
    for i, n in enumerate("kCGWindowListOptionOnScreenOnly kCGWindowListExcludeDesktopElements kCGNullWindowID kCGMouseButtonLeft kCGMouseEventClickState kCGHIDEventTap kCGEventSourceStateHIDSystemState".split()): setattr(q, n, i)
    for n in "MouseMoved LeftMouseDown LeftMouseUp LeftMouseDragged".split(): setattr(q, "kCGEvent" + n, n)
    q.CGWindowListCopyWindowInfo = lambda a, b: st.wins
    q.CGEventSourceKeyState = lambda a, k: st.esc and k == 53
    q.CGEventCreate = lambda a: Ev(); q.CGEventGetLocation = lambda e: types.SimpleNamespace(x=st.cursor[0], y=st.cursor[1])
    q.CGEventCreateMouseEvent = lambda a, kind, pos, b: Ev(kind, pos); q.CGEventSetIntegerValueField = lambda *a: None
    q.CGEventPost = lambda tap, e: st.posted.append((e.kind, e.pos))
    a = types.ModuleType("AppKit"); app = types.SimpleNamespace(bundleIdentifier=lambda: "com.apple.ScreenContinuity", processIdentifier=lambda: 7, activateWithOptions_=lambda o: True)
    a.NSRunningApplication = types.SimpleNamespace(runningApplicationWithProcessIdentifier_=lambda p: app if p == 7 else None)
    a.NSWorkspace = types.SimpleNamespace(sharedWorkspace=lambda: types.SimpleNamespace(frontmostApplication=lambda: app)); a.NSScreen = types.SimpleNamespace(screens=lambda: [types.SimpleNamespace(backingScaleFactor=lambda: 2.0)])
    monkeypatch.setitem(sys.modules, "Quartz", q); monkeypatch.setitem(sys.modules, "AppKit", a)
    from blockparty import mac
    monkeypatch.setattr(mac, "_SCK", lambda *a: types.SimpleNamespace(grab=lambda: np.zeros((1400, 640, 3), np.uint8)))
    return st, mac


def test_retina_mapping_and_window_move(fake):
    st, mac = fake; d = mac.MacPhone(); d.grab()
    assert d.to_screen(0, 0) == (100, 50) and d.to_screen(640, 1400) == (420, 750) and d.to_screen(320, 700) == (260, 400)
    st.wins[0] = {**st.wins[0], "kCGWindowBounds": dict(X=300, Y=80, Width=320, Height=700)}; d._refresh()
    assert d.to_screen(320, 700) == (460, 430)


def test_drag_event_sequence(fake):
    st, mac = fake; d = mac.MacPhone(); d.grab(); d.down(100, 200); d.move(120, 220); d.up(); d.up()
    assert [k for k, _ in st.posted] == ["MouseMoved", "LeftMouseDown", "LeftMouseDragged", "LeftMouseUp"]


def test_covered_window_is_not_clicked(fake):
    st, mac = fake; d = mac.MacPhone(); d.grab()
    st.wins.insert(0, {"kCGWindowOwnerPID": 9, "kCGWindowOwnerName": "Mail", "kCGWindowLayer": 0, "kCGWindowNumber": 1, "kCGWindowBounds": dict(X=0, Y=0, Width=900, Height=900)})
    with pytest.raises(mac.DeviceLost): d.down(100, 200)
    assert not st.posted


def test_window_change_mid_drag_and_disappearance(fake):
    st, mac = fake; d = mac.MacPhone(); d.grab(); d.down(100, 200)
    st.wins[0] = {**st.wins[0], "kCGWindowBounds": dict(X=0, Y=0, Width=300, Height=650)}
    with pytest.raises(mac.DeviceLost): d._refresh()
    d.up(); st.wins.clear()
    with pytest.raises(mac.DeviceLost): d._refresh()


def test_emergency_stop(fake):
    st, mac = fake; d = mac.MacPhone(); assert not d.stop_requested()
    st.cursor = (0, 0); assert d.stop_requested(); st.cursor = (500, 500); assert d.stop_requested()   # latched
    e = mac.MacPhone(); st.esc = True; assert e.stop_requested()
