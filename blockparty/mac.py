"""iPhone Mirroring surface through public macOS APIs only (ScreenCaptureKit / screencapture, CGEvent).
NOT exercised in development: no Mac was available. Run `./bp doctor` and `./bp calibrate` first."""
import os, subprocess, tempfile, threading, time
import cv2
import numpy as np
from .device import DeviceLost

BUNDLE, NAMES = "com.apple.ScreenContinuity", ("iPhone Mirroring",)
ESC = 53


def _q():
    import Quartz
    return Quartz


def find_window():
    """-> dict(id, pid, x, y, w, h) in points, or None"""
    Q = _q(); from AppKit import NSRunningApplication
    best = None
    for w in Q.CGWindowListCopyWindowInfo(Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements, Q.kCGNullWindowID) or []:
        pid = w.get("kCGWindowOwnerPID"); app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if not ((app and app.bundleIdentifier() == BUNDLE) or w.get("kCGWindowOwnerName") in NAMES) or w.get("kCGWindowLayer", 0) != 0:
            continue
        b = w["kCGWindowBounds"]; d = dict(id=int(w["kCGWindowNumber"]), pid=int(pid), x=b["X"], y=b["Y"], w=b["Width"], h=b["Height"])
        if d["w"] > 150 and d["h"] > 300 and (best is None or d["w"] * d["h"] > best["w"] * best["h"]):
            best = d
    return best


def permissions():
    Q = _q(); out = {}
    out["screen_recording"] = bool(Q.CGPreflightScreenCaptureAccess())
    try:
        from ApplicationServices import AXIsProcessTrusted
        out["accessibility"] = bool(AXIsProcessTrusted())
    except ImportError:
        out["accessibility"] = bool(Q.CGPreflightPostEventAccess())
    return out


def request_permissions():
    Q = _q(); Q.CGRequestScreenCaptureAccess()
    from ApplicationServices import AXIsProcessTrustedWithOptions
    AXIsProcessTrustedWithOptions({"AXTrustedCheckOptionPrompt": True})


def _cg_to_bgr(im):
    Q = _q(); w, h, bpr = Q.CGImageGetWidth(im), Q.CGImageGetHeight(im), Q.CGImageGetBytesPerRow(im)
    raw = Q.CGDataProviderCopyData(Q.CGImageGetDataProvider(im)); a = np.frombuffer(raw, np.uint8)[:bpr * h].reshape(h, bpr)
    if Q.CGImageGetBitsPerPixel(im) != 32:
        raise DeviceLost("unexpected pixel format")
    px = a[:, :w * 4].reshape(h, w, 4)
    little = Q.CGImageGetBitmapInfo(im) & Q.kCGBitmapByteOrderMask == Q.kCGBitmapByteOrder32Little
    return px[:, :, :3].copy() if little else px[:, :, 2::-1].copy()


class _SCK:
    """Single-window screenshots with ScreenCaptureKit (macOS 14+; Mirroring itself needs 15)."""

    def __init__(self, wid, wpt, hpt, scale):
        import ScreenCaptureKit as K
        self.K = K; ev, box = threading.Event(), {}

        def got(content, err): box.update(c=content, e=err); ev.set()
        K.SCShareableContent.getShareableContentWithCompletionHandler_(got)
        if not ev.wait(5) or box.get("c") is None:
            raise DeviceLost(f"ScreenCaptureKit unavailable: {box.get('e')}")
        win = next((w for w in box["c"].windows() if w.windowID() == wid), None)
        if win is None:
            raise DeviceLost("window not shareable")
        self.f = K.SCContentFilter.alloc().initWithDesktopIndependentWindow_(win); self.c = K.SCStreamConfiguration.alloc().init()
        self.c.setWidth_(int(wpt * scale)); self.c.setHeight_(int(hpt * scale)); self.c.setShowsCursor_(False)
        self.c.setIgnoreShadowsSingleWindow_(True)

    def grab(self):
        ev, box = threading.Event(), {}

        def got(img, err):
            try:
                box["a"] = _cg_to_bgr(img) if img is not None else None
            except Exception as e:
                box["e"] = e
            box.setdefault("e", err); ev.set()
        self.K.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(self.f, self.c, got)
        if not ev.wait(2) or box.get("a") is None:
            raise DeviceLost(f"capture failed: {box.get('e')}")
        return box["a"]


class MacPhone:
    def __init__(self, max_fps=30):
        self.win = find_window()
        if not self.win:
            raise DeviceLost("iPhone Mirroring window not found")
        self.pressed, self.at, self.period, self.last, self.stopped = False, None, 1 / max_fps, 0, False
        self.checked = 0; self._backend()

    def _scale(self):
        from AppKit import NSScreen
        return max((s.backingScaleFactor() for s in NSScreen.screens()), default=2.0)

    def _backend(self):
        try:
            self.cap = _SCK(self.win["id"], self.win["w"], self.win["h"], self._scale())
        except Exception:
            self.cap = None                               # falls back to the slower `screencapture` tool

    def now(self): return time.monotonic()
    def sleep(self, s): time.sleep(s)
    def alive(self): return find_window() is not None

    def _refresh(self):
        """Follow moves; rebuild capture after resizes. While the button is down any change aborts the drag."""
        w = find_window()
        if not w:
            raise DeviceLost("iPhone Mirroring window disappeared")
        if self.pressed and w != self.win:
            raise DeviceLost("window changed during a drag")
        old, self.win = self.win, w
        if (w["id"], w["w"], w["h"]) != (old["id"], old["w"], old["h"]):
            self._backend()

    def size(self):
        if self.now() - self.checked > .25:
            self._refresh(); self.checked = self.now()
        return getattr(self, "px", (int(self.win["w"] * 2), int(self.win["h"] * 2)))

    def grab(self):
        wait = self.period - (self.now() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = self.now()
        if self.cap:
            img = self.cap.grab()
        else:
            fd, f = tempfile.mkstemp(suffix=".png"); os.close(fd)
            try:
                subprocess.run(["screencapture", "-x", "-o", f"-l{self.win['id']}", f], check=True, timeout=5); img = cv2.imread(f)
            finally:
                os.unlink(f)
            if img is None:
                raise DeviceLost("screencapture returned nothing (Screen Recording permission?)")
        self.px = (img.shape[1], img.shape[0])
        return img

    def to_screen(self, x, y):
        """image pixels -> global points; handles Retina and any capture scale"""
        w, h = self.px
        return self.win["x"] + x * self.win["w"] / w, self.win["y"] + y * self.win["h"] / h

    def stop_requested(self):
        """Emergency stop: Esc, or slam the pointer into the top-left screen corner."""
        Q = _q()
        if Q.CGEventSourceKeyState(Q.kCGEventSourceStateHIDSystemState, ESC):
            self.stopped = True
        p = Q.CGEventGetLocation(Q.CGEventCreate(None))
        if p.x < 3 and p.y < 3:
            self.stopped = True
        return self.stopped

    def _post(self, kind, x, y):
        Q = _q(); e = Q.CGEventCreateMouseEvent(None, kind, (x, y), Q.kCGMouseButtonLeft)
        Q.CGEventSetIntegerValueField(e, Q.kCGMouseEventClickState, 1); Q.CGEventPost(Q.kCGHIDEventTap, e); self.at = (x, y)

    def _topmost(self, x, y):
        Q = _q()
        for w in Q.CGWindowListCopyWindowInfo(Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements, Q.kCGNullWindowID) or []:
            b = w["kCGWindowBounds"]
            if w.get("kCGWindowLayer", 0) == 0 and b["X"] <= x < b["X"] + b["Width"] and b["Y"] <= y < b["Y"] + b["Height"]:
                return int(w["kCGWindowNumber"]) == self.win["id"]
        return False

    def activate(self):
        from AppKit import NSRunningApplication, NSWorkspace
        if NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier() != self.win["pid"]:
            NSRunningApplication.runningApplicationWithProcessIdentifier_(self.win["pid"]).activateWithOptions_(2); time.sleep(.3)

    def down(self, x, y):
        Q = _q(); self._refresh(); self.activate(); sx, sy = self.to_screen(x, y)
        if not self._topmost(sx, sy):
            raise DeviceLost("another window covers the phone; not clicking")
        self._post(Q.kCGEventMouseMoved, sx, sy); time.sleep(.02); self._post(Q.kCGEventLeftMouseDown, sx, sy); self.pressed = True

    def move(self, x, y):
        Q = _q()
        self._post(Q.kCGEventLeftMouseDragged if self.pressed else Q.kCGEventMouseMoved, *self.to_screen(x, y))

    def up(self):
        if self.pressed:
            self._post(_q().kCGEventLeftMouseUp, *self.at); self.pressed = False
