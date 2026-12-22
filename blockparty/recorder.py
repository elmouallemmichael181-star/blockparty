"""Session recording: video + one JSON line per event, finalised however the session ends."""
import json, queue, threading, time, zipfile
import cv2
import numpy as np
from .paths import RUNS, DATA


def _js(o):
    return o.item() if isinstance(o, np.generic) else o.tolist() if isinstance(o, np.ndarray) else str(o)


class Recorder:
    def __init__(self, meta, fps=12, video=True, root=None):
        self.dir = (root or RUNS) / (time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 10**6:06d}"); (self.dir / "frames").mkdir(parents=True)
        self.f = open(self.dir / "events.jsonl", "a", buffering=1); self.fps, self.video, self.n = fps, video, 0
        (self.dir / "meta.json").write_text(json.dumps(meta, default=_js, indent=1))
        self.q, self.last, self.closed, self.dropped = queue.Queue(60), -1e9, False, 0
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def _run(self):
        vw = None
        while (it := self.q.get()) is not None:
            kind, a, img = it
            if kind == "png":
                cv2.imwrite(str(self.dir / "frames" / a), img); continue
            if vw is None:
                size = (img.shape[1] // 2 * 2, img.shape[0] // 2 * 2)
                vw = cv2.VideoWriter(str(self.dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
            vw.write(img[:size[1], :size[0]])
        if vw is not None:
            vw.release()

    def frame(self, img, now):
        if self.video and not self.closed and now - self.last >= 1 / self.fps:
            self.last = now
            try:
                self.q.put_nowait(("vid", None, img))
            except queue.Full:
                self.dropped += 1                         # recording never stalls the control loop

    def snapshot(self, name, img):
        if not self.closed:
            self.n += 1
            try:
                self.q.put_nowait(("png", f"{self.n:04d}-{name}.jpg", img))
            except queue.Full:
                self.dropped += 1

    def event(self, kind, **kw):
        if not self.closed:
            self.f.write(json.dumps({"kind": kind, **kw}, default=_js) + "\n")

    def close(self, reason):
        if self.closed:
            return
        self.event("end", reason=reason, dropped_frames=self.dropped); self.closed = True
        self.q.put(None); self.th.join(30); self.f.close()


def sessions(root=None):
    return sorted(p for p in (root or RUNS).glob("*") if (p / "events.jsonl").exists())


def events(d):
    out = []
    for line in (d / "events.jsonl").read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass                                          # torn last line after a crash
    return out


def export(dirs, out):
    """Claude Review package: sessions + strategy versions + mechanics + benchmark."""
    from .paths import ROOT
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in dirs:
            for p in d.rglob("*"):
                if p.is_file():
                    z.write(p, f"sessions/{d.name}/{p.relative_to(d)}")
        for p in [*DATA.glob("*.json"), *(DATA / "strategies").glob("*.json"), *(ROOT / "docs").glob("*.md")]:
            z.write(p, str(p.relative_to(ROOT)))
    return out
