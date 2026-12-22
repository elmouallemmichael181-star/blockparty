"""Minimal local control panel (127.0.0.1 only, token protected). Shows measured values only."""
import json, secrets, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from . import rules as R, strategies as S
from .paths import DATA, RUNS
from .bot import Bot, Status
from .recorder import Recorder, export, sessions

PB = DATA / "personal_best.json"
PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Block Party bot</title><style>
body{font:15px system-ui;margin:24px;max-width:720px;color:#1c1c22;background:#fafafa}@media(prefers-color-scheme:dark){body{color:#eee;background:#17171c}}
button{font:inherit;padding:8px 14px;margin:0 6px 8px 0}#stop{background:#c62828;color:#fff;border:0;border-radius:6px}
.r{display:flex;gap:28px;flex-wrap:wrap}table{border-collapse:collapse}td{padding:3px 14px 3px 0}#b{display:grid;grid-template-columns:repeat(8,22px);gap:2px}#b i{height:22px;background:#8883}#b i.x{background:#4a6cf0}pre{white-space:pre-wrap}</style>
<h2>Block Party bot</h2><div><button data-c=start>Start</button><button data-c=observe>Observe only</button><button data-c=calibrate>Calibrate</button><button data-c=train>Training mode</button><button data-c=stopsoft>Stop</button><button id=stop data-c=estop>Emergency stop</button><button data-c=export>Export session</button></div>
<div class=r><div id=b></div><table id=t></table></div><p id=m></p><pre id=l></pre><p>On the Mac, Esc or the pointer in the top-left screen corner also stops everything.</p>
<script>const T=location.hash.slice(1),q=(p,m)=>fetch(p,{method:m,headers:{'X-Token':T}}).then(r=>r.json());
document.querySelectorAll('button').forEach(b=>b.onclick=()=>q('/do/'+b.dataset.c,'POST').then(r=>m.textContent=r.message||''));
setInterval(()=>q('/status','GET').then(s=>{b.innerHTML=s.cells.split('').map(c=>'<i class="'+(c=='X'?'x':'')+'"></i>').join('');
t.replaceChildren(...s.rows.map(([k,v])=>{const r=document.createElement('tr');for(const x of[k,v]){const d=document.createElement('td');d.textContent=x;r.append(d)}return r}));l.textContent=s.log}),400)</script>"""


class Controller:
    def __init__(self, make_device):
        self.make, self.st, self.bot, self.th, self.dir, self.msg = make_device, Status(), None, None, None, ""

    def busy(self): return self.th is not None and self.th.is_alive()

    def _go(self, fn):
        if self.busy():
            return "already running; stop first"
        self.th = threading.Thread(target=fn, daemon=True); self.th.start(); return "started"

    def play(self, observe=False, max_moves=None):
        def run():
            self.st = Status(state="starting")
            try:
                dev = self.make(); s = S.champion(); rec = Recorder(dict(strategy=s.id, observe=observe, scoring=S.scoring().__dict__)); self.dir = rec.dir; self.st.recording = str(rec.dir)
                self.bot = Bot(dev, s, rec, observe=observe, status=self.st, max_moves=max_moves, wait_s=600); self.bot.run()
                if self.bot.final and not observe and not getattr(dev, "simulated", False) and self.bot.final > (best() or 0):
                    PB.write_text(json.dumps(dict(score=self.bot.final, session=rec.dir.name, strategy=s.id)))
            except Exception as e:
                self.st.state, self.st.reason = "stopped", f"{type(e).__name__}: {e}"
        return self._go(run)

    def train(self):
        def run():
            from . import bench, train
            self.st = Status(state="training", strategy=S.champion().id); log = lambda m: setattr(self.st, "log", (self.st.log + [m])[-8:])
            try:
                c = S.champion(); s = train.td(10, warm=c.network or None, seed_block=1 + S._champ()["trials"], alpha=.3, log=log)
                bench.try_promote(c.but(network=s.network, training=s.training) if c.eval == 2 else s, log=log)
            except Exception as e:
                self.st.reason = f"{type(e).__name__}: {e}"
            self.st.state = "stopped"
        return self._go(run)

    def do(self, c):
        if c in ("stopsoft", "estop"):
            if self.bot:
                self.bot.stop = True
                if c == "estop":
                    self.bot.dev.stopped = self.bot.dev.stop = True      # also aborts a drag in progress
            return "stopping" if self.busy() else "nothing running"
        if c == "start": return self.play()
        if c == "observe": return self.play(True)
        if c == "calibrate": return self.play(max_moves=5)
        if c == "train": return self.train()
        if c == "export":
            ds = [self.dir] if self.dir else sessions()[-1:]
            return "saved " + str(export(ds, RUNS / f"claude-review-{ds[0].name}.zip")) if ds else "no session yet"
        return "unknown command"

    def status(self):
        s = self.st; f = lambda v, u="": "-" if v is None else f"{v}{u}"
        t = None if s.time_left is None else f"{s.time_left // 60}:{s.time_left % 60:02d}"
        return dict(cells=R.show(s.board).replace("/", ""), log="\n".join(s.log), rows=[("State", s.state + (f" ({s.reason})" if s.reason else "")), ("Score", f(s.score)), ("Personal best", f(best())),
                    ("Time left", f(t)), ("Move", s.move or "-"), ("Placed / failed", f"{s.placed} / {s.failed}"), ("Decision", f"{s.decision_ms:.0f} ms"), ("Last move total", f"{s.move_ms:.0f} ms"), ("Strategy", s.strategy or S.champion().id), ("Recording", s.recording or "off")])


def best():
    return json.loads(PB.read_text())["score"] if PB.exists() else None


def serve(make_device, port=8765, browser=True):
    ctl, tok = Controller(make_device), secrets.token_urlsafe(16)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def out(self, body, kind="application/json", code=200):
            self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def auth(self): return secrets.compare_digest(self.headers.get("X-Token", ""), tok)

        def do_GET(self):
            if self.path == "/": return self.out(PAGE.encode(), "text/html")
            if self.path == "/status" and self.auth(): return self.out(json.dumps(ctl.status()).encode())
            self.out(b"{}", code=403)

        def do_POST(self):
            if not (self.path.startswith("/do/") and self.auth()): return self.out(b"{}", code=403)
            self.out(json.dumps(dict(message=ctl.do(self.path[4:]))).encode())
    srv = ThreadingHTTPServer(("127.0.0.1", port), H); url = f"http://127.0.0.1:{srv.server_port}/#{tok}"
    srv.ctl, srv.url = ctl, url
    if browser:
        print("control panel:", url); webbrowser.open(url)
    return srv
