"""Learning evidence from recordings: move reconstruction, scoring fit, piece statistics."""
import hashlib, json, time
from collections import Counter, defaultdict
import cv2
from . import rules as R, vision as V
from .paths import DATA
from .shapes import OBS_FILE


def reconstruct(a, b):
    """The single placement leading from resting state a to b: (slot, pos, lines), None if nothing
    or 'gap' when it cannot be determined uniquely. States are (board, tray masks)."""
    if a[0] == b[0] and tuple(a[1]) == tuple(b[1]):
        return None
    hits, n = [], sum(m is not None for m in a[1])
    for i, m in enumerate(a[1]):
        if m is None:
            continue
        rest = tuple(x if j != i else None for j, x in enumerate(a[1]))
        if not (n == 1 or tuple(b[1]) == rest):
            continue
        for p in R.placements(a[0], m):
            nb, l = R.apply(a[0], m, p)
            if nb == b[0]:
                hits.append((i, p, l))
    return hits[0] if len(hits) == 1 else "gap"


class Coach:
    """Turns a stream of frames of someone playing into verified states and moves."""

    def __init__(self, need=3):
        self.stab, self.geom, self.states, self.moves, self.gaps, self.final, self.size = V.Stabilizer(need), None, [], [], 0, None, None

    def push(self, img, t=0., idx=0):
        if img.shape != self.size:
            self.geom, self.size = None, img.shape
        self.geom = self.geom or V.find_board(img)
        if self.geom is None:
            return None
        rd = V.read(img, self.geom)
        if not self.stab.push(rd):
            return rd
        if rd.screen == "game_over":
            self.final = rd.score; return rd
        s = (rd.board, tuple(p and p.mask for p in rd.tray))
        if self.states and self.states[-1]["key"] == s:
            self.states[-1].update(score=rd.score, t1=t); return rd        # score keeps counting up while at rest
        if self.states:
            m = reconstruct(self.states[-1]["key"], s)
            if m == "gap":
                self.gaps += 1
            elif m:
                self.moves.append(dict(frm=len(self.states) - 1, to=len(self.states), slot=m[0], pos=m[1], lines=m[2], shape=self.states[-1]["key"][1][m[0]]))
        self.states.append(dict(key=s, score=rd.score, t0=t, t1=t, idx=idx, time_left=rd.time_left))
        return rd

    def report(self):
        S = self.states; out = []
        for m in self.moves:
            a, b = S[m["frm"]], S[m["to"]]
            d = b["score"] - a["score"] if None not in (a["score"], b["score"]) else None
            out.append(dict(board=a["key"][0], tray=list(a["key"][1]), slot=m["slot"], pos=m["pos"], shape=m["shape"], predicted_lines=m["lines"],
                            score_before=a["score"], score_after=b["score"], delta=d, actual=b["key"][0], ok=True))
        trays = [[x for x in s["key"][1]] for s in S if all(s["key"][1])]
        return dict(moves=out, trays=trays, gaps=self.gaps, final=self.final)


def replay_video(path, step=1, width=640, annotate=None, log=print):
    cap, c, i = cv2.VideoCapture(str(path)), Coach(), 0; fps = cap.get(5) or 60; vw = None; t0 = time.time()
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            if f.shape[1] > width:
                f = cv2.resize(f, (width, round(f.shape[0] * width / f.shape[1])), interpolation=cv2.INTER_AREA)
            rd = c.push(f, i / fps, i)
            if annotate and rd:
                a = V.annotate(f, rd); a = a[:a.shape[0] // 2 * 2, :a.shape[1] // 2 * 2]
                vw = vw or cv2.VideoWriter(str(annotate), cv2.VideoWriter_fourcc(*"mp4v"), max(1, fps / step), a.shape[1::-1]); vw.write(a)
        i += 1
    if vw:
        vw.release()
    r = c.report(); log(f"{i} frames in {time.time() - t0:.0f}s: {len(r['moves'])} moves, {r['gaps']} gaps, {len(r['trays'])} trays, final {r['final']}")
    return r


def fit_scoring(moves):
    """Bonus = score change - cells placed, grouped by lines cleared at once. A value is confirmed
    only with >=3 agreeing observations that are at least 80% of all (one misread score must not block it); streak/combo dependence shows up as disagreement."""
    by = defaultdict(Counter)
    for m in moves:
        if m.get("ok") and None not in (m.get("score_before"), m.get("score_after")):
            by[m["predicted_lines"]][m["score_after"] - m["score_before"] - bin(m["shape"]).count("1")] += 1
    return {n: dict(observations=sum(c.values()), bonus=c.most_common(1)[0][0], consistent=len(c) == 1, confirmed=c.most_common(1)[0][1] >= 3 and c.most_common(1)[0][1] >= .8 * sum(c.values()), seen=dict(c)) for n, c in sorted(by.items())}


def session_moves(evs):
    """The HUD counts up after a drop, so a move's true total is the one read just before the NEXT release."""
    mv, out = [e for e in evs if e["kind"] == "move"], []
    final = next((e["score"] for e in evs if e["kind"] == "game_over"), None)
    for i, e in enumerate(mv):
        nxt = mv[i + 1]["drag"].get("score") if i + 1 < len(mv) else final
        a, b = (e["settled"] if "settled" in e else (e["drag"].get("score"), nxt))                # fast play records only scores known to have stopped counting
        out.append({**e, "shape": e["tray"][e["slot"]], "ok": e["ok"] and e["actual"] is not None, "score_before": a, "score_after": b})
    return out


def session_trays(evs):
    out, prev = [], None
    for e in evs:
        if e["kind"] in ("move", "state") and all(e["tray"]):
            k = (e["board"], tuple(e["tray"]))
            if k != prev:
                out.append(e["tray"])
            prev = k
    return out


def fingerprint(moves):
    return hashlib.sha1(json.dumps([[m["shape"], m["pos"], str(m["board"])] for m in moves if m["ok"]]).encode()).hexdigest()[:16]


def apply_learning(reports, name, log=print):
    """Merge evidence once per game (identified by its moves, not its file name) into the piece belief and (only if confirmed) the scoring model."""
    led = DATA / "learned_sources.json"; done = json.loads(led.read_text()) if led.exists() else {}
    source = fingerprint(reports["moves"])
    if not reports["moves"] or source in done:
        log(f"{name}: no moves or already learned, skipped"); return False
    obs = json.loads(OBS_FILE.read_text()); n = 0
    for t in reports["trays"]:
        for m in t:
            k = R.show(m, True); obs["counts"][k] = obs["counts"].get(k, 0) + 1; n += 1
    OBS_FILE.write_text(json.dumps(obs, indent=1))
    evf = DATA / "scoring_evidence.json"; ev = json.loads(evf.read_text()) if evf.exists() else []
    ev += [dict(predicted_lines=m["predicted_lines"], shape=m["shape"], score_before=m["score_before"], score_after=m["score_after"], ok=m["ok"]) for m in reports["moves"]]
    evf.write_text(json.dumps(ev)); fit = fit_scoring(ev)
    done[source] = dict(name=name, at=time.time(), pieces=n, moves=len(reports["moves"])); led.write_text(json.dumps(done, indent=1))
    conf = {k: v["bonus"] for k, v in fit.items() if v["confirmed"] and k > 0}
    if conf:
        unit = sorted(b / (10 * k * k) for k, b in conf.items())[len(conf) // 2]
        line = [float(conf.get(k, 10 * k * k * unit)) for k in range(17)]     # unobserved sizes follow the 10 n^2 rule seen so far
        (DATA / "scoring.json").write_text(json.dumps(dict(name="fitted", per_cell=1.0, line=line, confirmed=False, known=sorted(conf)), indent=1))
        log(f"scoring model updated from footage for {sorted(conf)} line(s); retrain with ./bp train")
    log(f"learned {n} pieces, {len(reports['moves'])} moves from {name}")
    return True
