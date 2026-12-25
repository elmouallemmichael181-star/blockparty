// Block Party solver core. Board = 64-bit bitboard, bit = row*8+col, (0,0) top-left.
// Shapes are passed in as normalised masks, so any geometry the camera sees works.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
typedef uint64_t u64;
#define API extern "C" __attribute__((visibility("default")))

static const int NF = 16;            // linear features
static const int NT = 60 * 4096 + 16 * 256;  // n-tuple weights
static const u64 COLA = 0x0101010101010101ULL;

static inline int pop(u64 x) { return __builtin_popcountll(x); }
static inline int ctz(u64 x) { return __builtin_ctzll(x); }

struct Shape { u64 mask; u64 valid; int n, w, h; uint8_t off[64]; };

static bool makeShape(u64 m, Shape &s) {
  if (!m) return false;
  int w = 0, h = 0; s.n = 0; s.mask = m;
  bool top = false, left = false;
  for (u64 t = m; t; t &= t - 1) {
    int o = ctz(t), r = o >> 3, c = o & 7;
    s.off[s.n++] = o; h = std::max(h, r + 1); w = std::max(w, c + 1);
    top |= r == 0; left |= c == 0;
  }
  if (!top || !left) return false;   // must be normalised
  s.w = w; s.h = h; s.valid = 0;
  for (int r = 0; r + h <= 8; r++) for (int c = 0; c + w <= 8; c++) s.valid |= 1ULL << (r * 8 + c);
  return true;
}
static inline u64 fits(const Shape &s, u64 b) {
  u64 e = ~b, m = s.valid;
  for (int i = 0; i < s.n; i++) m &= e >> s.off[i];
  return m;
}
// Clears full rows and columns simultaneously; returns the number of lines.
static inline int clearLines(u64 &b) {
  u64 r = b & (b >> 1); r &= r >> 2; r &= r >> 4; r &= COLA;
  u64 c = b & (b >> 8); c &= c >> 16; c &= c >> 32; c &= 0xFF;
  if (!(r | c)) return 0;
  int n = pop(r) + pop(c);
  b &= ~((r * 0xFF) | (c * COLA));
  return n;
}
static inline u64 transpose(u64 x) {
  u64 t;
  t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL; x ^= t ^ (t << 7);
  t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL; x ^= t ^ (t << 14);
  t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL; x ^= t ^ (t << 28);
  return x;
}

struct Rules { double perCell; double line[17]; };   // line[n] = points for n simultaneous lines
static Rules G = {1.0, {0, 10, 40, 90, 160, 250, 360, 490, 640, 810, 1000, 1210, 1440, 1690, 1960, 2250, 2560}};

struct Catalog { std::vector<Shape> s; std::vector<double> belief; };
static Catalog C;

struct Strat {           // mirrored in native.py
  int32_t kind;          // 0 random 1 first-fit 2 greedy lines (1 piece) 3 basic heuristic (1 piece) 4 full search
  int32_t eval;          // 0 none 1 linear 2 n-tuple
  int32_t K, M;          // look-ahead: top-K plans, M sampled future trays (0 = off)
  int32_t beam;          // beam width inside look-ahead (0 = exhaustive)
  int32_t timeAware;
  double gamma, death, comboBonus;
  double w[NF];
};
static std::vector<float> NTW(NT, 0.f);

// ---------- evaluation ----------
static Shape KEY[10]; static bool keyInit = false;
static void initKeys() {
  if (keyInit) return;
  const u64 ks[10] = {0x070707, 0x1F, 0x0101010101ULL, 0x0707, 0x030303, 0x070101, 0x070404, 0x010107, 0x040407, 0x0303};
  for (int i = 0; i < 10; i++) makeShape(ks[i], KEY[i]);
  keyInit = true;
}
static struct KeyBoot { KeyBoot() { initKeys(); } } keyBoot;

static void features(u64 b, double *f) {
  const u64 L = COLA, R = COLA << 7;
  u64 e = ~b;
  f[0] = pop(b) / 8.0;
  // filled/empty boundaries, walls counted as filled
  f[1] = (pop((b ^ (b >> 1)) & ~R) + pop((b ^ (b >> 8)) & 0x00FFFFFFFFFFFFFFULL) +
          pop(e & L) + pop(e & R) + pop(e & 0xFF) + pop(e >> 56)) / 8.0;
  u64 n = (b << 8) | 0xFF, s = (b >> 8) | (0xFFULL << 56), w = ((b & ~R) << 1) | L, x = ((b & ~L) >> 1) | R;
  f[2] = pop(e & n & s & w & x);                               // isolated single holes
  f[3] = pop(e & ((n & s & (w ^ x)) | (w & x & (n ^ s))));     // dead ends
  int comps = 0, big = 0;
  for (u64 t = e; t;) {
    u64 q = t & -t, p = 0;
    while (q != p) { p = q; q |= ((q << 8) | (q >> 8) | ((q & ~R) << 1) | ((q & ~L) >> 1)) & e; }
    comps++; big = std::max(big, pop(q)); t &= ~q;
  }
  f[4] = comps; f[5] = big / 8.0;
  int c[10]; for (int i = 0; i < 10; i++) c[i] = pop(fits(KEY[i], b));
  f[6] = c[0] == 0; f[7] = std::min(c[0], 6) / 6.0;            // 3x3
  f[8] = (c[1] == 0) + (c[2] == 0); f[9] = (std::min(c[1], 6) + std::min(c[2], 6)) / 6.0;  // 5-lines
  f[10] = (c[3] == 0) + (c[4] == 0);                           // 2x3 / 3x2
  f[11] = (c[5] == 0) + (c[6] == 0) + (c[7] == 0) + (c[8] == 0);  // big L orientations
  u64 tr = transpose(b); int near = 0, sq = 0;
  for (int i = 0; i < 8; i++) {
    int a = pop((b >> (8 * i)) & 0xFF), d = pop((tr >> (8 * i)) & 0xFF);
    near += (a >= 6) + (d >= 6); sq += a * a + d * d;
  }
  f[12] = near; f[13] = sq / 64.0;
  double mob = 0, stuck = 0;
  for (size_t i = 0; i < C.s.size(); i++) {
    int k = pop(fits(C.s[i], b)); mob += C.belief[i] * std::min(k, 12) / 12.0; stuck += k ? 0 : C.belief[i];
  }
  f[14] = mob; f[15] = stuck;
}

template <class F> static inline void tuples(u64 b, F f) {
  u64 t = transpose(b); int base = 0;
  for (int k = 0; k < 2; k++) {
    u64 x = k ? t : b;
    for (int r = 0; r < 6; r++) for (int c = 0; c < 5; c++) {
      u64 y = x >> (r * 8 + c);
      f(base + (int)((y & 15) | ((y >> 4) & 0xF0) | ((y >> 8) & 0xF00))); base += 4096;
    }
  }
  for (int k = 0; k < 2; k++) { u64 x = k ? t : b;
    for (int r = 0; r < 8; r++) { f(base + (int)((x >> (8 * r)) & 255)); base += 256; } }
}
static double ntValue(u64 b) { double v = 0; const float *w = NTW.data(); tuples(b, [&](int i) { v += w[i]; }); return v; }

static double evalBoard(const Strat &st, u64 b) {
  if (st.eval == 1) { double f[NF], v = 0; features(b, f); for (int i = 0; i < NF; i++) v += st.w[i] * f[i]; return v; }
  if (st.eval == 2) return ntValue(b);
  return 0;
}

// ---------- search ----------
struct Plan { u64 board; double pts, value, total; int n, lines, dead; int8_t slot[3], pos[3]; };

struct Table {               // open-addressed, epoch-cleared
  struct E { u64 key; double pts, val; uint32_t ep; };
  std::vector<E> e; uint32_t ep = 0; size_t used = 0;
  Table() : e(1 << 15) {}
  void reset() { ep++; used = 0; if (!ep) { for (auto &x : e) x.ep = 0; ep = 1; } }
  static size_t h(u64 k) { k *= 0x9E3779B97F4A7C15ULL; return k ^ (k >> 29); }
  E *find(u64 k) {
    if (used * 2 > e.size()) {
      std::vector<E> old(e.size() * 2); old.swap(e);
      for (auto &x : old) if (x.ep == ep) { size_t i = h(x.key) & (e.size() - 1); while (e[i].ep == ep) i = (i + 1) & (e.size() - 1); e[i] = x; }
    }
    size_t m = e.size() - 1, i = h(k) & m;
    while (e[i].ep == ep && e[i].key != k) i = (i + 1) & m;
    return &e[i];
  }
};

struct Searcher {
  const Strat *st; const Shape *sh; int n, maxd, keep; double scale;
  u64 nodes = 0; Table leaf, mid; std::vector<Plan> best; std::vector<double> bonus;
  Plan cur;

  void offer(u64 b, double pts, int depth, bool dead) {
    nodes++;
    // a dead position never shares an entry with a live one: a board is only a
    // completed-tray leaf or a dead one, and dead ones skip the table.
    double val, tot;
    if (dead) { val = -st->death; }
    else {
      Table::E *e = leaf.find(b);
      if (e->ep == leaf.ep) { if (e->pts >= pts) return; e->pts = pts; val = e->val; }
      else { val = evalBoard(*st, b) * scale; *e = {b, pts, val, leaf.ep}; leaf.used++; }
    }
    tot = pts + val;
    if ((int)best.size() >= keep && tot <= best.back().total) return;
    Plan p = cur; p.board = b; p.pts = pts; p.value = val; p.total = tot; p.n = depth; p.dead = dead;
    for (size_t i = 0; i < best.size(); i++) if (best[i].board == b && best[i].dead == (int)dead) {
      if (best[i].total >= tot) return; best.erase(best.begin() + i); break; }
    size_t i = best.size(); while (i && best[i - 1].total < tot) i--;
    best.insert(best.begin() + i, p); if ((int)best.size() > keep) best.pop_back();
  }
  double pay(const Shape &s, int l) const { return G.perCell * s.n + G.line[l] + (l > 1 ? st->comboBonus * (l - 1) : 0); }

  // perm = fixed order. Orders after the first only need leaves containing a clear:
  // without any clear the result is order independent and order 0 already produced it.
  void dfs(const int *perm, bool first, int d, u64 b, double pts, int lines) {
    if (d >= maxd || d >= 3) { offer(b, pts, d, false); return; }
    const Shape &s = sh[perm[d]];
    u64 m = fits(s, b);
    if (!m) {
      for (int k = d + 1; k < n; k++) if (fits(sh[perm[k]], b)) return;   // another order continues from here
      offer(b, pts, d, true); return;
    }
    bool last = d + 1 == maxd;
    cur.slot[d] = perm[d];
    for (; m; m &= m - 1) {
      int p = ctz(m); u64 nb = b | (s.mask << p); int l = clearLines(nb);
      if (last && !first && !l && !lines && maxd == n) continue;
      cur.pos[d] = p; double np = pts + pay(s, l); int nl = lines + l;
      if (d == 1 && n == 3 && maxd == 3) {     // transposition: same board, same remaining piece
        Table::E *e = mid.find(nb ^ (0xD6E8FEB86659FD93ULL * (perm[2] + 1)));
        if (e->ep == mid.ep) { if (e->pts >= np) continue; e->pts = np; }
        else { *e = {nb ^ (0xD6E8FEB86659FD93ULL * (perm[2] + 1)), np, 0, mid.ep}; mid.used++; }
      }
      int save = cur.lines; cur.lines = nl;
      dfs(perm, first, d + 1, nb, np, nl); cur.lines = save;
    }
  }
  void beamSearch(u64 b0, int width) {
    struct S { u64 b; double pts, tot; int used, lines, d; int8_t slot[3], pos[3]; };
    std::vector<S> cs, ns; S z; memset(&z, 0, sizeof z); z.b = b0; cs.push_back(z);
    for (int d = 0; d < maxd; d++) {
      ns.clear(); mid.reset();
      for (auto &c : cs) {
        bool any = false;
        for (int i = 0; i < n; i++) if (!(c.used >> i & 1)) {
          bool dup = false; for (int j = 0; j < i; j++) dup |= !(c.used >> j & 1) && sh[j].mask == sh[i].mask;
          for (u64 m = fits(sh[i], c.b); m; m &= m - 1) {
            any = true; if (dup) break;
            S t = c; int p = ctz(m); t.b |= sh[i].mask << p; int l = clearLines(t.b);
            t.pts += pay(sh[i], l); t.lines += l; t.used |= 1 << i; t.slot[d] = i; t.pos[d] = p; t.d = d + 1;
            u64 key = t.b ^ (0xD6E8FEB86659FD93ULL * (t.used + 1));
            Table::E *e = mid.find(key);
            if (e->ep == mid.ep) { if (e->pts >= t.pts) continue; e->pts = t.pts; }
            else { double v = d + 1 < maxd ? evalBoard(*st, t.b) * scale : 0; *e = {key, t.pts, v, mid.ep}; mid.used++; }
            t.tot = t.pts + e->val; ns.push_back(t);
          }
        }
        if (!any) { memcpy(cur.slot, c.slot, 3); memcpy(cur.pos, c.pos, 3); cur.lines = c.lines; offer(c.b, c.pts, d, true); }
      }
      if (d + 1 < maxd && (int)ns.size() > width) {
        std::nth_element(ns.begin(), ns.begin() + width, ns.end(), [](const S &a, const S &b) { return a.tot > b.tot; });
        ns.resize(width);
      }
      cs.swap(ns);
    }
    for (auto &c : cs) { memcpy(cur.slot, c.slot, 3); memcpy(cur.pos, c.pos, 3); cur.lines = c.lines; offer(c.b, c.pts, maxd, false); }
  }
  void run(const Strat &s, u64 b, const Shape *shapes, int cnt, int depth, int keepN, double sc, int beam) {
    st = &s; sh = shapes; n = cnt; maxd = std::min(depth, cnt); keep = keepN; scale = sc;
    best.clear(); leaf.reset(); mid.reset(); memset(&cur, 0, sizeof cur);
    if (beam > 0) { beamSearch(b, beam); return; }
    int perm[3] = {0, 1, 2}; bool first = true; std::vector<std::vector<u64>> seen;
    do {
      std::vector<u64> k; for (int i = 0; i < n; i++) k.push_back(sh[perm[i]].mask);
      if (std::find(seen.begin(), seen.end(), k) != seen.end()) continue;   // identical shapes
      seen.push_back(k); dfs(perm, first, 0, b, 0, 0); first = false;
    } while (std::next_permutation(perm, perm + n));
  }
};

struct Rng { u64 s; explicit Rng(u64 x) : s(x * 0x9E3779B97F4A7C15ULL + 0x1234567) {}
  u64 next() { u64 z = (s += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
  double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  double gauss() { return std::sqrt(-2 * std::log(1 - uni())) * std::cos(6.283185307179586 * uni()); }
  int pick(const std::vector<double> &cdf) { double u = uni() * cdf.back(); return std::min<int>(std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin(), cdf.size() - 1); } };

static double horizonScale(const Strat &s, int movesLeft) {
  if (!s.timeAware || movesLeft > 100000) return 1;
  return movesLeft <= 0 ? 0 : 1 - std::pow(s.gamma, movesLeft / 3.0);   // share of discounted future still reachable
}

struct Brain {
  Searcher outer, inner; Rng rng{77};
  // movesLeft: placements the clock still allows, incl. these. budgetMs>0 = anytime look-ahead.
  const std::vector<Plan> &plan(const Strat &s, u64 b, const Shape *sh, int n, int movesLeft, u64 seed, double budgetMs) {
    auto t0 = std::chrono::steady_clock::now();
    int depth = std::max(1, std::min(n, movesLeft)), after = movesLeft - depth;
    outer.run(s, b, sh, n, depth, std::max(s.K, 1), horizonScale(s, after), 0);
    auto &B = outer.best;
    if (s.M <= 0 || B.size() < 2 || after <= 0) return B;
    std::vector<double> cdf; double a = 0; for (double x : C.belief) cdf.push_back(a += x);
    rng = Rng(seed); std::vector<double> sum(B.size(), 0); int done = 0;
    for (int m = 0; m < s.M; m++) {
      Shape t[3]; for (auto &x : t) x = C.s[rng.pick(cdf)];      // common random trays for all candidates
      std::vector<double> v(B.size());
      for (size_t i = 0; i < B.size(); i++) {
        if (B[i].dead) { v[i] = B[i].value; continue; }
        inner.run(s, B[i].board, t, 3, std::min(3, after), 1, horizonScale(s, after - 3), s.beam);
        v[i] = s.gamma * inner.best[0].total;
        if (budgetMs > 0 && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > budgetMs) goto out;
      }
      for (size_t i = 0; i < B.size(); i++) sum[i] += v[i];
      done++;
    }
  out:
    if (done) { for (size_t i = 0; i < B.size(); i++) { B[i].value = sum[i] / done; B[i].total = B[i].pts + B[i].value; }
      std::stable_sort(B.begin(), B.end(), [](const Plan &x, const Plan &y) { return x.total > y.total; }); }
    return B;
  }
};

// ---------- baselines: one piece at a time ----------
static bool baseline(const Strat &s, u64 b, const Shape *sh, int used, int n, Rng &r, int &slot, int &pos) {
  double best = -1e300; int cnt = 0;
  for (int i = 0; i < n; i++) if (!(used >> i & 1))
    for (u64 m = fits(sh[i], b); m; m &= m - 1) {
      int p = ctz(m); double v = 0;
      if (s.kind == 0) { if (r.next() % ++cnt == 0) { slot = i; pos = p; } best = 0; continue; }
      if (s.kind == 1) { slot = i; pos = p; return true; }
      u64 nb = b | (sh[i].mask << p); int l = clearLines(nb);
      if (s.kind == 2) v = G.line[l] + G.perCell * sh[i].n;
      else { double f[NF]; features(nb, f); v = 10 * l - 2 * f[1] - 3 * f[2] - f[0]; }
      if (v > best) { best = v; slot = i; pos = p; }
    }
  return best > -1e300;
}

// ---------- simulator ----------
struct Result { double score, meanMs, maxMs; int32_t pieces, lines, multi, dead; };   // dead=1 board-lock, 0 clock

// Each game hides its own piece distribution (profile + noise). The planner only knows C.belief.
static std::vector<double> gameCdf(int profile, Rng &r) {
  int p = profile == 3 ? (int)(r.next() % 3) : profile; std::vector<double> c; double a = 0;
  for (size_t i = 0; i < C.s.size(); i++) {
    double w = p == 0 ? C.belief[i] : p == 1 ? 1.0 : C.s[i].n * C.s[i].n * 0.1;
    if (profile == 3) w *= std::exp(0.5 * r.gauss());
    c.push_back(a += w);
  }
  return c;
}
struct Step { u64 board; double pts; };
static Result playGame(const Strat &s, u64 seed, int profile, int maxMoves, Brain &br, std::vector<Step> *traj) {
  Rng gen(seed), pol(seed ^ 0xABCDEF); auto cdf = gameCdf(profile, gen);
  Result R; memset(&R, 0, sizeof R); u64 b = 0; int left = maxMoves, dec = 0; double tot = 0;
  while (left > 0) {
    Shape t[3]; for (auto &x : t) x = C.s[gen.pick(cdf)];
    double p0 = R.score; auto t0 = std::chrono::steady_clock::now(); bool dead = false;
    Plan pl; if (s.kind == 4) pl = br.plan(s, b, t, 3, left, pol.next(), 0)[0];
    int used = 0;
    for (int d = 0; d < 3 && left > 0; d++) {
      int sl = 0, ps = 0; bool ok;
      if (s.kind == 4) { ok = d < pl.n; if (ok) { sl = pl.slot[d]; ps = pl.pos[d]; } }
      else ok = baseline(s, b, t, used, 3, pol, sl, ps);
      if (!ok) { dead = true; break; }
      if ((used >> sl & 1) || !(fits(t[sl], b) >> ps & 1)) { R.dead = -1; return R; }   // illegal move: reported loudly
      used |= 1 << sl; b |= t[sl].mask << ps; int l = clearLines(b);
      R.score += G.perCell * t[sl].n + G.line[l]; R.lines += l; R.multi += l > 1; R.pieces++; left--;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    tot += ms; R.maxMs = std::max(R.maxMs, ms); dec++;
    if (traj) traj->push_back({b, R.score - p0});
    if (dead) { R.dead = 1; break; }
  }
  R.meanMs = dec ? tot / dec : 0; return R;
}
template <class F> static void parallel(int n, int threads, F f) {
  std::atomic<int> next(0); std::vector<std::thread> th; threads = std::max(1, std::min(threads, n));
  for (int t = 0; t < threads; t++) th.emplace_back([&] { std::unique_ptr<Brain> br(new Brain); for (int i; (i = next++) < n;) f(i, *br); });
  for (auto &t : th) t.join();
}

// ---------- C API ----------
API int bp_nf() { return NF; }
API int bp_nt() { return NT; }
API void bp_set_rules(double perCell, const double *line17) { G.perCell = perCell; memcpy(G.line, line17, sizeof G.line); }
API int bp_set_catalog(const u64 *m, const double *belief, int n) {
  Catalog c; double a = 0; for (int i = 0; i < n; i++) { Shape s; if (!makeShape(m[i], s)) return -1; c.s.push_back(s); a += belief[i]; }
  for (int i = 0; i < n; i++) c.belief.push_back(belief[i] / a); C = c; return 0;
}
API void bp_set_ntuple(const float *w) { memcpy(NTW.data(), w, NT * sizeof(float)); }
API void bp_get_ntuple(float *w) { memcpy(w, NTW.data(), NT * sizeof(float)); }
API u64 bp_fits(u64 mask, u64 b) { Shape s; return makeShape(mask, s) ? fits(s, b) : 0; }
API u64 bp_apply(u64 b, u64 mask, int pos, int *lines) { b |= mask << pos; *lines = clearLines(b); return b; }
API void bp_features(u64 b, double *f) { features(b, f); }
API double bp_eval(const Strat *s, u64 b) { return evalBoard(*s, b); }
API int bp_solve(const Strat *s, u64 b, const u64 *masks, int n, int movesLeft, u64 seed, double budgetMs, Plan *out, int cap, u64 *nodes) {
  if (n < 1 || n > 3) return -1; Shape sh[3];
  for (int i = 0; i < n; i++) if (!makeShape(masks[i], sh[i])) return -2;
  static thread_local std::unique_ptr<Brain> br; if (!br) br.reset(new Brain);
  br->outer.nodes = 0; auto &B = br->plan(*s, b, sh, n, movesLeft, seed, budgetMs);
  *nodes = br->outer.nodes; int k = std::min<int>(cap, B.size()); for (int i = 0; i < k; i++) out[i] = B[i]; return k;
}
API void bp_play(const Strat *s, const u64 *seeds, int n, int profile, int maxMoves, int threads, Result *out) {
  parallel(n, threads, [&](int i, Brain &b) { out[i] = playGame(*s, seeds[i], profile, maxMoves, b, nullptr); });
}
static u64 flipH(u64 x) { x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
  x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
  return ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4); }
// TD(0) afterstate learning with per-weight temporal-coherence step sizes. Games run in
// parallel against frozen weights, updates are applied serially: deterministic per seed.
static std::vector<float> TE, TA;
API void bp_td_state(float *e, float *a, int set) {   // step-size memory, so training can continue where it stopped
  if (TE.empty()) { TE.assign(NT, 0); TA.assign(NT, 0); }
  if (set) { memcpy(TE.data(), e, NT * sizeof(float)); memcpy(TA.data(), a, NT * sizeof(float)); }
  else { memcpy(e, TE.data(), NT * sizeof(float)); memcpy(a, TA.data(), NT * sizeof(float)); }
}
API double bp_td_train(const Strat *s, u64 seed0, int rounds, int perRound, int profile, int maxMoves, int threads, double alpha) {
  if (TE.empty()) { TE.assign(NT, 0); TA.assign(NT, 0); }
  double sum = 0;
  for (int r = 0; r < rounds; r++) {
    std::vector<std::vector<Step>> T(perRound); std::vector<Result> R(perRound);
    parallel(perRound, threads, [&](int i, Brain &b) { R[i] = playGame(*s, seed0 + (u64)r * perRound + i, profile, maxMoves, b, &T[i]); });
    for (int g = 0; g < perRound; g++) {
      sum += R[g].score; auto &t = T[g];
      for (int i = (int)t.size() - 2; i >= 0; i--) {
        bool term = i + 1 == (int)t.size() - 1 && R[g].dead;
        double target = t[i + 1].pts + (term ? 0 : s->gamma * ntValue(t[i + 1].board));
        u64 b = t[i].board;
        for (int k = 0; k < 8; k++) {
          double err = (target - ntValue(b)) / 76.0 * alpha;
          tuples(b, [&](int j) { float a = TA[j], e = TE[j]; double lr = a > 0 ? std::fabs(e) / a : 1.0;
            NTW[j] += (float)(lr * err); TE[j] = e + (float)err; TA[j] = a + (float)std::fabs(err); });
          b = k & 1 ? flipH(b) : transpose(b);
        }
      }
    }
  }
  return sum / (rounds * perRound);
}
