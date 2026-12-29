"""The common people on the stands: about 1200, each with own body, face, clothes, colours and movement. add(ctx) puts them in the scene of a shot.
assets/crowd_people.npz (made by src/build/crowd_people.py) holds bodies and heads in rest pose. Here they are combined, coloured and posed: per frame every person's skeleton is a pure function of time, a handler writes the posed vertices into one mesh, so frames can be rendered in any order. Outside Blender only `People` is used."""
import numpy as np, os, io, time
from concurrent.futures import ThreadPoolExecutor
import common as c
from common import ROOT, FPS, unit, ease
BAKE = 'crowd_people_9.npz'       # the bake and this code belong together: a new bake gets a new name
NB = 30; BROW, LID = 28, 29; PEL, SPI, CHE, NEC, HEA, JAW = range(6); ARM = {0: 6, 1: 13}; LEG = {0: 20, 1: 23}      # clav uarm farm hand fA fB thumb / thigh shin foot
SKIN, MAIN, SECOND, HOSE, LEATHER, HAIR, HAT, TEETH, MOUTH, WHITE, IRIS, PUPIL, THIRD = range(13)
S_ = np.diag([1., -1, 1])
WILD = {1: .5, 2: 1.6, 3: .3, 4: .3, 5: .1, 6: .5, 7: .6, 8: 1.9, 9: 1.4, 10: .8, 11: .8, 12: .8, 13: 1.05, 14: 1., 15: .7, 16: .5, 17: .3, 18: .2, 19: .08, 20: 1., 21: 1., 22: 1., 23: 1., 24: .25, 25: .1, 26: .3, 27: .1, 28: .45, 29: .1, 30: .75}
HIT = .42
# What happens in a shot (shot second, what, where along x (None: where White is), how many join in). It runs through the stand as a wave: everybody notices at his own moment.
REACT = {1: [(1.2, 'talk', -5, .5)], 2: [(-.5, 'roar', -15, 1.)], 3: [(.5, 'crane', 0, .6), (2.0, 'talk', 0, .7)], 4: [(.8, 'talk', None, .5)], 6: [(.6, 'crane', None, .5)], 8: [(.05, 'cheer', -10, .6)], 13: [(HIT, 'gasp', None, .45), (HIT + .12, 'cheer', None, .5)], 14: [(.7, 'talk', None, .5)], 15: [(.12, 'crane', -8, .7)], 16: [(.5, 'crane', None, .7), (1.4, 'talk', None, .5)], 23: [(HIT, 'gasp', None, 1.)],
         24: [(-.55, 'gasp', None, .95), (.95, 'crane', None, .8)], 25: [(-1.2, 'gasp', 0, .75), (.15, 'talk', 0, .9)], 26: [(1.9, 'crane', 0, .6)], 27: [(.9, 'crane', 0, .6)], 28: [(-.1, 'crane', -3, .8), (.84, 'throw', -4, 1.)], 29: [(-.743, 'throw', -4, 1.), (.8, 'cheer', 0, 1.)], 30: [(1.95, 'clang', 0, .9)]}
# The front of the stands (arena.py, stands()): boards at |y| = 10.2 up to 1.06, a rail of 13 cm on top, its upper edge at 1.11
FRONT = 10.46; BOARD, RAIL, RAIL_TOP = 10.245, 10.272, 1.122
def behind_wall(v):
    """Nobody comes through the front boards: what is lower than the rail is pressed flat behind them, what lies on the rail lies on top (changes v)"""
    y = np.abs(v[:, 1]); i = np.nonzero((y < BOARD + .25) & (v[:, 2] < RAIL_TOP) & (y > 9.))[0]
    if not len(i): return v
    a, z = y[i], v[i, 2]; on = (z > 1.0) & (a < RAIL); lo = np.where(z > 1.0, RAIL, BOARD); a2 = lo + .045 * np.logaddexp(0, (a - lo) / .045); v[i, 1] = np.where(on, v[i, 1], np.sign(v[i, 1]) * a2); v[i, 2] = np.where(on, RAIL_TOP, z); return v
def wild(n, s):
    """How excited the people are at shot second s (array)"""
    s = np.asarray(s, float); w = np.full(s.shape, WILD[n])
    if n == 13: w = np.where(s > HIT, 1.1, w)
    if n == 23: w = np.where(s > HIT, .28, w)
    if n == 29: w = c.key(s, [(.6, .1), (.9, 1.5)])
    if n == 30: w = np.where(s > 1.95, .22, w)
    return w
def clock(n, s):
    """Slow motion: how far the people's own time has come at shot second s"""
    s = np.asarray(s, float)
    if n in (13, 23): return np.where(s > HIT, HIT + (s - HIT) * .3, s)
    if n == 30: return np.where(s > 1.95, 1.95 + .25 * (1 - np.exp(-(s - 1.95) * 4)), s)
    return s * (1.3 if n == 8 else 1.)
def hsh(*a):
    """Repeatable random numbers 0..1 from whole numbers"""
    x = np.zeros(np.broadcast_shapes(*[np.shape(q) for q in a]), np.uint64)
    for q in a: x = (x ^ np.asarray(q, np.int64).astype(np.uint64)) * np.uint64(0x9E3779B97F4A7C15); x = (x ^ (x >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9); x ^= x >> np.uint64(32)
    return (x >> np.uint64(11)).astype(float) / 2 ** 53
# ---------- small matrix helpers for arrays of people ----------
def R3(ax, a):
    a = np.asarray(a, float); s, k = np.sin(a), np.cos(a); o, i = np.zeros_like(a), np.ones_like(a); m = {'x': [[i, o, o], [o, k, -s], [o, s, k]], 'y': [[k, o, s], [o, i, o], [-s, o, k]], 'z': [[k, -s, o], [s, k, o], [o, o, i]]}[ax]; return np.stack([np.stack(r, -1) for r in m], -2)
def frame(a, b):
    """Axes: a, b made square to a, a x b, as columns"""
    b = unit(b - (a * b).sum(-1, keepdims=True) * a); return np.stack([a, b, np.cross(a, b)], -1)
def turn(axis, a):
    K = np.zeros(axis.shape[:-1] + (3, 3)); x, y, z = np.moveaxis(axis, -1, 0); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -z, y, z, -x, -y, x; a = np.asarray(a)[..., None, None]; return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)
def mv(M, v): return np.einsum('...ij,...j->...i', M, v)
REST, KNEES, CLAP, PUMP, BOTH, WAVE, SHOUT, GASP, POINT, FOLD, LAUGH, NUDGE, CHIN, SHADE = range(14); NA = 14
JOIN = {'roar': ([(BOTH, .40), (PUMP, .33), (WAVE, .06), (CLAP, .15), (POINT, .06)], 1., .35, 0.), 'greet': ([(CLAP, .28), (SHOUT, .18), (POINT, .15), (PUMP, .11), (BOTH, .10), (LAUGH, .10), (NUDGE, .08)], .35, .25, 0.), 'gasp': ([(GASP, .42), (REST, .12), (NUDGE, .12), (POINT, .15), (SHADE, .04), (SHOUT, .07), (CHIN, .08)], .35, .25, 1.), 'crane': ([(-1, .48), (SHADE, .06), (POINT, .19), (NUDGE, .19), (CHIN, .08)], .22, .08, 0.), 'talk': ([(NUDGE, .42), (CHIN, .16), (-1, .42)], 0., 0., 0.), 'throw': ([(POINT, .22), (SHOUT, .13), (BOTH, .15), (GASP, .17), (SHADE, .03), (PUMP, .08), (CLAP, .06), (REST, .10), (-1, .04)], .62, .42, .45), 'cheer': ([(PUMP, .32), (BOTH, .28), (CLAP, .28), (SHOUT, .12)], .85, .8, 0.), 'clang': ([(-1, .5), (GASP, .25), (NUDGE, .10), (SHOUT, .15)], .1, .15, .9)}        # what they do, how many rise, how much louder it gets, how much they start back
class Library:
    def __init__(s):
        
        with open(ROOT + '/assets/' + BAKE, 'rb') as f: z = np.load(io.BytesIO(f.read()))
        s.men, s.women, s.heads = z['n']; s.hsex, s.hage = z['hsex'], z['hage']; s.z = z; s.cache = {}
    def __getitem__(s, k):
        if k not in s.cache: s.cache[k] = {a: s.z[f'{k}.{a}'] for a in ('v', 'f', 'm', 'k', 'w', 'a', 'b', 'mix', 'tint', 'J', 'x')}
        return s.cache[k]
def palettes(rng, n):
    """Colours (linear) of the 13 slots for n people"""
    def pick(L, n): L = np.array(L); return L[rng.integers(len(L), size=n)]
    wool = [(.36, .285, .185), (.27, .205, .13), (.105, .064, .036), (.060, .038, .024), (.155, .145, .13), (.085, .082, .08),          # undyed: cream, oatmeal, brown and dark sheep, grey
            (.33, .185, .045), (.27, .145, .035), (.34, .25, .095), (.27, .052, .032), (.19, .032, .025), (.25, .095, .038), (.165, .062, .03),      # ochre, weld, madder, russet
            (.075, .110, .155), (.045, .066, .105), (.14, .175, .195), (.095, .125, .045), (.062, .088, .034), (.15, .165, .075), (.09, .05, .058)]    # woad, moss, heather
    linen = [(.50, .43, .32), (.42, .35, .25), (.56, .51, .42), (.33, .27, .18), (.28, .25, .21)]; leather = [(.055, .028, .014), (.085, .045, .022), (.035, .022, .015), (.12, .066, .032)]
    tone = np.array([(.47, .285, .205), (.43, .235, .165), (.39, .195, .13), (.35, .20, .13), (.30, .155, .095), (.255, .118, .072), (.20, .095, .058), (.38, .165, .115)])[rng.choice(8, n, p=[.10, .17, .17, .15, .15, .11, .06, .09])]; skin = tone * (1 + .09 * rng.normal(size=(n, 1))) * (1 + .03 * rng.normal(size=(n, 3))); P = np.zeros((n, 13, 3)); P[:, SKIN] = np.clip(skin, .035, .6)
    P[:, MAIN] = pick(wool, n); P[:, SECOND] = np.where(rng.random((n, 1)) < .75, pick(linen, n), pick(wool, n)); P[:, THIRD] = np.where(rng.random((n, 1)) < .3, pick(linen, n), pick(wool, n)); P[:, HOSE] = pick(wool, n) * .8; P[:, MAIN:THIRD + 1] = P[:, MAIN:THIRD + 1]; P[:, LEATHER] = pick(leather, n); P[:, HAT] = np.where(rng.random((n, 1)) < .25, pick(linen, n), pick(wool, n)); P[:, HAIR] = pick([(.035, .020, .012), (.060, .032, .016), (.10, .053, .024), (.17, .092, .038), (.018, .012, .009), (.14, .05, .02), (.25, .130, .050)], n)
    lum = P @ np.array([.3, .6, .1]); P[:] = lum[..., None] * np.array([1.12, .98, .78]) * .42 + P * .56; P *= (1 + .16 * rng.normal(size=(n, 13, 1))).clip(.6, 1.5) * (1 + .05 * rng.normal(size=(n, 13, 3))); P[:, SKIN] = np.clip(skin, .035, .6); P[:, TEETH] = (.46, .37, .23); P[:, MOUTH] = (.020, .005, .004); P[:, WHITE] = (.44, .39, .35); P[:, IRIS] = pick([(.035, .018, .009), (.055, .075, .09), (.05, .048, .022), (.022, .012, .007)], n); P[:, PUPIL] = .004; return P.clip(.003, .8)
class People:
    """Who sits where, and the pose of everybody at any time of shot n"""
    def __init__(s, n, lib=None, seed=5):
        s.n = n; s.lib = lib = lib or Library(); g = np.random.default_rng(seed); seats = []
        for side in (1, -1):
            for r in range(5):
                x = -35.2 + g.random() * .3
                while x < 35.4:
                    if not (side > 0 and abs(x) < 4.75) and g.random() > .035: seats.append((x + g.normal() * .05, side, r))
                    x += .490 + g.random() * .12 + (.25 if g.random() < .05 else 0)
        s.x, s.side, s.row = np.array(seats).T; s.row = s.row.astype(int); N = len(s.x); order = np.arange(N)
        s.woman = g.random(N) < .42; men, women = np.nonzero(lib.hsex == 0)[0], np.nonzero(lib.hsex == 1)[0]; s.head = np.zeros(N, int); s.body = np.zeros(N, int)
        for i in range(N):                   # nobody near has the same head or clothes
            j = np.nonzero((np.abs(s.x[:i] - s.x[i]) < 3.2) & (s.side[:i] == s.side[i]) & (np.abs(s.row[:i] - s.row[i]) < 3))[0]; w = s.woman[i]; H = women if w else men; B = np.arange(lib.men, lib.men + lib.women) if w else np.arange(lib.men)
            uh = np.bincount(s.head[j], minlength=lib.heads)[H] + g.random(len(H)) * .9; ub = np.bincount(s.body[j], minlength=lib.men + lib.women)[B] + g.random(len(B)) * .9; s.head[i] = H[np.argmin(uh)]; s.body[i] = B[np.argmin(ub)]
        s.pal = palettes(g, N); age = lib.hage[s.head]; gray = np.clip((age - .55) * 2.6 + g.normal(size=N) * .15, 0, .95)[:, None]; s.pal[:, HAIR] = s.pal[:, HAIR] * (1 - gray) + np.array([.36, .315, .26]) * gray
        s.size = np.where(s.woman, 1.0 + .035 * g.normal(size=N), 1.02 + .04 * g.normal(size=N)).clip(.92, 1.12); s.child = (~s.woman) & (s.row > 0) & (g.random(N) < .0); s.hs = 1.0 + .02 * g.normal(size=N); s.on = np.full(N, -1)
        # children: some on shoulders, some standing in between
        ride = np.nonzero((~s.woman) & (g.random(N) < .035))[0]; ride = np.union1d(ride, [249]); ride = ride[(s.side[ride] < 0) | (np.abs(s.x[ride] + 13.5) > 4.5)] if n == 2 else ride; s.on = np.concatenate([s.on, ride]); K = len(ride); kids = g.integers(0, 2, K).astype(bool); hh = np.where(kids, g.choice([20, 23, 28], K), g.choice([2, 17, 9], K)); bb = np.where(kids, g.choice([1, 8], K), g.choice([1, 3, 8], K))
        for a, b in (('x', s.x[ride]), ('side', s.side[ride]), ('row', s.row[ride]), ('woman', kids), ('head', hh), ('body', bb), ('size', g.uniform(.58, .70, K)), ('hs', np.full(K, 1.30)), ('pal', palettes(g, K))): setattr(s, a, np.concatenate([getattr(s, a), b]))
        s.N = N = len(s.x); s.adult = N - K; s.y = s.side * np.where(s.row == 0, FRONT, 10.35 + s.row); s.z = .45 * s.row; s.id = np.arange(N); s.carry = np.zeros(N, bool); s.carry[ride] = True
        Jb = np.array([lib[f'b{i}.2']['J'] for i in range(lib.men + lib.women)]); Jh = np.array([lib[f'h{i}.2']['J'] for i in range(lib.heads)]); s.J = Jb[s.body].astype(float); s.Jh = Jh[s.head].astype(float); s.across = np.array([lib[f'b{i}.2']['x'][:3] for i in range(lib.men + lib.women)])[s.body].astype(float); s.J[:, HEA] = s.J[:, NEC] + s.Jh[:, HEA] - s.Jh[:, NEC]; s.J[:, JAW] = s.J[:, NEC] + s.Jh[:, JAW] - s.Jh[:, NEC]
        for q in (s.J, s.Jh): q[:, 26:29] = q[:, HEA:HEA + 1]
        s.J[:, LID] = s.J[:, NEC] + s.Jh[:, LID] - s.Jh[:, NEC]; s.still = (g.random(N) < np.where(np.r_[age, np.zeros(K)] > .65, .45, .12)) & (s.id < s.adult) & ~s.carry
        s.timeline()
    def rnd(s, k): return hsh(s.id, 1000 + k)
    def timeline(s):
        """Excitement, standing and what everybody does, on a fixed grid of moments (springs run from two seconds before the shot)"""
        n = s.n; dt = 1 / 24; s.t0 = -2.; ts = np.arange(-2.6, c.frames(n) / 24 + .7, 1 / 48); cs = clock(n, ts); s.tg = tg = np.arange(int((cs[-1] + 2.5) / dt)) * dt + s.t0; G, N = len(tg), s.N; shot_t = lambda q: np.interp(q, cs, ts)          # tg: the people's own time (slow motion), shot_t: when that is in the shot
        start = c.shot(n)['start'] / 24; tf = start + tg; s.temper = tm = np.exp(.38 * (s.rnd(1) + s.rnd(2) + s.rnd(3) - 1.5) * 1.6); delay = .06 + .45 * s.rnd(4) ** 1.6
        w = np.array([wild(n, shot_t(t - delay)) for t in tg]); e = w * tm + .10 * np.sin(tf[:, None] * (1.2 + s.rnd(5)) + 6.28 * s.rnd(6)); e = np.where(s.still, np.minimum(e, .5) * .45, e); s.e = e
        lean = (s.row == 0) & (s.rnd(7) < (.12 if n == 2 else .42)); s.lean = lean; stand = np.where((s.row == 0) | s.carry, 1., c.clamp((e - .56 - .5 * (s.rnd(8) - .5)) / .10)); kid = s.id >= s.adult; stand = np.where((n == 2) & (s.row > 0) & (s.rnd(120) < .5) & ~s.carry, 0., stand); stand[:, kid] = 0; s.kid = kid
        dur = 1.5 + 2.0 * s.rnd(10); seg = np.floor(tf[:, None] / dur + s.rnd(11)).astype(int); u = hsh(s.id[None], seg, 77); u2 = hsh(s.id[None], seg, 78); A = np.zeros((G, N), int); calm = e < .30; mid = (e >= .30) & (e < .62)
        def choose(p): cp = np.cumsum([q for _, q in p]); return np.array([a for a, _ in p])[np.searchsorted(cp / cp[-1], u.clip(0, .999999))]
        A = np.where(calm, choose([(KNEES, .33), (FOLD, .19), (REST, .13), (POINT, .07), (CHIN, .12), (SHADE, .02), (NUDGE, .14)]), np.where(mid, choose([(KNEES, .16), (FOLD, .11), (REST, .08), (CLAP, .18), (PUMP, .09), (POINT, .10), (SHOUT, .06), (LAUGH, .06), (NUDGE, .08), (SHADE, .04), (CHIN, .04)]), choose([(CLAP, .25), (PUMP, .12), (BOTH, .08), (WAVE, .06), (SHOUT, .12), (LAUGH, .09), (FOLD, .07), (POINT, .09), (NUDGE, .08), (REST, .04)] if n != 2 else [(CLAP, .30), (PUMP, .34), (BOTH, .30), (POINT, .06)])))
        rise, louder, back, crane = [np.zeros((G, N)) for _ in range(4)]; T_ = tg[:, None]
        for j, (te, kind, x0, many) in enumerate(REACT.get(n, ())):
            what, up_, loud, start_ = JOIN[kind]; x0 = float(np.interp(te, np.arange(-1, c.frames(n) + 1) / 24, np.nan_to_num(c.staged_pos(n, 'white.hips')[:, 0]))) if x0 is None else x0; k_ = 300 + 10 * j + 1000 * (kind == 'throw')
            d_ = .06 + (.22 if kind == 'throw' else .38) * s.rnd(k_) ** 1.5 + np.abs(s.x - x0) / 60 + .04 * s.row; d_ = np.where(s.still, d_ * 1.6, d_); d_ = 1.35 * s.rnd(k_) + np.abs(s.x - x0) / 60 if kind == 'roar' else d_; a0 = float(clock(n, te)) + d_; a1 = a0 + 1.3 + 1.6 * s.rnd(k_ + 1) + (kind == 'roar'); on = (T_ > a0) & (T_ < a1) & (s.rnd(k_ + 2) < many); q_ = np.cumsum([x for _, x in what]); new = np.array([x for x, _ in what])[np.searchsorted(q_ / q_[-1], s.rnd(k_ + 3).clip(0, .999999))]
            A = np.where(on & (new >= 0), new, A); rise = np.where((T_ > a0 + .15) & (T_ < a1 + 1.5) & (s.rnd(k_ + 4) < up_ * many), 1., rise); louder = np.maximum(louder, on * loud * (.6 + .8 * s.rnd(k_ + 5))); back = np.maximum(back, ((T_ > a0) & (T_ < a0 + .24)) * start_ * (.4 + s.rnd(k_ + 6))); crane = np.maximum(crane, ((T_ > a0 + (.45 if start_ else 0)) & (T_ < a1 + .5) & (s.rnd(k_ + 7) < .75)) * (.4 + .8 * s.rnd(k_ + 8)) * (kind != 'cheer'))
        if n == 2: rise[:, 144] = stand[:, 144] = 0          # he stood right in front of the laughing man in the middle
        stand = np.maximum(stand, rise * ~kid); e = np.minimum(e + louder, np.maximum(e, 1.5))
        A = np.where((A == LAUGH) & np.isin(s.head, [3, 10, 16, 20, 23, 30]), PUMP, A)      # long hair would hide the face
        A[:, s.carry] = REST; wv = s.rnd(12) < (.36 if n == 2 else .16); s.scarf = np.nonzero(wv & ~s.carry & ~kid)[0]; s.hatw = {int(i): int(h_) for i, h_ in zip(s.scarf, np.array([4, 14, 19, 31, 3, 13])[(s.rnd(111)[s.scarf] * 6).astype(int)]) if s.lib[f'h{s.head[i]}.2']['x'][2] == 0 and s.rnd(112)[i] < (.30 if n == 2 else .75)}; s.scarf = np.array([i for i in s.scarf if int(i) not in s.hatw and (n != 2 or s.rnd(123)[i] < .45)], int); wv = wv if n != 2 else np.isin(s.id, np.r_[s.scarf, list(s.hatw)].astype(int)); A = np.where((A == WAVE) & ~wv, np.where(u2 < .5, PUMP, BOTH), A); A = np.where(wv & (e > .55) & (A != GASP) & (u2 < .85), WAVE, A)
        def smooth(x, om):               # heavy, slightly springy following
            y = x[0].astype(float); v = np.zeros_like(y); o = np.empty(x.shape); h = dt / 3
            for i in range(len(x)):
                for _ in range(3): v += ((x[i] - y) * om * om - 1.7 * om * v) * h; y = y + v * h
                o[i] = y
            return o
        s.stand = smooth(stand, 5.8 + 2.4 * s.rnd(13)); s.back, s.crane = smooth(back, 9.), smooth(crane, 5. + 2 * s.rnd(80)); ch = np.zeros((G, N)); ch[:-4] = A[4:] != A[:-4]; s.prep = smooth(ch, 13.)          # before every new gesture the body gathers itself
        d2 = 1.0 + 1.7 * s.rnd(73); sg = np.floor(tf[:, None] / d2 + s.rnd(74)).astype(int); h_ = lambda k: hsh(s.id[None], sg, k) * 2 - 1; om = 4.5 + 2.5 * s.rnd(75); s.life = smooth(np.stack([h_(82), h_(83), h_(84), h_(85)], -1), om[:, None]); s.vary = smooth(np.stack([hsh(s.id[None], seg, 86 + k) for k in range(4)], -1), 6.)
        E_ = np.eye(NA)[A]; E_ = sum(E_[np.clip(np.arange(G) - k, 0, G - 1)] for k in range(-1, 5)) / 6; s.act = smooth(E_, (9 + 3.5 * s.rnd(14) + 2 * np.minimum(tm, 1.5))[:, None]).clip(0, 1.1).astype('f4'); s.act /= s.act.sum(-1, keepdims=True); s.ee = smooth(e, 9.); mt = hsh(s.id[None], seg, 81); mouth = np.where(A == GASP, .75 + .25 * s.rnd(15), np.where(A == SHOUT, .9, np.where(A == LAUGH, .55, c.clamp((e - .35) * 1.3) * (.42 + .75 * hsh(s.id[None], seg, 79)) * np.where(mt < .22, .05, np.where(mt < .45, .5, 1.))))); s.round = smooth(((mt > .86) & (e > .4)) | (A == GASP) | (A == SHOUT), 12.); mouth = np.where((n == 2) & (s.rnd(121) < .8) & (e > .5), np.maximum(mouth, .55 + .45 * hsh(s.id[None], seg, 122)), mouth); s.mouth = smooth(mouth, 13.)
        s.side_ = s.rnd(16) < .74        # which arm
        # where they look: the action of the shot
        P = {}; look = {2: (-9, 1.5), 9: 'w', 10: 'w', 5: 'd', 7: 'd', 18: 'd', 20: 'd', 22: 'd', 26: 'd', 12: 'near', 14: 'near'}.get(n, 'w' if n in (1, 3, 4, 6, 15, 16, 17, 19, 21, 25, 27, 28, 29) else 'near'); r = np.arange(-1, c.frames(n) + 1) / 24
        for k, nm in (('w', 'white.hips'), ('d', 'dark.hips')):
            q = c.staged_pos(n, nm); ok = np.isfinite(q[:, 0]); q = np.array([np.interp(tg, r[ok], q[ok, i]) for i in range(3)]).T if ok.sum() > 1 else np.tile({'w': [0., -2.6, 1], 'd': [4., -2.6, 1]}[k], (G, 1)); P[k] = q
        if isinstance(look, tuple): Q = np.tile(np.array([*look, 1.4]), (G, N, 1))
        elif look != 'near': Q = np.repeat(P[look][:, None], N, 1)
        else: base = np.stack([s.x, s.y], -1); dw, dd = (np.linalg.norm(P[k][:, None, :2] - base, axis=-1) for k in 'wd'); f = 1 / (1 + np.exp((dw - dd) * .6 + (s.rnd(17) - .5) * 5)); Q = P['w'][:, None] * f[..., None] + P['d'][:, None] * (1 - f[..., None])
        if n == 2: x_ = -15.5 + 9.5 * ease(c.clamp((tg - .15) / 1.2)); Q = np.stack([x_, 0 * x_ + 1.2, 0 * x_ + 1.7], -1)[:, None] + np.zeros((G, N, 3))        # the white knight comes past
        if n == 8: a_, b_ = np.array([-14., 1.5, 1.5]), np.array([15., 1.5, 1.5]); sw = tg[:, None] > np.where(s.rnd(83) < .55, .1 + 1.0 * s.rnd(84), 99.); Q = np.where(((s.rnd(18) < .5) ^ sw)[..., None], a_, b_)
        if n in (15, 25): Q = np.repeat(np.array([[[-6. if n == 15 else 0., -2., 1.2]]]), G, 0) + np.zeros((G, N, 3))
        if n in (28, 29):                    # the sword: in her hands, through the air, in his
            q_ = shot_t(tg) + (1.583 if n == 29 else 0.); u_ = c.clamp((q_ - 1.08) / 1.30)[:, None]; a_, b_ = np.array([-1.6, 10.1, 3.2]), np.array([0, -2.6, 1.7]); q_ = a_ + (b_ - a_) * u_ + np.array([0, 0, 8.3]) * u_ * (1 - u_); Q = np.repeat(q_[:, None], N, 1)
        late = (s.rnd(86) ** 1.5 * 9).astype(int); I_ = np.arange(N); Q = np.stack([Q[np.maximum(i - late, 0), I_] for i in range(G)])      # everybody notices at his own moment and turns at his own speed
        face = np.where(s.side > 0, -np.pi / 2, np.pi / 2); dl = Q - np.stack([s.x, s.y, s.z + 1.4], -1); want = np.arctan2(dl[..., 1], dl[..., 0]) - face; want = np.clip((want + np.pi) % (2 * np.pi) - np.pi, -1.25, 1.25) + .22 * (s.rnd(30) - .5); wantp = np.arctan2(-dl[..., 2], np.hypot(dl[..., 0], dl[..., 1])).clip(-.3, .5)
        # a word to the neighbour, and the neighbour looks back
        dirn = np.where(s.side_, -1, 1); nb = {1: I_.copy(), -1: I_.copy()}
        for sd in (1, -1):
            for ro in range(5):
                q_ = np.nonzero((s.side == sd) & (s.row == ro) & ~kid)[0]; q_ = q_[np.argsort(s.x[q_] * sd)]; nb[1][q_[:-1]] = q_[1:]; nb[-1][q_[1:]] = q_[:-1]
        to = np.where(A == NUDGE, dirn, 0) * (hsh(s.id[None], sg, 90) < .8); other = np.where(dirn > 0, nb[1], nb[-1]); ans = np.zeros((G + 9, N), int)
        for i in np.nonzero((A == NUDGE).any(0))[0]: ans[9:, other[i]] = np.where(A[:, i] == NUDGE, -dirn[i], ans[9:, other[i]])
        ans = ans[:G] * (hsh(s.id[None], sg, 91) < .75); gl = np.where(hsh(s.id[None], sg, 92) < .26 * (e < .7) * (crane < .2), np.where(hsh(s.id[None], sg, 93) < .5, 1, -1), 0); to = np.where(to != 0, to, np.where(ans != 0, ans, gl)); to = np.where(back > 0, 0, to); s.to = smooth(to, 7.)
        om = 6.5 + 6 * s.rnd(85); s.want = smooth(np.where(to != 0, to * (.95 + .3 * s.rnd(94)), want), om); s.wantp = smooth(np.where(to != 0, .06, wantp), om)
    def at(s, a, t):
        """Value of a timeline array at shot second t"""
        k = min(max((float(clock(s.n, t)) - s.t0) * 24, 0), len(a) - 1.001); i = int(k); f = k - i; return a[i] * (1 - f) + a[i + 1] * f
    def pose(s, t, idx=None):
        """Rotation*scale (N,26,3,3) and position (N,26,3) of all bones for the people idx, carriers first"""
        I = s.id if idx is None else np.asarray(idx); N = len(I); r = lambda k: s.rnd(k)[I]; A = s.at(s.act, t)[I].astype(float); st = np.clip(s.at(s.stand, t)[I], -.1, 1.1); e = s.at(s.ee, t)[I]; mouth = s.at(s.mouth, t)[I]; J = s.J[I]; sc = s.size[I]; tau = c.shot(s.n)['start'] / 24 + float(clock(s.n, t)); kid = s.kid[I]; lean = s.lean[I] & True; lau = A[:, LAUGH]; dirn = np.where(s.side_[I], -1., 1.); rou = s.at(s.round, t)[I]
        f0 = 1.45 + .8 * r(20); ph = 6.283 * (f0 * tau + r(21)); wildn = np.clip(e, 0, 1.6); party = A[:, [PUMP, BOTH, WAVE, SHOUT, CLAP]].sum(1); jumper = (r(22) < (.7 if s.n == 2 else .45)) * (1.5 if s.n == 2 else 1.); hop = np.maximum(0, np.sin(ph)) * jumper * np.clip((e - .85) / .6, 0, 1) * st * .13 * (r(23) + .4) * party * ~s.carry[I]; bob = (.5 + .5 * np.cos(ph)) * np.clip(e - .4, 0, 1) * .045 * party; sway = np.sin(tau * (1.1 + r(24)) + 6.28 * r(25)); sway2 = np.sin(tau * (.7 + .8 * r(26)) + 6.28 * r(27)); breath = np.sin(tau * (1.5 + .6 * r(28)) + 6.28 * r(29))
        face = np.where(s.side[I] > 0, -np.pi / 2, np.pi / 2); life = s.at(s.life, t)[I]; want = s.at(s.want, t)[I] + .05 * sway2 + .15 * life[:, 3] + (.11 * A[:, GASP] + .03) * np.sin(tau * (5 + 3 * r(98)) + 6 * r(99)); vary = s.at(s.vary, t)[I]; back, crane, prep, to = (s.at(q, t)[I] for q in (s.back, s.crane, s.prep, s.to)); calm_ = np.clip(1.25 - wildn, .35, 1.) * np.where(s.carry[I], .3, 1.); lat = calm_ * (.060 * life[:, 0] + .05 * crane * np.tanh(1.5 * want)) + .03 * to; want = want * (1 - .9 * lau) + dirn * .72 * lau; wantp = s.at(s.wantp, t)[I]
        yaw = face + want * (.28 + .10 * st) + .12 * (r(31) - .5); s1 = st[:, None]; fw = np.stack([np.cos(face), np.sin(face), 0 * face], -1); lf = np.stack([-np.sin(face), np.cos(face), 0 * face], -1); up = np.array([0, 0, 1.]); org = np.stack([s.x[I], s.y[I], s.z[I]], -1)
        hipz = (J[:, PEL, 2]) * sc; g = A[:, GASP]; crouch = .02 + .05 * r(32) * (1 - lean) + bob + .05 * g * r(33) + .022 * prep + .03 * back + .035 * np.sin(np.pi * np.clip(st, 0, 1))
        pel = org + fw * ((-.40 * (1 - st) + .03 * st * (r(34) - .5) - .10 * np.sin(np.pi * np.clip(st, 0, 1)) - (.10 * st * lean))[:, None]) + lf * ((.026 * sway * (.5 + st) + .02 * (r(35) - .5) + lat * (.35 + .65 * st))[:, None]) + up * (((hipz - crouch + hop) * st + (1 - st) * (.45 + .095 * sc + .012))[:, None])
        pitch = (1 - st) * (-.06 + .10 * r(36)) + st * (.02 + .04 * party * np.sin(ph + 1)) + .5 * np.sin(np.pi * np.clip(st, 0, 1)) * .6 + .22 * lean * st + .13 * crane * (1 - .6 * lean) - .10 * back + calm_ * .075 * life[:, 2]; kn = A[:, KNEES] * (1 - st); sp = .05 + .16 * kn * r(37) + .026 * breath + .055 * prep - .13 * back + .05 * crane + calm_ * .045 * life[:, 2] + .05 * party * np.sin(ph + .4) + .10 * g * (r(38) - .3) + .16 * lean * (1 - party) + (1 - st) * .06; arch = A[:, BOTH] * .10
        roll = .035 * sway * (.4 + wildn) - calm_ * .085 * life[:, 0] - .10 * to; R = np.empty((N, NB, 3, 3)); P = np.empty((N, NB, 3))
        carrier = None
        if kid.any():                        # children sit on their father's neck
            src = s.on[I[kid]]; where = {q: k for k, q in enumerate(I)}; ca = np.array([where[q] for q in src]); carrier = ca
        def chain(rows, base_pos):
            pass
        Rz = R3('z', yaw); R[:, PEL] = Rz @ R3('y', pitch) @ R3('x', roll); P[:, PEL] = pel; tw = want * .16 + .09 * np.sin(ph * .5) * party + calm_ * .11 * life[:, 1]; R[:, SPI] = R[:, PEL] @ R3('z', tw) @ R3('y', sp) @ R3('x', -roll * .8); R[:, CHE] = R[:, SPI] @ R3('z', tw) @ R3('y', sp * .8 - arch) @ R3('x', -roll * .9 + .04 * sway2)
        def put(b, par): P[:, b] = P[:, par] + mv(R[:, par], (J[:, b] - J[:, par]) * sc[:, None])
        hd = np.array([want * .24, wantp * .5]); nod = .05 * party * np.sin(ph + 2.2) + .04 * sway2 - .16 * A[:, BOTH] - .06 * A[:, PUMP] - (sp * .8 + pitch * .55) * .9 + .06 * g + .10 * back + .05 * np.abs(to) * np.sin(tau * (6 + 3 * r(95)) + 6 * r(96)) + .06 * life[:, 2] * calm_
        def upper():
            put(SPI, PEL); put(CHE, SPI); put(NEC, CHE); hy = want - (yaw - face) - 2 * tw; R[:, NEC] = R[:, CHE] @ R3('z', hy * .42) @ R3('y', nod * .5 + .06); put(HEA, NEC); R[:, HEA] = R[:, CHE] @ R3('z', hy) @ R3('y', nod + wantp * .8) @ R3('x', .10 * (r(39) - .5) + .05 * sway + .09 * calm_ * life[:, 3] - .10 * to); put(JAW, HEA)
            op = np.clip(mouth * (.60 + .40 * np.sin(tau * (8 + 9 * r(40)) + 6 * r(41)) * (.6 + .4 * np.sin(tau * (2 + 2 * r(87)) + 6 * r(88)))) + .02, 0, 1.); R[:, JAW] = R[:, HEA] @ R3('y', op * (.36 + .10 * r(42))); joy = np.clip(party * 1.1 + .25 * A[:, POINT], 0, 1) * (.45 + .65 * r(71)) * (1 - g) * (1 - rou); joy = np.clip(np.maximum(joy, 1.2 * lau), 0, 1.2); joy = np.maximum(joy, (.70 + .45 * r(124)) * np.clip(e, 0, 1) * (1 - .6 * rou)) if s.n == 2 else joy
            for b_, sg in ((26, 1.), (27, -1.)): R[:, b_] = R[:, HEA]; P[:, b_] = P[:, HEA] + mv(R[:, HEA], (joy[:, None] * np.array([-.006, sg * .0115, .0155]) + (rou * op)[:, None] * np.array([.004, -sg * .008, -.001])) * (sc * s.hs[I])[:, None])
            cross = (r(89) < .13) * (A[:, SHOUT] + A[:, PUMP] + A[:, FOLD] * .8); bh = .0075 * (g + .6 * rou * (1 - cross) + .5 * A[:, BOTH] + .3 * lau + .65 * joy) - .0045 * cross + .0015 * np.sin(tau * (1.3 + r(90)) + 6 * r(91)); k_ = (sc * s.hs[I])[:, None]; R[:, BROW] = R[:, HEA]; P[:, BROW] = P[:, HEA] + mv(R[:, HEA], np.stack([0 * bh, 0 * bh, bh], -1) * k_)
            bl_ = (tau / (2.2 + 2.5 * r(92)) + r(93)) % 1; sq = np.where(bl_ < .035, .9, np.clip(.16 + .28 * r(94) + .32 * joy + .15 * cross - .45 * g + (.10 * r(125) + .06 if s.n == 2 else 0.), -.4, .62)); Z = np.tile(np.eye(3), (N, 1, 1)); Z[:, 2, 2] = 1 - sq; R[:, LID] = R[:, HEA] @ Z; P[:, LID] = P[:, HEA] + mv(R[:, HEA], (J[:, LID] - J[:, HEA]) * k_)
        upper()
        if carrier is not None:
            q = P[carrier, NEC] + mv(R[carrier, CHE], np.tile([-.085, 0, .115], (len(carrier), 1)) * sc[carrier, None]); d = q - P[kid, PEL]; P[kid] += d[:, None]; pel[kid] = q
        # legs
        for k, sg in ((0, 1.), (1, -1.)):
            T, Sh, Fo = LEG[k], LEG[k] + 1, LEG[k] + 2; put(T, PEL); wide = (.085 + .05 * r(43 + k)) * sc; stag = (r(45 + k) - .5) * .16; toe = sg * (.18 + .25 * r(47))
            an = org + fw * ((stag * st - .02 * lean * st + (1 - st) * (.06 + .16 * (r(49 + k) - .5)))[:, None]) + lf * ((sg * (wide + .02 * st) + .03 * (r(35) - .5))[:, None]) + up * ((J[:, Fo, 2] * sc + hop * (.92 + .16 * r(51 + k)))[:, None]); heel = np.clip(hop * 7, 0, .7) * st
            if kid.any(): ch = R[carrier, CHE]; an[kid] = P[carrier, CHE] + mv(ch, np.tile([.175, sg * .085, .03], (len(carrier), 1)) * sc[carrier, None])
            l1 = np.linalg.norm(J[:, Sh] - J[:, T], axis=1) * sc; l2 = np.linalg.norm(J[:, Fo] - J[:, Sh], axis=1) * sc; v = an - P[:, T]; D = np.linalg.norm(v, axis=1); D2 = np.minimum(D, (l1 + l2) * .995); vn = v / D[:, None]; an = P[:, T] + vn * D2[:, None]; pole = fw + lf * (sg * (.22 + .3 * r(53) * (1 - st)))[:, None] + up * .55; b = unit(pole - (pole * vn).sum(-1, keepdims=True) * vn); ca = ((l1 ** 2 + D2 ** 2 - l2 ** 2) / (2 * l1 * D2)).clip(-1, 1); kp = P[:, T] + vn * (l1 * ca)[:, None] + b * (l1 * np.sqrt(1 - ca * ca))[:, None]
            x = np.array([1., 0, 0]); d1, d2 = unit(kp - P[:, T]), unit(an - kp); rd1, rd2 = unit(J[:, Sh] - J[:, T]), unit(J[:, Fo] - J[:, Sh]); R[:, T] = frame(d1, b) @ np.swapaxes(frame(rd1, x + 0 * rd1), -1, -2); bb = np.cross(np.cross(d1, b), d2); R[:, Sh] = frame(d2, bb) @ np.swapaxes(frame(rd2, x + 0 * rd2), -1, -2); P[:, Sh] = kp; P[:, Fo] = an; R[:, Fo] = R3('z', yaw * .5 + face * .5 + toe) @ R3('y', heel)
            if kid.any(): R[np.nonzero(kid)[0], Fo] = R[np.nonzero(kid)[0], Sh]
        # arms: hand targets in the world for each thing they can do, mixed by weight
        front = (s.row[I] == 0) & ~s.carry[I] & ~kid; right = s.side_[I]; Hd, Ch = R[:, HEA], R[:, CHE]; arm = np.linalg.norm(J[:, 8] - J[:, 7], axis=1) * sc + np.linalg.norm(J[:, 9] - J[:, 8], axis=1) * sc
        for k, sg in ((0, 1.), (1, -1.)):
            cl, ua, fa, ha, f1, f2, th = range(ARM[k], ARM[k] + 7); mir = np.array([1., sg, 1.]); main = (right == (k == 1)); put(cl, CHE); M1 = main.astype(float); vy = .35 * r(60 + k) + .65 * vary[:, k]; vz = .35 * r(62 + k) + .65 * vary[:, 2 + k]; Ak = np.where(M1[:, None] > 0, A, s.at(s.act, t - .05 - .10 * r(76)[0])[I])          # the second hand comes a little later
            pos, fin, pal, pol, cur, rz = [np.zeros((N, NA, 3)) for _ in range(4)] + [np.zeros((N, NA)), np.zeros((N, NA))]
            def act(a, p, fd, pn, pole, curl, raise_=0.):          # directions and places in the chest's axes, y outward
                e_ = lambda q: np.stack([np.broadcast_to(np.asarray(z, float), N) for z in q], -1) * mir
                pos[:, a] = P[:, cl] + mv(Ch, (J[:, ua] - J[:, cl]) * sc[:, None]) + mv(Ch, e_(p)) * arm[:, None]; fin[:, a] = mv(Ch, unit(e_(fd))); pal[:, a] = mv(Ch, unit(e_(pn))); pol[:, a] = mv(Ch, unit(e_(pole))); cur[:, a] = curl; rz[:, a] = raise_
            o1 = (r(72) < .4) | (s.row[I] == 0); o2 = r(72) < .78; sn, cs = np.sin(ph), np.cos(ph); q2 = 6.283 * ((2.6 + 1.2 * r(64)) * tau + r(65)); shy = J[:, ua, 1] * sg * sc / arm
            act(REST, (.10 + .04 * sway, .10 + .10 * vy, -.93), (.25, -.05, -1), (0, -1, 0), (-1, .5, 0), .35)
            act(KNEES, (0, 0, 0), (1, -.25, -.25), (0, 0, -1), (-.5, 1, -.2), .25)
            act(FOLD, (.42 + .05 * vz + .05 * M1, -shy + .02 + .05 * M1, -.62 + .10 * vz * 0 + .06 * M1 + .16 * (r(66) - .5)), (.35, -.95, -.05), (-.75, -.1, -.35 - .0 * M1), (-.4, 1, -.6), .45)
            sep = (.045 / arm + .20 * (.5 + .5 * np.cos(q2)) ** 1.0); act(CLAP, (.60 + .1 * r(67), -shy + sep, -.16 + .45 * (r(68) - .35) - .05 * M1), (.55, -.10 - .5 * sep, .8), (.0, -1, .1), (-.2, 1, -.8), .12)
            pump = .5 + .5 * sn; act(PUMP, (np.where(main, .34 - .22 * pump, np.where(o1, .46 + .05 * cs, np.where(o2, .14 + .05 * cs, .06))), np.where(main, .14 + .14 * vy, np.where(o1, -.16 + .1 * vy, np.where(o2, .10 + .10 * vy, .24))), np.where(main, .55 + .38 * pump, np.where(o1, -.26 + .10 * pump, np.where(o2, -.90, -.66)))), (np.where(main, .15 + .5 * (1 - pump), np.where(o1, .7, .3)), np.where(main, 0, np.where(o1, -.45, np.where(o2, 0, -.9))), np.where(main, 1, np.where(o1, .75, -.8))), (np.where(main, 1, -.3), np.where(main, -.25, -.9), np.where(main, -.2, .1)), (np.where(main, .3, -.3), 1, np.where(main, -.4, -1)), 1. - .82 * np.clip((r(110) - .48) * 9, 0, 1) * main - .5 * (~o1 & ~main), np.where(main, .30 + .15 * pump, 0))
            lagb = np.sin(ph - .5 * vy); hi_ = r(113) ** .8; hi_ = .45 + .55 * hi_ if s.n == 2 else hi_; act(BOTH, (.42 - .30 * hi_ + .10 * vz - .10 * lagb, .05 + .50 * r(114) + .16 * vy + .05 * lagb, .22 + .56 * hi_ + .10 * vz + .14 * lagb), (.12 - .25 * lagb, .25, 1), (1, -.35, 0), (.15, 1, -.25), np.where(r(69) < .45, 1., .10 + .15 * vz), .40 + .1 * lagb)
            ws = np.sin(ph * .75); act(WAVE, (np.where(main, .20 + .12 * np.cos(ph * 1.5), .44), np.where(main, .08 + .42 * ws, -.1), np.where(main, .88 - .12 * ws * ws, -.25 + .1 * sn)), (np.where(main, .1, .6), np.where(main, .55 * ws, -.4), 1), (np.where(main, 1, -.3), np.where(main, 0, -1), 0), (.2, 1, -.4), 1., np.where(main, .42, 0))
            act(LAUGH, (np.where(main, .30, .46), np.where(main, .72 + .1 * vy, -shy + .06), np.where(main, -.10 + .05 * sn, -.52)), (np.where(main, .25, .3), np.where(main, .9, -.95), np.where(main, -.15, -.1)), (np.where(main, .1, -.8), np.where(main, -.1, -.1), np.where(main, -1, -.3)), (-.4, 1, -.6), np.where(main, .3, .35), np.where(main, .08, 0))
            act(SHOUT, (0, 0, 0), (0, 0, 1), (0, -1, 0), (-.1, 1, -.7), .22, .06); act(GASP, (0, 0, 0), (0, 0, 1), (0, -1, 0), (.1, 1, -.35), .22, .12)
            act(POINT, (np.where(main, .92, .10), np.where(main, .02, .15), np.where(main, .04 + .04 * sn, -.93)), (np.where(main, 1, .2), 0, np.where(main, .05, -1)), (0, np.where(main, -.4, -1), np.where(main, -1, 0)), (-.3, 1, -.6), np.where(main, .55, .3))
            tap = np.maximum(0, np.sin(tau * 8 + 6 * r(97))) * np.abs(to)
            act(NUDGE, (np.where(main, .30, .40), np.where(main, .66 + .10 * vy - .05 * tap, -shy + .04), np.where(main, -.22 + .10 * vz + .04 * tap, -.62)), (np.where(main, .25, .35), np.where(main, 1, -.9), np.where(main, .05, -.1)), (np.where(main, .3, -.8), np.where(main, 0, -.1), np.where(main, -1, -.35)), (-.45, np.where(main, .4, 1), np.where(main, -1, -.6)), .28, np.where(main, .06, 0))
            act(CHIN, (.38, -shy - .02, -.58 + .06 * vz), (.2, -1, .05), (-.8, 0, -.4), (-.3, 1, -.7), .35); act(SHADE, (np.where(o1, .36, .08), np.where(o1, -shy + .05, .12 + .1 * vy), np.where(o1, -.62, -.92)), (.3, np.where(o1, -.9, 0), np.where(o1, -.1, -1)), (np.where(o1, -.7, 0), -.6, 0), (-.3, 1, -1.1), .35)
            th_ = R[:, LEG[k]]; thv = J[:, LEG[k] + 1] - J[:, LEG[k]]; lap = P[:, LEG[k]] + mv(th_, thv * (.70 + .22 * vy)[:, None] * sc[:, None]) + up * (.095 * sc)[:, None] - fw * .03; ins = lf * (sg * -.02); s_ = np.clip(st, 0, 1)[:, None]; pos[:, KNEES] = (lap + ins) * (1 - s_) + pos[:, REST] * s_; fin[:, KNEES] = unit(fw * 1. - lf * (sg * .35) - up * .25) * (1 - s_) + fin[:, REST] * s_; pal[:, KNEES] = -up * (1 - s_) + pal[:, REST] * s_
            e_ = lambda q: np.stack([np.broadcast_to(np.asarray(z, float), N) for z in q], -1) * mir; hs = (sc * s.hs[I])[:, None]
            pos[:, SHOUT] = P[:, HEA] + mv(Hd, e_((.105 + .02 * r(115), .100, -.108 - .02 * r(116))) * hs); fin[:, SHOUT] = mv(Hd, unit(e_((.42, -.06, .88)))); pal[:, SHOUT] = mv(Hd, unit(e_((-.35, -1, 0))))
            for a_, q_ in ((CHIN, ((.150, .012 + .02 * vy, -.135), (.02, -.45, .9), (-1, -.1, .1), .55)), (SHADE, ((.100, .118, .128 + .015 * vy), (.42, -.85, .30), (-.30, -.1, -1), .12))):
                m_ = main[:, None]; pos[:, a_] = np.where(m_, P[:, HEA] + mv(Hd, e_(q_[0]) * hs), pos[:, a_]); fin[:, a_] = np.where(m_, mv(Hd, unit(e_(q_[1]))), fin[:, a_]); pal[:, a_] = np.where(m_, mv(Hd, unit(e_(q_[2]))), pal[:, a_]); cur[:, a_] = np.where(main, q_[3], cur[:, a_])
            mo = (r(70) < .62); mm = mo & main; pos[:, GASP] = P[:, HEA] + mv(Hd, e_((np.where(mo, np.where(main, .165, .13), .045), np.where(mo, np.where(main, .055, .06), .150), np.where(mo, np.where(main, -.085, -.17), .065))) * hs); fin[:, GASP] = mv(Hd, unit(e_((np.where(mo, .05, -.12), np.where(mo, -.75, -.62), np.where(mo, .55, .85))))); pal[:, GASP] = mv(Hd, unit(e_((np.where(mo, -1, -.05), np.where(mo, -.2, -1), np.where(mo, 0, -.45)))))
            if front.any():                  # forearms on the rail in front of the first row
                L_ = np.nonzero(front)[0]; y_ = (s.side[I] * 10.20)[L_]; pr = np.stack([P[L_, CHE, 0] + (lf[L_, 0] * sg * (.13 + .12 * vy[L_])), y_, 1.165 + 0 * y_], -1)
                for a in (KNEES, FOLD, REST): pos[L_, a] = pr; fin[L_, a] = unit(fw[L_] * .5 - lf[L_] * (sg * (.3 + .6 * vz[L_]))[:, None] - up * .25); pal[L_, a] = -up; cur[L_, a] = .35; pol[L_, a] = pd = unit(lf[L_] * (sg * .55) - up - fw[L_] * .25)
                O_ = np.nonzero(front & ~main)[0]; qr = pr[np.isin(L_, O_)]
                for a in (POINT, NUDGE, LAUGH, WAVE, SHADE, CHIN): pos[O_, a] = qr; fin[O_, a] = fin[O_, REST]; pal[O_, a] = -up; cur[O_, a] = .35; pol[O_, a] = pol[O_, REST]
            if s.carry[I].any():            # fathers hold the child's feet
                cI = np.nonzero(s.carry[I])[0]; a = REST; pos[cI, a] = P[cI, CHE] + mv(Ch[cI], np.tile([.235, sg * .105, .035], (len(cI), 1)) * sc[cI, None]); fin[cI, a] = mv(Ch[cI], unit(np.tile([.1, -sg * .8, .5], (len(cI), 1)))); pal[cI, a] = mv(Ch[cI], np.tile([-1., 0, 0], (len(cI), 1))); cur[cI, a] = .6; pol[cI, a] = mv(Ch[cI], unit(np.tile([.2, sg * 1., -.9], (len(cI), 1))))
            w = Ak[..., None]; tp = (pos * w).sum(1); tp = tp + (fw * .24 + lf * (sg * .06)) * (1 - (Ak ** 2).sum(1)).clip(0, .5)[:, None]; floor = np.where(s.row[I] == 0, 1.165 - 1.3 * c.clamp((np.abs(tp[:, 1]) - 10.36) / .24), -9.); tp[:, 2] = np.where(kid, tp[:, 2], floor + .03 * np.logaddexp(0, (tp[:, 2] - floor) / .03)); fd = unit((fin * w).sum(1) + 1e-6); pn = (pal * w).sum(1) + 1e-6 * fw; po = (pol * w).sum(1); cu = (cur * Ak).sum(1); ra = (rz * Ak).sum(1) + .035 * breath + .10 * back + .05 * prep
            R[:, cl] = Ch @ R3('x', sg * ra); put(ua, cl); l1 = np.linalg.norm(J[:, fa] - J[:, ua], axis=1) * sc; l2 = np.linalg.norm(J[:, ha] - J[:, fa], axis=1) * sc; v = tp - P[:, ua]; D = np.linalg.norm(v, axis=1).clip(1e-4); D2 = np.clip(D, abs(l1 - l2) + .06, (l1 + l2) * .985); vn = v / D[:, None]; wr = P[:, ua] + vn * D2[:, None]; po = unit(po) + .25 * mv(Ch, np.tile([-.5, sg, -.6], (N, 1))); b = unit(po - (po * vn).sum(-1, keepdims=True) * vn); ca = ((l1 ** 2 + D2 ** 2 - l2 ** 2) / (2 * l1 * D2)).clip(-1, 1); el = P[:, ua] + vn * (l1 * ca)[:, None] + b * (l1 * np.sqrt(1 - ca * ca))[:, None]
            x = np.array([1., 0, 0]); d1, d2 = unit(el - P[:, ua]), unit(wr - el); rd1, rd2 = unit(J[:, fa] - J[:, ua]), unit(J[:, ha] - J[:, fa]); R[:, ua] = frame(d1, -b) @ np.swapaxes(frame(rd1, x + 0 * rd1), -1, -2); bb = np.cross(np.cross(d1, -b), d2); F0 = frame(rd2, x + 0 * rd2); Rf = frame(d2, bb) @ np.swapaxes(F0, -1, -2)
            rf = unit(J[:, f1] - J[:, ha]); ac = s.across[I] * mir; rp = np.cross(rf, ac) * sg; Hr = frame(rf, rp); R[:, ha] = frame(fd, pn) @ np.swapaxes(Hr, -1, -2); u_ = mv(R[:, ha], F0[..., 1]); u_ = u_ - (u_ * d2).sum(-1, keepdims=True) * d2; bf = unit(bb - (bb * d2).sum(-1, keepdims=True) * d2); an = np.arctan2((np.cross(bf, u_) * d2).sum(-1), (bf * u_).sum(-1)); R[:, fa] = turn(d2, an * .62) @ Rf; R[:, ua] = turn(d1, an * .16) @ R[:, ua]
            P[:, fa] = el; P[:, ha] = wr; put(f1, ha); ax = Hr[..., 2]; R[:, f1] = R[:, ha] @ turn(ax, cu * 1.55); put(f2, f1); R[:, f2] = R[:, f1] @ turn(ax, cu * 1.95); put(th, ha); ac2 = unit(ac - (ac * rf).sum(-1, keepdims=True) * rf); td = unit(.6 * ac2 + .79 * rf); tt = unit(rf * .45 + rp * .62 - ac2 * .50); R[:, th] = R[:, ha] @ turn(unit(np.cross(td, tt)), np.arccos((td * tt).sum(-1).clip(-1, 1)) * np.clip(cu, 0, 1))
        scl = np.repeat(sc[:, None], NB, 1); scl[:, [HEA, JAW, 26, 27, BROW, LID]] *= s.hs[I][:, None]; return R, P, scl
    def matrices(s, t, idx=None):
        """For skinning: world vertex = M @ v + b. Two rest skeletons: the body's (0) and the head's (1)."""
        I = s.id if idx is None else idx; R, P, k = s.pose(t, I); M = R * k[..., None, None]; return M, P - mv(M, s.J[I]), P - mv(M, s.Jh[I]), R, P
# ---------- the mesh ----------
def lods(s, n, scale=1.):
    """Level of detail per person for shot n: 0 near, 1 middle, 2 far, 3 a few pixels, 4 out of sight (left out, or only for the shadow)"""
    M, lens = c.camera(n); M = M[1:-1:4]; p = np.stack([s.x, s.y, s.z + 1.0], -1); best = np.full(s.N, 1e9); dmin = np.full(s.N, 1e9)
    for m in M:
        q = (p - m[:3, 3]) @ m[:3, :3]; d = -q[:, 2]; r = .8; inside = (d > -.5) & (np.abs(q[:, 0]) < d * 18 / lens + r) & (np.abs(q[:, 1]) < d * 18 / lens * 822 / 1920 + r + .4); best = np.where(inside, np.minimum(best, np.maximum(d, .5)), best); dmin = np.minimum(dmin, np.linalg.norm(q, axis=1))
    px = .22 * lens / 36 * 1920 / best * scale; L = np.where(px > 46, 0, np.where(px > 15.5, 1, np.where(px > 7., 2, np.where(px > .01, 3, 4)))); near = np.sort(px[L == 0])[::-1]
    if len(near) > 42: L = np.where((L == 0) & (px < near[41]), 1, L)
    s.nearest = best; k = np.nonzero(s.on >= 0)[0]; L[k] = np.minimum(L[k], L[s.on[k]]); L[s.on[k]] = np.minimum(L[k], L[s.on[k]]); return L, dmin
def shown(A, z):
    """A body without what is lower than z in the rest pose: legs behind the boards or behind the people in front"""
    if z <= 0: return A
    q = (A['v'][A['f']][..., 2] > z).any(1); i, f = np.unique(A['f'][q], return_inverse=True); return {**A, 'f': f.reshape(-1, 3).astype('i4'), 'm': A['m'][q], **{k: A[k][i] for k in ('v', 'k', 'w', 'a', 'b', 'mix', 'tint')}}
def pieces(n, f):
    """Number of the connected piece of every point"""
    l = np.arange(n)
    while True:
        k = l.copy(); np.minimum.at(k, f.ravel(), np.repeat(l[f].min(1), 3)); k = k[k]
        if (k == l).all(): return l
        l = k
def pattern(A, lv):
    """The clothes of a body (or a hood) as fine cloth: which points of A they start from (sel), the pairs whose middles become new points (mids, one array per step), the fine faces, what every fine point belongs to (kind: 0 tunic, 1 skirt, 2 worn over it, 3 hood), which faces of A it replaces, and mended places, which become colour"""
    v, f, a = A['v'], A['f'], A['a']; cf = A['m'] == 1; l = pieces(len(v), f); tw = A['J'][1, 2]; kind = np.full(len(v), -1); patch = np.zeros(len(v), bool)
    for c_ in np.unique(l[f[cf]]):
        i = np.nonzero(l == c_)[0]
        if len(i) < 85: continue
        z = v[i, 2]; sl = set(a[i].tolist())
        if sl & {MAIN, SECOND}: kind[i] = 0 if z.max() > tw + .12 else 1
        elif THIRD in sl:
            if np.ptp(z) > .24 or len(i) > 300: kind[i] = 2
            else: patch[i] = True
        elif HAT in sl and z.min() < A['J'][HEA, 2] - .02: kind[i] = 3
    mine = cf & (kind[f[:, 0]] >= 0); sel, g = np.unique(f[mine], return_inverse=True); g = g.reshape(-1, 3); n = len(sel); mids = []
    for _ in range(lv):
        e = np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]); q, j = np.unique(np.sort(e, 1), axis=0, return_inverse=True); j = j.ravel() + n; a_, b_, c_ = np.split(j, 3); mids.append(q); x, y, z = g.T; g = np.concatenate([np.stack(k, -1) for k in ((x, a_, c_), (a_, y, b_), (c_, b_, z), (a_, b_, c_))]); n += len(q)
    kd = np.concatenate([kind[sel]]); 
    for q in mids: kd = np.concatenate([kd, kd[q[:, 0]]])
    return dict(sel=sel, mids=mids, f=g, n=n, kind=kd, gone=mine | (cf & patch[f[:, 0]]), patch=np.nonzero(patch)[0])
def finer(x, pt):
    """Values of the points sel -> of all fine points"""
    for q in pt['mids']: x = np.concatenate([x, (x[q[:, 0]] + x[q[:, 1]]) * .5])
    return x
def hung(n):
    """The folds of the near people's clothes in shot n (cache/crowd_cloth, made by src/build/crowd_cloth.py): {(person, part): (steps, first point)}, array frames x points x 3 in tenths of a millimetre"""
    d = os.environ.get('CROWD_CLOTH', ROOT + '/cache/crowd_cloth'); f = f'{d}/{n:02d}'
    if not os.path.exists(f + '.npy') or not os.path.exists(f + '.npz'): return {}, None
    k = np.load(f + '.npz'); return {(int(i), int(p)): (int(lv), int(o), int(m), k['probe'][j]) for j, (i, p, lv, o, m) in enumerate(k['who'])} if str(k['bake']) == BAKE else {}, np.load(f + '.npy', mmap_mode='r')
def face_tint(t):
    l = t @ np.array([.3, .6, .1]); l2 = np.where(l > .95, .95 + (l - .95) * .35, l); ch = t / l.clip(.02)[:, None]; ch = 1 + (ch - 1) * .75; ch[:, 1] = np.minimum(ch[:, 1], ch[:, 0] * .5 + ch[:, 2] * .5); return ch * (l2 ** 1.15)[:, None] * np.array([1.05, .95, .87])
def fingers(A):
    """Which finger (0 index .. 3 little) every point of the left and right hand belongs to, -1 none, and the knuckle each finger turns about"""
    if 'fing' in A: return A['fing']
    v, w = A['v'], np.zeros((len(A['v']), NB)); np.put_along_axis(w, A['k'].astype(int), A['w'].astype(float), 1); lab = np.full(len(v), -1); how = np.zeros(len(v)); piv = {}
    for side, (ha, a_, b_) in enumerate(((9, 10, 11), (16, 17, 18))):
        ac = A['x'][:3] * [1, 1 if side == 0 else -1, 1]; wf = w[:, a_] + w[:, b_]; q = v @ ac; tip = np.nonzero((w[:, b_] > .9) & (A['m'] is not None) & (A['a'] == SKIN))[0]
        if len(tip) < 40: continue
        c_ = np.quantile(q[tip], [.12, .37, .63, .88])
        for _ in range(20): g = np.abs(q[tip][:, None] - c_).argmin(1); c_ = np.array([q[tip][g == k].mean() if (g == k).any() else c_[k] for k in range(4)])
        i = np.nonzero((wf > .02) & (A['a'] == SKIN))[0]; g = np.abs(q[i][:, None] - c_).argmin(1); lab[i] = g + 4 * side; how[i] = wf[i]; mid = (c_ - (A['J'][a_] @ ac))[:, None] * ac
        for k in range(4): piv[k + 4 * side] = A['J'][a_] + mid[k]
    A['fing'] = lab, how, piv; return A['fing']
def spread(P, i, A):
    """Everybody's own hands: fingers a little apart and not bent alike"""
    lab, how, piv = fingers(A); v = A['v'].astype(float).copy(); g = np.random.default_rng(700 + i)
    for side, (ha, a_) in enumerate(((9, 10), (16, 17))):
        rf = unit(A['J'][a_] - A['J'][ha]); ac = A['x'][:3] * [1, 1 if side == 0 else -1, 1]; ac = unit(ac - (ac @ rf) * rf); no = np.cross(rf, ac); s_ = g.uniform(.03, .13); bend = np.array([-.10, -.02, .05, .12]) * g.uniform(.4, 1.6) + g.normal(size=4) * .08
        for k in range(4):
            q = np.nonzero(lab == k + 4 * side)[0]
            if not len(q): continue
            p = piv[k + 4 * side]; fan = (k - 1.4) * s_; sg = 1. if side == 0 else -1.
            for ax, an in ((no, fan), (ac, bend[k] * sg)): d = v[q] - p; an = an * how[q][:, None]; v[q] = p + d * np.cos(an) + np.cross(ax, d) * np.sin(an) + ax * (d @ ax)[:, None] * (1 - np.cos(an))
    return v.astype('f4')
def held(P, i, h):
    """A hat in the hand that waves"""
    H = P.lib[f'h{h}.0']; f = H['f'][(H['a'][H['f']] == HAT).all(1)]; q, g = np.unique(f, return_inverse=True); v = H['v'][q].astype(float) + (thin(H)[q] if P.n == 2 else 0.); z0 = np.quantile(v[:, 2], .12); c_ = np.array([(v[:, 0].min() + v[:, 0].max()) / 2, 0, z0]); d = v - c_; R_ = np.ptp(v[:, 0]) / 2; right = bool(P.side_[i]); ha, a_ = (16, 17) if right else (9, 10); J = P.lib[f'b{P.body[i]}.0']['J']; rf = unit(J[a_] - J[ha]); ac = P.lib[f'b{P.body[i]}.0']['x'][:3] * [1, -1 if right else 1, 1]; ac = unit(ac - (ac @ rf) * rf); rp = np.cross(rf, ac) * (1 if not right else -1)
    v = J[ha] + rf * (.105 + R_) + rp * -.012 + d[:, :1] * rf + d[:, 1:2] * ac - d[:, 2:3] * rp; n = len(q); k = np.zeros((n, 3), 'i1'); k[:, 0] = ha; v = v if P.n != 2 else J[ha] + rf * .095 + rp * -.012 + (R_ + d[:, :1]) * (rf * .42 + rp * .90) + d[:, 1:2] * ac + d[:, 2:3] * (rf * .90 - rp * .42); return dict(v=v.astype('f4'), f=g.reshape(-1, 3).astype('i4'), m=np.ones(len(f), 'i1'), k=k, w=np.tile(np.array([1, 0, 0], 'f4'), (n, 1)), a=H['a'][q], b=H['b'][q], mix=H['mix'][q], tint=H['tint'][q], J=J)
def wisps(P, i, A, many=5200):
    """Loose hairs on head and beard, thin tapering ribbons: against the light they give a head its soft bright edge"""
    g = np.random.default_rng(9000 + i); v, f, a = A['v'].astype(float), A['f'], A['a']; q = np.nonzero(((a == HAIR) | (a == SKIN) & (A['b'] == HAIR) & (A['mix'] > .16) & (v[:, 0] > .02) & (v[:, 2] < A['J'][LID, 2] - .035) & ((np.abs(v[:, 1]) > .027) | (v[:, 2] < A['J'][LID, 2] - .090))) & (A['k'][:, 0] != BROW) & (A['k'][:, 0] != LID))[0]
    if len(q) < 400: return None
    no = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); no = unit(np.stack([np.bincount(f.ravel(), np.repeat(no[:, j], 3), len(v)) for j in range(3)], -1) + 1e-12); c0 = np.array([0, 0, A['J'][HEA, 2] + .09]); q = q[((v[q] - c0) * no[q]).sum(1) > 0]; q = g.choice(q, many); hat = v[a == HAT][::5]
    if len(hat): q = q[np.array([((hat - p) ** 2).sum(1).min() for p in v[q]]) > .022 ** 2]
    if len(q) < 50: return None
    n = len(q); K = 5; p, u = v[q] + no[q] * -.003 + g.normal(size=(n, 3)) * .002, no[q]; beard = (A['k'][q, 0] == JAW) | (p[:, 0] > .055); down = np.array([-.25, 0, -1.]) - u * (u @ np.array([-.25, 0, -1.]))[:, None]; d = unit(u * (.55 + .5 * g.random((n, 1))) + unit(down + 1e-6) * .75 + .55 * g.normal(size=(n, 3))); ln = np.where(beard, g.uniform(.008, .026, n), .018 + .055 * g.random(n) ** 1.7)
    side = unit(np.cross(d, g.normal(size=(n, 3)))); curl = side * (g.normal(size=(n, 1)) * .30) ; X = []
    for j in range(K): t = j / (K - 1); m = p + ln[:, None] * (d * t + curl * np.sin(3.2 * t) + np.array([0, 0, -.45]) * t * t); h = side * (.00055 * (1 - t) ** .6 + .00004); X += [m - h, m + h]
    X = np.stack(X, 1).reshape(-1, 3); o = np.arange(n)[:, None] * 2 * K; F = np.concatenate([o + np.array([[2 * j, 2 * j + 1, 2 * j + 3]]) for j in range(K - 1)] + [o + np.array([[2 * j, 2 * j + 3, 2 * j + 2]]) for j in range(K - 1)]); e = np.repeat(q, 2 * K)
    return dict(v=X.astype('f4'), f=F.astype('i4'), m=np.full(len(F), 2, 'i1'), k=A['k'][e], w=A['w'][e], a=np.full(len(e), HAIR, A['a'].dtype), b=A['b'][e], mix=A['mix'][e], tint=(np.maximum(A['tint'][e], .6 * (a[e] == SKIN)[:, None]).astype('f4') * np.repeat(g.uniform(.8, 1.8, n) ** (1. if P.n != 2 else 1.8), 2 * K)[:, None]).astype('f4'), J=A['J'])
def thin(A):
    """Brims of felt, not of paste: how far the points of a hat go inward where its two sides lie less than 14 mm apart"""
    if 'thin' in A: return A['thin']
    v, f = A['v'].astype(float), A['f']; f = f[(A['a'][f] == HAT).all(1)]; out = np.zeros_like(v); A['thin'] = out
    if not len(f) or int(A['x'][2]) not in (1, 2): return out
    no = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); q = np.unique(f); N = unit(np.stack([np.bincount(f.ravel(), np.repeat(no[:, j], 3), len(v)) for j in range(3)], -1)[q] + 1e-12); p = v[q]; t = np.full(len(q), 9.); pn = (p * N).sum(1)
    for i in range(0, len(q), 500): w = slice(i, i + 500); dn = pn[w, None] - N[w] @ p.T; d2 = (p[w] ** 2).sum(1)[:, None] + (p ** 2).sum(1)[None] - 2 * p[w] @ p.T - dn ** 2; t[w] = np.where((d2 < .006 ** 2) & (N[w] @ N.T < -.5) & (dn > .0005), dn, 9.).min(1)
    out[q] = -N * (.32 * t * np.clip((.018 - t) / .004, 0, 1))[:, None]; return out
def flesh(P, i, part, A, tn):
    """Shot 2, people close by: living skin. Colour (factor on the person's own tone): red cheeks, nose, ears, lips, knuckles and finger tips, weather, dirt, stubble; the face's relief softer (less carved folds). Returns colours, points"""
    v = A['v'].astype(float); g = np.random.default_rng(1700 + i); r = g.random(12); sk = A['a'] == SKIN; ph = g.random(9) * 6.28; low = lambda k, j: np.sin(v[:, 0] * k + ph[j]) * np.sin(v[:, 1] * k * 1.13 + ph[j + 1]) * np.sin(v[:, 2] * k * .9 + ph[j + 2]); G = lambda x, s_: np.exp(-(x / s_) ** 2); out = tn.astype(float).copy(); red = np.zeros(len(v))
    if part == 1:
        e = v - A['J'][LID]; ay = np.abs(e[:, 1]); z = e[:, 2]; fr = np.clip((v[:, 0] - .055) / .03, 0, 1); t = A['tint'].astype(float); l = (t @ np.array([.3, .6, .1])).clip(.02); ch = t / l[:, None]; ch = 1 + (ch - 1) * .8; ch[:, 2] = np.minimum(ch[:, 2], .5 * ch[:, 0] + .5 * ch[:, 1]); ch[:, 1] = np.minimum(ch[:, 1], 1.0); l = np.where(l > .92, .92 + (l - .92) * .35, l); l = l ** (.95 + .35 * r[0]); base = ch * l[:, None] * np.array([1.05, .94, .82])
        lip = G(z + .073, .0075) * G(ay, .021) * fr; red = (.11 + .28 * r[1]) * (.75 + .5 * low(95, 1)) * G(ay - .040, .021) * G(z + .034, .021) * fr + (.30 + .53 * r[2]) * G(ay, .013) * G(z + .036, .014) * fr + .75 * np.clip((ay - .064) / .010, 0, 1) * G(z + .02, .035) * (v[:, 0] < .10) + 1.0 * lip + .30 * G(ay - .032, .017) * G(z + .011, .006) * fr + .25 * G(z + .108, .014) * G(ay, .02) * fr
        if not P.woman[i]: st_ = np.clip((-z - .048) / .016, 0, 1) * np.clip((v[:, 0] - .035) / .04, 0, 1) * (1 - lip) * (z > -.135) * r[3] * .55; base = base * (1 - st_[:, None] * np.array([.42, .36, .28]))
    else:
        base = np.tile(np.array([.86, .93, .86]), (len(v), 1)); w = np.zeros((len(v), NB)); np.put_along_axis(w, A['k'].astype(int), A['w'].astype(float), 1)
        for ha, a_, b_, th in ((9, 10, 11, 12), (16, 17, 18, 19)): kn = 4 * w[:, ha] * w[:, a_] + 4 * w[:, a_] * w[:, b_]; tip = (w[:, b_] > .9) * np.clip(np.linalg.norm(v - A['J'][b_], axis=1) / .03 - .3, 0, 1); red += .30 * kn + .26 * tip + .12 * w[:, th]
        chest = sk & (np.abs(v[:, 1]) < .16) & (v[:, 2] > 1.05); red += .35 * chest * (.4 + r[4])
    red = np.clip(red, 0, 1.5) * (.55 + .7 * r[5]); mott = low(70, 0) * .5 + low(150, 3) * .5; dirt = np.clip(low(42, 6) * 1.6 + low(95, 2) - .55 + .5 * r[6], 0, 1) * (.35 + .4 * r[7]) * (1.3 if part == 0 else .8); base = base * (1 + red[:, None] * np.array([.10, -.27, -.25])) * (1 + mott[:, None] * np.array([.05, .10, .10])) * (1 - dirt[:, None] * np.array([.30, .36, .42])); out[sk] = base[sk]
    if part == 1: v = v + thin(P.lib[f'h{P.head[i]}.0'])
    if part == 1:                            # folds of the face less deep; eyelids, lips and what touches hair or neck stay
        f = A['f'][A['m'] == 0]; f = f[sk[f].all(1)]; e_ = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); n = len(v); deg = np.bincount(e_.ravel(), minlength=n).clip(1)[:, None]; q = v.copy()
        for _ in range(14): q = q + .6 * (np.stack([np.bincount(e_[:, 0], q[e_[:, 1], j], n) + np.bincount(e_[:, 1], q[e_[:, 0], j], n) for j in range(3)], -1) / deg - q)
        eye = np.hypot(ay - .031, z); k = fr * np.clip((eye - .017) / .010, 0, 1) * (1 - np.clip(1.6 * G(z + .075, .013) * G(ay, .030), 0, 1)) * (1 - .6 * G(ay, .016) * G(z + .030, .022)) * np.clip((.066 - ay) / .012, 0, 1) * (.10 + .18 * r[8]) * sk; k = np.where(np.linalg.norm(q - v, axis=1) < .004, k, 0); v = v + (q - v) * k[:, None]
    return out, v.astype('f4')
class Skin:
    """All vertices of the chosen people in one array, and their posed places at any time"""
    def __init__(s, P, idx, L, folds=True):
        s.P, s.idx = P, np.asarray(idx); who, s.hang = hung(P.n) if folds else ({}, None); s.fine = []; Fv = []; lib = P.lib; v, f, m, k, w, col, rest = [], [], [], [], [], [], []; n = 0; s.span = []
        for j, i in enumerate(s.idx):
            n0 = n
            for part, A in ((0, lib[f'b{P.body[i]}.{L[i]}']), (1, lib[f'h{P.head[i]}.{L[i]}'])) + (((2, held(P, i, P.hatw[int(i)])),) if folds and L[i] < 2 and int(i) in P.hatw else ()) + (((3, wisps(P, int(i), lib[f'h{P.head[i]}.0'])),) if folds and P.n == 2 and L[i] == 0 else ()):
                if A is None: continue
                fine = who.get((int(i), part)) if L[i] == 0 and part < 2 else None; A = {**A, 'v': spread(P, int(i), A)} if part == 0 and L[i] == 0 else A; pt = pattern(A, fine[0]) if fine else None; fine = fine if fine and pt['n'] == fine[2] else None; A = {**A, 'f': A['f'][~pt['gone']], 'm': A['m'][~pt['gone']]} if fine else A if not folds else shown(A, .55 if P.row[i] == 0 else .30 if L[i] > 1 else 0.) if part == 0 else A; shirt = part == 0 and L[i] == 0 and hsh(np.array([i]), 1120)[0] < .6; pal = P.pal[i].astype('f4'); nv = len(A['v']); cc = pal[A['a']] * (1 - A['mix'][:, None]) + pal[A['b']] * A['mix'][:, None]; v.append(A['v']); f.append(A['f'] + n); m.append(A['m']); k.append(A['k'].astype('i4') + (j * 2 + part % 2) * NB); w.append(A['w']); tn = A['tint']; ru = .55 + 1.25 * float(hsh(np.array([i]), 1095)[0]); tn = np.where((A['m'].size > 0) & (A['a'] == SKIN)[:, None], np.maximum(tn, .02) ** ru, tn) if part == 1 else tn; tn = np.where((A['a'] == SKIN)[:, None], face_tint(tn), tn) if part == 1 and L[i] < 2 else tn; tn, v[-1] = flesh(P, int(i), part, A, tn) if P.n == 2 and part < 2 and L[i] == 0 else (tn * np.where((A['a'] == SKIN)[:, None], (.86, .93, .86), 1.) if P.n == 2 and part == 0 else tn, v[-1]); A = {**A, 'v': v[-1]}; col.append(cc * tn); 
                if shirt:                    # a linen shirt under the open collar
                    in_ = (A['a'] == SKIN) & (np.abs(A['v'][:, 1]) < .16) & (A['v'][:, 2] > 1.05) & (A['v'][:, 2] < A['J'][NEC, 2] + .004 - .35 * np.maximum(0, .03 - np.abs(A['v'][:, 1]))); cc = np.where(in_[:, None], np.array([.40, .345, .255]) * (.75 + .5 * hsh(np.array([i]), 1121)[0]), cc); col[-1] = cc * np.where(in_[:, None], 1., tn); m[-1] = np.where(in_[A['f']].all(1), 5, A['m'])
                
                if part < 2 and L[i] < 2:    # the end of the neck goes in under the skin of the chest: above the line between them the head's skin is outside, below it the body's
                    J3 = A['J'][NEC, 2]; q_ = (A['a'] == SKIN) & (np.abs(A['v'][:, 1]) < .16) & (A['v'][:, 2] > J3 - .06); z_ = A['v'][:, 2]; line = J3 - .003; lo = np.clip((line - z_ if part else z_ - line) / .010, 0, 1) * (q_ & (z_ < J3 + .04)); nv_ = A['v'].copy(); d_ = nv_[:, :2] - [-.005, 0]; nv_[:, :2] -= d_ / np.linalg.norm(d_, axis=1, keepdims=True).clip(.02) * (.013 * lo)[:, None]
                    if part: nv_[A['a'] == TEETH] += np.array([.008, 0, -.0005], 'f4'); nv_[(A['a'] == TEETH) & (A['k'][:, 0] == HEA)] += np.array([0, 0, -.0022], 'f4')          # the upper teeth show when somebody laughs or shouts
                    v[-1] = nv_
                rest.append(A['v'] + np.array([(i * 7) % 90, (i * 13) % 70, part * 3], 'f4'));
                if fine: Fv.append(s.dress(P, int(i), part, A, pt, cc, n, fine)) ; s.fine.append((j, n, pt, fine[1], P.row[i] == 0))
                n += nv
            s.span.append((n0, n))
        s.v, s.k, s.w = [np.concatenate(q) for q in (v, k, w)]; s.nc = n; s.at_ = []
        for (f_, m_, c_, r_) in Fv: f.append(f_ + n); m.append(m_); col.append(c_); rest.append(r_); s.at_.append(n); n += len(c_)
        s.nap = None
        if P.n == 2 and s.fine:              # the nap of the wool: short fibres that stand off the cloth and catch the light at its edge
            g = np.random.default_rng(77); Q, H = [], []
            for (j, n0_, pt, o, fr), (f_, m_, c_, r_), at_ in zip(s.fine, Fv, s.at_): e = r_[f_]; ar = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1); k_ = g.choice(len(f_), int(min(26000, ar.sum() / 2 * 11000)), p=ar / ar.sum()); Q.append(f_[k_] + at_); H.append((c_[f_[k_, 0]] * 1.25, r_[f_[k_, 0]]))
            Q = np.concatenate(Q); N_ = len(Q); b_ = g.dirichlet((1, 1, 1), N_).astype('f4'); s.nap = Q, b_, (g.normal(size=(N_, 3)) * .55).astype('f4'), (.0025 + .0085 * g.random((N_, 1)) ** 2).astype('f4'), n; f.append(np.arange(3 * N_).reshape(-1, 3) + n); m.append(np.full(N_, 4)); col.append(np.repeat(np.concatenate([h[0] for h in H]), 3, 0)); rest.append(np.repeat(np.concatenate([h[1] for h in H]), 3, 0)); n += 3 * N_
        s.f, s.m = np.concatenate(f), np.concatenate(m); s.col = np.concatenate(col).clip(0, 1); s.rest = np.concatenate(rest); s.n = n; s.ex = ThreadPoolExecutor(4)
        s.front = [q for q, i in zip(s.span, s.idx) if P.row[i] == 0]
    def dress(s, P, i, part, A, pt, cc, n0, fine):
        """Faces, materials, colours and rest places of one fine piece of clothing"""
        g = np.random.default_rng(4000 + i * 2 + part); sel = pt['sel']; t = A['tint'][sel]; t = np.where(t.mean(1, keepdims=True) > .6, 1., t); col = finer(cc[sel] * t, pt); v = finer(A['v'][sel], pt); a = np.concatenate([A['a'][sel]]); 
        for q in pt['mids']: a = np.concatenate([a, a[q[:, 0]]])
        J = A['J']; kd = pt['kind']; ph = g.random(12) * 6.28; low = lambda k, j: np.sin(v[:, 0] * k + ph[j]) * np.sin(v[:, 1] * k * 1.1 + ph[j + 1]) * np.sin(v[:, 2] * k * .9 + ph[j + 2]); nz = J[NEC, 2]
        if len(pt['patch']):                 # mended places: another cloth, sewn on
            p = A['v'][pt['patch']]; c0 = p.mean(0); near = np.nonzero((np.abs(v - c0) < np.ptp(p, 0) / 2 + .015).all(1) & (kd == 0))[0]; d = np.sqrt(((v[near, None] - p[None]) ** 2).sum(-1)).min(1); q = near[d < .0085]; e = near[(d >= .0085) & (d < .0125)]; col[q] = P.pal[i][THIRD] * 1.1; col[e] *= .45
        arm = np.abs(v[:, 1]) > J[7, 1] + .02
        if part == 0:                        # sun-bleached shoulders, darker under the arms and toward the hem, seams
            tun = kd == 0; fade = np.clip((v[:, 2] - J[CHE, 2]) / .2, 0, 1) * ~arm; col *= (1 + .16 * fade + .10 * low(14, 0) + .07 * low(37, 3))[:, None]; sweat = np.exp(-((np.abs(v[:, 1]) - J[7, 1]) / .05) ** 2 - ((v[:, 2] - J[7, 2] + .07) / .06) ** 2) * tun; col *= (1 - .32 * sweat * g.random())[:, None]
            seam = tun & ((np.abs(np.abs(v[:, 1]) - J[7, 1] - .012 - .3 * (v[:, 2] - J[7, 2])) < .0035) | (~arm & (np.abs(v[:, 0] - .0) < .0035))); col[seam] *= .62
            dirt = np.clip(1 - (v[:, 2] - v[:, 2].min()) / .35, 0, 1) * (kd == 1); col = col * (1 - .5 * dirt[:, None]) + np.array([.055, .038, .024]) * (.5 * dirt[:, None])
            if P.body[i] % 3 != 2:           # the slit of the collar with its lace
                sl = tun & (np.abs(v[:, 1]) < .0045) & (v[:, 0] > .02) & (v[:, 2] > nz - .19); col[sl] *= .25; la = tun & (np.abs(v[:, 1]) < .017) & (v[:, 0] > .02) & (v[:, 2] > nz - .18) & (np.abs(((v[:, 2] - nz) / .024) % 1 - .5) < .16); col[la] = np.array([.42, .35, .24])
        else: col *= (1 + .10 * low(25, 0))[:, None]
        m = np.where((a[pt['f'][:, 0]] == SECOND) | ((part == 1) & (g.random() < .5)), 5, 4); return pt['f'], m, col, (v + np.array([(i * 7) % 90, (i * 13) % 70, part * 3])).astype('f4')
    def fold(s, out, t):
        """Fine clothes: the garment's own place plus its folds at this moment"""
        q = int(np.clip(round(t * FPS), 0, len(s.hang) - 1)); full = np.empty((s.n, 3), 'f4'); full[:s.nc] = out; H = s.hang[q]
        def one(k): j, n0, pt, o, front = s.fine[k]; x = finer(out[n0 + pt['sel']], pt) + H[o:o + pt['n']] * 1e-4; full[s.at_[k]:s.at_[k] + pt['n']] = behind_wall(x) if front else x
        list(s.ex.map(one, range(len(s.fine))))
        if s.nap:
            Q, b_, r_, ln, n1 = s.nap
            def fibres(i): w_ = slice(i, i + 40000); a, b, c_ = (full[Q[w_, j]] for j in range(3)); u = np.cross(b - a, c_ - a); u /= np.linalg.norm(u, axis=1, keepdims=True).clip(1e-9); p = a * b_[w_, :1] + b * b_[w_, 1:2] + c_ * b_[w_, 2:]; d = u + r_[w_]; h = np.cross(d, r_[w_][:, ::-1]); h *= .00032 / np.linalg.norm(h, axis=1, keepdims=True).clip(1e-6); full[n1 + 3 * i:n1 + 3 * (i + len(p))] = np.stack([p - h, p + h, p + d * ln[w_]], 1).reshape(-1, 3)
            list(s.ex.map(fibres, range(0, len(Q), 40000)))
        return full
    def only(s, i):
        """Forget all points but these (for the maker of the folds)"""
        s.v, s.k, s.w = s.v[i], s.k[i], s.w[i]; s.nc = s.n = len(i); s.col = s.rest = s.f = None; row = s.P.row[s.idx[s.k[:, 0] // (2 * NB)]] == 0; e = np.flatnonzero(np.diff(np.r_[0, row, 0])); s.front = list(zip(e[::2], e[1::2]))
    def at(s, t):
        M, a, b, R, Pp = s.P.matrices(t, s.idx); s.R, s.Pp = R, Pp; A = np.zeros((len(s.idx), 2, NB, 3, 4), 'f4'); A[:, 0, :, :, :3] = A[:, 1, :, :, :3] = M; A[:, 0, :, :, 3] = a; A[:, 1, :, :, 3] = b; A = A.reshape(-1, 12); out = np.empty((s.nc, 3), 'f4')
        def part(i):
            q = slice(i, i + 60000); k, w, v = s.k[q], s.w[q], s.v[q]; T = A[k[:, 0]] * w[:, :1]; T += A[k[:, 1]] * w[:, 1:2]; T += A[k[:, 2]] * w[:, 2:3]; T = T.reshape(-1, 3, 4); out[q] = T[:, :, 0] * v[:, :1] + T[:, :, 1] * v[:, 1:2] + T[:, :, 2] * v[:, 2:3] + T[:, :, 3]
        list(s.ex.map(part, range(0, s.nc, 60000)))
        for a, b in s.front: behind_wall(out[a:b])
        return s.fold(out, t) if s.fine else out
class Scarves:
    """Cloths waved in the air: every cloth trails behind the path of its hand"""
    K, W = 22, 6
    def __init__(s, P, idx):
        s.P = P; s.idx = np.array([i for i in idx if i in set(P.scarf.tolist())], int); n = len(s.idx); f = []; K, W = s.K, s.W; g = np.arange(K * W).reshape(K, W); q = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1).reshape(-1, 4); s.f = (np.concatenate([q[:, :3], q[:, [0, 2, 3]]])[None] + np.arange(n)[:, None, None] * K * W).reshape(-1, 3) if n else np.zeros((0, 3), int); s.n = n * K * W
        g = np.random.default_rng(3); pal = np.array([(.42, .36, .26), (.20, .035, .03), (.30, .20, .07), (.12, .14, .07), (.52, .47, .38), (.10, .14, .19)])[g.integers(0, 6, n)] if n else np.zeros((0, 3)); pal = pal * .45 + (pal @ np.array([.3, .6, .1]))[:, None] * np.array([1.2, .98, .7]) * .55 if P.n == 2 else pal; s.col = np.repeat(pal, K * W, 0) * (1 - .12 * np.tile(np.repeat(np.arange(K) % 3 == 0, W), n)[:, None] if n else 1); s.len = g.uniform(.55, .85, n); s.wid = g.uniform(.10, .19, n); u, w = np.meshgrid(np.linspace(0, .7, K), np.linspace(0, .2, W), indexing='ij'); s.rest = (np.stack([u, w, 0 * u], -1).reshape(1, -1, 3) + np.arange(n)[:, None, None] * 1.7).reshape(-1, 3)
    def at(s, t):
        P, K, W, I = s.P, s.K, s.W, s.idx; n = len(I)
        if not n: return np.zeros((0, 3), 'f4')
        need = np.unique(np.concatenate([I])); H = []; own = P.rnd(16)[I] < .74; tl = np.linspace(0, .42, K)
        for d in tl: R, p, k = P.pose(t - d, need); b = np.where(own, 18, 11); q = np.arange(n); H.append(p[q, b] * .5 + p[q, b - 1] * .5)
        H = np.array(H); raised = (H[0, :, 2] - (P.z[I] + 1.35)).clip(0, .5) * 2; seg = s.len / (K - 1); p = H[0].copy(); X = [p.copy()]; tau = c.shot(P.n)['start'] / 24 + float(clock(P.n, t))
        for j in range(1, K): v = (H[j] - H[j - 1]) / (tl[1]) ; d = unit(v * (.55 + .4 * raised)[:, None] + np.array([.55, .12, -.95]) * (1.15 - .25 * raised)[:, None] + .35 * np.stack([np.sin(tau * 11 - j * .8 + I), np.cos(tau * 9 - j * .7 + I * 2.), .6 * np.sin(tau * 13 - j * 1.1 + I * 3.)], -1) * (j / K)); p = p + d * seg[:, None]; X.append(p.copy())
        X = np.array(X); T = unit(np.gradient(X, axis=0)); side = unit(np.cross(T, np.array([.35, .2, 1.])) + .25 * np.stack([np.sin(np.arange(K) * .5 + i)[:, None] * np.ones(3) for i in I], 1)); nor = np.cross(T, side); u = np.linspace(0, 1, K)[:, None, None, None]; w = np.linspace(-.5, .5, W)[None, None, :, None]; wd = s.wid[None, :, None, None] * (.18 + .82 * np.minimum(1, u * 3.2)); rip = .035 * u * np.sin(w * 9 + u * 9 + tau * 12 + I[None, :, None, None])
        return behind_wall((X[:, :, None] + side[:, :, None] * w * wd + nor[:, :, None] * rip).transpose(1, 0, 2, 3).reshape(-1, 3).astype('f4'))
# ---------- Blender ----------
def materials():
    import bpy
    def new(name, rough, view, build):
        m = bpy.data.materials.get(name)
        if m: return m
        m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; N = nt.nodes; b = next(x for x in N if x.type == 'BSDF_PRINCIPLED'); b.inputs['Roughness'].default_value = rough; m.diffuse_color = (*view, 1); at = N.new('ShaderNodeAttribute'); at.attribute_name = 'col'; re = N.new('ShaderNodeAttribute'); re.attribute_name = 'rest'; build(nt, N, b, at, re); return m
    def noise(nt, N, vec, scale, detail=3, stretch=None):
        n = N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = scale; n.inputs['Detail'].default_value = detail
        if stretch: mp = N.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = stretch; nt.links.new(vec, mp.inputs[0]); vec = mp.outputs[0]
        nt.links.new(vec, n.inputs['Vector']); return n.outputs[0]
    def mul(nt, N, col, fac, lo, hi):
        r = N.new('ShaderNodeMapRange'); r.inputs['From Min'].default_value = .3; r.inputs['From Max'].default_value = .7; r.inputs['To Min'].default_value = lo; r.inputs['To Max'].default_value = hi; nt.links.new(fac, r.inputs[0]); m = N.new('ShaderNodeVectorMath'); m.operation = 'SCALE'; nt.links.new(col, m.inputs[0]); nt.links.new(r.outputs[0], m.inputs['Scale']); return m.outputs[0]
    def bump(nt, N, b, fac, strength, dist, prev=None):
        u = N.new('ShaderNodeBump'); u.inputs['Strength'].default_value = strength; u.inputs['Distance'].default_value = dist; nt.links.new(fac, u.inputs['Height'])
        if prev: nt.links.new(prev, u.inputs['Normal'])
        nt.links.new(u.outputs[0], b.inputs['Normal']); return u.outputs[0]
    def tone(nt, N, col, fac, a, b, lo=.35, hi=.65):
        """Colour times something between the colours a and b"""
        r = N.new('ShaderNodeMapRange'); r.data_type = 'FLOAT_VECTOR'; q = {x.name + str(k): x for k, x in enumerate(r.inputs) if x.enabled}; v = [x for x in r.inputs if x.enabled]; v[1].default_value = (lo,) * 3; v[2].default_value = (hi,) * 3; v[3].default_value = a; v[4].default_value = b; nt.links.new(fac, v[0]); m = N.new('ShaderNodeVectorMath'); m.operation = 'MULTIPLY'; nt.links.new(col, m.inputs[0]); nt.links.new(next(x for x in r.outputs if x.enabled), m.inputs[1]); return m.outputs[0]
    def skin(nt, N, b, at, re):          # red and yellow blotches, freckles, pores; oily in places
        q = tone(nt, N, at.outputs[0], noise(nt, N, re.outputs[1], 30, 3), (1.03, .90, .86), (.99, 1.05, 1.05)); q = tone(nt, N, q, noise(nt, N, re.outputs[1], 9, 5), (.80, .74, .68), (1.03, 1.03, 1.03), .30, .46); q = mul(nt, N, q, noise(nt, N, re.outputs[1], 260, 3), .88, 1.10); nt.links.new(q, b.inputs['Base Color'])
        r = N.new('ShaderNodeMapRange'); r.inputs['From Min'].default_value = .35; r.inputs['From Max'].default_value = .65; r.inputs['To Min'].default_value = .50; r.inputs['To Max'].default_value = .72; nt.links.new(noise(nt, N, re.outputs[1], 22, 4), r.inputs[0]); nt.links.new(r.outputs[0], b.inputs['Roughness'])
        p = bump(nt, N, b, noise(nt, N, re.outputs[1], 420, 3), .30, .0012); bump(nt, N, b, noise(nt, N, re.outputs[1], 120, 4, (1, 1, 1.5)), .22, .0022, p); b.inputs['Subsurface Weight'].default_value = .12; b.inputs['Subsurface Radius'].default_value = (.009, .0035, .0018); b.inputs['Subsurface Scale'].default_value = 1.; b.inputs['Specular IOR Level'].default_value = .30
    def cloth(nt, N, b, at, re):         # hanging folds with dark valleys, wear, weave
        fo = noise(nt, N, re.outputs[1], 1., 2, (9.5, 9.5, 1.5)); fd = noise(nt, N, re.outputs[1], 1., 2, (6, 5, 8)); q = mul(nt, N, at.outputs[0], fo, .36, 1.22); q = mul(nt, N, q, fd, .90, 1.05); q = mul(nt, N, q, noise(nt, N, re.outputs[1], 5, 4), .72, 1.20); q = mul(nt, N, q, noise(nt, N, re.outputs[1], 260, 2), .80, 1.18); nt.links.new(q, b.inputs['Base Color'])
        p = bump(nt, N, b, fo, 1., .055); p = bump(nt, N, b, fd, .7, .030, p); p = bump(nt, N, b, noise(nt, N, re.outputs[1], 34, 2, (1, 1, .5)), .5, .010, p); bump(nt, N, b, noise(nt, N, re.outputs[1], 480, 2), .45, .0022, p); b.inputs['Specular IOR Level'].default_value = .2; b.inputs['Sheen Weight'].default_value = .06; b.inputs['Sheen Roughness'].default_value = .5
    def hair(nt, N, b, at, re):
        s_ = noise(nt, N, re.outputs[1], 330, 2, (1, 1, .16)); nt.links.new(mul(nt, N, at.outputs[0], s_, .74, 1.24), b.inputs['Base Color']); bump(nt, N, b, s_, .35, .003); b.inputs['Specular IOR Level'].default_value = .30
    def eye(nt, N, b, at, re): nt.links.new(at.outputs[0], b.inputs['Base Color'])
    def woven(lin):
        """Real folds are in the shape: only thread, nap, stains and wear"""
        def f(nt, N, b, at, re):
            q = mul(nt, N, at.outputs[0], noise(nt, N, re.outputs[1], 7, 5), .74, 1.20); q = mul(nt, N, q, noise(nt, N, re.outputs[1], 1., 3, (30, 30, 420)), .84, 1.15); q = mul(nt, N, q, noise(nt, N, re.outputs[1], 1., 3, (420, 420, 30)), .84, 1.15); q = tone(nt, N, q, noise(nt, N, re.outputs[1], 3.1, 6), (.66, .60, .52), (1.05, 1.05, 1.05), .34, .50); nt.links.new(q, b.inputs['Base Color'])
            p = bump(nt, N, b, noise(nt, N, re.outputs[1], 1., 2, (60, 60, 600)), .5, .0022); p = bump(nt, N, b, noise(nt, N, re.outputs[1], 1., 2, (600, 600, 60)), .5, .0022, p); bump(nt, N, b, noise(nt, N, re.outputs[1], 95, 4), .35 if lin else .5, .004, p); b.inputs['Specular IOR Level'].default_value = .25 if lin else .12; b.inputs['Sheen Weight'].default_value = .04 if lin else .16; b.inputs['Sheen Roughness'].default_value = .4
        return f
    return [new('crowd.skin', .52, (.50, .30, .22), skin), new('crowd.cloth', .92, (.22, .15, .09), cloth), new('crowd.hair', .62, (.07, .045, .03), hair), new('crowd.eye', .12, (.3, .3, .3), eye), new('crowd.wool', .95, (.22, .15, .09), woven(False)), new('crowd.linen', .82, (.4, .35, .28), woven(True))]
def build_mesh(name, v, f, m, col, rest, mats, coll):
    import bpy
    me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.loops.add(len(f) * 3); me.polygons.add(len(f)); me.vertices.foreach_set('co', v.astype('f4').ravel()); me.loops.foreach_set('vertex_index', f.astype('i4').ravel()); me.polygons.foreach_set('loop_start', np.arange(0, len(f) * 3, 3, dtype='i4'))
    for x in mats: me.materials.append(x)
    a = me.attributes.new('material_index', 'INT', 'FACE') if 'material_index' not in me.attributes else me.attributes['material_index']; a.data.foreach_set('value', m.astype('i4')); srgb = np.where(col < .0031308, col * 12.92, 1.055 * np.maximum(col, 1e-9) ** (1 / 2.4) - .055); a = me.attributes.new('col', 'BYTE_COLOR', 'POINT'); a.data.foreach_set('color_srgb', np.c_[srgb, np.ones(len(col))].astype('f4').ravel()); a = me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', rest.astype('f4').ravel()); me.update(calc_edges=True); o = bpy.data.objects.new(name, me); coll.objects.link(o); return o
def leaves(ctx, sun, far=8.):
    """Shot 22 looks at the stand that has the low sun straight in its faces: a bright pink row of heads, where all other pictures have people in the shade of trees. Tree tops outside the picture give this side the same broken shade: seen by nothing but the light"""
    import bpy
    nx, ny = 300, 26; u, v = np.meshgrid(np.linspace(-38, 38, nx + 1), np.linspace(0, 1, ny + 1), indexing='ij'); X = np.stack([u, -10.22 - 5.6 * v, 1.0 + 4.9 * v], -1).reshape(-1, 3) + far * np.asarray(sun); g = np.random.default_rng(22); X += g.normal(size=X.shape) * .05
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij'); hole = sum(np.sin(i * a + j * b + p) for a, b, p in ((.61, .9, 1.), (1.37, -.8, 2.), (.23, 1.7, 4.), (2.1, .5, 5.))) + g.normal(size=i.shape) * .7 > 1.45; q = (i * (ny + 1) + j)[~hole]
    me = bpy.data.meshes.new('crowd.leaves'); me.from_pydata(X.tolist(), [], np.stack([q, q + ny + 1, q + ny + 2, q + 1], -1).tolist()); o = bpy.data.objects.new('crowd.leaves', me); ctx['scene'].collection.objects.link(o); o.visible_camera = o.visible_diffuse = o.visible_glossy = o.visible_transmission = False
def plain(P):
    """Shot 2: poor people's cloth, undyed and washed out, no loud colours and nothing white"""
    q = [MAIN, SECOND, THIRD, HOSE, HAT]; x = P.pal[:, q]; l = (x @ np.array([.3, .6, .1]))[..., None]; l2 = np.where(l > .16, .16 + (l - .16) * .45, l); P.pal[:, q] = (x * .68 + l * np.array([1.16, .97, .72]) * .32) * l2 / l.clip(1e-3)
    P.pal[:, MOUTH] = (.085, .022, .018); P.pal[:, TEETH] = (.60, .50, .35)
    for j, i in enumerate(P.hatw): P.pal[i, HAT] = ((.30, .215, .095), (.135, .075, .036), (.21, .135, .065))[j % 3]          # the hats they wave: straw and brown felt
def near_by(ctx, mats):
    """Shot 2, half into the sun: strong light from behind over the trees, dust in the air between the rows, skin and cloth as one sees them from near by"""
    import bpy, grade
    grade.lamp(ctx, 'crowd.sun', (-12.6, 16.4, 7.7), (-14.0, 12.1, 2.7), 1.3, 62., (1., .84, .62), .6); grade.EXPOSE[2] = .16
    g = grade.air(46.)                       # grade.py takes this air for everything in the picture
    for x in g.nodes:
        if x.type == 'MATH' and x.operation == 'SUBTRACT' and abs(x.inputs[1].default_value - 13.) < 1e-3: x.inputs[1].default_value = 5.5
        if x.type == 'EMISSION': x.inputs[1].default_value = .43
    def hollow(m, far, dark, lo=.25):        # what lies deep is darker: eye sockets, nostrils, under hoods and arms
        nt = m.node_tree; b = next(x for x in nt.nodes if x.type == 'BSDF_PRINCIPLED'); i = b.inputs['Base Color']; ao = nt.nodes.new('ShaderNodeAmbientOcclusion'); ao.samples = 4; ao.inputs['Distance'].default_value = far; mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = lo; mr.inputs['From Max'].default_value = .9; mr.inputs['To Min'].default_value = dark; nt.links.new(ao.outputs['AO'], mr.inputs[0]); s_ = nt.nodes.new('ShaderNodeVectorMath'); s_.operation = 'SCALE'; nt.links.new(i.links[0].from_socket, s_.inputs[0]); nt.links.new(mr.outputs[0], s_.inputs['Scale']); nt.links.new(s_.outputs[0], i); return b
    def bumps(m, k):                         # strengths of the bumps, in the order they were made
        for x, q in zip([x for x in m.node_tree.nodes if x.type == 'BUMP'], k): x.inputs['Strength'].default_value = q
    def rough(m, scale, stretch, lo, hi, strength, dist):          # threads, creases and felt one can still see from here: colour and relief
        nt = m.node_tree; N, K = nt.nodes, nt.links; b = next(x for x in N if x.type == 'BSDF_PRINCIPLED'); at = next(x for x in N if x.type == 'ATTRIBUTE' and x.attribute_name == 'rest'); mp = N.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = stretch; K.new(at.outputs[1], mp.inputs[0]); t = N.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = scale; t.inputs['Detail'].default_value = 3; t.inputs['Distortion'].default_value = .4; K.new(mp.outputs[0], t.inputs['Vector']); r = N.new('ShaderNodeMapRange'); r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = .32, .68, lo, hi; K.new(t.outputs[0], r.inputs[0]); i = b.inputs['Base Color']; q = N.new('ShaderNodeVectorMath'); q.operation = 'SCALE'; K.new(i.links[0].from_socket, q.inputs[0]); K.new(r.outputs[0], q.inputs['Scale']); K.new(q.outputs[0], i); u = N.new('ShaderNodeBump'); u.inputs['Strength'].default_value = strength; u.inputs['Distance'].default_value = dist; K.new(t.outputs[0], u.inputs['Height']); K.new(b.inputs['Normal'].links[0].from_socket, u.inputs['Normal']); K.new(u.outputs[0], b.inputs['Normal'])
    bumps(mats[0], (.30, .16)); rough(mats[0], 150., (1, 1, 1), .87, 1.10, .12, .0015); b = hollow(mats[0], .022, .45); b.inputs['Subsurface Radius'].default_value = (.0022, .0011, .0007); b.inputs['Specular IOR Level'].default_value = .5
    nt = mats[0].node_tree; at = next(x for x in nt.nodes if x.type == 'ATTRIBUTE' and x.attribute_name == 'rest'); sx = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(at.outputs[1], sx.inputs[0]); r = nt.nodes.new('ShaderNodeMapRange'); r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = 2.9, 3.1, .10, .50; nt.links.new(sx.outputs[2], r.inputs[0]); nt.links.new(r.outputs[0], b.inputs['Subsurface Weight'])          # heads lie 3 m higher in the rest places: fingers against the sun would glow red
    r = next(x for x in mats[0].node_tree.nodes if x.type == 'MAP_RANGE' and x.data_type == 'FLOAT' and abs(x.inputs['To Max'].default_value - .72) < 1e-3); r.inputs['To Min'].default_value, r.inputs['To Max'].default_value = .34, .60
    bumps(mats[1], (.35, .30, .5, .45)); r = next(x for x in mats[1].node_tree.nodes if x.type == 'MAP_RANGE' and x.data_type == 'FLOAT' and abs(x.inputs['To Min'].default_value - .36) < 1e-3); r.inputs['To Min'].default_value = .70          # hats and hoods: the painted folds much weaker
    for q in (1, 4, 5): rough(mats[q], 1., (45, 45, 210), .80, 1.17, .45, .0035); rough(mats[q], 1., (210, 210, 45), .82, 1.15, .45, .0035); rough(mats[q], 26., (1, 1, .45), .86, 1.10, .55, .010)
    rough(mats[1], 85., (1, 1, 1), .78, 1.16, .5, .004)          # felt
    next(x for x in mats[2].node_tree.nodes if x.type == 'BSDF_PRINCIPLED').inputs['Specular IOR Level'].default_value = .18
    for q, k in ((1, .35), (4, .35), (5, .20)): b = hollow(mats[q], .09, .42); b.inputs['Sheen Weight'].default_value = k; b.inputs['Sheen Roughness'].default_value = .35
    nt = mats[3].node_tree; N, K = nt.nodes, nt.links; b = next(x for x in N if x.type == 'BSDF_PRINCIPLED'); ge = N.new('ShaderNodeNewGeometry')          # wet eyes: the bright sky over the camera mirrored in them
    def vm(op, a, c_):
        q = N.new('ShaderNodeVectorMath'); q.operation = op
        for k, x in enumerate((a, c_)):
            if hasattr(x, 'links'): K.new(x, q.inputs[k])
            elif x is not None: q.inputs[k].default_value = x
        return q.outputs['Value' if op == 'DOT_PRODUCT' else 'Vector']
    h = vm('NORMALIZE', vm('ADD', vm('NORMALIZE', vm('ADD', ge.outputs['Incoming'], (.10, .0, .42)), None), ge.outputs['Incoming']), None); d = vm('DOT_PRODUCT', h, ge.outputs['Normal']); r = N.new('ShaderNodeMapRange'); r.interpolation_type = 'SMOOTHSTEP'; r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = float(np.cos(np.radians(7.))), float(np.cos(np.radians(3.))), 0., .75; K.new(d, r.inputs[0]); K.new(r.outputs[0], b.inputs['Emission Strength']); b.inputs['Emission Color'].default_value = (1., .97, .90, 1)
def add(ctx):
    import bpy
    n, S = ctx['n'], ctx['scene']; look = ctx['look']; t0 = time.time()
    if n == 22 and not look: from grade import SUN; leaves(ctx, SUN)
    P = People(n); n == 2 and plain(P); L, d = lods(P, n, .4 if look else 1.); keep = np.nonzero((L < 4) | ((d < 16) & (P.id % 3 > 0)))[0]
    if look: keep = np.nonzero(L < 4)[0]
    k = P.on[keep]; keep = np.unique(np.concatenate([keep, k[k >= 0]]))
    L = np.minimum(L, 3); sk = Skin(P, keep, L); sc = Scarves(P, keep[L[keep] < 2] if not look else keep[:0]); coll = bpy.data.collections.new('crowd'); S.collection.children.link(coll); mats = materials(); n == 2 and not look and near_by(ctx, mats); v0 = sk.at(0.)
    f = np.concatenate([sk.f, sc.f + sk.n]); m = np.concatenate([sk.m, np.full(len(sc.f), 1)]); o = build_mesh('crowd', np.concatenate([v0, sc.at(0.)]), f, m, np.concatenate([sk.col, sc.col]), np.concatenate([sk.rest, sc.rest]), mats, coll); o.cycles.use_motion_blur = False; state = {'f': 0}; name = o.name; import quick; places = quick.prefetch(lambda q: np.concatenate([sk.at(q / FPS), sc.at(q / FPS)]).ravel())
    def handler(scene, dg=None):
        q = round(scene.frame_current_final) if hasattr(scene, 'frame_current_final') else scene.frame_current
        if state['f'] == q: return
        state['f'] = q; ob = bpy.data.objects.get(name)
        if ob: ob.data.vertices.foreach_set('co', places(q)); ob.data.update()
    bpy.app.handlers.frame_change_pre.append(handler); print(f'  crowd: {len(keep)} people ({", ".join(str((L[keep] == i).sum()) for i in range(4))}), {sk.n / 1e6:.2f} M points, {len(f) / 1e6:.2f} M triangles, {time.time() - t0:.1f} s', flush=True)
