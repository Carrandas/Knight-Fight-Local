"""The horses' engine: any mix of gaits along any path, from a list of footsteps. A hoof that carries weight stands still in the world; the legs come from gait_a.solve.
  steps = plan(t, M, gaits, phase)  ->  {'H.L': [(down, lift, spot), ...], ...}      ride(sk, t, M, phase, steps, [(gait, weight), ...])  ->  Pose, info"""
import numpy as np
from common import *
from skel import *
import gait_a as A
from gait_a import SEG, TIP, SCALE, PHOTO, HOOF, PAST, bn, rad, fourier, loop, solve
KEYS = ('H.L', 'H.R', 'F.L', 'F.R'); wave = lambda ph, a, n=1: np.cos(2 * np.pi * n * (ph - a))
def hump(s, a=1.5, b=1.8): m = a / (a + b); s = np.clip(s, 0, 1); return s ** a * (1 - s) ** b / (m ** a * (1 - m) ** b)
def _clock(A_): st, sw = A_; f = loop([(x * .5, y) for x, y in st] + [(.5 + x * .5, y) for x, y in sw]); return lambda d, share, s: rad(f(np.where(d, share * .5, .5 + s * .5)))

# ---------- the gaits: what they want from legs and body; everything is a wish, the footsteps decide ----------
class Gallop:
    hoofs = 1.; ahead = {'H': .10, 'F': .26}                                              # how far (m) a swinging hoof reaches beyond its landing place before it is drawn back
    def __init__(s, name): s.G = A.GALLOP[name]; m = s.G.mid; s.mid = {(l[1] + A.mirror(l, s.G.lead)): v for l, v in m.items()}; s.duty = {l[1] + A.mirror(l, s.G.lead): s.G.duty[l] for l in A.LEGS}; s.reach = {l[1] + A.mirror(l, s.G.lead): s.G.reach[l] for l in A.LEGS}; s.wide = s.G.wide; s.hoof = {k: _clock(HOOF[k]) for k in 'HF'}; s.past = {k: _clock(PAST[k]) for k in 'HF'}
    def stride(s, v): return s.G.stride * (np.maximum(v, 2.2) / 8.5) ** .62
    def body(s, ph):
        G, m = s.G, s.G.mid; L = 1 if G.lead == '.L' else -1
        return dict(zc=PHOTO['croup'](ph) * G.rise - G.down, zf=PHOTO['fore'](ph) * G.fore - G.down * 1.5, tuck=-rad(PHOTO['tuck'](ph)) * .62 - .045, roll=-L * rad(1.6) * G.roll * wave(ph, m['TH'] + .06), turn=L * rad(1.5) + L * rad(1.4) * G.roll * wave(ph, m['LH']), dx=.018 * wave(ph, m['LF'] + .1), dy=.012 * G.roll * wave(ph, m['TH']) * L,
                    neck=G.neck, poll=-.045 - G.neck * .45 + PHOTO['poll'](ph) * .9 - G.down * .7, nose=rad(PHOTO['nose'](ph)) * .9 + G.neck * .3 + .14, ears=-1.25 + .07 * wave(ph, .2), tail=1., jaw=.05 + .04 * wave(ph, .3))
    def legs(s, k, d, share, u, lean, bp):
        ph = PHOTO[k]; fp = np.where(d, share * ph['duty'], ph['duty'] + u * (1 - ph['duty'])); up, ca = rad(ph['upper'](fp)) * .9, rad(ph['cannon'](fp)) * .9; past = s.past[k](d, share, u); hoof = s.hoof[k](d, share, u); G = s.G
        ref = [.62 * lean + .3 * bp - .10 * np.sin(np.pi * u), up, ca, past] if k == 'H' else [.30 * lean + bp, .55 * lean + .3 * bp - .22 * np.sin(np.pi * u) ** 2, up, np.where(d, up + rad(2), ca), past]
        return hoof, np.stack(ref, 1), ph['go'](u), np.maximum(0, ph['high'](u)) * G.lift * (G.knee if k == 'F' else 1)
class Library:
    """Walk and trot: joint wishes sampled from the model's own loops, footsteps and body from here"""
    hoofs = .5
    def __init__(s, name, sk, mid, duty, reach, wide, long, body, high, hoof, past, zone):
        s.mid, s.wide, s._long, s._body, s._high = mid, wide, long, body, high; s.duty = {k: duty[k[0]] for k in KEYS}; s.reach = {k: reach[k[0]] for k in KEYS}; s.hoof = {k: _clock(hoof[k]) for k in 'HF'}; s.past = {k: _clock(past[k]) for k in 'HF'}; s.cur = {}
        q = np.load(f'{ROOT}/assets/base/gait_{name}.npz'); names = list(q['names']); M = q[name].astype(float)
        for k in 'HF':
            td, n = zone[k]; f = ((np.arange(64) - td) % 64); c = np.where(f < n, f / n * .5, .5 + (f - n) / (64 - n) * .5); s.cur[k] = [fourier(c, np.unwrap(np.arctan2(-M[:, names.index(bn(sg[0], '.L')), 2, 0], M[:, names.index(bn(sg[0], '.L')), 0, 0])), 6) for sg in SEG[k][:-1]]
    def stride(s, v): return s._long(v)
    def body(s, ph): return s._body(ph)
    def legs(s, k, d, share, u, lean, bp):
        c = np.where(d, share * .5, .5 + u * .5); r = [f(c) for f in s.cur[k]]; r[-1] = s.past[k](d, share, u)
        if k == 'F': r[3] = np.where(d, r[2] + .02, r[3])
        return s.hoof[k](d, share, u), np.stack(r, 1), ease(u) + .12 * u * u * (1 - u) * (u > 0), hump(u) * s._high[k]
def _zero(ph): return dict(zc=ph * 0, zf=ph * 0, tuck=ph * 0, roll=ph * 0, turn=ph * 0, dx=ph * 0, dy=ph * 0, neck=ph * 0, poll=ph * 0, nose=ph * 0 + .1, ears=ph * 0 - .1, tail=ph * 0, jaw=ph * 0)
class Stand:
    hoofs = .3; wide = dict(H=.215, F=.20); duty = {k: .7 for k in KEYS}; reach = {'H.L': -.95, 'H.R': -.90, 'F.L': .63, 'F.R': .66}; mid = {k: 0. for k in KEYS}
    def __init__(s, neck=0., nose=.12): s.neck, s.nose = neck, nose; s.hoof = {k: _clock(HOOF_W[k]) for k in 'HF'}; s.past = {k: _clock(PAST_W[k]) for k in 'HF'}
    def stride(s, v): return 1.5 + 0 * np.asarray(v)
    def body(s, ph): return {**_zero(ph), 'zc': ph * 0 - .02, 'zf': ph * 0 - .04, 'neck': ph * 0 + s.neck, 'poll': ph * 0 - s.neck * .45 - .02, 'nose': ph * 0 + s.nose}
    def legs(s, k, d, share, u, lean, bp):
        z = lean * 0; b = np.sin(np.pi * u) ** 1.2 * ~d; r = [.5 * lean - .25 * b, .35 * lean + .35 * b, .4 * lean - .35 * b, .15 * z + np.where(d, -.05, s.past[k](d, share, u))] if k == 'H' else [.3 * lean, .3 * lean - .25 * b, .8 * lean - .7 * b, .8 * lean + .9 * b, np.where(d, -.05, s.past[k](d, share, u))]
        return s.hoof[k](d, share, u), np.stack(r, 1), ease(u), hump(u, 1.6, 1.6) * .16
HOOF_W = {'F': ([(.08, 0), (.72, 0), (.86, 8), (.95, 24)], [(0, 38), (.1, 72), (.28, 100), (.45, 84), (.65, 34), (.82, -2), (.93, -9), (.985, -5)]), 'H': ([(.08, 0), (.72, 0), (.86, 8), (.95, 24)], [(0, 36), (.1, 66), (.28, 84), (.45, 68), (.65, 28), (.82, -2), (.93, -9), (.985, -5)])}
PAST_W = {'F': ([(.03, -14), (.2, -28), (.5, -31), (.75, -14), (.9, 6)], [(0, 24), (.12, 54), (.28, 70), (.45, 58), (.65, 14), (.82, -14), (.93, -18)]), 'H': ([(.03, -14), (.2, -28), (.5, -31), (.75, -14), (.9, 6)], [(0, 22), (.12, 46), (.28, 54), (.45, 42), (.65, 10), (.82, -14), (.93, -18)])}
def _walk(ph): return {**_zero(ph), 'zc': -.045 + .017 * wave(ph, .32, 2), 'zf': -.055 + .012 * wave(ph, .10, 2), 'tuck': -.02 + .03 * wave(ph, .45, 2), 'roll': rad(2.6) * wave(ph, .82), 'turn': rad(2.) * wave(ph, .05), 'dy': .022 * wave(ph, .36), 'neck': ph * 0 + .10, 'poll': -.09 + .055 * wave(ph, .12, 2), 'nose': .13 + .05 * wave(ph, .2, 2), 'ears': -.15 + .1 * wave(ph, .3), 'tail': ph * 0 + .12}
def _trot(ph): return {**_zero(ph), 'zc': -.055 - .036 * wave(ph, .37, 2), 'zf': -.07 - .034 * wave(ph, .385, 2), 'tuck': -.03 + .035 * wave(ph, .5, 2), 'roll': rad(2.) * wave(ph, .62), 'turn': rad(1.6) * wave(ph, .1), 'dy': .012 * wave(ph, .4), 'neck': ph * 0 + .05, 'poll': -.06 - .022 * wave(ph, .42, 2), 'nose': .15 + .03 * wave(ph, .3, 2), 'ears': ph * 0 - .35, 'tail': ph * 0 + .55, 'jaw': ph * 0 + .05}
WALK = Library('walk', WHITEHORSE, {'H.L': .32, 'F.L': .60, 'H.R': .82, 'F.R': 1.10}, dict(H=.63, F=.62), dict(H=-.88, F=.62), dict(H=.17, F=.15), lambda v: 1.95 * (np.maximum(v, .35) / 2.6) ** .5, _walk, dict(H=.11, F=.16), HOOF_W, PAST_W, dict(H=(27, 42), F=(48, 46)))
def trot(lead): a, b = ('H.L', 'F.R'), ('H.R', 'F.L'); a, b = (a, b) if lead == '.R' else (b, a); m = {k: .87 for k in a} | {k: .37 for k in b}; m[a[0]] -= 1; return Library('trot', WHITEHORSE, m, dict(H=.42, F=.41), dict(H=-.90, F=.62), dict(H=.15, F=.13), lambda v: 2.75 * (np.maximum(v, 1.) / 3.4) ** .55, _trot, dict(H=.19, F=.30), HOOF, PAST_W, dict(H=(62, 26), F=(31, 25)))

# ---------- path and footsteps ----------
class Path:
    """The way of a horse through time, straight on before and after the shot"""
    def __init__(s, t, M): s.t, s.p, s.y = t, M[:, :3, 3].copy(), A.yawof(M); s.a = (s.p[2] - s.p[1]) / (t[2] - t[1]); s.b = (s.p[-2] - s.p[-3]) / (t[-2] - t[-3])
    def at(s, q): q = np.asarray(q, float); P = np.stack([np.interp(q, s.t, s.p[:, i]) for i in range(3)], -1); return P + np.minimum(q - s.t[0], 0)[..., None] * s.a + np.maximum(q - s.t[-1], 0)[..., None] * s.b
    def yaw(s, q): return np.interp(q, s.t, s.y)
    def spot(s, q, sk, key, reach, wide, gz): k = SCALE[sk.name]; g = 1 if key[1:] == '.L' else -1; v = s.at(q) + (rot('z', s.yaw(q)) @ np.array([reach * k[0], g * wide * k[1], 0])); v[..., 2] = gz(v); return v
def plan(sk, path, t, phase, gaits, gz, shift=None):
    """Footsteps from the stride counter. t, phase and the weights: a fine time axis that reaches beyond the shot on both sides (rising); gaits: [(gait, weight (len(t),) or number)]"""
    W = [np.broadcast_to(np.asarray(w, float), t.shape) for _, w in gaits]; S = sum(W); mix = lambda f: sum(f(g) * w for (g, _), w in zip(gaits, W)) / S; out = {}
    for k in KEYS:
        du = mix(lambda g: g.duty[k]); clock = np.maximum.accumulate(phase - mix(lambda g: g.mid[k]) + 1e-9 * np.arange(len(t))); r = mix(lambda g: g.reach[k]) + (shift[k[0]] if shift else 0.); wd = mix(lambda g: g.wide[k[0]]); L = []
        for n in range(int(np.ceil(clock[0] + .5)), int(np.floor(clock[-1] - .5)) + 1):
            m = np.interp(n, clock, t); a = np.interp(n, clock + du / 2, t); b = np.interp(n, clock - du / 2, t); 
            rr, ww = np.interp(m, t, r), np.interp(m, t, wd); q = path.spot(m, sk, k, rr, ww, gz); f = rot('z', path.yaw(a))[:, 0]; over = float((q - path.spot(a, sk, k, rr - (float(np.interp(m, t, shift[k[0]])) * .6 if shift else 0.), ww, gz)) @ f) - .68             # no leg reaches further than this when it lands
            if over > 0: q = q - f * over; q[2] = gz(q)
            L.append((float(a), float(b), q))
        out[k] = L
    return out

# ---------- body and legs together ----------
HIP = (1., .92, .72, .42, .16, 0.)                                                     # extra 'hip': the croup rolls and the withers stay; 'sho' the other way round (+ = right side down)
NONE = {'H': 0., 'F': 0.}; SOFT = np.hanning(9)[1:-1] / np.hanning(9).sum()
def ride(sk, t, M, phase, steps, gaits, gz=None, extra=None, nominal=.3, lift=None, guard=6):
    """t: time of the rows. nominal: seconds a foot normally carries weight (longer stances just stand). Where a loaded leg would be too short, the body gives way: croup and withers sink smoothly (guard: how many times this is corrected)"""
    ex = dict(extra or {}); F = len(t); near = np.exp(-(np.abs(np.subtract.outer(phase, phase)) / .11) ** 2 - (np.abs(np.subtract.outer(np.arange(F), np.arange(F))) / 6.) ** 2)
    for i in range(guard + 1):
        p, info = _ride(sk, t, M, phase, steps, gaits, gz, ex, nominal, lift); d = {k: np.max([np.where(q['down'], np.maximum(0, q['miss'] - .001), 0) for n, q in info.items() if n[0] == k], 0) for k in 'HF'}
        if i == guard or max(v.max() for v in d.values()) < .002: info['H.L']['sunk'] = {n: float(np.ptp(np.asarray(ex.get(n, 0.)) - np.asarray((extra or {}).get(n, 0.)))) for n in ('dzc', 'dzf')}; return p, info
        for k, n in (('H', 'dzc'), ('F', 'dzf')): e = (near * np.minimum(d[k], .10)[None]).max(1); ex[n] = np.asarray(ex.get(n, 0.)) * np.ones(F) - 1.15 * np.convolve(np.pad(e, 3, 'edge'), SOFT, 'valid')
def _ride(sk, t, M, phase, steps, gaits, gz, extra, nominal, lift):
    gz = gz or (lambda q: np.zeros(np.shape(q)[:-1])); F = len(t); p = Pose(sk, F); k = SCALE[sk.name]; pos, yaw = M[:, :3, 3].copy(), A.yawof(M); x = lambda n: np.asarray((extra or {}).get(n, 0.)) * np.ones(F); W = [np.broadcast_to(np.asarray(w, float), (F,)) for _, w in gaits]; S = sum(W); W = [w / S for w in W]
    f0 = np.stack([np.cos(yaw), np.sin(yaw), 0 * yaw], -1); soft = lambda c: sum(w * gz(pos + f0 * (c + q)) for q, w in zip(np.linspace(-2.4, 2.4, 23), np.hanning(25)[1:-1] / 12)); g0, g1 = soft(-.85 * k[0]), soft(.6 * k[0]); pos[:, 2] = g0
    B = [g.body(phase) for g, _ in gaits]; b = {n: sum(w * (q[n] * np.ones(F)) for w, q in zip(W, B)) for n in B[0]}; zc = b['zc'] + x('dz') + x('dzc'); zf = b['zf'] + x('dz') + x('dzf') + g1 - g0
    names = ['spine.%03d' % i for i in range(1, 7)]; off = [sk.off(n) for n in names[1:]] + [sk.off('neck.001')]; th = b['tuck'] + x('pitch'); sh = np.array([0, .30, .56, .77, .92, 1.0]); tf = th * 0
    for _ in range(8): a = [th + (tf - th) * s for s in sh]; h = sum(-o[0] * np.sin(v) + o[2] * np.cos(v) - o[2] for o, v in zip(off, a)); tf = tf + (h - (zf - zc)) / 1.2
    Rz = rot('z', yaw + x('yaw')); p.at = pos + (rot('z', yaw) @ np.stack([sk.rest['spine.001'][0] + b['dx'] + x('dx'), b['dy'] + x('dy'), sk.rest['spine.001'][2] + zc], -1)[..., None])[..., 0]
    def put(n, R, pa): p.L[n] = R if pa is None else np.swapaxes(p.R[pa], -1, -2) @ R; p.R[n] = R
    for i, (n, v) in enumerate(zip(names, a)): put(n, Rz @ rot('z', b['turn'] * (1 - .35 * i)) @ rot('x', b['roll'] * (1 - .3 * i) + x('roll') + x('hip') * HIP[i] + x('sho') * HIP[5 - i]) @ rot('y', v), names[i - 1] if i else None)
    p.fk(); base = p.P['neck.001'][:, 2]; nb = ['neck.%03d' % i for i in range(1, 5)]; no = [sk.off(n) for n in nb[1:]] + [sk.off('head')]; N = b['neck'].copy(); want = sk.rest['head'][2] + b['poll'] + x('dz') * .8; ns = np.array([.35, .7, 1., 1.])
    for _ in range(6): v = [tf * (1 - s) + N * s for s in ns]; v[3] = v[3] + N * .1; h = sum(-o[0] * np.sin(q) + o[2] * np.cos(q) for o, q in zip(no, v)); N = N + .75 * (base + h - pos[:, 2] - want) / .55
    N = np.clip(N, b['neck'] - .35, b['neck'] + .35) + x('neck'); v = [tf * (1 - s) + N * s for s in ns]; pa = names[-1]; hb = nb + ['head']
    for i, (n, q) in enumerate(zip(hb, v + [b['nose'] + x('nose') + .5 * x('neck')])): put(n, Rz @ rot('z', x('look') * (i + 1) / 5) @ rot('x', x('tilt') * (i + 1) / 5) @ rot('y', q), pa); pa = n
    p.L['jaw'] = rot('y', b['jaw'] + x('jaw'))
    for s, g in (('.L', 1), ('.R', -1)): p.L['ear' + s] = rot('y', b['ears'] + x('ears') + x('ear' + s)) @ rot('x', -g * .15 + g * x('ear' + s) * .5)
    if extra and 'flare' in extra: p.L['nose.L'], p.L['nose.R'] = rot('z', .16 * x('flare')), rot('z', -.16 * x('flare'))      # nostrils
    if extra and 'eyes' in extra: p.L['eye.L'] = p.L['eye.R'] = rot('z', x('eyes'))
    tl = [.16, .34, .24, .10, -.12]; T = b['tail'] + x('tail')
    for i in range(5): p.L['tail.%03d' % (i + 1)] = rot('y', tl[i] * T + (.05 + .035 * i) * np.minimum(T, 1) * np.sin(2 * np.pi * (phase - .1 - .11 * i))) @ rot('z', (.03 + .03 * i) * np.minimum(T, 1) * np.sin(2 * np.pi * (phase - .2 * i) + 1) + x('swish%d' % i) + x('swish') * (.5 + .25 * i))
    p.fk(); info = {}; nominal = np.broadcast_to(np.asarray(nominal, float), (F,)); hoofs = sum(w * g.hoofs for w, (g, _) in zip(W, gaits)); LM = np.broadcast_to(1. if lift is None else lift, (F,))
    for key in KEYS:
        kind, side = key[0], key[1:]; L = steps[key]; td, lo, sp = np.array([s[0] for s in L]), np.array([s[1] for s in L]), np.array([s[2] for s in L]); lift_k = np.array([(s[3] if len(s) > 3 else np.nan) for s in L]); i = np.clip(np.searchsorted(td, t, side='right') - 1, 0, len(L) - 1); j = np.minimum(i + 1, len(L) - 1)
        down = (t < lo[i]) | (j == i); D = np.minimum(nominal, lo[i] - td[i]); e, r = t - td[i], lo[i] - t; share = np.where(e < D / 2, e / np.maximum(D, 1e-6), np.where(r < D / 2, 1 - r / np.maximum(D, 1e-6), .5)); share = np.clip(share, 0, 1); s = np.where(down, 0, np.clip((t - lo[i]) / np.maximum(1e-6, td[j] - lo[i]), 0, 1))
        top = p.P[bn(SEG[kind][0][0], side)]; long = np.linalg.norm(sp[j] - sp[i], axis=1)
        def leg(h):
            tip = sp[i] + (sp[j] - sp[i]) * h[:, None]; return tip
        far = sum(w * getattr(g, 'ahead', NONE)[kind] for w, (g, _) in zip(W, gaits)) * np.where(down, 0, (s / .78) ** 7 * ((1 - s) / .22) ** 2) * np.clip(long / 3., 0, 1); fw = unit(np.where(long[:, None] > .5, sp[j] - sp[i], f0) * [1, 1, 0])
        res = None; lean0 = leg(ease(s)) + fw * far[:, None]; lean = np.arctan2(-((lean0 - top) * f0).sum(1), 1.6) + (.14 if kind == 'F' else -.14); bp = np.arcsin(np.clip(-p.R['spine.006' if kind == 'F' else 'spine.001'][:, 2, 0], -1, 1))
        for w, (g, _) in zip(W, gaits): q = g.legs(kind, down, share, s, lean, bp); res = [w.reshape((-1,) + (1,) * (np.ndim(v) - 1)) * v + (0 if res is None else res[m]) for m, v in enumerate(q)]
        hoof, ref, h, high = res; hoof = np.where(down & (share > .06), np.maximum(hoof, 0), hoof); tip = leg(h) + fw * far[:, None]; hl = np.where(np.isnan(lift_k[i]), high * np.clip(.35 + long / 1.4, 0, 1), hump(s, 1.6, 1.6) * np.nan_to_num(lift_k[i])) * k[2] * LM; sl = lambda q: np.arctan2(gz(q - f0 * .115) - gz(q), .115).clip(-.35, .35); k_ = ease((s - .6) / .4); hoof = hoof + np.where(down, sl(sp[i]) * (1 - ease((share - .72) / .2)), sl(sp[j]) * k_); hl = hl + np.where(down, 0, np.maximum(0, -np.sin(hoof - sl(sp[j]) * k_)) * .12 + .45 * far); tip[:, 2] = np.where(down, sp[i][:, 2], np.maximum(sp[i][:, 2] + (sp[j][:, 2] - sp[i][:, 2]) * s, gz(tip)) + hl)
        if extra and 'cock' + key in extra: c = x('cock' + key); hoof = hoof + c * down; ref = ref + c[:, None] * down[:, None] * (np.array([-.10, .22, -.20, .30]) if kind == 'H' else np.zeros(ref.shape[1]))      # a resting hind leg stands on the point of its hoof
        miss = solve(p, kind, side, tip, hoof, ref, yaw, [1.2, 1., 1., 1.6] if kind == 'H' else [2.6, 1.4, 1., 1., 1.6]); info[key] = dict(down=down, share=share, s=s, tip=tip, miss=miss, strikes=[(a, q) for a, q in zip(td, sp)], hoofs=hoofs)
    for s in '.L', '.R': q = np.arcsin(np.clip(-(np.swapaxes(p.R['spine.006'], -1, -2) @ p.R['shoulder' + s])[:, 2, 0], -1, 1)); p.L['breast' + s] = rot('y', .35 * q + x('shiver'))
    return p.fk(), info
