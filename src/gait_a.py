"""Gallop A, measured from Muybridge's plate 631 (gait_a_data.py), and the leg solver that every gait of the horses uses.
  p = gallop(WHITEHORSE, phase, 8.5)                 horse in its own travelling frame (standing at the origin, X forward): add the way travelled yourself
  p, info = place(sk, M, phase, GALLOP[sk.name])     the same along any path M (rows,4,4): hooves that carry weight are nailed to the ground in the world
phase counts strides; 0 = the trailing hind hoof lands. Angles: pitch about the horse's left axis, positive = a hanging leg swings back / the body leans forward."""
import numpy as np, functools
from common import *
from skel import *
import gait_a_data as D
rad = np.radians
for _sk in (WHITEHORSE, DARKHORSE):                                                      # the model hangs eyes and nose on the left ear; they belong to the head
    for _b in ('eye.L', 'eye.R', 'nose.L', 'nose.R'): _sk.parent[_b] = 'head'
LEGS = ('TH', 'LH', 'TF', 'LF')
SEG = {'H': [('thigh', 'thigh.001'), ('lower_leg', 'lower_leg.001'), ('hind_foot', 'hind_foot.001'), ('r_toe',), ('r_hoof',)], 'F': [('shoulder',), ('upper_arm', 'upper_arm.001'), ('forearm', 'forearm.001'), ('forefoot', 'forefoot.001'), ('f_toe',), ('f_hoof',)]}
TIP = {'H': (-.94909, .24476, .0), 'F': (.65457, .24318, .0)}                             # tip of the hoof in the rest pose (WHITEHORSE before its scale)
SCALE = {'whiteHorse': np.array([1.0, 1.05, 1.0]), 'darkHorse': np.array([1.05, 1.22, 1.06])}

def bn(b, s): return b.replace('.001', '') + s + ('.001' if b.endswith('.001') else '')
def yawof(M): return np.unwrap(np.arctan2(M[:, 1, 0], M[:, 0, 0]))

# ---------- periodic curves ----------
def fourier(x, y, n, ridge=1e-3):
    """Least-squares periodic curve through scattered samples (period 1); returns a function"""
    B = lambda x: np.concatenate([np.ones(np.shape(x) + (1,))] + [np.stack([np.cos(2 * np.pi * k * x), np.sin(2 * np.pi * k * x)], -1) for k in range(1, n + 1)], -1)
    A = B(np.asarray(x, float)); w = np.array([0] + [k ** 2 for k in range(1, n + 1) for _ in (0, 1)]) * ridge * len(x); c = np.linalg.solve(A.T @ A + np.diag(w), A.T @ np.asarray(y, float)); return lambda x: B(np.asarray(x, float)) @ c
def loop(pts):
    """Smooth periodic curve through (x, y), x in 0..1: cubic with Catmull-Rom slopes, limited so that it does not overshoot"""
    x = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts], float); X = np.concatenate([x[-2:] - 1, x, x[:2] + 1]); Y = np.concatenate([y[-2:], y, y[:2]]); h = np.diff(X); d = np.diff(Y) / h; m = np.zeros(len(X)); a, b = d[:-1], d[1:]
    m[1:-1] = (a * h[1:] + b * h[:-1]) / (h[1:] + h[:-1]); m[1:-1] = np.where(a * b <= 0, m[1:-1] * .35, np.sign(m[1:-1]) * np.minimum(np.abs(m[1:-1]), 3 * np.minimum(np.abs(a), np.abs(b))))
    def f(q):
        q = np.asarray(q, float) % 1; i = np.clip(np.searchsorted(X, q, side='right') - 1, 0, len(h) - 1); k = (q - X[i]) / h[i]
        return (1 + 2 * k) * (1 - k) ** 2 * Y[i] + k * (1 - k) ** 2 * h[i] * m[i] + k * k * (3 - 2 * k) * Y[i + 1] + k * k * (k - 1) * h[i] * m[i + 1]
    return f

# ---------- what the photographs say ----------
def _photo():
    P = np.arange(1, 13); G = np.array(D.GROUND, float); C, S, H = [np.array(a, float) for a in (D.CROUP, D.SADDLE, D.CHEST)]; x0 = (C[:, 0] + 164 + H[:, 0] - 194 + S[:, 0] + 58) / 3; q = {}
    rest = dict(H=[(-.2834, -.447), (-.0455, -.4598)], F=[(-.0447, -.4916), (-.0176, -.3956)]); ph = (P - D.DOWN['TH'][0]) / 12 % 1; stride = 12 * .57
    for kind, legs in (('H', ('TH', 'LH')), ('F', ('TF', 'LF'))):
        F, U, K, X, Z = [], [], [], [], []
        for l in legs:
            J = np.array(getattr(D, l), float); a, b = D.DOWN[l]; f = (P - a) / 12 % 1; d = np.diff(J, axis=1); d[..., 1] *= -1; an = [np.degrees((np.arctan2(r[1], r[0]) - np.arctan2(d[:, i, 1], d[:, i, 0]) + np.pi) % (2 * np.pi) - np.pi) for i, r in enumerate(rest[kind])]
            F.append(f); U.append(an[0]); K.append(an[1]); x = (J[:, 3, 0] - x0) / D.PX; z = (G - J[:, 3, 1]) / D.PX; st = f < (b - a) / 12; xt = np.mean(x[st] + stride * f[st]); X.append((x - xt + stride * f) / stride); Z.append(np.where(st, 0, z))
        F, U, K, X, Z = [np.concatenate(v) for v in (F, U, K, X, Z)]; du = np.mean([(D.DOWN[l][1] - D.DOWN[l][0]) / 12 for l in legs]); s = (F - du) / (1 - du); m = s > .02; s, X, Z = s[m], X[m], Z[m]
        e = s * s * (1 - s) ** 2; c = np.linalg.lstsq(np.stack([e, e * s, e * s * s], 1), X - ease(s), rcond=None)[0]; b = s * s * (1 - s); cz = np.linalg.lstsq(np.stack([b, b * s, b * s * s, b * s ** 3], 1), Z, rcond=None)[0]
        q[kind] = dict(duty=du, upper=fourier(F, U, 4), cannon=fourier(F, K, 4), go=lambda s, c=c: ease(s) + s * s * (1 - s) ** 2 * (c[0] + c[1] * s + c[2] * s * s), high=lambda s, c=cz: s * s * (1 - s) * (c[0] + c[1] * s + c[2] * s * s + c[3] * s ** 3))
    up = lambda A: (G - np.array(A, float)[:, 1]) / D.PX; m0 = lambda y: y - y.mean(); po, mu = [np.array(a, float) for a in (D.POLL, D.MUZZLE)]; do = np.array(D.DOCK, float)
    q['croup'] = fourier(ph, m0(up(D.CROUP)), 2, 0); q['fore'] = fourier(ph, m0(up(D.CHEST)), 2, 0); q['poll'] = fourier(ph, m0(up(D.POLL)), 2, 0)
    q['nose'] = fourier(ph, m0(np.degrees(np.arctan2(mu[:, 1] - po[:, 1], mu[:, 0] - po[:, 0]))), 2, 0); q['tuck'] = fourier(ph, m0(np.degrees(np.arctan2(do[:, 1] - C[:, 1], C[:, 0] - do[:, 0]))), 1, 0); return q
PHOTO = _photo()
# hoof and pastern, degrees; x = share of the stance (first list) and of the swing (second list). From the plate's toe line, split over the two bones; while loaded the hoof is flat and the fetlock sinks.
HOOF = {'F': ([(.06, 0), (.66, 0), (.8, 9), (.92, 30)], [(0, 50), (.06, 92), (.12, 128), (.23, 150), (.33, 150), (.44, 126), (.55, 70), (.67, 16), (.78, -4), (.9, -13), (.985, -6)]),
        'H': ([(.06, 0), (.68, 0), (.82, 10), (.93, 32)], [(0, 50), (.07, 100), (.13, 130), (.2, 132), (.31, 108), (.44, 72), (.55, 44), (.66, 16), (.78, -4), (.9, -13), (.985, -6)])}
PAST = {'F': ([(.02, -20), (.15, -36), (.4, -48), (.6, -45), (.8, -14)], [(0, 36), (.06, 78), (.12, 112), (.23, 132), (.33, 132), (.44, 110), (.55, 56), (.67, 5), (.78, -15), (.9, -25)]),
        'H': ([(.02, -20), (.15, -36), (.4, -48), (.6, -45), (.8, -14)], [(0, 36), (.07, 86), (.13, 114), (.2, 116), (.31, 94), (.44, 58), (.55, 34), (.66, 8), (.78, -14), (.9, -25)])}
def warp(f, a, b):
    """Leg clock with share a on the ground -> clock with share b on the ground"""
    f = np.asarray(f) % 1; return np.where(f < a, f / a * b, b + (f - a) / (1 - a) * (1 - b))

# ---------- the leg solver ----------
def solve(p, kind, side, tip, hoof, ref, yaw, w, iters=22):
    """Turns all bones of one leg: hoof tip at `tip` (F,3, world) with pitch `hoof` (F,), the other joints as near as possible to the wanted pitches ref (F, n). Knee, hock and stifle never bend the wrong way. Returns the distance that is missing."""
    sk = p.sk; g = 1 if side == '.L' else -1; segs = SEG[kind]; k = SCALE[sk.name]; heads = [sk.rest[bn(s[0], side)] for s in segs] + [np.array(TIP[kind]) * k * [1, g, 1]]; O = np.diff(np.array(heads), axis=0); n = len(segs) - 1; F = p.F
    Rz = rot('z', yaw); Rt = np.swapaxes(Rz, -1, -2); hv = (rot('y', hoof) @ O[-1]); T = (Rt @ (tip - p.P[bn(segs[0][0], side)])[..., None])[..., 0] - hv                # from the first joint to the coronet, seen along the horse
    y0 = O[:n, 1].sum(); z = -np.sqrt(np.maximum(1e-6, T[:, 1] ** 2 + T[:, 2] ** 2 - y0 * y0)); r = np.arctan2(T[:, 2], T[:, 1]) - np.arctan2(z, y0); r = (r + np.pi) % (2 * np.pi) - np.pi
    q = np.array(ref, float); ref = np.array(ref, float); w = np.asarray(w, float); lim = [(1, 0, -.30, 1), (2, 1, .42, -1)] if kind == 'H' else [(3, 2, -.02, 1), (2, 1, .35, -1)]                 # (joint, its parent, limit of the difference, +1: must stay above, -1: below)
    for it in range(iters):
        s, c = np.sin(q), np.cos(q); X = (O[:n, 0] * c + O[:n, 2] * s).sum(1); Z = (-O[:n, 0] * s + O[:n, 2] * c).sum(1); JX = -O[:n, 0] * s + O[:n, 2] * c; JZ = -O[:n, 0] * c - O[:n, 2] * s; W = 200.
        A = np.zeros((F, n, n)); b = np.zeros((F, n)); A[:, range(n), range(n)] = w * w; b += w * w * (ref - q)
        for J, e in ((JX, T[:, 0] - X), (JZ, z - Z)): A += W * W * J[:, :, None] * J[:, None, :]; b += W * W * J * e[:, None]
        for i, j, L, sg in lim: v = (q[:, i] - q[:, j] - L) * sg; act = 36. * (v < 0); A[:, i, i] += act; A[:, j, j] += act; A[:, i, j] -= act; A[:, j, i] -= act; b[:, i] -= act * v * sg; b[:, j] += act * v * sg
        q = q + np.clip(np.linalg.solve(A, b[..., None])[..., 0], -.5, .5)
    s, c = np.sin(q), np.cos(q); X = (O[:n, 0] * c + O[:n, 2] * s).sum(1); Z = (-O[:n, 0] * s + O[:n, 2] * c).sum(1); Rx = Rz @ rot('x', r)
    for i, sg in enumerate(segs):
        R = Rz @ rot('y', hoof) if i == n else Rx @ rot('y', q[:, i])
        for b_ in sg: b_ = bn(b_, side); pa = sk.parent[b_]; p.L[b_] = np.swapaxes(p.R[pa], -1, -2) @ R; p.R[b_] = R; p.P[b_] = p.P[pa] + (p.R[pa] @ sk.off(b_))
    p.angles = getattr(p, 'angles', {}); p.angles[kind + side] = q; return np.hypot(X - T[:, 0], Z - z)

# ---------- a gait ----------
class Gait: 
    def __init__(s, **k): s.__dict__.update(k)
    def but(s, **k): return Gait(**{**s.__dict__, **k})
def mirror(l, lead): return {'TH': '.L' if lead == '.R' else '.R', 'LH': lead, 'TF': '.L' if lead == '.R' else '.R', 'LF': lead}[l]
def gallop_gait(stride=4.4, duty_h=.31, duty_f=.28, rise=.62, roll=1., lift=.82, down=.07, lead='.R', neck=.20, knee=1., fore=.75):
    """mid: moment in the stride at which each leg stands under its joint, from the plate"""
    m = {l: ((sum(D.DOWN[l]) / 2 - D.DOWN['TH'][0]) / 12) % 1 for l in LEGS}
    return Gait(name='gallop', stride=stride, duty=dict(TH=duty_h, LH=duty_h, TF=duty_f, LF=duty_f), mid=m, reach=dict(TH=-.93, LH=-.87, TF=.61, LF=.62), wide=dict(H=.15, F=.12), rise=rise, fore=fore, roll=roll, lift=lift, down=down, lead=lead, neck=neck, knee=knee)
GALLOP = {'whiteHorse': gallop_gait(rise=.44, duty_h=.29, duty_f=.265), 'darkHorse': gallop_gait(stride=4.7, duty_h=.29, duty_f=.265, rise=.42, fore=.85, roll=1.7, lift=.88, down=.085, neck=.12, knee=1.28, lead='.L')}

def body(p, G, ph, pos, yaw, extra=None):
    """Trunk, neck, head, tail. extra: dict of small additions (rows): dz, dx, pitch, roll, yaw, neck, nose, ears, tail (radians, metres)"""
    sk = p.sk; k = SCALE[sk.name]; F = p.F; x = lambda n: np.asarray((extra or {}).get(n, 0.)) * np.ones(F); wave = lambda a: np.cos(2 * np.pi * (ph - a)); mid = G.mid
    zc = PHOTO['croup'](ph) * G.rise - G.down + x('dz'); zf = PHOTO['fore'](ph) * G.fore - G.down * 1.5 + x('dz')
    names = ['spine.%03d' % i for i in range(1, 7)]; off = [sk.off(b) for b in names[1:]] + [sk.off('neck.001')]; th = -rad(PHOTO['tuck'](ph)) * .62 + x('pitch') - .045; sh = np.array([0, .30, .56, .77, .92, 1.0]); tf = th * 0
    for _ in range(8):                                                                      # pitch of the rib cage, so that the shoulders are as high as in the photographs
        a = [th + (tf - th) * s for s in sh]; h = sum(-o[0] * np.sin(v) + o[2] * np.cos(v) - o[2] for o, v in zip(off, a)); tf = tf + (h - (zf - zc)) / 1.2
    roll = rad(1.6) * G.roll * wave(mid['TH'] + .06) * (1 if mirror('TH', G.lead) == '.R' else -1); lead = 1 if G.lead == '.L' else -1; turn = lead * rad(1.5) + rad(1.4) * G.roll * wave(mid['LH']) * lead
    Rz = rot('z', yaw + x('yaw')); at = pos + (rot('z', yaw) @ np.stack([sk.rest['spine.001'][0] + .018 * wave(mid['LF'] + .1) + x('dx'), .012 * G.roll * wave(mid['TH']) * lead, sk.rest['spine.001'][2] + zc], -1)[..., None])[..., 0]
    for i, (b, v) in enumerate(zip(names, a)):
        R = Rz @ rot('z', turn * (1 - .35 * i)) @ rot('x', roll * (1 - .3 * i) + x('roll')) @ rot('y', v)
        if i == 0: p.at = at; p.L[b] = R; p.R[b] = R
        else: p.L[b] = np.swapaxes(p.R[names[i - 1]], -1, -2) @ R; p.R[b] = R
    p.fk(); base = p.P['neck.001'][:, 2]; nb = ['neck.%03d' % i for i in range(1, 5)]; no = [sk.off(b) for b in nb[1:]] + [sk.off('head')]; N = tf * 0 + G.neck; want = sk.rest['head'][2] - .045 - G.neck * .45 + PHOTO['poll'](ph) * .9 - G.down * .7 + x('dz')
    ns = np.array([.35, .7, 1., 1.1])
    for _ in range(6): v = [tf * (1 - s) + N * s for s in np.minimum(ns, 1)]; v[3] = v[3] + N * .1; h = sum(-o[0] * np.sin(q) + o[2] * np.cos(q) for o, q in zip(no, v)); N = N + .7 * (base + h - pos[:, 2] - want) / .5
    N = np.clip(N, G.neck - .35, G.neck + .35) + x('neck'); v = [tf * (1 - s) + N * s for s in np.minimum(ns, 1)]; pa = names[-1]
    for b, q in zip(nb + ['head'], v + [rad(PHOTO['nose'](ph)) * .9 + G.neck * .3 + x('nose') + .14]): R = Rz @ rot('z', x('look') * (nb + ['head']).index(b) / 4) @ rot('y', q); p.L[b] = np.swapaxes(p.R[pa], -1, -2) @ R; p.R[b] = R; pa = b
    p.L['jaw'] = rot('y', .05 + .04 * wave(.3)); 
    for s, g in (('.L', 1), ('.R', -1)): p.L['ear' + s] = rot('y', -1.25 + .07 * wave(.2) + x('ears')) @ rot('x', -g * .15)
    t = [.16, .34, .24, .10, -.12]
    for i, b in enumerate(['tail.%03d' % j for j in range(1, 6)]): p.L[b] = rot('y', t[i] * (1 + x('tail')) + (.05 + .035 * i) * np.sin(2 * np.pi * (ph - .1 - .11 * i))) @ rot('z', (.03 + .03 * i) * np.sin(2 * np.pi * (ph * 1. - .2 * i) + 1) + .05 * noise(ph, 7 + i, .5))
    return p.fk()

def place(sk, M, phase, G, ground=None, extra=None, path=None):
    """Gallop along the path M (rows,4,4; the horse's origin on the ground) with the stride counter `phase` (rows, rising). ground(x, y) -> height. Returns (Pose, info): info['hooves'] = {leg: dict(f, down, tip, strikes)}"""
    phase = np.asarray(phase, float); F = len(phase); sk_k = SCALE[sk.name]; pos, yaw = M[:, :3, 3], yawof(M); gz = (lambda q: ground(q[..., 0], q[..., 1])) if ground else (lambda q: np.zeros(q.shape[:-1])); p = Pose(sk, F)
    pg = pos.copy(); pg[:, 2] = pos[:, 2] * 0 + gz(pos); body(p, G, phase, pg, yaw, extra); info = {}; kx = sk_k[0]
    d0 = (pos[min(1, F - 1)] - pos[0]) / max(1e-6, phase[min(1, F - 1)] - phase[0]); d1 = (pos[-1] - pos[max(-2, -F)]) / max(1e-6, phase[-1] - phase[max(-2, -F)])
    def along(q):
        P = np.stack([np.interp(q, phase, pos[:, i]) for i in range(3)], -1); P = P + np.where(q < phase[0], q - phase[0], 0)[..., None] * d0 + np.where(q > phase[-1], q - phase[-1], 0)[..., None] * d1; return P, np.interp(q, phase, yaw)
    path = path or along
    for l in LEGS:
        kind = l[1]; side = mirror(l, G.lead); g = 1 if side == '.L' else -1; du = G.duty[l]; ph = PHOTO[kind]; u = phase - (G.mid[l] - du / 2); n = np.floor(u); f = u - n; down = f < du; s = np.clip((f - du) / (1 - du), 0, 1)
        def spot(n): c, y = path(n + G.mid[l]); q = c + (rot('z', y) @ np.array([G.reach[l] * kx, g * G.wide[kind] * sk_k[1], 0])); q[..., 2] = gz(q); return q
        a, b = spot(n), spot(n + 1); h = ph['go'](s)[:, None]; tip = a + (b - a) * h; high = np.maximum(0, ph['high'](s)) * G.lift * (G.knee if kind == 'F' else 1) * sk_k[2]; tip[:, 2] += np.where(down, 0, high)
        clock = lambda q: warp(q, .5, du)                                                       # curves below are stored with half the clock on the ground
        def curve(A): st, sw = A[kind]; return rad(loop([(x * .5, y) for x, y in st] + [(.5 + x * .5, y) for x, y in sw])(np.where(down, f / du * .5, .5 + s * .5)))
        hoof = curve(HOOF); hoof = np.where(down & (f < .06 * du), hoof, np.where(down, np.maximum(hoof, 0), hoof)); past = curve(PAST); fp = np.where(down, f / du * ph['duty'], ph['duty'] + s * (1 - ph['duty'])); soft = .9
        up = rad(ph['upper'](fp)); ca = rad(ph['cannon'](fp)); lean = np.arctan2(-(tip[:, 0] - p.P[bn(SEG[kind][0][0], side)][:, 0]) * np.cos(yaw) - (tip[:, 1] - p.P[bn(SEG[kind][0][0], side)][:, 1]) * np.sin(yaw), 1.6) + (.14 if kind == 'F' else -.14)
        body_pitch = np.arcsin(np.clip(-p.R['spine.006' if kind == 'F' else 'spine.001'][:, 2, 0], -1, 1))
        if kind == 'H': ref = np.stack([.62 * lean + .3 * body_pitch - .10 * np.sin(np.pi * s) , up * soft, ca * soft, past], 1); w = [1.2, 1., 1., 1.6]
        else: ref = np.stack([.30 * lean + body_pitch, .55 * lean + .3 * body_pitch - .22 * np.sin(np.pi * s) ** 2, up * soft, np.where(down, up * soft + rad(2), ca * soft), past], 1); w = [2.6, 1.4, 1., 1., 1.6]
        miss = solve(p, kind, side, tip, hoof, ref, yaw, w); st = [dict(n=float(m), phase=float(m + G.mid[l] - du / 2), pos=spot(np.array(float(m)))) for m in np.arange(np.floor(u[0]), np.floor(u[-1]) + 1)]
        info[l] = dict(f=f, down=down, tip=tip, miss=miss, side=side, kind=kind, strikes=st)
    for s in '.L', '.R': sh = np.arcsin(np.clip(-(np.swapaxes(p.R['spine.006'], -1, -2) @ p.R['shoulder' + s])[:, 2, 0], -1, 1)); p.L['breast' + s] = rot('y', .35 * sh)
    p.fk(); return p, info
def stride_length(sk, speed): G = GALLOP[sk.name]; return G.stride * (np.maximum(speed, 3.) / 8.5) ** .62
def gallop(sk, phase, speed=8.5):
    """The horse in its travelling frame: origin on the ground under the saddle, X forward"""
    G = GALLOP[sk.name].but(stride=stride_length(sk, speed)); phase = np.atleast_1d(np.asarray(phase, float)); one = lambda q: np.asarray(q, float)[..., None] * np.array([G.stride, 0, 0]); M = np.broadcast_to(np.eye(4), (len(phase), 4, 4)).copy(); M[:, :3, 3] = one(phase)
    p, info = place(sk, M, phase, G, path=lambda q: (one(q), np.zeros(np.shape(q)))); p.at = p.at - M[:, :3, 3]; return p.fk()
