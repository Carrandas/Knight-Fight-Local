"""The gallop from the mechanics (version B). Ground forces of the four legs in the transverse order (trailing hind, leading hind, trailing fore, leading fore, suspension)
-> rise, pitch and surge of the trunk by integration -> hooves nailed to the ground in the world -> legs by inverse kinematics while they carry, by joint angles while they swing.
  p, ev = run(sk, t, x, phase0=.0, y=.., lead='.R')      world-locked along +X for any smooth speed; x (rows): where the horse is, metres along its way
  p = gallop(sk, phase, speed)                           on the spot: horse's ground point at the origin; phase in strides (rows)
  place(p, M)                                            puts a local pose on the ground matrices M
General part, also for rearing and landing: legs(p, t, stances) completes a Pose whose trunk is set, for any list of stances {leg: [(t_on, t_off, x, y), ...]}.
Angles of leg segments ('psi'): 0 = hanging straight down, positive = swung back, radians, in the frame of the pelvis or the thorax."""
import functools
from common import *
from skel import *
D = np.radians
LEGS = {'h.L': ('spine.001', 'thigh.L', 'lower_leg.L', 'hind_foot.L', 'r_toe.L', 'r_hoof.L'), 'f.L': ('spine.006', 'upper_arm.L', 'forearm.L', 'forefoot.L', 'f_toe.L', 'f_hoof.L')}
for _k in ('h', 'f'): LEGS[_k + '.R'] = (LEGS[_k + '.L'][0],) + tuple(b[:-2] + '.R' for b in LEGS[_k + '.L'][1:])
HALF = {'thigh': 'thigh.%s.001', 'lower_leg': 'lower_leg.%s.001', 'hind_foot': 'hind_foot.%s.001', 'upper_arm': 'upper_arm.%s.001', 'forearm': 'forearm.%s.001', 'forefoot': 'forefoot.%s.001'}
TOE = {'h': np.array([-.922, 0, 0.]), 'f': np.array([.703, 0, 0.])}; HEEL = {'h': np.array([-1.10, 0, 0.]), 'f': np.array([.542, 0, 0.])}
def scale(sk): return sk.rest['head'] / WHITEHORSE.rest['head'] if 0 else np.array([1.05, 1.22 / 1.05, 1.06]) if sk.name == 'darkHorse' else np.ones(3)
def heavy(sk): return sk.name == 'darkHorse'
def e(psi): return np.stack([-np.sin(psi), -np.cos(psi)], -1)                 # direction of a segment in the (x, z) plane
def seg(sk, a, b): v = sk.rest[b] - sk.rest[a]; return np.hypot(v[0], v[2]), np.arctan2(-v[0], -v[2]), v[1]
Ry = lambda a: rot('y', a)
Rx = lambda a: rot('x', a)
T_ = lambda R: np.swapaxes(R, -1, -2)
def mul(R, v): return (R @ np.asarray(v, float)[..., None])[..., 0]

# ---------- how the gallop is timed ----------
def style(sk, v):
    """stride (m), duty hind/fore, landing moments of trailing hind, leading hind, trailing fore, leading fore. v: number"""
    w = heavy(sk); f = (8.5 / max(v, 3.)) ** .5
    if w: return dict(stride=1.45 + .355 * v, dh=.285 * f, df=.305 * f, on=(0., .16, .35, .535))
    return dict(stride=1.40 + .355 * v, dh=.255 * f, df=.275 * f, on=(0., .175, .335, .52))
XMID = {'h': -.70, 'f': .47}                                                    # middle of the print, relative to the body, of hind and fore hooves (coffin joint)
TRACK = {'h': .115, 'f': .10}                                                   # how far the prints lie from the middle line
@functools.lru_cache(None)
def dynamics(name, v10):
    """Trunk movement over one stride (256 moments) from the forces: rise z (m), pitch (rad, nose down +), surge x (m), load"""
    sk = ACTORS[name]; v = v10 / 10; q = style(sk, v); N = 256; f = np.arange(N) / N; T = q['stride'] / v; h = 1.32 * scale(sk)[2]; F = []; X = []; P = []
    for on, d, k, piv in ((q['on'][0], q['dh'], 'h', -.62), (q['on'][1], q['dh'], 'h', -.62), (q['on'][2], q['df'], 'f', .50), (q['on'][3], q['df'], 'f', .50)):
        u = ((f - on) % 1) / d; s = np.where(u < 1, np.sin(np.pi * np.clip(u, 0, 1) ** .88) ** 1.15, 0); xh = (XMID[k] + (.5 - np.clip(u, 0, 1)) * d * q['stride']); F.append(s); X.append(xh); P.append(piv + .05)
    F, X, P = np.array(F), np.array(X), np.array(P); hind = F[0] * 1.0 + F[1] * .9; fore = F[2] * 1.05 + F[3] * .95; W = np.array([1.0, .9, 1.05, .95])[:, None] * F
    fx = W * (P[:, None] - X) / h * .55; r = 0.62 ** 2                          # force lines aim above hip and shoulder; radius of gyration with rider
    def tq(i): return (-h * fx[i] - X[i] * W[i])
    A = np.array([[hind.sum(), fore.sum()], [(tq(0) + tq(1)).sum(), (tq(2) + tq(3)).sum()]]); a = np.linalg.solve(A, [9.81 * N, 0]); az = a[0] * hind + a[1] * fore - 9.81; ax = a[0] * (fx[0] + fx[1]) + a[1] * (fx[2] + fx[3]); ax -= ax.mean(); at = (a[0] * (tq(0) + tq(1)) + a[1] * (tq(2) + tq(3))) / r
    k = np.fft.fftfreq(N, 1 / N); w = 2 * np.pi * k / T; w[0] = 1; S = np.exp(-(k / 9.) ** 2)
    def twice(y): Y = np.fft.fft(y) * S / -(w * w); Y[0] = 0; return np.fft.ifft(Y).real
    return twice(az), twice(at), twice(ax), (a[0] * hind + a[1] * fore) / 9.81
def trunk_wave(sk, ph, v):
    """z, pitch, surge at the moments ph (strides) for speeds v (rows)"""
    out = np.zeros((3, len(ph))); v = np.clip(v, 4.5, 11.); g = np.array([45, 60, 75, 90, 110]) / 10; i = np.clip(np.searchsorted(g, v, side='right') - 1, 0, len(g) - 2); k = (v - g[i]) / (g[i + 1] - g[i])
    for j in np.unique(i):
        for m, w in ((j, 1 - k), (j + 1, k)):
            W = dynamics(sk.name, int(round(g[m] * 10))); s = i == j; x = np.arange(257) / 256
            for c in range(3): out[c][s] += w[s] * np.interp(ph[s] % 1, x, np.append(W[c], W[c][0]))
    return out
def wave(ph, at, k=1): return np.cos(2 * np.pi * k * (np.asarray(ph) - at))       # 1 at phase `at`
def trunk(sk, ph, v, x, y=0., lead='.R', amp=1.):
    """Pose with trunk, neck, head, tail set; x: metres along the way"""
    F = len(ph); v = np.broadcast_to(v, (F,)).astype(float); amp = np.broadcast_to(amp, (F,)).astype(float); w = heavy(sk); g = 1 if lead == '.L' else -1; z, th, sx = trunk_wave(sk, ph, v); p = Pose(sk, F); L = {}
    th = th * amp * .8 + D(-1.0 if not w else -.5); z = z * amp * 1.05
    B = D(8.5 if not w else 7.) * amp * (wave(ph, .93) + .22 * wave(ph, .90, 2)) + D(3.5) * amp                                     # the back: + = gathered, croup tucked under; stretched at push-off
    roll = D(1.6 if not w else 3.6) * amp * wave(ph, .16) * g; yaw = D(2.2) * amp * wave(ph, .42) * -g; sway = (.012 if not w else .03) * amp * wave(ph, .20) * g
    TH = Ry(th) @ Rx(roll); base = rot('z', yaw * .5) @ TH
    rel = {'spine.001': -B, 'spine.002': -B * .72, 'spine.003': -B * .40, 'spine.004': -B * .13, 'spine.005': 0 * B, 'spine.006': B * .10}; W = {}
    for b, a in rel.items(): k = -a / np.where(np.abs(B) < 1e-6, 1e-6, B) if 0 else {'spine.001': 1, 'spine.002': .7, 'spine.003': .4, 'spine.004': .15, 'spine.005': 0, 'spine.006': -.3}[b]; W[b] = rot('z', yaw * k) @ base @ Ry(a) @ Rx(-roll * .5 * k)
    for b in rel: pa = sk.parent[b]; p.L[b] = W[b] if pa is None else T_(W[pa]) @ W[b]
    p.at = np.zeros((F, 3)); p.fk(); ref = p.P['spine.005']; drop = (.095 if not w else .115) * amp; goal = np.stack([x + sx * amp + sk.rest['spine.005'][0], y + sway, sk.rest['spine.005'][2] + z - drop], -1); p.at = goal - ref
    lag = lambda d: trunk_wave(sk, ph - d, v)[1] * amp; n1, n2, h = lag(.06), lag(.11), lag(.15); down = D(9 if not w else 7) * np.minimum(1, .35 + .65 * amp)
    p.L['neck.001'] = Ry(down * .55 + n1 * -.12 - B * .05); p.L['neck.002'] = Ry(down * .25 + n1 * -.08); p.L['neck.003'] = Ry(down * .10 + n2 * .04); p.L['neck.004'] = Ry(down * .10 + n2 * .06 + D(1.) * amp * wave(ph, .62, 2))
    nod = D(1.5 if not w else 2.2) * amp; p.L['neck.002'] = p.L['neck.002'] @ rot('z', -nod * wave(ph, .5) * g) @ Rx(nod * .8 * wave(ph, .35) * g)
    p.L['head'] = Ry(D(10 if not w else 14) * amp - th * .5 - (n1 * -.20 + n2 * .10) * .9 + h * .35 + D(3))                                    # the head keeps itself level and lags a little
    p.L['jaw'] = Ry(D(1.5) + D(1.2) * amp * wave(ph, .55)); tail = D(9) * amp
    p.L['tail.001'] = Ry(D(26) * amp - B * .6 + tail * .3 * wave(ph, .25)) ; p.L['tail.002'] = Ry(-D(4) * amp + tail * .5 * wave(ph, .38)); p.L['tail.003'] = Ry(tail * .8 * wave(ph, .50)); p.L['tail.004'] = Ry(tail * wave(ph, .62)); p.L['tail.005'] = Ry(tail * wave(ph, .74))
    for s, q in (('.L', 1), ('.R', -1)): p.L['ear' + s + '.001'] = Ry(-D(30) * amp + D(7) * amp * wave(ph, .16)) @ rot('x', D(5) * q * wave(ph, .6))      # only the ear's upper half: eyes and nose hang on ear.L
    return p.fk()

# ---------- legs ----------
def key_angles_hind(sk, s, ph, r, p3):
    """keys given as direction and length share of hip-to-hock -> angles of thigh and lower leg"""
    l1, a1, _ = seg(sk, 'thigh.L', 'lower_leg.L'); l2, a2, _ = seg(sk, 'lower_leg.L', 'hind_foot.L'); d = np.array(r) * (l1 + l2); q1 = np.arccos(np.clip((l1 ** 2 + d ** 2 - l2 ** 2) / (2 * l1 * d), -1, 1)); q2 = np.arccos(np.clip((l2 ** 2 + d ** 2 - l1 ** 2) / (2 * l2 * d), -1, 1)); ph = D(np.array(ph, float)); return np.array(s, float), np.stack([ph - q1, ph + q2, D(np.array(p3, float))], -1)
def swing_keys(sk):
    w = heavy(sk)
    H = key_angles_hind(sk, [.13, .30, .45, .58, .70, .82, .93], [28, 27, 20, 8, -7, -18, -21], [.84, .765, .74, .765, .825, .895, .925] if not w else [.84, .745, .71, .73, .80, .885, .925], [34, 25, 3, -13, -23, -31, -32])
    F = np.array([.10, .22, .35, .48, .60, .72, .82, .92]); c = [62, 96, 100, 90, 76, 58, 34, 8] if not w else [66, 110, 114, 102, 86, 64, 36, 8]; f = [22, -4, -31, -56, -67, -66, -56, -41] if not w else [22, -6, -36, -64, -75, -72, -59, -42]; h = [24, 17, 2, -14, -22, -24, -20, -12]
    return H, (F, D(np.stack([h, f, np.array(f) + c], -1).astype(float)))
FL = {'h': ([.12, .30, .50, .70, .90], [42, 42, 32, 25, 24], [20, 18, 12, 6, 0]), 'f': ([.12, .30, .50, .70, .90], [44, 56, 50, 38, 30], [22, 26, 20, 9, 2])}      # fetlock and hoof folding in the swing
def hermite(s, S, V, m0, m1):
    """Smooth curve through (S, V) with given slopes at both ends"""
    h = np.diff(S)[:, None]; d = np.diff(V, axis=0) / h; m = np.zeros_like(V); m[1:-1] = (d[:-1] * h[1:] + d[1:] * h[:-1]) / (h[1:] + h[:-1]); m[0], m[-1] = m0, m1; i = np.clip(np.searchsorted(S, s, side='right') - 1, 0, len(S) - 2); hh = h[i]; k = ((s - S[i]) / hh[:, 0])[:, None]
    return (1 + 2 * k) * (1 - k) ** 2 * V[i] + k * (1 - k) ** 2 * hh * m[i] + k * k * (3 - 2 * k) * V[i + 1] + k * k * (k - 1) * hh * m[i + 1]
def stance_shape(kind, u, load, off=.26):
    """hoof pitch and pastern turn (world, rad) at share u of the stance. off: the last share, in which the hoof rolls over its toe; small for a long stand"""
    b = D(56 if kind == 'h' else 50) * clamp((u - 1 + off) / off) ** 1.7; w = clamp(u) ** .9 if off > .25 else clamp(.5 + .5 * (u - 1 + off * 1.8) / (off * 1.8), .5, 1); s = load * np.sin(np.pi * w) ** .9 * D(24 if kind == 'h' else 28); return b, -s + b * .82
def sigma(u): return D(-14 + 24 * u)                                           # shoulder blade while the leg carries
FLAT = lambda x, y: np.zeros(np.broadcast(x, y).shape)                          # height of the ground at (x, y) along the way; hand in another as gz
class At:
    """Reads the trunk between the fine rows"""
    def __init__(s, p, t, gz=None): s.p, s.t = p, t; s.gz = (lambda x, y: np.quantile([gz(x + a, y + b) for a in (-.07, 0, .07) for b in (-.05, 0, .05)], .7, axis=0)) if gz else FLAT      # a hoof rests on the higher lumps under it and presses them flat
    def __call__(s, bone, q): i = np.clip(np.searchsorted(s.t, q, side='right') - 1, 0, len(s.t) - 2); k = np.clip((q - s.t[i]) / (s.t[i + 1] - s.t[i]), -3, 4); R = s.p.R[bone]; M = R[i] + (R[i + 1] - R[i]) * k[:, None, None]; u, _, v = np.linalg.svd(M); return u @ v, s.p.P[bone][i] + (s.p.P[bone][i + 1] - s.p.P[bone][i]) * k[:, None]
def stance_angles(sk, at, leg, q, st):
    """All joint angles of a leg at the moments q while its hoof stands. st: (t_on, t_off, x, y, load). Returns (rows, 8): seg1, seg2, seg3, sideways, fetlock, hoof, blade, miss"""
    kind = leg[0]; par, a, b, c, d, f = LEGS[leg]; R, P = at(par, q); u = (q - st[0]) / (st[1] - st[0]); be, pa = stance_shape(kind, u, st[4], *st[5:6]); k = scale(sk); toe = np.array([st[2] + (TOE[kind][0] * k[0] - sk.rest[f][0]), st[3], float(at.gz(st[2], st[3]))]); toe0 = np.array([TOE[kind][0] * k[0], sk.rest[f][1], 0])
    cof = toe + mul(Ry(be), sk.rest[f] - toe0); fet = cof - mul(Ry(pa), sk.rest[f] - sk.rest[d]); sg = sigma(u) if kind == 'f' else 0 * u
    if kind == 'h': J = P + mul(R, sk.rest[a] - sk.rest[par])
    else: sh = 'shoulder' + leg[-2:]; J = P + mul(R, sk.rest[sh] - sk.rest[par]) + mul(R @ Ry(sg), sk.rest[a] - sk.rest[sh])
    v = mul(T_(R), fet - J); y0 = sk.rest[d][1] - sk.rest[a][1]; Z = -np.sqrt(np.maximum(1e-4, v[:, 1] ** 2 + v[:, 2] ** 2 - y0 ** 2)); al = np.arctan2(v[:, 2], v[:, 1]) - np.arctan2(Z, y0); al = (al + np.pi) % (2 * np.pi) - np.pi; X = v[:, 0]; dist = np.hypot(X, Z); dr = np.arctan2(-X, -Z)
    l1, a1, _ = seg(sk, a, b); l2, a2, _ = seg(sk, b, c); l3, a3, _ = seg(sk, c, d)
    if kind == 'h':                                                              # stifle and hock fold together
        k0, h0 = a2 - a1, a2 - a3; lo, hi = np.full(len(q), D(5.)), np.full(len(q), D(120.)); ho = lambda kn: h0 + .92 * (kn - k0) + D(3) - D(8) * ease((u - 1 + (st[5] * 2 if len(st) > 5 else .55)) / (st[5] * 2 if len(st) > 5 else .55))
        vec = lambda kn: l1 * e(0 * kn) + l2 * e(kn) + l3 * e(kn - np.maximum(D(4), ho(kn)))
        for _ in range(28): m = (lo + hi) / 2; far = np.linalg.norm(vec(m), axis=-1) > dist; lo = np.where(far, m, lo); hi = np.where(far, hi, m)
        kn = (lo + hi) / 2; w = vec(kn); miss = dist - np.linalg.norm(w, axis=-1); p1 = dr - np.arctan2(-w[:, 0], -w[:, 1]); p2 = p1 + kn; p3 = p2 - np.maximum(D(4), ho(kn))
    else:
        c_ = a3 - a2 - D(1.5) * np.sin(np.pi * clamp(u)) + D(16) * clamp((u - .8) / .2) ** 1.6; L = np.sqrt(l2 ** 2 + l3 ** 2 + 2 * l2 * l3 * np.cos(c_)); g = np.arctan2(l3 * np.sin(c_), l2 + l3 * np.cos(c_)); m = np.clip(dist, abs(L - l1) + .01, (L + l1) * .9995); miss = dist - m
        p1 = dr + np.arccos(np.clip((l1 ** 2 + m ** 2 - L ** 2) / (2 * l1 * m), -1, 1)); pl = dr - np.arccos(np.clip((L ** 2 + m ** 2 - l1 ** 2) / (2 * L * m), -1, 1)); p2 = pl - g; p3 = p2 + c_
    pp = np.arctan2(-R[:, 2, 0], R[:, 0, 0]); return np.stack([p1, p2, p3, al, (pa - pp) - (p3 - a3), be - pa, sg, miss], -1)
def pose_leg(sk, p, leg, A, hold):
    """Joint angles -> Pose. hold (rows): 1 where the hoof must lie flat across"""
    kind = leg[0]; par, a, b, c, d, f = LEGS[leg]; s = leg[-1]; R0 = p.R[par]; X = R0 @ Rx(A[:, 3]); W = {}
    if kind == 'f': W['shoulder.' + s] = R0 @ Ry(A[:, 6]); W['breast.' + s] = R0 @ Ry(A[:, 6] * .35 + (A[:, 0]) * .10)
    for i, (m, n) in enumerate(((a, b), (b, c), (c, d))): W[m] = W[HALF[m[:-2]] % s] = X @ Ry(A[:, i] - seg(sk, m, n)[1])
    t3 = A[:, 2] - seg(sk, c, d)[1]; W[d] = X @ Ry(t3 + A[:, 4]); W[f] = X @ Ry(t3 + A[:, 4] + A[:, 5])
    for m in (d, f):                                                             # flat across the ground: no roll or yaw left while it carries
        q = W[m]; pit = np.arctan2(-q[:, 2, 0], np.hypot(q[:, 0, 0], q[:, 1, 0])); pit = np.where(q[:, 0, 0] < 0, np.pi - pit, pit); W[m] = slerp(q, Ry(pit), hold)
    for m in W: pa = sk.parent[m]; p.L[m] = T_(W[pa] if pa in W else p.R[pa]) @ W[m]
def legs(p, t, stances, **more):
    """See legs_once. Where a planted hoof would be out of reach the trunk sinks a little, softly, until every hoof stands"""
    for i in range(3):
        U, miss = legs_once(p, t, stances, **more); m = np.max([np.where(np.isnan(U[l]), 0, np.maximum(0, miss[l])) for l in U], 0)
        if m.max() < 5e-4 or i == 2: return U, miss
        n = max(1, int(round(.05 / (t[1] - t[0])))); m = np.max([np.roll(m, j) for j in range(-n, n + 1)], 0); k = np.hanning(2 * n + 3); m = np.convolve(np.pad(m, n + 1, mode='edge'), k / k.sum(), 'valid'); p.at = p.at - np.stack([0 * m, 0 * m, m * 1.35], -1); p.fk()
def legs_once(p, t, stances, extra=None, land=.55, keys=None, free=None, gz=None):
    """Completes the Pose p (trunk set, fine rows at times t) with all four legs. stances: {leg: [(t_on, t_off, x, y, load), ...]} in order of time, x/y: print of the coffin joint.
    free: {leg: (times, angles)} movement of a leg before its first landing (rearing): angles (n, 7) = seg1, seg2, seg3, sideways, fetlock, hoof, blade.
    extra: {leg: function(t, angles) -> angles} to bend the result. Returns (rows, legs) share of the stance (nan while swinging) and the misses"""
    sk = p.sk; at = At(p, t, gz); H, F_ = keys or swing_keys(sk); U = {}; miss = {}
    for leg, st in stances.items():
        kind = leg[0]; st = [tuple(q) + (1.,) * (5 - len(q)) for q in st]; A = np.zeros((len(t), 8)); ho = np.zeros(len(t)); us = np.full(len(t), np.nan); ks, kv = H if kind == 'h' else F_; fs, f1, f2 = FL[kind]; tf = np.unique(np.concatenate([ks, fs]))
        for s in st:
            i = (t >= s[0] - 1e-9) & (t <= s[1] + 1e-9)
            if i.any(): A[i] = stance_angles(sk, at, leg, t[i], s); ho[i] = 1; us[i] = (t[i] - s[0]) / (s[1] - s[0])
        for a, b in zip([None] + st, st + [None]):
            i = (t > (a[1] if a else -1e9)) & (t < (b[0] if b else 1e9)) & np.isnan(us)
            if not i.any(): continue
            eps = 2e-3; t0 = a[1] if a else b[0] - .36; t1 = b[0] if b else a[1] + .36; s = (t[i] - t0) / (t1 - t0); T = t1 - t0
            A0 = stance_angles(sk, at, leg, np.array([a[1] - eps, a[1]]), a) if a else None; A1 = stance_angles(sk, at, leg, np.array([b[0], b[0] + eps]), b) if b else None; mid = np.zeros((len(ks), 8)); mid[:, :3] = kv
            if A0 is None: A0 = np.repeat(np.concatenate([kv[0], A1[0, 3:]])[None], 2, 0)
            if A1 is None: A1 = np.repeat(np.concatenate([kv[-1], A0[1, 3:]])[None], 2, 0)
            v0 = (A0[1] - A0[0]) / eps * T * .4; v1 = (A1[1] - A1[0]) / eps * T * land; v0 = np.clip(v0, -14, 14); v1 = np.clip(v1, -8, 8); q = np.zeros((i.sum(), 8)); sc = np.clip(s, 0, 1)
            if a is None and free and leg in free:
                S, V = np.asarray(free[leg][0], float), np.asarray(free[leg][1], float); S, V = np.append(S, t1), np.concatenate([V, A1[:1, :7]]); q[:, :7] = hermite(np.maximum(t[i], S[0]), S, V, 0 * V[0], (A1[1, :7] - A1[0, :7]) / eps * land); A[i] = q; ho[i] = 1 - ease((t1 - t[i]) / .06); continue
            V = np.concatenate([A0[1:, :3], kv, A1[:1, :3]]); q[:, :3] = hermite(sc, np.concatenate([[0], ks, [1]]), V, v0[:3], v1[:3])
            V = np.concatenate([A0[1:, 4:6], D(np.stack([f1, f2], -1).astype(float)), A1[:1, 4:6]]); q[:, 4:6] = hermite(sc, np.concatenate([[0], fs, [1]]), V, v0[4:6], v1[4:6] * 0)
            q[:, 3] = hermite(sc, np.array([0., 1.]), np.array([[A0[1, 3]], [A1[0, 3]]]), 0, 0)[:, 0] + D(1.5 if leg[-1] == 'L' else -1.5) * np.sin(np.pi * sc) * (1 if kind == 'h' else 1.4); q[:, 6] = hermite(sc, np.array([0., .45, 1.]), np.array([A0[1, 6:7], [D(-4.)], A1[0, 6:7]]), v0[6] * .5, v1[6] * .5)[:, 0]
            A[i] = q; ho[i] = np.maximum(1 - ease(s / .16), 1 - ease((1 - s) / .16))
        if extra and leg in extra: A = extra[leg](t, A)
        pose_leg(sk, p, leg, A, ho)
        if True:                                                                 # never through the ground on the way: a little more bend
            f = LEGS[leg][5]; k3 = scale(sk)
            for _ in range(4):
                p.fk(); low = np.min([w[:, 2] - at.gz(w[:, 0], w[:, 1]) for w in (p.P[f] + mul(p.R[f], np.array([q[0] * k3[0], sk.rest[f][1], 0]) - sk.rest[f]) for q in (TOE[kind], HEEL[kind]))], 0); dz = np.where(np.isnan(us), np.maximum(0, .002 - low), 0)
                if dz.max() < 1e-4: break
                if kind == 'h': A[:, 1] += dz / .42; A[:, 0] -= dz / .42 * .4
                else: q = A[:, 2] < 0; A[:, 1] -= np.where(q, dz / .43, 0); A[:, 2] += np.where(q, -dz / .43, dz / .3)
                pose_leg(sk, p, leg, A, ho)
        U[leg] = us; miss[leg] = A[:, 7]
    p.fk(); return U, miss

# ---------- the gallop ----------
def footfalls(sk, tt, xx, pp, vv, y, lead):
    """Stances of all legs over the fine rows, from the phase. Prints lie where the body passes in the middle of the stance"""
    tr = '.L' if lead == '.R' else '.R'; out = {}; a = int(np.floor(pp[0])) - 1; b = int(np.ceil(pp[-1])) + 1; k = scale(sk); dt = np.median(np.diff(tt)); dp0, dp1 = (pp[1] - pp[0]) / dt, (pp[-1] - pp[-2]) / dt
    T = lambda ph: np.where(ph < pp[0], tt[0] + (ph - pp[0]) / dp0, np.where(ph > pp[-1], tt[-1] + (ph - pp[-1]) / dp1, np.interp(ph, pp, tt)))
    x_ = lambda q: np.where(q < tt[0], xx[0] + (q - tt[0]) * (xx[1] - xx[0]) / dt, np.where(q > tt[-1], xx[-1] + (q - tt[-1]) * (xx[-1] - xx[-2]) / dt, np.interp(q, tt, xx)))
    q0 = style(sk, float(np.median(vv)))['on']
    for j, leg in enumerate(('h' + tr, 'h' + lead, 'f' + tr, 'f' + lead)):
        out[leg] = []; kind = leg[0]; g = 1 if leg[-1] == 'L' else -1
        for n in range(a, b + 1):
            q = style(sk, float(np.interp(n + q0[j], pp, vv))); on = n + q['on'][j]; off = on + q['d' + kind]; t0, t1, tm = (float(T(np.array(z))) for z in (on, off, (on + off) / 2)); out[leg].append((t0, t1, float(x_(np.array(tm))) + XMID[kind] * k[0], y + g * TRACK[kind] * k[1], 1.))
    return out
def roll_over(p, x, y, gz):
    """The trunk follows the ground softly"""
    if gz: h = np.mean([gz(x + d, np.full(len(x), float(y))) for d in (-1.1, -.8, -.5, -.2, .1, .4, .7, 1.)], 0); p.at = p.at + np.stack([0 * h, 0 * h, h], -1); p.fk()
def solve(sk, tt, xx, pp, vv, y=0., lead='.R', amp=1., gz=None, bend=None):
    """bend: function(p, tt) that changes the trunk (a blow, a look) before the legs are found"""
    p = trunk(sk, pp, vv, xx, y, lead, amp); roll_over(p, xx, y, gz); bend and (bend(p, tt), p.fk()); st = footfalls(sk, tt, xx, pp, vv, y, lead); U, miss = legs(p, tt, st, gz=gz); return p, st, U, miss
def pick(p, i):
    """Rows i of a Pose"""
    q = Pose(p.sk, len(i)); q.L = {b: v[i] for b, v in p.L.items()}; q.at = p.at[i]; return q.fk()
def place(p, M):
    """Local pose (horse's ground point at the origin, looking along +X) onto the ground matrices M (rows,4,4)"""
    q = p.copy(); r = p.sk.main[0]; q.at = M[:, :3, 3] + mul(M[:, :3, :3], p.at); q.L[r] = M[:, :3, :3] @ p.L[r]; return q.fk()
def fine(t, sub=8, more=.32):
    """Fine moments around the rows t (evenly spaced), reaching `more` seconds beyond, and the index of every row"""
    d = (t[1] - t[0]) / sub; n = int(np.ceil(more / d)); return t[0] + d * (np.arange((len(t) - 1) * sub + 1 + 2 * n) - n), n + sub * np.arange(len(t))
def on(tt, t, y):
    """Values y at the rows t -> at the fine moments tt, carried on straight outside"""
    return np.interp(tt, t, y) + np.minimum(tt - t[0], 0) * (y[1] - y[0]) / (t[1] - t[0]) + np.maximum(tt - t[-1], 0) * (y[-1] - y[-2]) / (t[-1] - t[-2])
def run(sk, t, x, phase0=0., lead=None, amp=1., y=0., vary=True, speed=None, phase=None, gz=None, bend=None):
    """World-locked gallop along +X. t: evenly spaced seconds, x: metres along the way (rows). phase0: phase at t = 0 (at the first row when t does not contain 0); or phase: strides at every row.
    speed: how fast the horse really goes, for slow motion. gz(x, y): height of the ground. bend(p, tt): changes the trunk. Returns (Pose, stances, phase of the rows)"""
    lead = lead or ('.L' if heavy(sk) else '.R'); t, x = np.asarray(t, float), np.asarray(x, float); v = np.gradient(x, t); real = speed or 0; more = 1.2 * max(style(sk, real or a)['stride'] / max(a, .3) for a in (abs(v[0]), abs(v[-1]))); tt, ix = fine(t, more=min(6., more)); dt = tt[1] - tt[0]; xx = on(tt, t, x)
    if not real: k = np.exp(-(np.arange(-16, 17) / 8.) ** 2); xx = np.convolve(np.pad(xx, 16, mode='reflect', reflect_type='odd'), k / k.sum(), 'valid')
    vv = np.gradient(xx, dt); vs = np.full(len(tt), float(real)) if real else vv
    if phase is not None: pp = on(tt, t, np.asarray(phase, float))
    else: q = np.array([style(sk, a)['stride'] for a in vs]); pp = np.concatenate([[0], np.cumsum((vv / q)[:-1] * dt)]); pp += phase0 - np.interp(0. if t[0] <= 0 <= t[-1] else t[0], tt, pp)
    amp = amp * (1 + .05 * noise(pp, 7 + len(sk.name), .42)) if vary else amp; p, st, U, miss = solve(sk, tt, xx, pp, vs, y, lead, amp, gz, bend); return pick(p, ix), st, pp[ix]
def gallop(sk, phase, speed, lead=None, amp=1.):
    """On the spot: a Pose whose hooves run backward under the body at exactly `speed` while they carry, when phase advances by speed * dt / stride(sk, speed)"""
    lead = lead or ('.L' if heavy(sk) else '.R'); phase = np.asarray(phase, float); q = style(sk, speed)['stride']; T = q / speed; N = 192; pp = np.arange(-48, N + 49) / N; tt = pp * T; key_ = (sk.name, round(float(speed), 3), lead, float(amp))
    if key_ not in _G: _G[key_] = solve(sk, tt, pp * q, pp, np.full(len(pp), float(speed)), 0., lead, amp)[0]
    p = _G[key_]; f = (phase % 1) * N + 48; i = f.astype(int); k = f - i; o = Pose(sk, len(phase)); o.L = {b: slerp(v[i], v[i + 1], k) for b, v in p.L.items()}; at = p.at - np.stack([pp * q, 0 * pp, 0 * pp], -1); o.at = at[i] + (at[i + 1] - at[i]) * k[:, None]; return o.fk()
_G = {}
def stride(sk, speed): return style(sk, speed)['stride']
def hoof_events(sk, st, t0, t1, W=None):
    """Landing events between t0 and t1; W(x, y): place on the ground in the world"""
    out = []
    for leg, l in st.items():
        for q in l:
            if t0 <= q[0] <= t1: out.append(dict(t=q[0], kind='hoof', pos=(W(q[2], q[3]) if W else (q[2], q[3], 0.)), strength={'h': .9, 'f': 1.}[leg[0]] * (1.25 if heavy(sk) else 1.), actor=sk.name, leg=LEGS[leg][5]))
    return sorted(out, key=lambda q: q['t'])
