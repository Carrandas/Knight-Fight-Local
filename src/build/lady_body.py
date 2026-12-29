"""Bodies of princess and queen: the female base mesh fitted to the skeleton, face shaped after the refs, shape keys. Pure numpy plus one Blender load. Axes: X forward, Y left, Z up, metres."""
import bpy, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import skel
K0 = 1.036
def sst(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def gauss(V, c, s): d = (V - np.asarray(c, float)) / np.asarray(s, float); return np.exp(-.5 * (d ** 2).sum(-1))
def base(level=1):
    """Female body at one multires step: points, faces"""
    with bpy.data.libraries.load(ROOT + '/assets/base/human_base.blend') as (f, t): t.objects = ['GEO-body_female_realistic']
    o = t.objects[0]; bpy.context.scene.collection.objects.link(o); o.location = (0, 0, 0)
    for m in o.modifiers: m.levels = level
    bpy.context.view_layer.update(); e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; n = len(e.vertices); v = np.empty(n * 3); e.vertices.foreach_get('co', v); v = v.reshape(-1, 3) * K0; F = [tuple(p.vertices) for p in e.polygons]; bpy.data.objects.remove(o)
    return np.stack([-v[:, 1], v[:, 0], v[:, 2]], 1), F
class Graph:
    def __init__(s, n, F):
        s.n = n; e = np.array([(a, b) for f in F for a, b in zip(f, f[1:] + f[:1])]); e = np.unique(np.sort(e, 1), axis=0); s.e = e; s.i = np.concatenate([e[:, 0], e[:, 1]]); s.j = np.concatenate([e[:, 1], e[:, 0]]); s.deg = np.maximum(1, np.bincount(s.i, minlength=n))
    def mean(s, x):
        x = np.asarray(x, float)
        if x.ndim == 1: return np.bincount(s.i, x[s.j], s.n) / s.deg
        return np.stack([np.bincount(s.i, x[s.j, k], s.n) for k in range(x.shape[1])], 1) / s.deg[:, None]
    def smooth(s, x, it=5, k=.6, mask=None):
        for _ in range(it): d = (s.mean(x) - x) * k; x = x + (d if mask is None else d * (mask[:, None] if x.ndim > 1 else mask))
        return x
def seg(V, a, b): a, b = np.array(a, float), np.array(b, float); t = np.clip((V - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1); return np.linalg.norm(V - a - t[:, None] * (b - a), axis=1), t
# joints of the base mesh (left side), scaled
J = {'uarm': (-.012, .168, 1.362), 'farm': (-.026, .252, 1.10), 'hand': (.023, .349, .901), 'fing1': (.057, .402, .818), 'fing2': (.078, .420, .772), 'fing3': (.085, .425, .750), 'thumb1': (.047, .352, .872), 'thumb2': (.100, .345, .861)}
THUMBTIP = (.145, .362, .822)
def weights(V, G):
    """Skin weights on the base pose; returns dict bone -> (n,)"""
    y = np.abs(V[:, 1]); W = {}; U = V.copy(); U[:, 1] = y; j = {k: np.array(v) for k, v in J.items()}
    # how far along the arm: distance to arm line against the trunk
    arm = sst(.120, .185, y + .10 * (1.30 - np.minimum(U[:, 2], 1.36))) * sst(.70, .75, U[:, 2]); arm = np.where((U[:, 2] < 1.30) & (y > .14 + (1.30 - U[:, 2]) * .30 - .03 * (U[:, 2] > 1.2)), 1, arm); arm = np.where((U[:, 2] < 1.05) & (y < .19), 0, arm); arm = np.where((U[:, 2] < .92) & (y < .29), 0, arm); arm = np.where((U[:, 2] >= 1.05) & (U[:, 2] < 1.25) & (y < .185), 0, arm)
    d1, t1 = seg(U, j['uarm'], j['farm']); d2, t2 = seg(U, j['farm'], j['hand']); el = np.clip(.5 + ((U - j['farm']) @ unit(unit(j['farm'] - j['uarm']) + unit(j['hand'] - j['farm']))) / .07, 0, 1); wr = np.clip(.5 + ((U - j['hand']) @ unit(j['fing1'] - j['farm'])) / .045, 0, 1); el, wr = sst(0, 1, el), sst(0, 1, wr)
    dt = np.minimum(seg(U, j['thumb1'], j['thumb2'])[0], seg(U, j['thumb2'], THUMBTIP)[0]); th = sst(.026, .012, dt) * sst(.030, .050, U[:, 0] + (.86 - U[:, 2]) * .1) * wr * (U[:, 0] > .055 + 0 * U[:, 2]); th *= sst(.80, .82, U[:, 2] + (U[:, 0] - .1) * .3)
    ax = unit(j['fing2'] - j['fing1']); s = (U - j['fing1']) @ ax; curve = 2.2 * (np.clip(U[:, 0] - .058, -.05, .08)) ** 2 * 3; s = s + curve * .5
    f1 = sst(-.012, .010, s) * wr * (1 - th); f2 = sst(-.008, .008, s - .049) * f1; f3 = sst(-.006, .006, s - .074) * f2; t2w = sst(-.012, .012, (U - j['thumb2']) @ unit(np.array(THUMBTIP) - j['thumb1'])) * th
    # clavicle: top of the shoulder
    cl = sst(.03, .10, y) * sst(1.30, 1.36, U[:, 2]) * (1 - arm) * sst(1.47, 1.42, U[:, 2]) * .6
    A = {'uarm': arm * (1 - el), 'farm': arm * el * (1 - wr), 'hand': arm * wr * (1 - f1 - th), 'fing1': arm * (f1 - f2), 'fing2': arm * (f2 - f3), 'fing3': arm * f3, 'thumb1': arm * (th - t2w), 'thumb2': arm * t2w, 'clav': cl}
    L = sst(-.006, .006, V[:, 1])
    for b, w in A.items(): W[b + '.L'] = w * (V[:, 1] > 0); W[b + '.R'] = w * (V[:, 1] <= 0)
    rest = np.clip(1 - arm - cl, 0, 1); z = V[:, 2]; zl = 1.478 + (.10 - V[:, 0]) * .30; hd = sst(-.055, 0, z - zl); nk = sst(1.375, 1.44, z + (V[:, 0] - .0) * .25); ch = sst(1.06, 1.17, z); sp = sst(.95, 1.04, z)
    W['head'] = rest * hd; W['neck'] = rest * nk * (1 - hd); W['chest'] = rest * ch * (1 - nk) * (1 - hd); W['spine'] = rest * sp * (1 - ch); W['pelvis'] = rest * (1 - sp)
    names = list(W); M = np.stack([W[b] for b in names], 1); body = z < 1.47 + (.10 - V[:, 0]) * .3; hand = (z < .93) & (y > .29); M = G.smooth(M, 14, .6, (body & ~hand).astype(float)); M = G.smooth(M, 3, .5, body.astype(float)); M /= M.sum(1, keepdims=True); return names, M
def align(V, names, M, sk):
    """Moves the base mesh into the skeleton's rest pose with the same weights"""
    r = {b: sk.rest[b] for b in sk.main}; T = {}
    for s, g in (('.L', 1), ('.R', -1)):
        f = np.array([1, g, 1]); j = {k: np.array(v) * f for k, v in J.items()}
        def turn(a, b, c, d): u, v = unit(np.array(b) - a), unit(np.array(d) - c); x = np.cross(u, v); c0 = u @ v; X = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]]); return np.eye(3) + X + X @ X / (1 + c0)
        Ru = turn(j['uarm'], j['farm'], r['uarm' + s], r['farm' + s]); Rf = turn(j['farm'], j['hand'], r['farm' + s], r['hand' + s]); Rh = turn(j['hand'], j['fing1'], r['hand' + s], r['fing1' + s]); ch = np.array([0, r['uarm' + s][1] - j['uarm'][1], .006])
        T['uarm' + s] = (Ru, j['uarm'], r['uarm' + s]); T['farm' + s] = (Rf, j['farm'], r['farm' + s]); T['clav' + s] = (np.eye(3), np.zeros(3), ch * [0, .5, 1])
        for b in ('hand', 'fing1', 'fing2', 'fing3', 'thumb1', 'thumb2'): T[b + s] = (Rh, j['hand'], r['hand' + s])
    out = np.zeros_like(V)
    for i, b in enumerate(names):
        if b in T: R, a, c = T[b]; p = (V - a) @ R.T + c
        else: p = V.copy(); p[:, 1] = V[:, 1] * (.93 if b in ('chest', 'spine', 'pelvis') else 1); p[:, 2] += .004
        out += M[:, i:i + 1] * p
    return out
def warp(V, src, dst, sigma=.024, mask=None):
    """Smooth field that takes the points src exactly to dst (both sides), nothing far away"""
    s = np.array(src, float); d = np.array(dst, float) - s; far = np.abs(s[:, 1]) > 1e-4; s2 = np.concatenate([s, s[far] * [1, -1, 1]]); d2 = np.concatenate([d, d[far] * [1, -1, 1]]); k = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / (2 * sigma ** 2)); C = np.linalg.solve(k(s2, s2) + 2e-2 * np.eye(len(s2)), d2)
    near = np.abs(V - [.1, 0, 1.54]).max(1) < .2; o = V.copy(); q = k(V[near], s2) @ C; o[near] += q if mask is None else q * mask[near][:, None]; return o
class Eye:
    """Lids in angles around the eyeball: a = sideways (outward positive), e = up"""
    def __init__(s, C, R, V, side): s.C, s.R, s.g = np.array(C, float), R, side; s.margins(V)
    def ang(s, V): d = V - s.C; d = d * [1, s.g, 1]; r = np.linalg.norm(d, axis=1); return np.arctan2(d[:, 1], d[:, 0]), np.arcsin(np.clip(d[:, 2] / np.maximum(r, 1e-9), -1, 1)), r, d
    def margins(s, V, mid=None):
        a, e, r, d = s.ang(V); ok = (r < s.R * 1.16) & (d[:, 0] > .1 * s.R) & (r > s.R * .9); s.grid = np.linspace(-1.35, 1.35, 55); up, lo = [], []
        m0 = -.05
        for x in s.grid:
            q = ok & (np.abs(a - x) < .07); u = e[q & (e > m0)]; l = e[q & (e <= m0)]; up.append(u.min() if len(u) else np.nan); lo.append(l.max() if len(l) else np.nan)
        s.up, s.lo = np.array(up), np.array(lo)
    def E(s, a, which): g = getattr(s, which); ok = np.isfinite(g); return np.interp(a, s.grid[ok], g[ok])
def lids(V, eye, du, dl, span=.62, out=0.):
    """Turns the upper lid by du(a) and the lower by dl(a) radians (functions of the sideways angle), fading into brow and cheek"""
    a, e, r, d = eye.ang(V); near = (r < eye.R * 2.6) & (d[:, 0] > -.2 * eye.R); U, L = eye.E(a, 'up'), eye.E(a, 'lo'); mid = (U + L) / 2; upm = e > mid; fade = sst(eye.R * 2.5, eye.R * 1.25, r)
    wu = np.where(upm, sst(span, .0, e - U), 0) * fade; wl = np.where(~upm, sst(span * .8, .0, L - e), 0) * fade; de = (wu * du(a) + wl * dl(a)) * near; e2 = e + de; h = r * np.cos(e2) * (1 + out * np.abs(de)); h0 = np.maximum(1e-6, np.hypot(d[:, 0], d[:, 1])); r2 = r * (1 + out * np.abs(de)); q = np.stack([d[:, 0] / h0 * r2 * np.cos(e2), d[:, 1] / h0 * r2 * np.cos(e2), r2 * np.sin(e2)], 1) * [1, eye.g, 1] + eye.C
    return np.where((np.abs(de) > 1e-6)[:, None], q, V)
EYE = np.array([.1243, .0342, 1.5932]); RE = .0128
SRC = dict(tip=(0, 1.5632), colu=(0, 1.5502), alar=(.0182, 1.555), liptop=(.005, 1.5305), mouth=(0, 1.5239), corner=(.0243, 1.5217), lipbot=(0, 1.5127), pog=(0, 1.4938), chin=(0, 1.4762), nasion=(0, 1.6025), glab=(0, 1.619), brow=(.033, 1.622), browout=(.052, 1.615), cheek=(.060, 1.565), fore=(0, 1.665), jaw=(.058, 1.500), sub=(.035, 1.545))
def front(V, y, z, r=.004):
    """Front surface point nearest to (y, z)"""
    d = np.hypot(V[:, 1] - y, V[:, 2] - z); c = np.nonzero((d < r) & (V[:, 0] > .02))[0]; c = c[V[c, 0] > V[c, 0].max() - .008]; w = 1 / (d[c] + 5e-4); return np.array([np.sum(V[c, 0] * w) / w.sum(), y, z])
def shape_face(V, G, P):
    """P: landmark name -> (dx, new y, new z - eye height); then soft sculpting strokes and lids"""
    src = {k: front(V, *v) for k, v in SRC.items()}; keys = list(P['marks']); s = [src[k] for k in keys]; d = [[src[k][0] + P['marks'][k][0], P['marks'][k][1], EYE[2] + P['marks'][k][2]] for k in keys]
    fixed = [src[k] for k in SRC if k not in keys] + [EYE + [RE, 0, 0], EYE + [.008, .013, 0], EYE + [.008, -.013, 0]]; V = warp(V, s + fixed, d + fixed, P.get('sigma', .017)); N = normals(V, G)
    for c, sg, amt in P['strokes']:
        c = np.array(c, float); side = [1, -1] if abs(c[1]) > 1e-4 else [1]
        for g in side:
            w = gauss(V, c * [1, g, 1] + [0, 0, EYE[2]], sg); a = np.asarray(amt, float); V = V + (w[:, None] * N * a if a.ndim == 0 else w[:, None] * (a * [1, g, 1]))
    for c, sg, k in P.get('soften', ()):
        for g in ([1, -1] if abs(c[1]) > 1e-4 else [1]): V = G.smooth(V, int(k), .6, gauss(V, np.array(c, float) * [1, g, 1] + [0, 0, EYE[2]], sg))
    for g in (1, -1):
        E = eye(V, g); up, lo = P['lids']; V = lids(V, E, lambda a: up * np.cos(np.clip(a / 1.0, -1.57, 1.57)) + P.get('outer', 0) * sst(.1, .9, a) - P.get('inner', 0) * sst(.1, .9, -a), lambda a: -lo * np.cos(np.clip(a / 1.0, -1.57, 1.57)) + P.get('outer', 0) * sst(.1, .9, a))
    # wider corners of the eyes, then the fold above the upper lid
    q = P.get('corners', ((.0232, -.0028, -.0010), (.0487, .0014, .0006)))
    for y0, dy, dz in q:
        for g in (1, -1): p = front(V, y0, EYE[2], .005) * [1, g, 1]; w = gauss(V, p, (.010, .0050, .0045)); V = V + w[:, None] * np.array([-.0004, dy * g, dz])
    for g in (1, -1):
        E = eye(V, g); a, e, r, d = E.ang(V); t = e - E.E(a, 'up'); near = (r < .024) & (d[:, 0] > .003) & (e > 0); c = np.cos(np.clip(a * 1.05, -1.57, 1.57)); k = P.get('crease', .0013); ln = np.maximum(r, 1e-6)[:, None]; V = V + (d * [1, g, 1] / ln) * (near * c * (-k * np.exp(-((t - .40) / .10) ** 2) + .75 * k * np.exp(-((t - .66) / .15) ** 2) + .25 * k * np.exp(-((t - .18) / .10) ** 2)))[:, None]
    return V
def eye(V, g): return Eye(EYE * [1, g, 1], RE, V, g)
def _margins(s, V, mid=None):
    a, e, r, d = s.ang(V); ok = (r < .0172) & (r > .0100) & (d[:, 0] > .001); s.grid = np.linspace(-1.2, 1.2, 49); m = -.02; up, lo = [], []
    for x in s.grid:
        q = ok & (np.abs(a - x) < .13); u = e[q & (e > m)]; l = e[q & (e <= m)]; up.append(np.percentile(u, 4) if len(u) else np.nan); lo.append(np.percentile(l, 96) if len(l) else np.nan)
    f = lambda q: np.convolve(np.pad(np.interp(s.grid, s.grid[np.isfinite(q)], q[np.isfinite(q)]), 3, mode='edge'), np.ones(7) / 7, 'valid'); s.up, s.lo = f(np.array(up)), f(np.array(lo))
Eye.margins = _margins
def normals(V, G, F=None):
    F = G.F; a, b, c, d = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]], V[F[:, 3]]; n = np.cross(c - a, d - b); N = np.zeros_like(V)
    for k in range(4): N += np.stack([np.bincount(F[:, k], n[:, i], len(V)) for i in range(3)], 1)
    return N / np.maximum(1e-12, np.linalg.norm(N, axis=1, keepdims=True))
def slim(V, names, M, sk, P):
    """Slender arms and hands (shrunk toward the bones), ears closer to the head"""
    out = V.copy()
    for e, g in (('.L', 1), ('.R', -1)):
        w = lambda *k: M[:, [names.index(q + e) for q in k]].sum(1); S, E, H, K = [sk.rest[q + e] for q in ('uarm', 'farm', 'hand', 'fing1')]; arm, hand = w('uarm', 'farm'), w('hand', 'fing1', 'fing2', 'fing3', 'thumb1', 'thumb2'); L1, L2 = np.linalg.norm(E - S), np.linalg.norm(H - E); s1, s2 = np.clip((V - S) @ unit(E - S), 0, L1), np.clip((V - E) @ unit(H - E), 0, L2); up = np.linalg.norm(V - S - s1[:, None] * unit(E - S), axis=1) < np.linalg.norm(V - E - s2[:, None] * unit(H - E), axis=1); c = np.where(up[:, None], S + s1[:, None] * unit(E - S), E + s2[:, None] * unit(H - E)); s = np.where(up, s1, L1 + s2) / (L1 + L2); k = np.interp(s, [0, .12, .30, .55, .75, .95, 1], P['slim']); out += ((c - V) * (1 - k)[:, None]) * arm[:, None]
        ax = unit(K - H); d = V - H; al = (d @ ax)[:, None] * ax; pr = d - al; n = np.array([0, 1., 0]); n = unit(n - ax * (n @ ax)); th = (pr @ n)[:, None] * n; wd = pr - th; out += (th * (.90 - 1) + wd * (.88 - 1)) * hand[:, None]
    y, z = V[:, 1], V[:, 2]; ear = sst(.066, .072, np.abs(y)) * sst(1.50, 1.53, z) * sst(1.66, 1.63, z) * (V[:, 0] < .06); out[:, 1] -= np.sign(y) * np.maximum(0, np.abs(y) - .068) * .42 * ear; out[:, 1] *= 1 - .045 * sst(.040, .066, np.abs(y)) * sst(1.475, 1.51, z); bu = sst(1.10, 1.17, z) * sst(1.37, 1.29, z) * (1 - np.clip(sum(M[:, names.index(q + e)] for q in ('uarm', 'farm', 'hand') for e in ('.L', '.R')), 0, 1)); out[:, 0] -= np.maximum(0, V[:, 0] - .066) * .46 * bu; return out
def fingers(V, F, G, names, M, sk):
    """Relaxed hand: the four fingers of the base mesh stand spread like a rake; each is turned at its knuckle until it lies beside its neighbour, and each is bent a little differently"""
    out = V.copy()
    for e, g in (('.L', 1), ('.R', -1)):
        r = {k: sk.rest[k + e] for k in ('fing1', 'fing2', 'fing3')}; ax = unit(r['fing3'] - r['fing1']); lat = unit(np.cross(ax, [0, 1., 0])); pal = -g * np.cross(lat, ax); w = sum(M[:, names.index(b + e)] for b in ('hand', 'fing1', 'fing2', 'fing3')); H = (w > .5) & (V[:, 1] * g > 0); d = V - r['fing1']; s, u, h = d @ ax, d @ lat, d @ pal
        lab = np.where(H & (s > .045), np.arange(len(V)), -1); ed = (lab[G.i] >= 0) & (lab[G.j] >= 0); i, j = G.i[ed], G.j[ed]
        for _ in range(400):
            n = lab.copy(); np.maximum.at(n, i, lab[j])
            if (n == lab).all(): break
            lab = n
        L = sorted([q for q in np.unique(lab[lab >= 0]) if (lab == q).sum() > 60], key=lambda q: -u[lab == q].mean()); assert len(L) == 4, len(L)          # index, middle, ring, little finger
        C = [np.polyfit(s[lab == q], u[lab == q], 1) for q in L]; wd = [np.ptp(u[(lab == q) & (np.abs(s - .058) < .006)] - np.polyval(c, s[(lab == q) & (np.abs(s - .058) < .006)])) * np.cos(np.arctan(c[0])) for q, c in zip(L, C)]; hc = [h[lab == q].mean() for q in L]; print('finger widths', np.round(np.array(wd) * 1000, 1), 'slopes', [round(float(c[0]), 2) for c in C])
        at = np.array([wd[1] / 2 + wd[0] / 2, 0, -wd[1] / 2 - wd[2] / 2, -wd[1] / 2 - wd[2] - wd[3] / 2]) * 1.0 + np.array([.0004, 0, -.0003, -.0012]) + np.mean([np.polyval(C[1], .0), np.polyval(C[2], .0)]) + .5 * (wd[1] + wd[2]) / 2          # where each should be 58 mm beyond the knuckles
        line = np.stack([np.polyval(c, np.clip(s, 0, .2)) for c in C], 1); near = np.exp(-((u[:, None] - line) / .0070) ** 2) + 1e-12; near /= near.sum(1, keepdims=True)
        for k, q in enumerate(L): near[lab == q] = np.eye(4)[k]
        new = np.zeros_like(V)
        for k in range(4):
            b0 = np.polyval(C[k], .0); th = np.arctan2(at[k] - b0, .058) - np.arctan(C[k][0]); a = th * sst(-.004, .036, s); c_, s_ = np.cos(a), np.sin(a); s1, u1 = s * c_ - (u - b0) * s_, b0 + s * s_ + (u - b0) * c_; h1 = h.copy()
            for z, bend in ((.004, (.03, -.03, .07, .13)[k]), (.043 - .004 * (k == 3), (.10, .05, .10, .16)[k]), (.068 - .010 * (k == 3), (.04, .02, .05, .08)[k])): t = bend * sst(-.010, .010, s - z); ds, dh = s1 - z, h1 - hc[k]; s1, h1 = z + ds * np.cos(t) - dh * np.sin(t), hc[k] + ds * np.sin(t) + dh * np.cos(t)
            new += near[:, k:k + 1] * (r['fing1'] + s1[:, None] * ax + u1[:, None] * lat + h1[:, None] * pal)
        on = (H * sst(-.008, .004, s) * w)[:, None]; out = out * (1 - on) + new * on
    return out
def figure(sk, P):
    V, F = base(1); G = Graph(len(V), F); G.F = np.array([f if len(f) == 4 else (*f, f[-1]) for f in F]); names, M = weights(V, G); V = align(V, names, M, sk); V = slim(V, names, M, sk, P) if P.get('slim') else V; V = fingers(V, F, G, names, M, sk) if P.get('slim') else V; V = shape_face(V, G, P); return V, F, G, names, M
PRINCESS = dict(marks=dict(tip=(-.0022, 0, -.0350), colu=(-.001, 0, -.0472), alar=(-.0005, .0140, -.0424), liptop=(.0008, .005, -.0622), mouth=(.0004, 0, -.0698), corner=(-.0005, .0236, -.0704), lipbot=(.0006, 0, -.0797), pog=(-.0012, 0, -.0955), chin=(-.002, 0, -.1118), jaw=(-.002, .0508, -.0905), cheek=(.0025, .0592, -.0300)),
    strokes=[((.150, 0, .028), (.03, .022, .010), -.0025), ((.142, .030, .030), (.03, .020, .009), -.0022), ((.12, .043, -.040), (.03, .016, .014), .0026), ((.095, .054, -.066), (.03, .016, .017), -.0030), ((.146, .0115, -.010), (.03, .0045, .014), -.0010), ((.152, 0, -.066), (.02, .016, .005), .0010), ((.152, 0, -.078), (.02, .014, .005), .0014)],
    soften=[((.150, 0, .028), (.03, .03, .012), 10), ((.142, .032, .028), (.03, .022, .009), 8)], lids=(-.095, -.005), outer=.035)
FIRST = dict(marks=dict(tip=(-.0015, 0, -.0365), colu=(-.001, 0, -.0490), alar=(0, .0158, -.0440), liptop=(.0005, .005, -.0640), mouth=(0, 0, -.0720), corner=(0, .0246, -.0725), lipbot=(.0005, 0, -.0835), pog=(-.001, 0, -.0980), chin=(-.002, 0, -.1145), jaw=(-.002, .0530, -.0930), cheek=(.002, .0605, -.0290)),
    strokes=[((.150, 0, .028), (.03, .022, .010), -.0025), ((.142, .030, .030), (.03, .020, .009), -.0022), ((.12, .042, -.045), (.03, .018, .020), .0028), ((.152, 0, -.066), (.02, .016, .005), .0010), ((.152, 0, -.078), (.02, .014, .005), .0014)],
    soften=[((.150, 0, .028), (.03, .03, .012), 10), ((.142, .032, .028), (.03, .022, .009), 8)], lids=(-.075, .03), outer=.05)          # the first face, only used to label the points
QUEEN = dict(marks=dict(tip=(.001, 0, -.0385), colu=(0, 0, -.0535), alar=(0, .0185, -.0480), liptop=(-.001, .005, -.0712), mouth=(-.001, 0, -.0775), corner=(-.001, .0275, -.0770), lipbot=(-.001, 0, -.0872), pog=(0, 0, -.1050), chin=(0, 0, -.1235), jaw=(-.003, .0560, -.0980), cheek=(.002, .0630, -.0270)),
    strokes=[((.150, 0, .028), (.03, .022, .010), -.0015), ((.142, .030, .030), (.03, .020, .009), -.0010), ((.12, .046, -.055), (.03, .014, .018), -.0030), ((.12, .055, -.020), (.03, .016, .010), .0012)], soften=[((.150, 0, .028), (.03, .03, .012), 6)], lids=(-.16, .0), outer=-.03)
