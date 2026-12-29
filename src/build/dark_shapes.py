"""The plates of the Dark knight as functions, in his rest pose (metres). The guard uses some of them, scaled to his skeleton."""
from dark_kit import *
def table(rows):
    rows = np.array(rows, float); rows = rows[np.argsort(rows[:, 0])]; return lambda z: spline(np.asarray(z, float).ravel(), [(r[0], list(r[1:])) for r in rows]).reshape(np.shape(z) + (rows.shape[1] - 1,))
def pw(c, k): return np.sign(c) * np.abs(c) ** k
def section(q, th):
    """Closed shape round the body: q (..., 5): half width, front, back, power, middle; th 0 = front, + = left"""
    a, f, b, n, cx = np.moveaxis(q, -1, 0); c, s = np.cos(th), np.sin(th); x = np.where(c > 0, cx + (f - cx) * pw(np.abs(c), 2 / n), cx + (b - cx) * pw(np.abs(c), 2 / n)); return x, a * pw(s, 2 / n)
TORSO = table([(1.10, .222, .172, -.112, 2.3, .03), (1.22, .216, .178, -.108, 2.35, .03), (1.30, .224, .196, -.117, 2.4, .03), (1.40, .243, .212, -.137, 2.5, .025), (1.48, .250, .210, -.150, 2.5, .02), (1.55, .241, .184, -.152, 2.45, .01), (1.61, .213, .150, -.140, 2.3, .005), (1.655, .172, .128, -.122, 2.15, .005), (1.70, .132, .112, -.105, 2.05, .005), (1.80, .118, .105, -.098, 2., .005)])
def torso(z, th, grow=0., crease=0.):
    z, th = np.broadcast_arrays(z, th); x, y = section(TORSO(z) + np.array([1, 1, -1, 0, 0.]) * np.broadcast_to(np.asarray(grow, float), z.shape)[..., None], th); return np.stack([x + crease * np.exp(-np.abs(y) / .035) * (np.cos(th) > 0) * sm(z, 1.68, 1.58), y, z], -1)
def between_rows(zb, zt, th, nu, f, p=1.):
    u = lin(0, 1, nu)[:, None] ** p; return f(zt + (zb - zt) * u, np.broadcast_to(th, (nu, len(th))))      # row 0 = top
def frame(a, b, front=(1., 0, 0)):
    d = unit(np.asarray(b) - a); x = unit(np.asarray(front) - np.dot(front, d) * d); return d, x, np.cross(d, x)
def limb(a, b, T, th, R, side=None):
    """Rings round a limb from joint a to b. T: (nu,) or (nu,nv) place along it (0..1), th angle (0 = front, + = toward the left side of the body), R(t, th) -> (rx, ry, cx, cy) or (rx front, ry, cx, cy)"""
    a, b = np.asarray(a, float), np.asarray(b, float); d, x, y = frame(a, b); y = y if y[1] > 0 else -y; th = np.asarray(th, float); T = np.asarray(T, float); T = np.broadcast_to(T[:, None], (len(T), len(th))) if T.ndim == 1 else T; th = np.broadcast_to(th, T.shape); rx, ry, cx, cy = [np.broadcast_to(q, T.shape)[..., None] for q in R(T, th)]
    return a + (b - a) * T[..., None] + x * (cx + rx * np.cos(th)[..., None]) + y * (cy + ry * np.sin(th)[..., None])
def deg(*a): return np.radians(lin(*a))
def cols(a, n, extra=()):
    """Angles -a..a with columns close to the middle ridge"""
    q = np.radians(np.concatenate([lin(-a, a, n), [-1.2, 0, 1.2], *extra])); q = np.unique(np.round(q, 5)); return q
# ---------- armour of the body ----------
def cuirass(K, mat='steel', trim='red', waist=1.235, low=True):
    th = cols(97, 73); zt = 1.692 - .012 * np.cos(th) - .235 * sm(np.abs(th), np.radians(52), np.radians(88)); zb = np.full(len(th), waist)
    K.grid(between_rows(zb, zt, th, 46, lambda z, t: torso(z, t, .006, .010)), 'chest', mat, (.02, 0, 1.45), th=.004, ridge=[(np.argmin(abs(th))) / (len(th) - 1)], dents=9, bead='l r'.split() + ['b'], br=.004, wobble=.0016, rivets=[('l', 5, .02), ('r', 5, .02)])
    tb = cols(92, 73) + np.pi; zt = 1.705 - .012 * np.cos(tb - np.pi) - .245 * sm(np.abs(tb - np.pi), np.radians(52), np.radians(86)); K.grid(between_rows(np.full(len(tb), waist), zt, tb, 46, lambda z, t: torso(z, t, .001)), 'chest', mat, (-.02, 0, 1.45), th=.004, dents=8, wobble=.0016, bead='b')
    t2 = cols(70, 51) + np.pi; low and K.grid(between_rows(np.full(len(t2), waist - .008), 1.385 - .11 * sm(abs(t2 - np.pi), 0, np.radians(80)) + .0 * t2, t2, 14, lambda z, t: torso(z, t, .0065)), 'chest', mat, (-.02, 0, 1.3), th=.003, bead='t', br=.003, rivets=[('t', 2, .015)])      # lower back plate with its point upward
    tn = np.radians(lin(-180, 180, 97))[:-1]; zt = 1.707 - .020 * np.cos(tn) ** 1 * (np.cos(tn) > 0); K.grid(between_rows(zt - .040 - .006 * (np.cos(tn) > 0) * np.exp(-(tn / .25) ** 2), zt, tn, 7, lambda z, t: torso(z, t, .013 + .004 * sm(z, 1.66, 1.71))), 'chest', mat, (0, 0, 1.69), th=.0035, wrap=True, bead='t', beadmat=trim, br=.0052); 
def collar_soft(V):
    k = sm(V[:, 2], 1.63, 1.80)[:, None]; return ['chest', 'gorget', 'head'], np.concatenate([np.clip(1 - 2 * k, 0, 1), 1 - np.abs(2 * k - 1), np.clip(2 * k - 1, 0, 1)], 1)
def mail_collar(K, mat='mail', high=1.):
    th = np.radians(lin(-180, 180, 121))[:-1]; r = lin(0, 1, 26)[:, None]; T = np.broadcast_to(th, (26, 120)); zt = 1.795 - .062 * np.maximum(0, np.cos(T)) - .0 * T + .020 * np.maximum(0, -np.cos(T)); zt = 1.70 + (zt - 1.70) * high; z = zt + (1.63 - zt) * r; bul = .010 * np.sin(np.pi * np.clip(r * 1.6, 0, 1)) + .0035 * np.sin(T * 7 + 2 * r * 3) * np.sin(np.pi * r) + .002 * np.sin(T * 13 + 1); a = .117 + .03 * r ** 2 + bul; x = .004 + np.where(np.cos(T) > 0, .108, .100) * np.cos(T) * (a / .117); P = np.stack([x, a * np.sin(T), z], -1); K.grid(P, None, mat, (0, 0, 1.7), th=.006, wrap=True, soft=collar_soft, wobble=.002, edge=.02)
PAUL = table([(0, .012, .030, 1.742, 1.738), (.15, .060, .072, 1.738, 1.726), (.30, .102, .112, 1.712, 1.700), (.45, .130, .140, 1.670, 1.668), (.60, .148, .155, 1.618, 1.630), (.75, .158, .160, 1.566, 1.592), (.90, .163, .160, 1.512, 1.556), (1.05, .165, .158, 1.462, 1.520), (1.2, .165, .156, 1.415, 1.485)])
def pauldron(K, mat='steel', trim='red', spikes=True, disc=True, lames=((.03, .52, 'pauld.L', 152), (.44, .70, 'pauld.L', 97), (.62, .86, 'rerebrace.L', 95), (.78, 1.0, 'rerebrace.L', 93), (.93, 1.14, 'rerebrace.L', 90)), keel=.012):
    cy = .228
    for i, (t0, t1, bone, arc) in enumerate(lames):
        n = 45; al = cols(arc, n); u = lin(0, 1, 13)[:, None]; e = np.abs(al) / al.max(); t1a = t1 + .035 * np.exp(-((e - .86) / .10) ** 2) - .05 * sm(e, .92, 1) + .018 * np.exp(-(al / .22) ** 2); t1a = t1a - (.20 * sm(np.abs(al), np.radians(96), np.radians(135)) if arc > 130 else 0); t = t0 + (t1a - t0) * u; q = PAUL(t); A = np.broadcast_to(al, t.shape); grow = -.003 + .0125 * u ** 2.2 + .0015 * i; k = keel * np.exp(-np.abs(A) / .20) * (.3 + .7 * u) if keel else 0
        r = np.where(np.cos(A) > 0, q[..., 0], q[..., 0] * .55) + grow + k; P = np.stack([-.004 + (q[..., 1] + grow) * np.sin(A), cy + r * np.cos(A), q[..., 3] + (q[..., 2] - q[..., 3]) * np.cos(A) + grow * .4], -1)
        K.grid(P, bone, mat, (-.004, .24, 1.55), th=.003, bead='b', br=.0032, both=True, ridge=[np.argmin(abs(al)) / (len(al) - 1)] if keel else (), dents=2, rivets=[('l', 3, .018), ('r', 3, .018)] if i else [], rr=.0052)
    if spikes:                                                 # two blades of steel, thick at the foot and curved outward
        for foot, tip, bend, w, bone in (((.012, .185, 1.715), (.0, .238, 1.842), (.0, .192, 1.785), .066, 'pauld.L'), ((.010, .295, 1.690), (-.005, .385, 1.775), (0, .325, 1.755), .058, 'pauld.L')):
            f, t, b = np.array(foot), np.array(tip), np.array(bend); u = lin(0, 1, 15); c = ((1 - u) ** 2)[:, None] * f + (2 * u * (1 - u))[:, None] * b + (u * u)[:, None] * t; d = unit(np.gradient(c, axis=0)); X = np.array([1., 0, 0]); nrm = unit(np.cross(d, X)); q = lin(0, 2 * np.pi, 17)[:-1]; wx = w * (1 - u) ** .92 * (1 + .25 * np.exp(-(u / .15) ** 2)) + .001; wy = .016 * (1 - u ** 1.3) + .0008; lens = np.sign(np.sin(q)) * np.abs(np.sin(q)) * (1 - .25 * np.abs(np.cos(q)))
            P = c[:, None] + X * (np.cos(q)[None] * wx[:, None])[..., None] + nrm[:, None] * (lens[None] * wy[:, None])[..., None]; K.grid(P, bone, mat, c.mean(0), th=0, wrap=True, both=True, ridge=[0, .5, .25, .75], wobble=.0004, wear=.7)
    if disc:
        for g in (1, -1):
            c = np.array([.180 if g > 0 else -.176, .192, 1.622]); n = unit(np.array([.95 * g, -.04, .24])); K.add(lathe([(-.030, .040), (-.008, .054), (.000, .056), (.0035, .0565), (.0060, .0545), (.0066, .0520), (.0045, .0500)], n, 40, c), 'clav.L', 'bright', .004, True); K.add(lathe([(.0045, .0505), (.0075, .034), (.0088, .016), (.0092, .0001)], n, 40, c), 'clav.L', trim, .02, True)
            u, v, _ = basis(n); rs = [(.031 if j % 2 == 0 else .0125) * (1 + .10 * np.sin(j * 2.3)) for j in range(12)]; ang = np.arange(12) * np.pi / 6 + .2; ring = np.array([u * np.cos(a) * r + v * np.sin(a) * r for a, r in zip(ang, rs)]); V = np.concatenate([c + n * .0070 + ring, c + n * .0098 + ring * .93, [c + n * .0135]]); j = np.arange(12); k = (j + 1) % 12; K.add((V, np.concatenate([np.stack([j, k, 12 + k, 12 + j], -1), np.stack([12 + j, 12 + k, np.full(12, 24), np.full(12, -1)], -1)]), np.random.default_rng(3).random((24, 4, 2)) * .02), 'clav.L', 'bright', .004, True)
# ---------- arms ----------
def arm_soft(V):
    """Mail sleeve: chest - upper arm - forearm, blending round the joints"""
    W = np.zeros((len(V), 7)); names = ['chest', 'pauld.L', 'uarm.L', 'farm.L', 'pauld.R', 'uarm.R', 'farm.R']
    for g, o in ((1, 1), (-1, 4)):
        S = V * [1, g, 1]; a, b, c = D['uarm.L'], D['farm.L'], D['hand.L']; m = V[:, 1] * g > 0; d1, d2 = unit(b - a), unit(c - b); t = (S - a) @ d1; e = sm((S - b) @ unit(d1 + d2), -.05, .05); s = sm(t, -.10, .05); s2 = sm(t, -.02, .11); W[m, 0] = (1 - s)[m]; W[m, o] = (s * (1 - s2))[m]; W[m, o + 1] = (s * s2 * (1 - e))[m]; W[m, o + 2] = (s2 * e)[m]
    return names, W / W.sum(1, keepdims=True)
def sleeve(K, mat='mail', grow=0.):
    a, b, c = D['uarm.L'], D['farm.L'], D['hand.L']; pts = np.array([a + [0, -.10, .055], a + [0, -.035, .025], a + (b - a) * .18, a + (b - a) * .45, a + (b - a) * .78, b, b + (c - b) * .25, b + (c - b) * .6, b + (c - b) * .9]); rad = np.array([(.085, .075), (.108, .088), (.103, .082), (.082, .072), (.071, .066), (.064, .060), (.053, .049), (.046, .043), (.038, .037)]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]); u = lin(0, L[-1], 90); C = spline(u, list(zip(L, pts.tolist()))); R = spline(u, list(zip(L, rad.tolist()))) + grow; C = np.apply_along_axis(lambda q: np.convolve(np.pad(q, 6, 'edge'), np.ones(13) / 13, 'valid'), 0, C); d = unit(np.gradient(C, axis=0)); th = np.radians(lin(-180, 180, 57))[:-1]; X = unit(np.array([1., 0, 0]) - d * d[:, :1]); Y = np.cross(d, X); fold = .0045 * np.sin(u[:, None] * 62 + 1.6 * np.sin(th * 1 + 1) + np.cos(th * 2)) * sm(u[:, None], .1, .2) * (.5 + .5 * np.cos(th + .8))
    P = C[:, None] + X[:, None] * ((R[:, :1] + fold) * np.cos(th))[..., None] + Y[:, None] * ((R[:, 1:] + fold) * np.sin(th))[..., None]; K.grid(P, None, mat, a + (b - a) * .5, th=0, wrap=True, both=True, soft=arm_soft, wobble=.0025, edge=.02)
def voider(K, mat='mail'):
    """Mail that closes the armhole: from the edge of breast and back plate to a ring round the upper arm; seen when the arm is raised"""
    a, b = D['uarm.L'], D['farm.L']; d = unit(b - a); X = np.array([1., 0, 0]); Y = np.cross(d, X); Y = Y * np.sign(Y[1]); th = np.radians(lin(90, 50, 20)); zf = np.minimum(1.692 - .012 * np.cos(th) - .235 * sm(th, np.radians(52), np.radians(88)), 1.665) - .012; F = torso(zf, th, .001); zb = np.minimum(1.705 - .012 * np.cos(th) - .245 * sm(th, np.radians(52), np.radians(86)), 1.665) - .012; B = torso(zb, np.pi - th, -.004)
    L = np.concatenate([F, B[::-1], F[:1]]); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]); k = lin(0, 1, 81)[:-1]; A = np.stack([np.interp(k * s[-1], s, L[:, i]) for i in range(3)], 1); q = -np.pi / 2 + k * 2 * np.pi; R = a + d * .115 + X * (np.cos(q) * .100)[:, None] + Y * (np.sin(q) * .082)[:, None]; v = lin(0, 1, 18)[:, None]
    P = A[None] + (R - A)[None] * v[..., None]; c = A.mean(0) + (R.mean(0) - A.mean(0)) * v; o = P - c[:, None]; o = o / np.maximum(1e-6, np.linalg.norm(o, axis=-1, keepdims=True)); P = P - o * (np.sin(np.pi * v) * (-.012 + .004 * np.sin(7 * q + 2.5 * v) + .002 * np.sin(17 * q - 4 * v)))[..., None]
    def soft(V): S = V * [1, 0, 1] + np.abs(V) * [0, 1, 0]; near = lambda L: np.sqrt(((S[:, None] - L[None]) ** 2).sum(-1).min(1)); p, r = near(A), near(R); w = p / (p + r + 1e-9); w = .45 * w + .55 * sm(w); l = V[:, 1] > 0; return ['chest', 'uarm.L', 'uarm.R'], np.stack([1 - w, w * l, w * ~l], 1)
    K.grid(P, None, mat, a, th=0, wrap=True, both=True, soft=soft, wobble=.0015, edge=.02)
def armR(rx, ry=None, cx=0., cy=0.): ry = rx if ry is None else ry; return lambda t, th: (rx(t, th) if callable(rx) else rx, ry(t, th) if callable(ry) else ry, cx, cy)
def vambrace(K, mat='steel', trim='steel'):
    b, c = D['farm.L'], D['hand.L']; th = np.radians(lin(-180, 180, 57))[:-1] + 1.2; r = lambda t, h: .0625 - .013 * t + .016 * np.exp(-((t - .16) / .10) ** 2) + .008 * sm(t, .80, .98); T = lin(.16, .97, 26)
    K.grid(limb(b, c, T, th, armR(r, lambda t, h: r(t, h) * .97)), 'farm.L', mat, b + (c - b) * .5, wrap=True, both=True, bead='tb', br=.0036, dents=3, ridge=[0, .5], rivets=[('b', 9, .012), ('t', 8, .012)], rr=.0042)
    r2 = lambda t, h: .0685 + .013 * sm(t, .42, .17); th2 = cols(118, 33) + np.radians(100); U = lin(0, 1, 12)[:, None]; e = np.abs(th2 - np.radians(100)) / np.radians(118); T2 = (.115 + .05 * e) + ((.52 - .13 * e ** 1.5) - (.115 + .05 * e)) * U; K.grid(limb(b, c, T2, th2, armR(r2)), 'farm.L', mat, b + (c - b) * .3, both=True, bead='tb', br=.003, ridge=[np.argmin(abs(th2 - np.radians(100))) / (len(th2) - 1)], rivets=[('b', 4, .014)], dents=1)
    band(K, b, c, .125, lambda t, h: .068, 'farm.L', .020)
def couter(K, mat='steel'):
    a, b, c = D['uarm.L'], D['farm.L'], D['hand.L']; d = unit(unit(b - a) + unit(c - b)); th0 = np.radians(125); th = cols(112, 41) + th0; e = np.clip(np.abs(th - th0) / np.radians(112), 0, 1); up = .118 * (1 - e) ** .8 + .045 * e ** .6 * (e < 2) - .012 * np.exp(-((e - .35) / .2) ** 2); dn = .082 - .040 * e; u = lin(0, 1, 23)[:, None]; s = -up + (up + dn) * u; r = .073 + .014 * np.exp(-(s / .035) ** 2) * np.exp(-(e / .5) ** 2) + .004 * np.exp(-np.abs(s) / .012) - .10 * np.abs(s) * .25; P = limb(b, b + d, s, th, armR(lambda t, h: r, lambda t, h: r))
    K.grid(P, 'couter.L', mat, b, both=True, bead='tb', br=.0034, dents=2, ridge=[np.argmin(abs(th - th0)) / (len(th) - 1)], rivets=[('l', 2, .012), ('r', 2, .012)])
    band(K, a, b, .80, lambda t, h: .0735, 'uarm.L', .022, 'leather')
def band(K, a, b, t, r, bone, w, mat='leather', buckle=0., both=True, cx=0., cy=0., sx=1.):
    """A leather strap round a limb, with a steel buckle at the angle `buckle`"""
    L = np.linalg.norm(np.asarray(b) - a); th = np.radians(lin(-180, 180, 41))[:-1]; T = t + lin(-.5, .5, 4) * w / L; P = limb(a, b, T, th, armR(lambda q, h: r(q, h) * sx, r, cx, cy)); K.grid(P, bone, mat, P.reshape(-1, 3).mean(0), th=.0035, wrap=True, both=both, wobble=.0012, edge=np.array([.002, .004, .004, .004, .004, .002])[:, None])
    p = limb(a, b, np.array([t, t + .01]), np.array([buckle, buckle + .1]), armR(lambda q, h: r(q, h) * sx + .004, lambda q, h: r(q, h) + .004, cx, cy)); o, ax, tg = p[0, 0], unit(p[1, 0] - p[0, 0]), unit(p[0, 1] - p[0, 0]); q = [(-1, -1), (-1, 1), (1, 1), (1, -1)]; ring = [o + ax * i * w * .62 + tg * j * w * .55 for i, j in q]; ring = [ring[k] + (ring[(k + 1) % 4] - ring[k]) * f for k in range(4) for f in (.08, .5, .92)]; K.add(tube_path(ring, .0024, True, 6), bone, 'bright', .004, both)
def hand(K, mat='steel', glove='glove'):
    """Gauntlet: cuff and lames on the back, four fingers and a thumb whose bones close"""
    h, f1, f2, f3 = D['hand.L'], D['fing1.L'], D['fing2.L'], D['fing3.L']; d = unit(f1 - h); A = unit(np.array([1., 0, 0]) - d[0] * d); B = np.cross(d, A); B = B if B[1] > 0 else -B; L = np.linalg.norm(f1 - h); fa = unit(D['hand.L'] - D['farm.L'])
    s = lin(-.02, L + .004, 14); q = np.radians(lin(-180, 180, 29))[:-1]; wa = np.interp(s, [-.02, .02, .07, L], [.034, .037, .050, .052]); wb = np.interp(s, [-.02, .02, .07, L], [.029, .024, .021, .015]); o = np.interp(s, [-.02, .02, .07, L], [0, .003, .006, .003]); P = h + s[:, None, None] * d + (pw(np.cos(q), .8)[None] * wa[:, None])[..., None] * A + (pw(np.sin(q), .8)[None] * wb[:, None] + o[:, None])[..., None] * B; K.grid(P, 'hand.L', glove, h + d * .06, th=0, wrap=True, both=True, edge=.02, wobble=.001)
    th = np.radians(lin(-180, 180, 45))[:-1]; T = lin(-.060, .022, 12); R = lambda t, z: .054 + .012 * sm(-t, -.02, .06) + .0; c0 = h + fa * 0; P = limb(h, h + fa, T, th, armR(lambda t, z: R(t, z) * 1.02, R)); K.grid(P, 'hand.L', mat, h, wrap=True, both=True, bead='tb', br=.0032, ridge=[.25], rivets=[('t', 8, .010)], rr=.004)
    for i, (s0, s1) in enumerate(((.012, .050), (.040, .078), (.068, L + .010))):    # lames on the back of the hand
        a = np.radians(lin(8, 172, 25)); u = lin(0, 1, 7)[:, None]; s = s0 + (s1 + (.006 * np.sin(a * 4 - np.pi / 2) if i == 2 else 0) - s0) * u; w = np.interp(s, [0, .03, .07, L], [.042, .045, .054, .056]); H = np.interp(s, [0, .03, .07, L], [.036, .033, .031, .025]) + .004 * u + .002 * np.sin(a) ** 8; P = h + s[..., None] * d + (np.cos(a) * w)[..., None] * A + (np.sin(a) ** .55 * H)[..., None] * B; K.grid(P, 'hand.L', mat, h + d * .05 - B * .02, th=.0022, both=True, bead='b', br=.002, rivets=[('l', 2, .008), ('r', 2, .008)] if i < 2 else [(.75, .2), (.75, .4), (.75, .6), (.75, .8)], rr=.0034)
    J = [f1, f2, f3, f3 + unit(f3 - f2) * .030]; bones = ['fing1.L', 'fing2.L', 'fing3.L']
    for j, (off, k, r) in enumerate(((.039, .94, .0125), (.0135, 1.06, .0132), (-.0125, 1.0, .0128), (-.0375, .82, .0115))):
        for i in range(3):
            a, b = J[i] + A * off * (1 - .05 * i), J[i + 1] + A * off * (1 - .05 * (i + 1)); b = a + (b - a) * (k if i == 2 else 1); dd = unit(b - a); l = np.linalg.norm(b - a); rr = r * (1 - .07 * i); BB = unit(B - (B @ dd) * dd); AA = np.cross(dd, BB)
            u = np.array([-.35, -.15, 0, .5, 1, 1.15, 1.3]) if i == 2 else np.array([-.25, -.1, 0, .5, 1, 1.08, 1.16]); wr = np.array([.45, .85, 1, .98, .95, .75, .35]); u, wr = (np.append(u, 1.34), np.append(wr, .02)) if i == 2 else (u, wr); q = np.radians(lin(-180, 180, 13))[:-1]; P = a + (u * l)[:, None, None] * dd + ((np.cos(q) * wr[:, None])[..., None] * AA + (np.sin(q) * wr[:, None])[..., None] * BB) * rr * .93; K.grid(P, bones[i], glove, (a + b) / 2, th=0, wrap=True, both=True, edge=.02, wobble=0)
            q = np.radians(lin(-8, 188, 15)); u = lin(0, 1, 8)[:, None]; s = (-.22 + u * (1.17 if i < 2 else 1.42)) * l; end = sm(u, .72, 1) * .55 if i == 2 else 0; H = rr * 1.10 + .0022 + .0028 * np.exp(-((s / l + .02) / .16) ** 2) - end * rr; P = a + s[..., None] * dd + ((np.cos(q) * H)[..., None] * AA + ((np.sin(q) * H * 1.06) + .0016 * np.exp(-((q - np.pi / 2) / .12) ** 2))[..., None] * BB); K.grid(P, bones[i], mat, (a + b) / 2 - BB * .004, th=.0014, both=True, wobble=.0003, wear=1.6, ridge=[.5])
def thumb(K, mat='steel', glove='glove', shut=False):
    """Thumb with two plates; shut: closed over the fingers and stiff with the hand (see thumbs.py)"""
    h, f1 = D['hand.L'], D['fing1.L']; d = unit(f1 - h); A = unit(np.array([1., 0, 0]) - d[0] * d); B = np.cross(d, A); B = B if B[1] > 0 else -B
    if shut: TJ = [f1 + d * s * 1.08 + A * w - B * p for s, w, p in ((-.072, .034, .014), (-.042, .046, .046), (-.012, .036, .0765), (.009, .014, .0815))]; parts = [(0, 'hand.L', .0158), (1, 'hand.L', .0154), (2, 'hand.L', .0142)]; side = unit(A * .6 - B * .8)
    else: t1, t2 = D['thumb1.L'], D['thumb2.L']; t1 = t1 - B * .012 + A * .004; t2 = t2 - B * .012 + A * .004; TJ = [t1, t2, t2 + unit(t2 - t1) * .030]; parts = [(0, 'thumb1.L', .0162), (1, 'thumb2.L', .0140)]; side = unit(A * .8 + B * .6)
    for i, bone, rr in parts:
        last = i == len(parts) - 1; a, b = TJ[i], TJ[i + 1]; dd = unit(b - a); l = np.linalg.norm(b - a); BB = unit(side - (side @ dd) * dd); AA = np.cross(dd, BB); q = np.radians(lin(-180, 180, 15))[:-1]; u = np.array([-.35, -.15, 0, .5, 1, 1.15, 1.28]); wr = np.array([.5, .9, 1.05, 1, .92, .75, .35]); u, wr = np.append(u, 1.31), np.append(wr, .02); P = a + (u * l)[:, None, None] * dd + ((np.cos(q) * wr[:, None])[..., None] * AA + (np.sin(q) * wr[:, None])[..., None] * BB) * rr; K.grid(P, bone, glove, (a + b) / 2, th=0, wrap=True, both=True, edge=.02, wobble=0)
        q = np.radians(lin(-5, 185, 17)); u = lin(0, 1, 9)[:, None]; s = (-.2 + u * (1.15 + .22 * last)) * l; H = rr * 1.06 + .003 + .003 * np.exp(-((s / l) / .16) ** 2) - (sm(u, .7, 1) * .5 * rr if last else 0); P = a + s[..., None] * dd + (np.cos(q) * H)[..., None] * AA + (np.sin(q) * H * 1.05)[..., None] * BB; K.grid(P, bone, mat, (a + b) / 2 - BB * .004, th=.0016, both=True, wobble=.0003, wear=1.5, ridge=[.5])
def thumbs_(who, col, rig, mat, scale=(1, 1, 1), make=None):
    import thumbs
    for shut in (False, True): K = Kit(31 + shut, scale); make(K, shut) if make else thumb(K, mat, shut=shut); o = K.build(who + ('.thumbshut' if shut else '.thumb'), col, rig); thumbs.switch(o, rig, shut)
# ---------- the Dark knight's gauntlets (round 5) ----------
def digit(K, a, b, BB, r, bone, plates, tip=False, cop=True, glove='glove', mat='steel', back=.30):
    """One finger bone: leather all round, overlapping plates over back and sides (each lifts at its far end over the next), a small cup over the joint it starts from"""
    dd = unit(b - a); l = np.linalg.norm(b - a); BB = unit(BB - (BB @ dd) * dd); AA = np.cross(dd, BB); q = np.radians(lin(-180, 180, 15))[:-1]; u = np.array([-.28, -.12, 0, .5, .92, 1.1, 1.24]); wr = np.array([.6, .92, 1.0, .97, .97, .86, .5]); u, wr = (np.append(u, 1.29), np.append(wr, .02)) if tip else (u, wr)
    P = a + (u * l)[:, None, None] * dd + ((np.cos(q) * wr[:, None])[..., None] * AA + (np.sin(q) * wr[:, None])[..., None] * BB) * r * .95; K.grid(P, bone, glove, (a + b) / 2, th=0, wrap=True, both=True, edge=.02, wobble=0)
    def plate(s0, s1, h0, h1, arc=24, close=0., bulge=0., point=0.):
        q = np.radians(lin(-arc, 180 + arc, 21)); u = lin(0, 1, 9)[:, None]; mid = np.exp(-((q - np.pi / 2) / .55) ** 2); s = s0 + (s1 + point * mid - s0) * u; H = r + h0 + (h1 - h0) * u ** 1.4 + bulge * np.exp(-((u - .5) / .24) ** 2) * (.35 + .65 * mid); H = H * (1 - close * sm(u, .55, 1) ** 1.6) + .0015 * np.exp(-((q - np.pi / 2) / .11) ** 2) * (1 - close * u)
        K.grid(a + s[..., None] * dd + (np.cos(q) * H)[..., None] * AA + (np.sin(q) * H * 1.04)[..., None] * BB, bone, mat, (a + b) / 2 - BB * .004, th=.0013, both=True, wobble=.0003, wear=1.7, ridge=[.5])
    m = lin(-90, 90, 9); c = np.cos(np.radians(m)) * r * 1.0 + 1e-4; K.grid(a + (np.sin(np.radians(m)) * r)[:, None, None] * dd + ((np.cos(q)[None] * c[:, None])[..., None] * AA + (np.sin(q)[None] * c[:, None])[..., None] * BB) - BB * r * .06, bone, glove, a, th=0, wrap=True, both=True, edge=.02, wobble=0)          # leather over the joint, seen between the plates when it bends
    e = np.linspace(.10 if cop else -back, 1.0, plates + 1)
    for i in range(plates): last = i == plates - 1; plate((e[i] - .10) * l, (e[i + 1] + (.30 if tip and last else .04)) * l, .0008, .0036, close=.62 if tip and last else 0, point=.003)
    if cop: plate(-.0125, .0125, .0030, .0034, arc=30, bulge=.0034)
CURL = ((-.07, -.04, -.03), (.0, .0, .0), (.07, .05, .03), (.10, .05, .03)); SPLAY = (.045, .01, -.02, -.06)          # index to little finger: no two bend alike
def hand_axes():
    h, f1 = D['hand.L'], D['fing1.L']; d = unit(f1 - h); A = unit(np.array([1., 0, 0]) - d[0] * d); B = np.cross(d, A); return h, d, A, B if B[1] > 0 else -B, np.linalg.norm(f1 - h)
def fingers():
    """Rest joints of the four fingers of the left hand: (4, 4, 3). Knuckles lie on an arch, lengths differ"""
    h, d, A, B, L = hand_axes(); f = [D['fing%d.L' % i] for i in (1, 2, 3)]; e = [f[1] - f[0], f[2] - f[1], unit(f[2] - f[1]) * .029]; out = []
    for (a, s, b, k), c, sp in zip(((.0405, -.003, .001, .98), (.0138, .004, .004, 1.08), (-.0128, .0, .003, 1.02), (-.0375, -.011, -.002, .83)), CURL, SPLAY):
        p = f[0] + A * a + d * s + B * b; J = [p]; t = 0.
        for i in range(3):
            t += c[i]; v = e[i] * k; x, y, z = v @ d, v @ A, v @ B; x, z = x * np.cos(t) + z * np.sin(t), z * np.cos(t) - x * np.sin(t); y = y + x * sp * (1 - .3 * i); p = p + d * x + A * y + B * z; J.append(p)
        out.append(J)
    return np.array(out)
def finger_bones(rig):
    """Every finger gets its own joints: children of the hand that copy the turn of the common finger bones (fing1..3), so all existing motion works and every joint stays closed"""
    J = fingers(); bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT'); E = rig.data.edit_bones
    for s, g in (('.L', 1), ('.R', -1)):
        e = E.new('cuff' + s); e.head = D['hand' + s]; e.tail = D['hand' + s] + np.array([0, .06, 0]); e.roll = 0; e.parent = E['hand' + s]
        for j in range(4):
            for i in range(3): e = E.new(f'f{j}{i}{s}'); e.head = J[j, i] * [1, g, 1]; e.tail = J[j, i] * [1, g, 1] + np.array([0, .06, 0]); e.roll = 0; e.parent = E[f'f{j}{i - 1}{s}' if i else 'hand' + s]; e.use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT')
    for s in ('.L', '.R'):
        for j in range(4):
            for i in range(3): c = rig.pose.bones[f'f{j}{i}{s}'].constraints.new('COPY_ROTATION'); c.target = rig; c.subtarget = f'fing{i + 1}{s}'
        c = rig.pose.bones['cuff' + s].constraints.new('COPY_ROTATION'); c.target = rig; c.subtarget = 'farm' + s; c.influence = .92          # the bell cuff stays over the forearm when the wrist bends
def gauntlet(K, mat='steel', glove='glove'):
    """Bell cuff, wrist lame, fluted back plate, knuckle plate with four bosses, four fingers with overlapping plates over dark leather"""
    h, d, A, B, L = hand_axes(); J = fingers(); at = lambda s, x, y: h + np.asarray(s)[..., None] * d + np.asarray(x)[..., None] * A + np.asarray(y)[..., None] * B
    # leather hand: full palm, ball of the thumb
    s = np.concatenate([lin(-.034, -.016, 3), lin(-.005, L + .008, 15)]); q = np.radians(lin(-180, 180, 33))[:-1]; k = [-.034, -.016, .02, .05, .08, L, L + .008]; wa = np.interp(s, k, [.042, .041, .038, .046, .052, .053, .046])[:, None]; wb = np.interp(s, k, [.040, .038, .027, .025, .023, .017, .010])[:, None]; o = np.interp(s, k, [0, 0, .002, .004, .005, .003, .002])[:, None]; C, S_ = pw(np.cos(q), .85)[None], pw(np.sin(q), .85)[None]; ball = .015 * np.exp(-((s[:, None] - .048) / .026) ** 2) * np.clip(-S_, 0, 1) * np.clip(.35 + C, 0, 1); K.grid(at(np.broadcast_to(s[:, None], (len(s), len(q))), C * wa, S_ * (wb + ball) + o), 'hand.L', glove, h + d * .05, th=0, wrap=True, both=True, edge=.02, wobble=.001)
    # cuff
    th = np.radians(lin(-180, 180, 53))[:-1]; T = np.concatenate([lin(-.078, -.02, 8), lin(-.012, .024, 9)])[:, None]; r = np.interp(T, [-.078, -.045, -.012, .008, .030], [.0628, .0628, .0632, .0545, .0475]); T2 = T - .014 * np.clip(np.sin(th), 0, 1) ** 2 * sm(-T, .03, .078); fa = unit(h - D['farm.L']); along = lambda t: np.minimum(t, 0)[..., None] * (fa - d); K.grid(along(T2 + 0 * th) + at(T2 + 0 * th, r * np.cos(th) * 1.02, r * np.sin(th) * np.interp(T, [-.01, .03], [1, .80]) + .003 * sm(T, -.03, .02)), 'cuff.L', mat, h, wrap=True, both=True, bead='tb', br=.0028, ridge=[.75], rivets=[('t', 10, .009)], rr=.0036, dents=3)
    v = lin(0, 1, 5)[:, None]; tr = -.064 + .016 * v ** 1.5; rr_ = .0615 - .014 * v; K.grid(along(tr + 0 * th) + at(tr + 0 * th, rr_ * np.cos(th) * 1.02, rr_ * np.sin(th)), 'cuff.L', glove, h - d * .03, th=0, wrap=True, both=True, edge=.02, wobble=.001)          # padded lining: closes the gap between cuff and forearm
    # wrist lame, back plate with three flutes, knuckle plate
    a = np.radians(lin(-14, 194, 41)); ca, sa = np.cos(a), np.sin(a); arch = np.sign(sa) * np.abs(sa) ** .62
    def back(s0, s1, h0, h1, **k2):
        u = lin(0, 1, 12)[:, None]; s = s0 + (s1 - s0) * u; w = np.interp(s, [0, .03, .07, L, L + .02], [.043, .046, .0545, .0580, .0555]); H = np.interp(s, [0, .03, .07, L, L + .02], [.0345, .0335, .0325, .0265, .0215]); lift = h0 + (h1 - h0) * u; x = ca * (w + lift); fl = sum(np.exp(-((x - c * (.55 + .45 * u)) / .0040) ** 2) for c in (.027, .0005, -.026)) * k2.pop('flute', 0) * np.sin(np.pi * np.clip(u * .9 + .1, 0, 1)); K.grid(at(s + 0 * ca, x, arch * (H + lift) + .001 + fl * (sa > 0)), 'hand.L', mat, h + d * .05 - B * .02, th=.0020, both=True, br=.0018, **k2)
    arc = .010 * np.clip(sa, 0, 1); back(.014, .046 + arc * .5, -.001, .003, bead='b', rivets=[('l', 2, .008), ('r', 2, .008)], rr=.003); back(.034 + 0 * arc, L - .020 + arc * .5, -.0005, .0032, flute=.0034, bead='b', dents=3, rivets=[('l', 3, .009), ('r', 3, .009)], rr=.003)
    u = lin(0, 1, 13)[:, None]; x = ca * (.0635 - .0055 * u ** 2); edge = np.interp(ca * .0635, [-.0635, -.052, -.0375, -.0128, .0138, .0405, .055, .0635], [-.026, -.013, -.004, .007, .011, .004, -.007, -.020]); s = (L - .030 + arc * .4) + (.043 + edge - arc * .4) * u; H = np.interp(s, [L - .03, L, L + .012, L + .026], [.0345, .0325, .0270, .0190]); boss = sum(np.exp(-((x - c) / .0085) ** 2 - ((s - L - o) / .0095) ** 2) for c, o in ((.0405, -.003), (.0138, .004), (-.0128, 0), (-.0375, -.011))) * .0068; K.grid(at(s, x, arch * H + .001 + boss * (sa > 0)), 'hand.L', mat, h + d * .09 - B * .02, th=.0020, both=True, wear=1.3, bead='b', br=.0014)
    for j, r in enumerate((.0132, .0138, .0132, .0117)):
        for i in range(3): digit(K, J[j, i], J[j, i + 1], B, r * (1 - .06 * i), f'f{j}{i}.L', (2, 1, 1)[i], tip=i == 2, cop=i > 0)
def gauntlet_thumb(K, shut):
    """The thumb in the same style: stretched, or closed over the fingers (thumbs.py shows one of them)"""
    h, d, A, B, L = hand_axes(); f1 = D['fing1.L']
    if shut: J = [f1 + d * s * 1.08 + A * w - B * p for s, w, p in ((-.072, .034, .014), (-.042, .046, .046), (-.012, .036, .0785), (.009, .014, .0835))]; bones = ['hand.L'] * 3; side = unit(A * .6 - B * .8)
    else: t1, t2 = [D[x] - B * .012 + A * .004 for x in ('thumb1.L', 'thumb2.L')]; J = [h + d * .012 + A * .018 - B * .010, t1, t2, t2 + unit(t2 - t1) * .031]; bones = ['hand.L', 'thumb1.L', 'thumb2.L']; side = unit(A * .8 + B * .6)
    for i in range(3): digit(K, J[i], J[i + 1], side, (.0172, .0160, .0146)[i], bones[i], (1, 2, 1)[i], tip=i == 2, cop=i > 0, back=.15)
# ---------- belt, tassets, skirt ----------
def belt(K):
    th = np.radians(lin(-180, 180, 129))[:-1]; f = lambda z, t: torso(1.25, t, .019) * [1, 1, 0] + np.stack([0 * z, 0 * z, z], -1); K.grid(between_rows(np.full(128, 1.198), np.full(128, 1.288), th, 9, f), 'fauld', 'leather', (0, 0, 1.24), th=.006, wrap=True, wobble=.0022)
    for z in (1.206, 1.280): K.add(tube_path(torso(np.full(128, 1.25), th, .0205) * [1, 1, 0] + [0, 0, z], .0016, True, 6), 'fauld', 'leather', .0)
    x0 = torso(np.array([1.25]), np.array([0.]), .024)[0, 0]; w, h, r = .050, .053, .0088; ring = []
    for cx, cz, a0 in ((w, h, 0), (-w, h, 90), (-w, -h, 180), (w, -h, 270)): ring += [(cx - np.sign(cx) * .012 + .012 * np.cos(np.radians(a)), cz - np.sign(cz) * .012 + .012 * np.sin(np.radians(a))) for a in lin(a0, a0 + 90, 5)]
    ring = np.array([(x0 + .006 - .10 * abs(y) ** 1.5, y, 1.243 + z) for y, z in ring]); K.add(tube_path(ring, r, True, 10, flat=.62), 'fauld', 'bright', .004); K.add(tube_path([(x0 + .010, -w, 1.243), (x0 + .016, -.01, 1.244), (x0 + .013, w + .006, 1.243)], [.0062, .0055, .0040], False, 10), 'fauld', 'bright', .004)
    for y in (.078, .098): K.add(tube_path([(x0 - .001 - .15 * y ** 1.5 + .002, y, 1.243 + s * .050) for s in lin(-1, 1, 7)], .007, False, 8, flat=.4), 'fauld', 'leather', .004)
    for y in (.13, .155, -.08, -.105, -.13): K.add(dome(torso(np.array([1.25]), np.array([np.arcsin(y / .235) * .92]), .0245)[0] * [1, 1, 0] + [0, 0, 1.243], np.array([1., y * 2.4, 0]), .0048), 'fauld', 'bright', .004)
    K.add(tube_path([(-.142, y, 1.243 + z) for y, z in ((-.024, -.036), (.024, -.036), (.024, .036), (-.024, .036))], .004, True, 6), 'fauld', 'bright', .004)
HIP = table([(1.23, .222, .192, -.122, 2.3, .03), (1.17, .248, .200, -.140, 2.3, .03), (1.08, .275, .212, -.165, 2.25, .025), (.98, .300, .224, -.188, 2.2, .02), (.88, .322, .234, -.206, 2.2, .015), (.80, .335, .240, -.218, 2.2, .01)])
def tassets(K, mat='steel', trim='steel', lames=((1.215, 1.128, 'fauld', .0), (1.160, 1.050, 'pelvis', .010), (1.085, .965, 'tasset.L', .020), (1.000, .885, 'tasset.L', .030))):
    for i, (z0, z1, bone, dz) in enumerate(lames):
        th = np.radians(lin(40 - 2 * i, 146 + 1.5 * i, 49)); e = (th - th[0]) / (th[-1] - th[0]); u = lin(0, 1, 13)[:, None]; low = z1 + .035 * (1 - e) ** 2 - .030 * np.sin(np.pi * np.clip(e, 0, 1)) - .016 * np.exp(-((e - .52) / .07) ** 2) + .02 * e ** 4 - .022 * np.exp(-((e - .06) / .05) ** 2); top = z0 + 0 * e; z = top + (low - top) * u; T = np.broadcast_to(th, z.shape); q = HIP(z) + (np.array([1, 1, -1, 0, 0.]) * (.002 + .0045 * i + (.012 if i else -.006) * u ** 2)[..., None]); x, y = section(q, T); keel = .006 * np.exp(-np.abs(e - .52) / .05) * u; P = np.stack([x, y + keel, z], -1)
        K.grid(P, bone, mat, (.02, .08, z0 - .05), th=.003, both=True, bead='blr', br=.0034, ridge=[.52], rivets=[('l', 3, .016), ('r', 3, .016)] + ([('t', 5, .02)] if i == 0 else []), dents=3)
def skirt_soft(V):
    f = sm(-V[:, 2], -1.13, -.80); back = sm(V[:, 0], .02, -.08); f = f * (.92 - .34 * back); l = sm(V[:, 1], -.13, .13); p = 1 - f; return ['pelvis', 'thigh.L', 'thigh.R'], np.stack([p, f * l, f * (1 - l)], 1)
def skirt(K, mat='mail', front=.655, back=.745, sides=.76, jag=0., top=1.235):
    th = np.radians(lin(-180, 180, 193))[:-1]; c = np.cos(th); zb = np.where(c > 0, sides + (front - sides) * sm(c, .45, .86), sides + (back - sides) * sm(-c, .40, .72)) - .006 * np.cos(th * 9) - jag * np.abs(((th * 14 / np.pi) % 2) - 1); u = lin(0, 1, 60)[:, None]; z = top + (zb - top) * u; T = np.broadcast_to(th, z.shape); q = HIP(z) + np.array([-1, -1, 1, 0, 0.]) * (.012 + .016 * sm(z, 1.2, .85) * np.where(c > 0, 1, .7))[..., None]; x, y = section(q, T); d = sm(z, 1.15, .75); f = (.013 * np.sin(T * 8 + .6 * np.sin(3 * T)) + .006 * np.sin(T * 17 + 2 + z * 6)) * d; r = np.hypot(x, y); P = np.stack([x + f * x / r, y + f * y / r, z], -1); K.grid(P, None, mat, (0, 0, 1.), th=.005, wrap=True, soft=skirt_soft, wobble=.003, edge=.02)
# ---------- legs ----------
def leg_soft(V):
    W = np.zeros((len(V), 7)); names = ['pelvis', 'thigh.L', 'shin.L', 'foot.L', 'thigh.R', 'shin.R', 'foot.R']; mid = sm(V[:, 1], -.03, .03)
    for g, o in ((1, 1), (-1, 4)):
        S = V * [1, g, 1]; m = mid if g > 0 else 1 - mid; h = sm(-(S - D['thigh.L']) @ np.array([0, -.12, 1]), -.09, .10); k = sm(-(S[:, 2] - D['shin.L'][2]), -.06, .06); f = sm(-(S[:, 2] - D['foot.L'][2]), -.05, .02); W[:, 0] += m * (1 - h); W[:, o] = m * h * (1 - k); W[:, o + 1] = m * h * k * (1 - f); W[:, o + 2] = m * h * k * f
    return names, W
def cuisse(K, mat='steel'):
    a, b = D['thigh.L'], D['shin.L']; th = cols(116, 45) + .25; q = lambda t, *v: np.interp(t, [.3, .5, .7, .9], v); r = lambda t, h: (q(t, .130, .119, .105, .084), q(t, .140, .130, .113, .094), q(t, .029, .031, .019, .001), q(t, -.010, -.006, -.003, 0)); u = lin(0, 1, 24)[:, None]; e = np.abs(th - .25) / np.radians(116); T = (.27 + .06 * e) + (.815 - .27 - .06 * e) * u; K.grid(limb(a, b, T, th, r), 'thigh.L', mat, a + (b - a) * .5, both=True, bead='tblr', br=.0034, dents=5, ridge=[np.argmin(abs(th - .25)) / (len(th) - 1)], rivets=[('l', 5, .014), ('r', 5, .014)])
    for t in (.55, .74): band(K, a, b, t, lambda z, h, t=t: float(r(t, 0)[1]) - .003, 'thigh.L', .026, buckle=2.6, cx=float(r(t, 0)[2]), cy=float(r(t, 0)[3]), sx=float((r(t, 0)[0] - .003) / (r(t, 0)[1] - .003)))
def poleyn(K, mat='steel', trim='red', big=1.):
    a, b, c = D['thigh.L'], D['shin.L'], D['foot.L']; d = unit(unit(b - a) + unit(c - b)); th0 = .10; th = cols(108, 45) + th0; e = np.abs(th - th0) / np.radians(108); up = (.072 + .040 * np.exp(-(e / .30) ** 1.4)) * big - .030 * sm(e, .6, 1); dn = (.066 + .046 * np.exp(-(e / .28) ** 1.3)) * big - .026 * sm(e, .6, 1); u = lin(0, 1, 27)[:, None]; s = -up + (up + dn) * u; bul = .026 * np.exp(-((s + .004) / .050) ** 2) * np.exp(-(e / .62) ** 4); r = .091 + bul + .008 * np.exp(-np.abs(th - th0) / .10) + .006 * u ** 6 + .006 * (1 - u) ** 6; P = limb(b, b + d, s, th, lambda t, h: (r, r * .98, .006, .001)); K.grid(P, 'poleyn.L', mat, b, th=.0035, both=True, bead='tb', beadmat=trim, br=.0052, dents=2, ridge=[np.argmin(abs(th - th0)) / (len(th) - 1)], rivets=[('l', 3, .012), ('r', 3, .012)])
    if trim == 'red':                                          # red band inside the rim, as on the drawing
        for f0, f1 in ((.020, .085), (.915, .980)): v = lin(f0, f1, 5)[:, None]; s2 = -up + (up + dn) * v; m = slice(1, -1); r2 = .091 + .026 * np.exp(-((s2 + .004) / .050) ** 2) * np.exp(-(e / .62) ** 4) + .008 * np.exp(-np.abs(th - th0) / .10) + .006 * v ** 6 + .006 * (1 - v) ** 6 + .0016; K.grid(limb(b, b + d, s2[:, m], th[m], lambda t, h: (r2[:, m], r2[:, m] * .98, .006, .001)), 'poleyn.L', 'red', b, th=.0012, both=True, wobble=0)
    band(K, b, b + d, .035, lambda q, h: .088, 'poleyn.L', .024, buckle=2.4); band(K, b, b + d, -.045, lambda q, h: .089, 'poleyn.L', .024, buckle=2.2)
def shinR(g=0.): return table([(0, .083, .083, -.020, .004), (.18, .086, .086, -.026, .010), (.36, .084, .084, -.030, .012), (.6, .069, .070, -.026, .010), (.82, .054, .055, -.014, .004), (1.0, .056, .054, -.008, .003)])
def greave(K, mat='steel', straps=True):
    b, c = D['shin.L'], D['foot.L']; S = shinR(); th = np.unique(np.round(np.concatenate([np.radians(lin(-180, 180, 65))[:-1], [-.02, 0, .02]]), 5)); T = lin(.205, .955, 40)
    def r(t, h): q = S(t); e = .008 * np.exp(-np.abs(h) / .09) + .007 * sm(t, .28, .20) + .007 * sm(t, .88, .96); return q[..., 0] + e, q[..., 1] + e, q[..., 2], q[..., 3]
    K.grid(limb(b, c, T, th, r), 'shin.L', mat, b + (c - b) * .5, wrap=True, both=True, bead='tb', br=.0036, dents=9, ridge=[np.argmin(abs(th)) / len(th), .25, .75], rivets=[('t', 10, .014), ('b', 8, .012)], wobble=.0015)
    for t, bk in ((.27, 1.9), (.60, 2.1), (.885, 1.8)) if straps else (): q = S(np.array([t]))[0]; band(K, b, c, t, lambda z, h, q=q: q[1] + .0065, 'shin.L', .024, buckle=bk, cx=q[2], cy=q[3], sx=(q[0] + .0065) / (q[1] + .0065))
FX, FN = unit(np.array([.118, .033, 0])), unit(np.array([-.033, .118, 0])); FO = D['foot.L'] * [1, 1, 0]
FOOT = table([(-.0855, .004, .034, 0), (-.081, .028, .076, 0), (-.066, .045, .106, 0), (-.045, .050, .130, 0), (0, .056, .150, 0), (.05, .058, .128, 0), (.10, .063, .098, .002), (.15, .066, .078, .003), (.20, .060, .062, .001), (.24, .044, .047, -.004), (.262, .022, .034, -.008), (.270, .004, .022, -.010)])
def foot(s, al, g=0.):
    """al 0 (outer side, on the ground) .. pi (inner side), over the top"""
    s, al, g = np.broadcast_arrays(np.asarray(s, float), al, np.asarray(g, float)); g = g[..., None]; q = FOOT(s); return FO + FX * s[..., None] + FN * (q[..., 2:] + (q[..., :1] + g) * pw(np.cos(al), .62)[..., None]) + np.array([0, 0, 1.]) * ((q[..., 1:2] + g) * np.abs(np.sin(al))[..., None] ** .72 + .010)
def sabaton(K, mat='steel'):
    s = np.concatenate([lin(-.0848, -.06, 6), lin(-.05, .24, 24), lin(.245, .2698, 7)]); al = lin(0, np.pi, 25)
    def soft(V): f = (V * [1, 1, 1] - FO) @ FX if V[:, 1].mean() > 0 else (V * [1, -1, 1] - FO) @ FX; e = '.L' if V[:, 1].mean() > 0 else '.R'; k = sm(f, .09, .15); return ['foot' + e, 'toe' + e], np.stack([1 - k, k], 1)
    K.grid(foot(s[:, None], al[None], -.004), None, 'glove', FO + FX * .08 + [0, 0, .02], th=0, both=True, soft=soft, edge=.02)
    for z0, z1, g, s0, s1 in ((0, .012, .005, -.090, .275), (0, .022, .004, -.088, -.022)):            # sole and heel
        n = 40; ss = s0 + (s1 - s0) * (.5 - .5 * np.cos(lin(0, np.pi, n))); q = FOOT(np.clip(ss, -.0849, .2699)); w = np.clip(q[:, 0] + g, .004, .1); w[[0, -1]] = .006; o = q[:, 2]; pts = np.concatenate([FO + FX * ss[:, None] + FN * (o + w)[:, None], (FO + FX * ss[:, None] + FN * (o - w)[:, None])[::-1]]); m = len(pts); V = np.concatenate([pts + [0, 0, z0], pts + [0, 0, z1]]); j = np.arange(m); k = (j + 1) % m; F = [np.stack([j, k, m + k, m + j], -1)]; i = np.arange(n - 1); F += [np.stack([i, i + 1, m - 2 - i, m - 1 - i], -1), np.stack([i + 1, i, m - 1 - i, m - 2 - i], -1) + m]; F = np.concatenate(F); K.add((V, F, np.random.default_rng(2).random((len(F), 4, 2)) * .05), None, 'leather', .006, True, soft=soft)
    def lame(s0, s1, bone, g, cut=.22, tip=0., bead='b', n=33): al = lin(cut, np.pi - cut, n); al = np.unique(np.concatenate([al, [np.pi / 2 - .03, np.pi / 2, np.pi / 2 + .03]])); u = lin(0, 1, 9)[:, None]; mid = np.exp(-np.abs(al - np.pi / 2) / .5); a, b = s0, s1 + tip * mid; S = a + (b - a) * u - .030 * (1 - np.sin(al)) * (1 if s1 < .2 else 0); gg = g + .0045 * u + .004 * np.exp(-np.abs(al - np.pi / 2) / .10); K.grid(foot(np.clip(S, -.0845, .2695), al, gg), bone, mat, FO + FX * (s0 + s1) / 2 + [0, 0, .01], th=.0028, both=True, bead=bead, br=.003, ridge=[np.argmin(abs(al - np.pi / 2)) / (len(al) - 1)], dents=1, rivets=[('l', 2, .012), ('r', 2, .012)], rr=.0042)
    al = lin(.10, np.pi - .10, 33); S = lin(-.0845, .012, 16)[:, None]; K.grid(foot(np.broadcast_to(S, (16, 33)), al, .005), 'foot.L', mat, FO + [0, 0, .03], th=.003, both=True, bead='b', br=.003, dents=2, rivets=[('b', 4, .012)])            # heel
    lame(.000, .062, 'foot.L', .010, .30, .010); lame(.045, .098, 'foot.L', .008, .22, .010); lame(.082, .130, 'sabaton.L', .0065, .16, .008); lame(.114, .164, 'sabaton.L', .005, .12, .008); lame(.148, .200, 'toe.L', .0045, .10, .008)
    al = np.unique(np.concatenate([lin(.06, np.pi - .06, 35), [np.pi / 2]])); S = .176 + (.2695 - .176) * np.sin(lin(0, np.pi / 2, 18))[:, None]; K.grid(foot(np.broadcast_to(S, (18, len(al))), al, .0035), 'toe.L', mat, FO + FX * .22 + [0, 0, .01], th=.003, both=True, dents=3, ridge=[.5])
def ankle(K, mat='steel'):
    b, c = D['shin.L'], D['foot.L']; th = np.radians(lin(-180, 180, 49))[:-1]
    for i, (s0, s1, bone) in enumerate(((-.075, -.020, 'shin.L'), (-.040, .012, 'foot.L'))): T = lin(s0, s1, 7); K.grid(limb(c, c + [0, 0, -1.], T, th, lambda t, h: (.0675 + .009 * sm(t, s0, s1) + .012 * np.maximum(0, np.cos(h)) * i + .002 * i, .0635 + .007 * sm(t, s0, s1) + .002 * i, -.004 + .008 * i, .003)), bone, mat, c, wrap=True, both=True, bead='b', br=.003, wobble=.0008)
# ---------- helmet ----------
SK = table([(1.690, .158, .150, -.142, 2.15, .035), (1.73, .146, .160, -.118, 2.15, .04), (1.80, .1425, .185, -.108, 2.15, .045), (1.88, .142, .196, -.106, 2.15, .045), (1.92, .140, .196, -.103, 2.12, .045)])
POINT = [0.]
def dome_shape(v, th, g=0., zt=2.045):
    """v 0..1 from the brow (z 1.92) to the top"""
    v, th = np.broadcast_arrays(v, th); a = v * np.pi / 2; q = SK(np.full(v.shape, 1.92)) + np.array([1, 1, -1, 0, 0.]) * g; x, y = section(q, th); k = np.cos(a) ** .86 * (1 - POINT[0]) + (1 - v) ** .62 * POINT[0]; zt = zt + .020 * POINT[0]; cx = .045 - .004 * v; return np.stack([cx + (x - .045) * k, y * k, 1.92 + (zt - 1.92 + g) * np.sin(a) ** 1.02], -1)
PIV = np.array([D['visor'][0], .150, D['visor'][2]])
def helmet(K, KV, mat='steel', bright='bright', comb=True):
    th = np.radians(np.unique(np.concatenate([lin(-180, 180, 109)[:-1], lin(60, 74, 9), -lin(60, 74, 9)]))); u = lin(0, 1, 26)[:, None]; low = 1.695 + .025 * np.maximum(0, np.cos(th)); zb = low + (1.904 - low) * sm(-np.abs(th), -np.radians(72), -np.radians(63)); z = 1.92 + (zb - 1.92) * u; T = np.broadcast_to(th, z.shape); x, y = section(SK(z), T); lower = np.stack([x, y, z], -1); v = np.sin(lin(np.pi / 2, 0, 24) ** 1.0)[:, None] ** 1.15 * .985; upper = dome_shape(v, th[None]); P = np.concatenate([upper[:-1], lower])
    K.grid(P, 'head', mat, (.045, 0, 1.88), th=.004, wrap=True, bead='b', br=.0042, dents=10, wobble=.0015, uvcol=0., ridge=[] if comb else [np.argmin(abs(th)) / len(th), 0], rivets=[(.66, k) for k in (.36, .42, .5, .58, .64)] + [(.93, k) for k in (.33, .40, .47, .53, .60, .67)], rr=.0052)
    c = P[0].mean(0); K.add(dome(c + [0, 0, -.004], np.array([0, 0, 1.]), .03, .2), 'head', mat, .02)
    tb = np.radians(lin(-68, 68, 61)); K.grid(np.stack([np.stack(section(SK(np.full(61, z)) + np.array([1, 1, -1, 0, 0]) * (.0045 + .003 * k), tb) + (np.full(61, z),), -1) for z, k in ((1.936, 0), (1.926, .6), (1.915, 1), (1.907, 1))]), 'head', mat, (.045, 0, 1.92), th=.003, wobble=0, bead='b', br=.003)       # brow over the slit
    a = np.concatenate([lin(-.02, 1, 14) , 1 + lin(.06, 1.02, 16)]); mid = []
    for q in a: mid.append(dome_shape(np.array(max(q, 0.)), np.array(0.), .0)[...] if q <= 1 else dome_shape(np.array(2 - q), np.array(np.pi), .0) if q <= 2 else np.array([-.106, 0, 1.92 - (q - 2) * 2.0]))
    mid = np.array(mid); low = [np.array([SK(np.array(z))[2], 0, z]) for z in lin(1.90, 1.78, 6)]; mid = np.concatenate([mid, low]); t = unit(np.gradient(mid, axis=0)); n = unit(np.cross(t, [0, 1., 0])); n = n * np.sign(np.sum(n * (mid - [.045, 0, 1.86]), -1, keepdims=True)); w = np.array([-.0185, -.0145, -.0085, -.0082, -.0060, 0, .0060, .0082, .0085, .0145, .0185]); hh = np.array([.0022, .0036, .0036, .012, .019, .020, .019, .012, .0036, .0036, .0022]); lift = 1 - .85 * sm(lin(0, 1, len(mid)), .30, .18); H = np.where(hh > .005, .0036 + (hh - .0036) * lift[:, None], hh)
    P = mid[:, None] + np.array([0, 1., 0]) * w[None, :, None] + n[:, None] * (H - .24 * w ** 2 * 10)[..., None]; crest = (mid, n)
    if comb: K.grid(P, 'head', mat, (.045, 0, 1.86), th=.002, wobble=.0004, rivets=[(f, s) for f in lin(.04, .97, 12) for s in (.1, .9)], rr=.0040, wear=.8)
    # visor: wedge with a sharp middle, its top edge is the lower side of the one eye slit
    V = table([(1.63, .080, .196, 0, 1.65, .045), (1.68, .122, .222, 0, 1.6, .040), (1.74, .144, .238, 0, 1.6, .035), (1.80, .1525, .246, 0, 1.62, .03), (1.88, .1535, .242, 0, 1.68, .03), (1.95, .1535, .226, 0, 1.85, .03)]); v = np.unique(np.concatenate([lin(-1, 1, 81), [-.012, 0, .012], lin(.60, .70, 8), -lin(.60, .70, 8)])); u = lin(0, 1, 34)[:, None]; TE = lambda z: np.radians(80 + 24 * sm(z, 1.80, 1.865)); a0 = np.abs(v) * np.radians(100); top = 1.884 - .004 * np.abs(v) + .046 * sm(np.abs(v), .625, .675) - .036 * sm(np.abs(v), .80, 1.0); bot = 1.638 + .075 * sm(np.abs(v), 0, 1) ** .8 + .0 * v; z = top + (bot - top) * u; T = v * TE(z); x, y = section(V(z), T); P = np.stack([x + .004 * np.exp(-np.abs(v) / .03), y, z], -1); KV.grid(P, 'visor', mat, (.04, 0, 1.78), th=.0035, bead='tblr', br=.0032, ridge=[np.argmin(abs(v)) / (len(v) - 1)], dents=6, wobble=.0012, rivets=[('l', 4, .016), ('r', 4, .016)] + [(.94, k) for k in (.12, .25, .38, .62, .75, .88)], rr=.0052)
    for g in (1, -1): KV.add(lathe([(-.004, .021), (.004, .021), (.0075, .018), (.0085, .010), (.013, .009), (.0145, .0001)], (0, g, 0), 24, PIV * [1, g, 1] + [0, g * .003, 0]), 'visor', bright, .006)
    return crest
def lining(K):
    """Black inside, so that the slit stays dark"""
    th = np.radians(lin(-180, 180, 61))[:-1]; v = np.sin(lin(np.pi / 2, 0, 12))[:, None] * .985; up = dome_shape(v, th[None], -.008)
    return up
def crest_brush(K, mid, n, count=7000, length=.135, seed=4, mat='crest', t0=.165, t1=.985, spread=.020, thick=.00095, curve=.0):
    """Thousands of stiff bristles standing on the comb; the outline is an even fan, highest over the top of the head"""
    r = np.random.default_rng(seed); m = len(mid); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]); L /= L[-1]; u = t0 + (t1 - t0) * np.sort(r.random(count)); P = np.stack([np.interp(u, L, mid[:, k]) for k in range(3)], 1); N = unit(np.stack([np.interp(u, L, n[:, k]) for k in range(3)], 1)); k = (u - t0) / (t1 - t0); ln = length * np.interp(k, [0, .06, .35, .7, 1], [.80, .92, 1.02, .92, .55]) * (1 + .035 * r.normal(size=count)) * np.where(r.random(count) < .05, 1.06, 1); side = r.normal(size=count) * .35 + r.uniform(-1, 1, count) * .65
    tang = unit(np.cross(N, [0, 1., 0])); d = unit(N + np.array([0, 1., 0]) * (side * .21 + r.normal(size=count) * .035)[:, None] + tang * (r.normal(size=count) * .05)[:, None]); b0 = P + N * .013 + np.array([0, 1., 0]) * (side * .0062)[:, None]; bend = (tang * (r.normal(size=count) * .012)[:, None] + np.array([0, 1., 0]) * (side * .010 + r.normal(size=count) * .006)[:, None] + np.array([0, 0, -1.]) * .004) * (ln / .135)[:, None]; s = lin(0, 1, 5); C = b0[:, None] + d[:, None] * (ln[:, None] * s)[..., None] + bend[:, None] * (s ** 2)[None, :, None]; a = unit(np.cross(d, r.normal(size=(count, 3)))); b = np.cross(d, a); q = np.arange(3) * 2 * np.pi / 3; ring = np.cos(q)[None, :, None] * a[:, None] + np.sin(q)[None, :, None] * b[:, None]; w = thick * np.array([1.1, 1., .95, .8, .35]); V = (C[:, :, None] + ring[:, None] * w[None, :, None, None]).reshape(-1, 3); idx = np.arange(count * 15).reshape(count, 5, 3); A, B = idx[:, :-1], idx[:, 1:]; F = np.stack([A, np.roll(A, -1, 2), np.roll(B, -1, 2), B], -1).reshape(-1, 4)
    K.raw(V, F, np.zeros((len(F), 4, 2)), mat, np.broadcast_to(s[None, :, None], (count, 5, 3)).ravel(), 'head'); K.T[-1] = np.repeat(r.random(count), 15)
