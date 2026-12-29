"""Skin pictures of the men: colour, height (metres) and masks, painted in base-head space so that every landmark stays where it belongs."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, map_coordinates
from men_shape import *
def texels(b, P2, res):
    """Texture pixel -> point of the surface. Returns (mask rows, cols, points)"""
    im = Image.new('I', (res, res), 0); d = ImageDraw.Draw(im); uv = b.UV2 * [res, -res] + [-.5, res - .5]
    for i, q in enumerate(uv): d.polygon([tuple(x) for x in q.tolist()], fill=i + 1, outline=i + 1)
    I = np.asarray(im); r, c = np.nonzero(I); f = I[r, c] - 1; p = np.stack([c, r], 1).astype(np.float32); q = uv[f].astype(np.float32); V = P2[b.F2[f]].astype(np.float32)
    def bary(A, B, C): e, g, h = B - A, C - A, p - A; D = e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]; D = np.where(np.abs(D) < 1e-9, 1e-9, D); u = (h[:, 0] * g[:, 1] - h[:, 1] * g[:, 0]) / D; v = (e[:, 0] * h[:, 1] - e[:, 1] * h[:, 0]) / D; return np.stack([1 - u - v, u, v], 1)
    w1 = bary(q[:, 0], q[:, 1], q[:, 2]); w2 = bary(q[:, 0], q[:, 2], q[:, 3]); one = w1.min(1) >= w2.min(1); w1, w2 = [np.clip(w, 0, 1) for w in (w1, w2)]; w1 /= w1.sum(1, keepdims=True); w2 /= w2.sum(1, keepdims=True)
    X = np.where(one[:, None], np.einsum('ij,ijk->ik', w1, V[:, [0, 1, 2]]), np.einsum('ij,ijk->ik', w2, V[:, [0, 2, 3]])); return r, c, X, b.fs2[f]
def strokes(who):
    """(points in (y, z), depth mm, half width mm, bulge) ; mirrored with small differences"""
    age = dict(white=.42, dark=1., king=1.15)[who]; S = []
    def st(q, d, w, mirror=True, bulge=.35, a=None): S.append((np.array(q, float) / 1000, d * (age if a is None else a), w, mirror, bulge))
    for z, L, d in ((37, 36, .35), (47, 42, .5), (57, 43, .5), (67, 38, .4)): st([(-L, z - 3), (-L * .6, z + 1.5), (-L * .2, z - .6), (L * .15, z - .2), (L * .55, z + 1.8), (L, z - 2.5)], d, 1.1, False)
    for z, L, d in ((41, 20, .2), (52, 24, .22), (62, 18, .2)): st([(-L + 6, z), (0, z + 1), (L, z - 1)], d, .7, False)
    st([(5.5, 6), (6.3, 15), (5.0, 26), (6.5, 33)], .9, 1.3, a={'white': .22, 'dark': 1.4, 'king': .7}[who]); st([(10, 12), (11, 20), (12, 27)], .5, 1.1, a={'white': .15, 'dark': 1.2, 'king': .5}[who])
    st([(-8, 3), (0, 2), (8, 3)], .5, .9, False, a={'white': .0, 'dark': 1.2, 'king': .4}[who]); st([(-8, -3), (0, -3.5), (8, -3)], .35, .8, False, a={'white': 0, 'dark': 1.1, 'king': .3}[who])
    for q in ([(51, 3), (57, 8), (63, 14)], [(52, 0), (59, 1.5), (66, 3)], [(51, -3), (58, -6), (64, -10)], [(50, -6), (56, -12), (60, -18)]): st(q, .4, .7)
    st([(14, -8), (20, -14), (30, -17.5), (40, -15), (47, -9)], .75, 1.3, bulge=.8); st([(17, -13), (26, -21.5), (37, -21), (47, -15)], .4, 1.4, bulge=.4)
    for q in ([(20, -11), (28, -13)], [(26, -10.5), (36, -12.5)], [(33, -9), (43, -11)]): st(q, .25, .5)
    st([(18.5, -33), (23, -41), (28.5, -51), (32.5, -61), (35, -71)], 1.25, 1.7, bulge=.5, a=dict(white=.16, dark=1.1, king=1.0)[who]); st([(29, -75), (31.5, -84), (32, -93)], .7, 1.5, a=dict(white=.25, dark=1.2, king=.8)[who])
    st([(-15, -90), (-6, -88.5), (6, -88.5), (15, -90)], .7, 2., False, a=dict(white=.7, dark=1.2, king=.6)[who])
    st([(40, -38), (46, -52), (48, -66)], .45, 1.6, bulge=.2); st([(47, -30), (54, -45), (56, -62)], .3, 1.4, bulge=.2)
    for z in (-137, -150, -163): st([(-45, z + 9), (-20, z), (0, z - 2), (22, z + 1), (45, z + 10)], .5, 1.6, False, a=dict(white=.4, dark=1.3, king=1.)[who])
    return S
def snap(b, q):
    if not hasattr(b, 'yz'): m = b.skin & (b.P[:, 0] > -.075) & ~b.socket; b.yzi = np.nonzero(m)[0]; b.yz = cKDTree(b.P[m][:, 1:])
    d, i = b.yz.query(q, k=4); w = 1 / (d + 1e-5) ** 2; w /= w.sum(1, keepdims=True); return (b.P[b.yzi[i]] * w[:, :, None]).sum(1)
def line(q, step=.0005):
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; n = max(4, int(t[-1] / step)); s = np.linspace(0, t[-1], n); k = Pch(t, q, axis=0) if len(q) > 2 else None; return (k(s) if k else np.stack([np.interp(s, t, q[:, i]) for i in range(q.shape[1])], 1)), s / t[-1]
def folds(b, X, who, wide=1., lowest=0., gain=1., seed=3):
    """Height in metres of all folds at points X (base space)"""
    rng = np.random.default_rng(seed); H = np.zeros(len(X)); 
    for q, d, w, mirror, bulge in strokes(who):
        if d <= 0: continue
        for sd in ((1, -1) if mirror else (1,)):
            L, t = line(q * [sd, 1] + rng.normal(0, .0007, q.shape)); p = snap(b, L); amp = np.minimum(1, np.minimum(t, 1 - t) * 5) * rng.uniform(.75, 1.2); ww = max(w * wide, lowest) * .001; r = ww * 3.6; lo, hi = p.min(0) - r, p.max(0) + r; m = np.nonzero(((X > lo) & (X < hi)).all(1))[0]
            if not len(m): continue
            di, ix = cKDTree(p).query(X[m], distance_upper_bound=r, workers=4); ok = np.isfinite(di); m, di, ix = m[ok], di[ok], ix[ok]; e = (di / ww) ** 2; H[m] += d * .001 * gain * amp[ix] * (-np.exp(-e) + bulge * np.exp(-((di / ww - 1.7) / .9) ** 2))
    return H
_vol = {}
def noise3(X, f, seed, n=0):
    """Smooth band noise, spread about 1; waves of 2 pi / f metres"""
    k = seed % 5
    if k not in _vol: v = gaussian_filter(np.random.default_rng(100 + k).normal(size=(56, 56, 56)).astype(np.float32), 1.15, mode='wrap'); _vol[k] = v / v.std()
    R = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0].astype(np.float32); q = (X.astype(np.float32) @ R.T) * (f * 6.5 / 6.283) + seed * 7.3; return map_coordinates(_vol[k], q.T, order=1, mode='grid-wrap')
def beardzone(P):
    x, y, z = P.T; a = np.abs(y); top = np.interp(a, [0, .022, .032, .045, .058, .066, .08], [-.050, -.050, -.057, -.060, -.052, -.022, -.012]); m = sst(top + .006, top - .008, z) * sst(-.150, -.128, z + .25 * (np.clip(-.03 - x, 0, .1))) * sst(-.095, -.072, x); lip = lipzone(P, 1.10); soul = np.exp(-((a - .016) / .007) ** 2 - ((z + .084) / .006) ** 2) * .6; return m * (1 - lip) * (1 - soul) * (1 - np.exp(-(y / .0028) ** 2 - ((z + .054) / .006) ** 2) * .6)
def stubblezone(P):
    """White's short beard: thick on upper lip, chin and jaw line, thin and soft up the cheeks"""
    x, y, z = P.T; a = np.abs(y); lip = np.exp(-(a / .030) ** 4 - ((z + .058) / .010) ** 2) * (x > 0); jaw = sst(-.056, -.086, z - .010 * sst(.045, .062, a)); chin = np.exp(-(a / .026) ** 4) * sst(-.080, -.090, z); return beardzone(P) * np.clip(.16 + .84 * np.maximum(np.maximum(lip, chin), jaw), 0, 1) * sst(-.030, -.062, z)
def lipzone(P, k=1.):
    x, y, z = P.T; s = np.sqrt(np.clip(1 - (y / (.0265 * k)) ** 2, 0, 1)); hi = -.0712 + (.0076 * k) * s ** .8 * (1 - .10 * np.exp(-(y / .003) ** 2) + .06 * np.exp(-((np.abs(y) - .006) / .003) ** 2)); lo = -.0712 - .0100 * k * s; return sst(hi + .0006, hi - .0009, z) * sst(lo - .0008, lo + .0012, z) * (s > 0) * sst(.0, .012, x)
def scarline(b): # Dark: forehead, over the brow and beside the eye, down the cheek (his right side)
    return snap(b, line(np.array([(-31, 79), (-37, 62), (-40, 45), (-43.5, 28), (-46, 14), (-49, 2), (-45.5, -14), (-42, -22), (-37, -34), (-36, -46), (-39, -60)]) / 1000.)[0])
def cutline(b): return snap(b, line(np.array([(-44.5, -20), (-42.6, -23.5), (-40.2, -26.8), (-38.8, -29.5)]) / 1000.)[0])
def paint(b, P2, who, res, out):
    rng = np.random.default_rng(5); r, c, X, fs = texels(b, P2, res); X = X.astype(np.float32); n = len(X); x, y, z = X.T; a = np.abs(y); A = np.stack([x, a, z], 1); g = lambda cc, rr: gau(A, cc, rr).astype(np.float32); front = sst(-.08, -.03, x)
    ear = np.isin(fs, (3, 4)); inside = np.isin(fs, (7,)); big = noise3(X, 90, 1); mid = noise3(X, 330, 2); fine = noise3(X, 1300, 3); beard = stubblezone(X) if who == 'white' else beardzone(X); lip = lipzone(X, 1.06) * ~ear * ~inside
    red = .55 * g((.008, .046, -.028), (.03, .017, .016)) + .75 * g((.042, 0, -.036), (.016, .014, .013)) + .45 * g((.024, .016, -.04), (.01, .006, .009)) + .8 * ear + .25 * g((.016, 0, -.105), (.02, .018, .012)) + .2 * g((.02, .02, .05), (.03, .04, .02)); sock = g((.010, .031, -.010), (.02, .017, .0075)) + .9 * g((.014, .017, .004), (.012, .006, .009)) + .5 * g((.010, .034, .010), (.02, .018, .006))
    if who == 'white': red = .62 * g((.010, .042, -.030), (.030, .021, .019)) * (.9 + .16 * noise3(X, 260, 41)) + .85 * g((.042, 0, -.036), (.014, .013, .012)) + .55 * g((.026, .013, -.040), (.012, .007, .010)) + .95 * ear + .30 * g((.016, 0, -.105), (.02, .02, .014)) + .14 * g((.018, .02, .05), (.03, .045, .03)); sock = .55 * g((.010, .031, -.011), (.02, .017, .0075)) + .35 * g((.014, .017, .004), (.012, .006, .009)) + .55 * g((.010, .034, .009), (.02, .017, .0055))
    tone, rk, sk, spots = dict(white=((.480, .272, .165), .90, .65, .85), dark=((.60, .385, .295), 1.25, 1.0, .9), king=((.68, .43, .345), 1.7, .75, 1.))[who]; C = np.ones((n, 3), np.float32) * np.array(tone, np.float32)
    mix = lambda C, w, col: C + (np.asarray(col, np.float32) - C) * np.clip(w, 0, 1)[:, None]
    C *= (1 + (.03 if who == 'white' else .025) * big + (.022 if who == 'white' else .028) * mid + (.026 if who == 'white' else .035) * fine)[:, None]; C *= np.stack([1 + 0 * big, 1 - .014 * noise3(X, 200, 7), 1 - .018 * noise3(X, 200, 8)], 1)
    C *= 1 - np.clip(red * rk * (.8 + .25 * mid), 0, 1.4)[:, None] * np.array([.05, .34, .36], np.float32) * .85; C *= 1 - np.clip(sock * sk, 0, 1.3)[:, None] * np.array([.24, .38, .34], np.float32); C *= (1 - (.08 if who == 'white' else .16) * sst(-.115, -.14, z))[:, None]
    if who == 'white':                             # uneven skin that the picture still shows at one millimetre per pixel: blotches, tiny red and pale spots
        f2 = noise3(X, 2300, 42); f3 = noise3(X, 760, 43); C *= (1 + .046 * f2 + .030 * f3)[:, None]; C *= 1 - np.clip(.045 * noise3(X, 1250, 44) + .035 * noise3(X, 430, 45), -.15, .18)[:, None] * np.array([.15, .75, .85], np.float32)
        for q, rad in (((.012, -.047, -.044), .0011), ((.012, .030, -.055), .0009), ((.010, .052, -.026), .0008), ((.02, .021, .043), .0009), ((-.03, .058, -.070), .0012)): p = snap(b, np.array([q[1:]]))[0]; C = mix(C, np.exp(-(np.linalg.norm(X - p, axis=1) / rad) ** 4) * .75, (.20, .11, .075))
    # small veins, freckles, age spots, blotches
    v = np.abs(noise3(X, 900, 11, 14)); C *= 1 - (np.exp(-(v / .05) ** 2) * np.clip(red, 0, 1) * .35 * rk)[:, None] * np.array([.1, .55, .5], np.float32)
    for num, rad, dark in ((int(260 * spots), .0008, .35), (int(60 * spots), .0019, .30), (int(16 * spots), .0036, .22)):
        p = X[rng.integers(0, n, num)]; di, ix = cKDTree(p).query(X, distance_upper_bound=rad * 2, workers=4); ok = np.isfinite(di); q = np.zeros(n, np.float32); jr = rng.uniform(.5, 1.2, num); q[ok] = np.exp(-(di[ok] / (rad * jr[ix[ok]])) ** 4) * rng.uniform(.3, 1, num)[ix[ok]]; C *= 1 - (q * dark)[:, None] * np.array([.55, .85, 1.], np.float32)
    lipc = dict(white=(.350, .142, .105), dark=(.40, .19, .165), king=(.47, .21, .18))[who]; C = mix(C, lip * (.85 if who != 'white' else np.clip(.62 + .12 * noise3(X, 700, 46), 0, 1)), np.array(lipc)); C *= (1 - .09 * lip * noise3(X * np.float32([1, 1, .25]), 2600, 13))[:, None]
    # beard shadow and stubble roots
    bs = dict(white=(.80, (.200, .125, .084)), dark=(.50, (.25, .205, .185)), king=(.0, (.5, .5, .5)))[who]; scalp = scalpzone(X, who) * ~ear; C = mix(C, beard * bs[0] * (np.clip(.95 + .10 * mid + .34 * noise3(X, 3000, 47) + .10 * noise3(X, 900, 48), .1, 1.9) if who == 'white' else (.75 + .25 * mid)), bs[1])
    from men_hair import browmask; C = mix(C, browmask(who)(X) * ~ear * dict(white=.48, dark=.7, king=.1)[who], dict(white=(.175, .105, .062), dark=(.07, .05, .04), king=(.6, .5, .45))[who])
    if who == 'white': C = mix(C, scalp * np.clip(.74 + .10 * noise3(X, 1500, 49), 0, .9), (.150, .086, .045))
    if who == 'dark': C = mix(C, scalp * .30 * (.8 + .3 * mid), (.30, .27, .25)); red2 = np.clip(noise3(X, 60, 21), 0, 1) * (1 - beard); C *= 1 - (red2 * .22)[:, None] * np.array([.1, .8, .8], np.float32)
    if who == 'white': hole = g((.027, .0085, -.044), (.008, .0048, .0055)); C *= (1 - .72 * np.clip(hole * 1.15, 0, 1))[:, None]
    C = mix(C, inside * 1., (.28, .07, .06)); C = mix(C, g((.007, .0205, -.0015), (.004, .003, .002)) * .7 + (.30 if who == 'white' else .55) * lidedge(b, X), (.52, .20, .17))
    # relief: skin cells, pores, folds
    dens = 260000 if res >= 4096 else 120000; face = np.nonzero((x > -.06) & (z > -.13) & ~ear)[0]; p = X[face[rng.integers(0, len(face), dens)]]; t = cKDTree(p); H = np.zeros(n, np.float32); near = np.nonzero((x > -.085))[0]; di, ix = t.query(X[near], k=2, workers=4); d1, d2 = di[:, 0], di[:, 1]; s = .00042; cell = np.exp(-((d2 - d1) / (s * .28)) ** 2); H[near] -= .000028 * cell
    kp = rng.random(dens) < .22; pr = rng.uniform(.5, 1.3, dens); po = kp[ix[:, 0]] * np.exp(-(d1 / (.00016 * pr[ix[:, 0]])) ** 2); zone = (.35 + 1.0 * g((.03, .012, -.03), (.03, .014, .02)) + .7 * g((.012, .04, -.030), (.03, .02, .018)) + .4 * g((.02, .0, .045), (.03, .04, .02)) + .5 * g((.02, 0, -.1), (.03, .03, .015))) * (1 - lip) * dict(white=1.7, dark=1.6, king=1.25)[who]; H[near] -= (.000105 * po * zone[near]).astype(np.float32); C[near] *= (1 - .22 * po * zone[near])[:, None].astype(np.float32)
    H += ((.00011 if who == 'white' else .000045) * noise3(X, 2600, 31) + (.00013 * noise3(X, 1500, 36) if who == 'white' else 0) + .00008 * noise3(X, 900, 32) * dict(white=1.0, dark=1.5, king=1.2)[who] + .00012 * noise3(X, 330, 33) * dict(white=.55, dark=1.2, king=.8)[who]).astype(np.float32); H -= .00016 * lip * np.clip(noise3(X * np.array([1, 1, .18]), 3300, 35), -.2, 1); F = folds(b, X, who, .42, .35, .55); H += F.astype(np.float32); C *= (1 + np.clip(F * 1000 * .5, -.30, .05))[:, None].astype(np.float32)
    rough = (.55 if who == 'white' else .54) - .10 * g((.035, 0, -.02), (.02, .012, .03)) - .08 * g((.02, 0, .045), (.03, .035, .02)) - .05 * g((.012, .045, -.02), (.02, .02, .012)) - .10 * lip + .03 * big + .04 * mid + .03 * beard; rough -= (.07 * g((.02, 0, .045), (.03, .05, .03)) + .06 * g((.036, 0, -.015), (.02, .009, .03)) + .05 * g((.012, .046, -.018), (.02, .02, .012))) if who == 'white' else 0; rough = rough + ((.050 * noise3(X, 2100, 51) + .045 * noise3(X, 800, 52)) if who == 'white' else 0); rough -= dict(white=.0, dark=.06, king=.02)[who]; cut = np.zeros(n, np.float32)
    if who == 'dark':
        q = scarline(b); di, ix = cKDTree(q).query(X, workers=4); wob = .00035 * np.sin(np.arange(len(q)) * .55) + .0003 * np.sin(np.arange(len(q)) * .23 + 1); w = .00085 * (1 + .35 * np.sin(np.arange(len(q)) * .19))[ix] * np.minimum(1, np.minimum(ix, len(q) - ix) / 14 + .25); d = np.abs(di + wob[ix] * .6); core = np.exp(-(d / w) ** 2); halo = np.exp(-(di / .0042) ** 2); C = mix(C, halo * .55, (.50, .16, .13)); C = mix(C, core * .9, (.24, .025, .02)); H += (-.00035 * core + .00055 * np.exp(-((d / w - 1.9) / .8) ** 2) * (.7 + .5 * np.sin(ix * .9))).astype(np.float32); rough -= .14 * core
        for k in range(9): m = X[face[rng.integers(0, len(face))]]; e = rng.normal(size=3); e /= np.linalg.norm(e); q = m + e * np.linspace(-.006, .006, 24)[:, None] * rng.uniform(.4, 1.3); d, _ = cKDTree(q).query(X, distance_upper_bound=.003, workers=4); o = np.exp(-(np.minimum(d, 1) / .0004) ** 2); C = mix(C, o * .4, (.70, .50, .42)); H -= (.00012 * o).astype(np.float32)
    if who == 'white':
        q = cutline(b); di, ix = cKDTree(q).query(X, workers=4); w = .00062 * np.sin(np.clip(ix / (len(q) - 1), .02, .98) * np.pi) ** .6; cut = np.exp(-(di / w) ** 2) + .32 * np.exp(-(di / .0026) ** 2) + .75 * np.exp(-((y + .0388 + .10 * (z + .029) - .0004 * np.sin(z * 520)) / .00042) ** 2) * sst(-.0285, -.0300, z) * sst(-.0425, -.0375, z) * (x > -.03)
    img = lambda v, ch: (np.zeros((res, res) if ch == 1 else (res, res, ch), np.float32))
    def save(name, v, size, kind):
        v = v if v.ndim == 2 else v[:, None]; I = np.tile(np.median(v, 0).astype(np.float32), (res, res, 1)); I[r, c] = v; M = np.zeros((res, res), bool); M[r, c] = 1
        for k in range(6):
            for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)): Q = np.roll(M, sh, ax) & ~M; I[Q] = np.roll(I, sh, ax)[Q]; M |= Q
        if size < res: k = res // size; I = I.reshape(size, k, size, k, -1).mean((1, 3))
        if kind == 'height': Image.fromarray(np.clip((I[:, :, 0] / .004 + .5) * 65535, 0, 65535).astype(np.uint16)).save(out + f'/{who}_{name}.png')
        else: I = np.clip(I, 0, 1); I = np.where(I < .0031308, I * 12.92, 1.055 * I ** (1 / 2.4) - .055) if kind == 'color' else I; Image.fromarray((I * 255 + .5).astype(np.uint8)).save(out + f'/{who}_{name}.png')
    save('color', np.clip(C, .004, .95), res, 'color'); save('height', H, res, 'height'); save('mask', np.stack([rough, cut, np.clip(1.6 * lidedge(b, X) + g((.007, .0205, -.0015), (.006, .005, .004)) + g((.004, .046, .0), (.012, .007, .006)) + hole, 0, 1) if who == 'white' else beard], 1).astype(np.float32), min(res, 2048), 'data')
def lidedge(b, X):
    o = np.zeros(len(X), np.float32)
    for sd, (C, U, Lw) in b.lid0.items():
        d = X - C; r = np.linalg.norm(d, axis=1); m = (r < .0165) & (d[:, 0] > -.002); az = np.arctan2(d[m, 1] * sd, d[m, 0]); el = np.arctan2(d[m, 2], np.hypot(d[m, 0], d[m, 1])); o[m] = np.maximum(np.exp(-((el - np.interp(az, *U)) / .07) ** 2) * .5, np.exp(-((el - np.interp(az, *Lw)) / .07) ** 2))
    return o
HAIRLINE = dict(white=([0, 12, 25, 38, 50, 62, 72, 84, 93, 104, 125, 150, 180], [.0680, .0692, .0725, .0705, .0565, .037, .011, -.022, .004, .004, -.035, -.062, -.070]), dark=([0, 40, 55, 70, 82, 93, 104, 125, 150, 180], [.3, .3, .062, .03, -.022, .004, .004, -.035, -.058, -.064]), king=([0, 35, 48, 60, 70, 82, 93, 104, 125, 150, 180], [.3, .3, .085, .052, .02, -.022, .006, .006, -.035, -.066, -.072]))
def scalpzone(P, who):
    x, y, z = P.T; az = np.degrees(np.arctan2(np.abs(y), x + .075)); h = np.interp(az, *HAIRLINE[who]); h = h + (.0016 * np.sin(az * .19 + 1.2 + (y > 0) * .9) + .0011 * np.sin(az * .53 + (y > 0) * 2.)) * (az < 80) if who == 'white' else h; return sst(h - .003, h + .005, z) * (z > -.10)
