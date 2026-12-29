"""Skin pictures of the men: colour, height (metres) and masks, painted in base-head space so that every landmark stays where it belongs."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, map_coordinates
from brute_shape import *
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
    age = dict(white=.22, dark=1.45, king=2.5)[who]; S = []
    def st(q, d, w, mirror=True, bulge=.35, a=None): S.append((np.array(q, float) / 1000, d * (age if a is None else a), w, mirror, bulge))
    for z, L, d in ((37, 36, .35), (47, 42, .5), (57, 43, .5), (67, 38, .4)): st([(-L, z - 3), (-L * .6, z + 1.5), (-L * .2, z - .6), (L * .15, z - .2), (L * .55, z + 1.8), (L, z - 2.5)], d, 1.1, False)
    for z, L, d in ((41, 20, .2), (52, 24, .22), (62, 18, .2)): st([(-L + 6, z), (0, z + 1), (L, z - 1)], d, .7, False)
    st([(5.5, 6), (6.3, 15), (5.0, 26), (6.5, 33)], .9, 1.3, a={'white': .22, 'dark': 2.6, 'king': 1.5}[who]); st([(10, 12), (11, 20), (12, 27)], .5, 1.1, a={'white': .15, 'dark': 2.2, 'king': 1.1}[who])
    st([(-8, 3), (0, 2), (8, 3)], .5, .9, False, a={'white': .0, 'dark': 2.2, 'king': .4}[who]); st([(-8, -3), (0, -3.5), (8, -3)], .35, .8, False, a={'white': 0, 'dark': 2., 'king': .3}[who])
    for q in ([(51, 3), (57, 8), (63, 14)], [(52, 0), (59, 1.5), (66, 3)], [(51, -3), (58, -6), (64, -10)], [(50, -6), (56, -12), (60, -18)]): st(q, .4, .7)
    st([(14, -8), (20, -14), (30, -17.5), (40, -15), (47, -9)], .75, 1.3, bulge=.8); st([(17, -13), (26, -21.5), (37, -21), (47, -15)], .4, 1.4, bulge=.4)
    for q in ([(20, -11), (28, -13)], [(26, -10.5), (36, -12.5)], [(33, -9), (43, -11)]): st(q, .25, .5)
    st([(18.5, -33), (23, -41), (28.5, -51), (32.5, -61), (35, -71)], 1.25, 2.5 if who == 'dark' else 1.7, bulge=.75 if who == 'dark' else .5, a=dict(white=.16, dark=2.1, king=1.9)[who]); st([(29, -75), (31.5, -84), (32, -93)], .7, 1.5, a=dict(white=.25, dark=2., king=.8)[who])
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
def lipzone(P, k=1.):
    x, y, z = P.T; s = np.sqrt(np.clip(1 - (y / (.0265 * k)) ** 2, 0, 1)); hi = -.0712 + (.0076 * k) * s ** .8 * (1 - .10 * np.exp(-(y / .003) ** 2) + .06 * np.exp(-((np.abs(y) - .006) / .003) ** 2)); lo = -.0712 - .0100 * k * s; return sst(hi + .0006, hi - .0009, z) * sst(lo - .0008, lo + .0012, z) * (s > 0) * sst(.0, .012, x)
def scarline(b): # Dark: forehead, over the brow and beside the eye, down the cheek (his right side)
    return snap(b, line(np.array([(-31, 79), (-37, 62), (-40, 45), (-43.5, 28), (-46, 14), (-49, 2), (-45.5, -14), (-42, -22), (-37, -34), (-36, -46), (-39, -60)]) / 1000.)[0])
def scars(b):
    """Lines of the scar: (points, half width, strength): the long one, branches, an old white-red one on the other cheek"""
    L = lambda q: snap(b, line(np.array(q) / 1000.)[0])
    return [(scarline(b), .00145, 1.), (L([(-44, 26), (-35, 33), (-26, 36), (-19, 43)]), .0008, .85), (L([(-42, -22), (-33, -27), (-27, -37)]), .0009, .9), (L([(-36, -46), (-29, -53), (-24.5, -61)]), .0010, .9), (L([(20, 60), (27, 50), (34, 38), (37, 27)]), .0010, .85), (L([(40, -20), (46, -31), (45, -44), (39, -57), (37, -70)]), .0012, .90), (L([(46, -33), (53, -40), (57, -50)]), .0007, .7)]
def darkskin(b, C, X, beard, scalp, lip, ear, inside, rng):
    """Ruddy, dirty, weathered: blotches, broken veins, brown spots, dark stubble, dirt"""
    x, y, z = X.T; a = np.abs(y); A = np.stack([x, a, z], 1); g = lambda c, r: gau(A, c, r).astype(np.float32); mix = lambda C, w, col: C + (np.asarray(col, np.float32) - C) * np.clip(w, 0, 1)[:, None]; free = (1 - .75 * beard) * ~inside
    n1, n2, n3, n4 = noise3(X, 75, 21), noise3(X, 190, 22), noise3(X, 480, 23), noise3(X, 1500, 24)
    hot = np.clip(.72 * g((.044, 0, -.036), (.017, .016, .014)) + .75 * g((.010, .046, -.030), (.03, .018, .016)) + .85 * ear + .45 * g((.026, 0, .012), (.02, .014, .012)) + .35 * g((.016, 0, -.108), (.02, .02, .010)) + .25 * np.clip(n1, 0, 2) + .16 * np.clip(n2, 0, 2), 0, 1.15) * free
    C = mix(C, hot * (.62 + .14 * n3), (.290, .070, .044)); C = mix(C, np.clip(-n1 * .5 + n2 * .3 - .25, 0, 1) * .35 * free, (.37, .22, .135)); C *= (1 + .06 * n2 + .07 * n3 + .05 * n4)[:, None]
    for f, w, sd, amt in ((420, .055, 31, .55), (820, .07, 32, .55)): v = np.exp(-(noise3(X, f, sd) / w) ** 2) * sst(-.2, .8, noise3(X, 140, sd + 5)); C = mix(C, v * amt * np.clip(hot * 1.3, 0, 1), (.21, .030, .028))
    up = sst(.015, .06, z); sp = sst(1.35, 2.1, noise3(X, 700, 41)) * up * .75 + sst(1.4, 2.2, noise3(X, 330, 42)) * up * .60; C = mix(C, sp, (.17, .085, .045))
    bag = g((.010, .031, -.0135), (.02, .015, .006)) + .8 * g((.012, .016, .001), (.014, .006, .012)) + .5 * g((.010, .036, .010), (.02, .018, .005)); C = mix(C, bag * .78 * ~ear, (.125, .042, .034))
    root = sst(.55, 1.5, noise3(X, 5200, 51)) * .55 + sst(.6, 1.6, noise3(X, 3300, 52)) * .45; C *= (1 - .34 * beard * (.85 + .2 * n2))[:, None]; C = mix(C, beard * root * .95, (.036, .028, .024)); C = mix(C, scalp * (.20 + .55 * root), (.085, .062, .05))
    C = mix(C, sst(.35, .7, g((.028, .0085, -.0452), (.006, .0042, .0022))) * .85, (.030, .009, .007))
    dirt = np.clip(sst(.5, 1.9, n1 * .6 + noise3(X, 260, 61) * .7 + n4 * .25) * .75 + sst(-.105, -.15, z) * .45 + .30 * g((.03, .018, -.044), (.02, .008, .006)), 0, .75); dirt *= (1 - .6 * lip); return mix(C, dirt * .62, (.085, .055, .034))
def cutline(b): return snap(b, line(np.array([(-43, -19), (-41, -24), (-37.5, -30.5), (-36.5, -34)]) / 1000.)[0])
def paint(b, P2, who, res, out):
    rng = np.random.default_rng(5); r, c, X, fs = texels(b, P2, res); X = X.astype(np.float32); n = len(X); x, y, z = X.T; a = np.abs(y); A = np.stack([x, a, z], 1); g = lambda cc, rr: gau(A, cc, rr).astype(np.float32); front = sst(-.08, -.03, x)
    ear = np.isin(fs, (3, 4)); inside = np.isin(fs, (7, 77)); big = noise3(X, 90, 1); mid = noise3(X, 330, 2); fine = noise3(X, 1300, 3); beard = beardzone(X); lip = lipzone(X, 1.06) * ~ear * ~inside
    red = .55 * g((.008, .046, -.028), (.03, .017, .016)) + .75 * g((.042, 0, -.036), (.016, .014, .013)) + .45 * g((.024, .016, -.04), (.01, .006, .009)) + .8 * ear + .25 * g((.016, 0, -.105), (.02, .018, .012)) + .2 * g((.02, .02, .05), (.03, .04, .02)); sock = g((.010, .031, -.010), (.02, .017, .0075)) + .9 * g((.014, .017, .004), (.012, .006, .009)) + .5 * g((.010, .034, .010), (.02, .018, .006))
    tone, rk, sk, spots = dict(white=((.45, .265, .165), .75, .5, .30), dark=((.262, .124, .073), 1.25, 1.0, 1.5), king=((.43, .225, .150), 2.6, .75, 1.))[who]; C = np.ones((n, 3), np.float32) * np.array(tone, np.float32)
    mix = lambda C, w, col: C + (np.asarray(col, np.float32) - C) * np.clip(w, 0, 1)[:, None]
    C *= (1 + .025 * big + .028 * mid + .03 * fine)[:, None]; C *= np.stack([1 + 0 * big, 1 - .014 * noise3(X, 200, 7), 1 - .018 * noise3(X, 200, 8)], 1)
    C *= 1 - np.clip(red * rk * (.8 + .25 * mid), 0, 1.4)[:, None] * np.array([.05, .34, .36], np.float32) * .85; C *= 1 - np.clip(sock * sk, 0, 1.3)[:, None] * np.array([.24, .38, .34], np.float32); C *= (1 - .16 * sst(-.115, -.14, z))[:, None]
    # small veins, freckles, age spots, blotches
    v = np.abs(noise3(X, 900, 11, 14)); C *= 1 - (np.exp(-(v / .05) ** 2) * np.clip(red, 0, 1) * .35 * rk)[:, None] * np.array([.1, .55, .5], np.float32)
    for num, rad, dark in ((int(260 * spots), .0008, .35), (int(60 * spots), .0019, .30), (int(16 * spots), .0036, .22)):
        p = X[rng.integers(0, n, num)]; di, ix = cKDTree(p).query(X, distance_upper_bound=rad * 2, workers=4); ok = np.isfinite(di); q = np.zeros(n, np.float32); jr = rng.uniform(.5, 1.2, num); q[ok] = np.exp(-(di[ok] / (rad * jr[ix[ok]])) ** 4) * rng.uniform(.3, 1, num)[ix[ok]]; C *= 1 - (q * dark)[:, None] * np.array([.55, .85, 1.], np.float32)
    lipc = dict(white=(.44, .175, .145), dark=(.21, .080, .060), king=(.42, .15, .12))[who]; C = mix(C, lip * (.55 if who == 'dark' else .85), np.array(lipc)); C *= (1 - .09 * lip * noise3(X * np.float32([1, 1, .25]), 2600, 13))[:, None]
    # beard shadow and stubble roots
    bs = dict(white=(.34, (.27, .14, .09)), dark=(.88, (.078, .054, .043)), king=(.0, (.5, .5, .5)))[who]; scalp = scalpzone(X, who) * ~ear; C = mix(C, np.minimum(.92, beard * bs[0] * (.85 + .25 * mid)), bs[1])
    from brute_hair import browmask; C = mix(C, browmask(who)(X) * ~ear * dict(white=.45, dark=.62, king=.1)[who], dict(white=(.13, .075, .04), dark=(.030, .021, .016), king=(.6, .5, .45))[who])
    if who == 'white': C = mix(C, scalp * .75, (.14, .08, .04))
    if who == 'dark': C = darkskin(b, C, X, beard, scalp, lip, ear, inside, rng)
    if who == 'king':
        C = mix(C, (g((.010, .031, -.0215), (.02, .016, .0038)) * .5 + g((.012, .016, .001), (.014, .006, .012)) * .4) * ~ear, (.25, .095, .085))
        rosy = np.clip(1.0 * g((.010, .045, -.030), (.03, .020, .018)) + .9 * g((.042, 0, -.036), (.017, .016, .014)) + .35 * g((.018, .02, .045), (.03, .03, .02)) + .6 * ear, 0, 1) * (.75 + .22 * mid); C = mix(C, rosy * .78, (.46, .115, .092)); v = np.exp(-(noise3(X, 760, 32) / .07) ** 2) * sst(-.2, .8, noise3(X, 140, 37)); C = mix(C, v * .45 * rosy, (.30, .05, .05)); C = mix(C, sst(.35, .6, g((.0, -.052, .055), (.03, .0042, .0062))) * (y < 0) * .7, (.20, .09, .055))
    C = mix(C, inside * 1., (.095, .022, .018) if who == 'dark' else (.28, .07, .06)); C = mix(C, g((.007, .0205, -.0015), (.004, .003, .002)) * .7 + .55 * lidedge(b, X), (.52, .20, .17))
    # relief: skin cells, pores, folds
    dens = 260000 if res >= 4096 else 120000; face = np.nonzero((x > -.06) & (z > -.13) & ~ear)[0]; p = X[face[rng.integers(0, len(face), dens)]]; t = cKDTree(p); H = np.zeros(n, np.float32); near = np.nonzero((x > -.085))[0]; di, ix = t.query(X[near], k=2, workers=4); d1, d2 = di[:, 0], di[:, 1]; s = .00042; cell = np.exp(-((d2 - d1) / (s * .28)) ** 2); H[near] -= (.000060 if who == 'dark' else .000028) * cell
    kp = rng.random(dens) < .22; pr = rng.uniform(.5, 1.3, dens); po = kp[ix[:, 0]] * np.exp(-(d1 / (.00016 * pr[ix[:, 0]])) ** 2); zone = (.35 + 1.0 * g((.03, .012, -.03), (.03, .014, .02)) + .7 * g((.012, .04, -.030), (.03, .02, .018)) + .4 * g((.02, .0, .045), (.03, .04, .02)) + .5 * g((.02, 0, -.1), (.03, .03, .015))) * (1 - lip) * dict(white=.8, dark=3.2, king=1.25)[who]; H[near] -= (.000105 * po * zone[near]).astype(np.float32); C[near] *= (1 - np.minimum(.6, .22 * po * zone[near]))[:, None].astype(np.float32)
    H += ((.00012 if who == 'dark' else .000045) * noise3(X, 2600, 31) + .00008 * noise3(X, 900, 32) * dict(white=.6, dark=2.6, king=1.2)[who] + .00012 * noise3(X, 330, 33) * dict(white=.3, dark=2.6, king=.8)[who]).astype(np.float32); H -= .00016 * lip * np.clip(noise3(X * np.array([1, 1, .18]), 3300, 35), -.2, 1); F = folds(b, X, who, .42, .35, .55); H += F.astype(np.float32); C *= (1 + np.clip(F * 1000 * dict(white=.5, dark=1.1, king=.7)[who], -.55, .05))[:, None].astype(np.float32)
    rough = .54 - .10 * g((.035, 0, -.02), (.02, .012, .03)) - .08 * g((.02, 0, .045), (.03, .035, .02)) - .05 * g((.012, .045, -.02), (.02, .02, .012)) - .10 * lip + .03 * big + .04 * mid + .03 * beard; rough -= dict(white=.0, dark=.12, king=.02)[who]; cut = np.zeros(n, np.float32)
    if who == 'dark':
        for q, wd, st in scars(b):
            di, ix = cKDTree(q).query(X, workers=4); nn = len(q); i = np.arange(nn); wob = .0005 * np.sin(i * .55) + .0004 * np.sin(i * .23 + 1); w = (wd * (1 + .35 * np.sin(i * .19) + .2 * np.sin(i * .71)) * np.minimum(1, np.minimum(i, nn - i) / 14 + .25))[ix]; d = np.abs(di + wob[ix] * .5); core = np.exp(-(d / w) ** 2); lipp = np.exp(-((d / w - 2.0) / .8) ** 2); halo = np.exp(-(di / (wd * 3.4)) ** 2) * (.8 + .25 * mid)
            C = mix(C, halo * .80 * st, (.30, .050, .036)); C = mix(C, lipp * .50 * st * (.6 + .4 * np.sin(ix * .9)), (.40, .11, .08)); C = mix(C, core * .97 * st, (.070, .005, .005)); H += st * (-.00085 * core + .00080 * lipp * (.7 + .5 * np.sin(ix * .9))).astype(np.float32); rough = rough - .16 * core * st
        for k in range(9): m = X[face[rng.integers(0, len(face))]]; e = rng.normal(size=3); e /= np.linalg.norm(e); q = m + e * np.linspace(-.006, .006, 24)[:, None] * rng.uniform(.4, 1.3); d, _ = cKDTree(q).query(X, distance_upper_bound=.003, workers=4); o = np.exp(-(np.minimum(d, 1) / .0004) ** 2); C = mix(C, o * .5, (.50, .30, .23)); H -= (.0002 * o).astype(np.float32)
    if who == 'white':
        q = cutline(b); di, ix = cKDTree(q).query(X, workers=4); w = .00075 * np.sin(np.clip(ix / (len(q) - 1), .02, .98) * np.pi) ** .6; cut = np.exp(-(di / w) ** 2) + .32 * np.exp(-(di / .0026) ** 2) + .9 * np.exp(-((y + .0368 - .0008 * np.sin(z * 900)) / .0006) ** 2) * sst(-.034, -.036, z) * sst(-.056, -.050, z) * (x > -.03) * sst(-.06, -.04, z + .008)
    img = lambda v, ch: (np.zeros((res, res) if ch == 1 else (res, res, ch), np.float32))
    def save(name, v, size, kind):
        v = v if v.ndim == 2 else v[:, None]; I = np.tile(np.median(v, 0).astype(np.float32), (res, res, 1)); I[r, c] = v; M = np.zeros((res, res), bool); M[r, c] = 1
        for k in range(6):
            for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)): Q = np.roll(M, sh, ax) & ~M; I[Q] = np.roll(I, sh, ax)[Q]; M |= Q
        if size < res: k = res // size; I = I.reshape(size, k, size, k, -1).mean((1, 3))
        if kind == 'height': Image.fromarray(np.clip((I[:, :, 0] / .004 + .5) * 65535, 0, 65535).astype(np.uint16)).save(out + f'/{who}_{name}.png')
        else: I = np.clip(I, 0, 1); I = np.where(I < .0031308, I * 12.92, 1.055 * I ** (1 / 2.4) - .055) if kind == 'color' else I; Image.fromarray((I * 255 + .5).astype(np.uint8)).save(out + f'/{who}_{name}.png')
    save('color', np.clip(C, .004, .95), res, 'color'); save('height', H, res, 'height'); save('mask', np.stack([rough, cut, beard], 1).astype(np.float32), min(res, 2048), 'data')
def lidedge(b, X):
    o = np.zeros(len(X), np.float32)
    for sd, (C, U, Lw) in b.lid0.items():
        d = X - C; r = np.linalg.norm(d, axis=1); m = (r < .0165) & (d[:, 0] > -.002); az = np.arctan2(d[m, 1] * sd, d[m, 0]); el = np.arctan2(d[m, 2], np.hypot(d[m, 0], d[m, 1])); o[m] = np.maximum(np.exp(-((el - np.interp(az, *U)) / .07) ** 2) * .5, np.exp(-((el - np.interp(az, *Lw)) / .07) ** 2))
    return o
HAIRLINE = dict(white=([0, 12, 25, 38, 50, 62, 72, 84, 93, 104, 125, 150, 180], [.0745, .0755, .079, .077, .062, .040, .012, -.022, .004, .004, -.035, -.062, -.070]), dark=([0, 40, 55, 70, 82, 93, 104, 125, 150, 180], [.3, .3, .062, .03, -.022, .004, .004, -.035, -.058, -.064]), king=([0, 35, 48, 60, 70, 82, 93, 104, 125, 150, 180], [.3, .3, .085, .052, .02, -.022, .006, .006, -.035, -.066, -.072]))
def scalpzone(P, who):
    x, y, z = P.T; az = np.degrees(np.arctan2(np.abs(y), x + .075)); h = np.interp(az, *HAIRLINE[who]); return sst(h - .003, h + .005, z) * (z > -.10)
