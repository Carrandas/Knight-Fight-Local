"""Hair, crowns and dresses of the ladies. Everything in rest pose, character axes."""
from lady_parts import *
from lady_face import *
import bpy
Z0 = EYE[2]; HC = np.array([.028, 0, Z0 + .035])                              # middle of the skull
def noise1(t, seed, k=4):
    r = np.random.default_rng(seed); return sum(np.sin(t * (1 + i * .83) * 2 * np.pi + r.uniform(0, 6.3)) / (1 + i * .7) for i in range(k)) / 2
def dirv(az, el): return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
class Skull:
    """Distance of the skin from the middle of the skull by direction, as a table"""
    def __init__(s, V, F):
        k = np.nonzero(V[:, 2] > 1.42)[0]; m = np.zeros(len(V), bool); m[k] = True; f = F[m[F].all(1)]; B = bvh(V, f); s.az = np.linspace(-np.pi, np.pi, 145); s.el = np.linspace(-1.2, np.pi / 2, 70); s.R = np.zeros((70, 145))
        for i, e in enumerate(s.el):
            for j, a in enumerate(s.az):
                d = dirv(a, e); p, _ = ray(B, HC + d * .4, -d, .4); s.R[i, j] = np.linalg.norm(p - HC) if p is not None else np.nan
        s.R = np.where(np.isfinite(s.R), s.R, np.nanmean(s.R)); ear = (np.abs(np.abs(s.az)[None, :] - 1.75) < .55) & (np.abs(s.el[:, None] + .25) < .45); c = np.cos(s.az); s.smooth_ears(ear)
    def smooth_ears(s, ear):
        R = s.R.copy(); 
        for i in range(len(s.el)):
            for sg in (-1, 1): q = ear[i] & (s.az * sg > 0); j = np.nonzero(q)[0]; R[i, j] = np.minimum(R[i, j], np.interp(j, [j[0] - 1, j[-1] + 1], [R[i, j[0] - 1], R[i, j[-1] + 1]])) if len(j) else R[i, j]
        up = sst(-.62, -.38, s.el)[:, None]; s.R0, s.R = s.R, R + (np.maximum(s.R, R) - R) * up
    def r(s, az, el):
        az = (np.asarray(az) + np.pi) % (2 * np.pi) - np.pi; x = np.interp(az, s.az, range(145)); y = np.interp(el, s.el, range(70)); i, j = np.minimum(y.astype(int), 68), np.minimum(x.astype(int), 143); a, b = y - i, x - j; R = s.R; return (R[i, j] * (1 - a) + R[i + 1, j] * a) * (1 - b) + (R[i, j + 1] * (1 - a) + R[i + 1, j + 1] * a) * b
    def p(s, az, el, h): return HC + dirv(az, el) * (s.r(az, el) + h)[..., None]
def hairline(az):
    """Lowest elevation at which hair grows, by side angle from the front"""
    a = np.abs((az + np.pi) % (2 * np.pi) - np.pi); return np.interp(a, [0, .30, .55, .78, .95, 1.15, 1.35, 1.6, 1.9, 2.2, 2.6, 3.15], [.435, .395, .255, .05, -.12, -.27, -.36, -.06, -.25, -.52, -.70, -.74])
def bez(P, t):
    """Smooth curves through control points P (n, k, 3) at t (m,)"""
    k = P.shape[1]; q = np.concatenate([2 * P[:, :1] - P[:, 1:2], P, 2 * P[:, -1:] - P[:, -2:-1]], 1); x = t * (k - 1); i = np.minimum(x.astype(int), k - 2); f = (x - i)[None, :, None]; a, b, c, d = q[:, i], q[:, i + 1], q[:, i + 2], q[:, i + 3]; return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - 3 * c + d - a) * f ** 3)
def clump(S, rng, n, power=1.2, amount=.75, wave=.0, waves=7., tipkeep=1.):
    """Strands gather into locks: S (hairs, points, 3)"""
    N, m = S.shape[:2]; lead = rng.choice(N, n, replace=False); key = np.concatenate([S[:, m // 5], S[:, m // 2]], 1); L = key[lead]; own = np.zeros(N, int)
    for i in range(0, N, 4000): own[i:i + 4000] = ((key[i:i + 4000, None] - L[None]) ** 2).sum(-1).argmin(1)
    t = np.linspace(0, 1, m); w = amount * sst(.04, .45, t) * (rng.uniform(.6, 1.1, N).clip(0, 1))[:, None]; C = S[lead][own]; out = S + (C - S) * w[..., None]
    if wave:
        ln = np.linalg.norm(np.diff(S[lead], axis=1), axis=-1).sum(1)[own]; ph = (L[:, 4] * 26 + L[:, 3] * 30 + rng.normal(0, .8, n))[own] + rng.normal(0, .22, N); fr = waves * rng.uniform(.88, 1.12, n)[own] * ln; a = wave * rng.uniform(.6, 1.35, n)[own]; env = sst(.10, .55, t)[None] * (1 - .25 * t[None]); side = np.stack([np.cos(ph * 3) * .6, np.ones(N), np.zeros(N)], 1); d2 = np.stack([np.ones(N), np.zeros(N), np.zeros(N)], 1)
        out = out + (a[:, None] * env * np.sin(2 * np.pi * fr[:, None] * t[None] + ph[:, None]))[..., None] * side[:, None] + (a[:, None] * env * .7 * np.cos(2 * np.pi * fr[:, None] * t[None] + ph[:, None]))[..., None] * d2[:, None]
    return out, own
def fly(S, rng, amt, share=.08):
    """Loose hairs"""
    N, m = S.shape[:2]; t = np.linspace(0, 1, m); k = np.where(rng.random(N) < share, rng.uniform(1.5, 5, N), rng.uniform(.10, .5, N)); a = np.cumsum(rng.normal(0, 1, (N, m, 3)), 1); a = a - a[:, :1]; a = np.concatenate([a[:, :1]] * 3 + [a] + [a[:, -1:]] * 3, 1); a = sum(a[:, i:i + m] * w_ for i, w_ in enumerate((.06, .12, .2, .24, .2, .12, .06))); a = a - a[:, :1]; return S + a * (k[:, None] * amt * t[None] ** .7)[..., None] / np.sqrt(m) 
def two(S, rng, big, small, amount, wave, waves):
    """Locks and, inside them, thin wisps; returns strands and a tint per hair that belongs to its lock and wisp"""
    N = len(S); S, own = clump(S, rng, big, amount=amount, wave=wave, waves=waves); m = S.shape[1]; lead = rng.choice(N, small, replace=False); key = np.concatenate([S[:, m // 3], S[:, int(m * .7)]], 1).astype(np.float32); L = key[lead]; o2 = np.zeros(N, int)
    for i in range(0, N, 1000): o2[i:i + 1000] = ((key[i:i + 1000, None] - L[None]) ** 2).sum(-1).argmin(1)
    t = np.linspace(0, 1, m); w = .90 * sst(.01, .20, t) * rng.uniform(.5, 1.1, N).clip(0, 1)[:, None]; S = S + (S[lead][o2] - S) * w[..., None]; return S, np.clip(.50 + .20 * rng.normal(size=big)[own] + .42 * rng.normal(size=small)[o2] + rng.normal(0, .12, N), 0, 1)
def princess_hair(b, back, front):
    """back(y, z), front(y, z): the x of the dress' back and front surface"""
    F_ = b.fast; rng = b.rng; sk = Skull(b.V, b.Fq); n = 14000 if not F_ else 6000; m = 30; t = np.linspace(0, 1, m); mS = 46; tS = np.linspace(0, 1, mS); az = rng.uniform(-np.pi, np.pi, n * 3); el = np.arcsin(rng.uniform(-.75, 1, n * 3)); ok = el > hairline(az) + rng.uniform(0, .06, len(az)); az, el = az[ok][:n], el[ok][:n]; n = len(az); g = np.where(az >= 0, 1, -1.); a = np.abs(az); u = sst(-.6, 1.5, el)                         # u: high on the head = outer layer
    # the mass at the back: leaves the head from behind the ears round to the middle
    s = np.clip(2.08 + 1.02 * (a / np.pi) ** 1.3 + rng.normal(0, .06, n), 2.02, 3.13); lay = .005 + .011 * u * rng.uniform(.6, 1.1, n) + .004 * rng.random(n); fr = sst(1.5, .5, a) * sst(1.35, .9, el)
    P0 = sk.p(az, el, 0 * a - .0005); e1, a1 = el * .80 + .06 - .05 * fr, a + (s - a) * .30; e2, a2 = el * .36 - .02, a + (s - a) * .68; e3, a3 = -.42 + .12 * u, s; P = [P0, sk.p(g * (a + (s - a) * .07), el * .97 + .035 * (el < 1.2), lay * .8), sk.p(g * a1, e1, lay * 1.25 + .003 * fr), sk.p(g * a2, e2, lay * 1.25), sk.p(g * a3, e3, lay * 1.3)]
    q = (s - 2.02) / 1.11; side = np.cos(np.clip(q, 0, 1) * np.pi / 2) ** .9; L = rng.uniform(.44, .62, n) * (1 - .12 * side) * np.where(rng.random(n) < .18, rng.uniform(.5, .9, n), 1); lay2 = .010 + .046 * u * rng.uniform(.4, 1.1, n) + .012 * rng.random(n)
    for k, (z, wy) in enumerate(((1.475, .086), (1.415, .110), (1.33, .130), (1.20, .134), (1.07, .122), (.95, .100))):
        zz = Z0 - .13 - (Z0 - .13 - z) * L / .60 if k else np.full(n, z); y = g * (side * wy + rng.normal(0, .008, n)); y = np.where(np.abs(y) < .004, rng.normal(0, .01, n), y); xb = back(y, zz); neck = -.040 + .045 * side * (k < 2) * (1.6 - k); x = np.minimum(xb - lay2, neck - lay2 * .3) if k < 2 else xb - lay2 * (1 + .15 * k); P.append(np.stack([x, y, zz], 1))
    S, tint = two(bez(np.stack(P, 1), tS), rng, 150, 1300 if not F_ else 700, .82, .0145, 11.5); S = fly(S, rng, .0042, .07)
    w = (S[..., 2] < 1.47) & (np.abs(S[..., 1]) < .16); f = S[w]; xb = back(f[:, 1], f[:, 2]); S[w] = np.stack([f[:, 0] - np.maximum(0, f[:, 0] - xb + .003) * sst(1.47, 1.37, f[:, 2]), f[:, 1], f[:, 2]], 1)
    # combed from the parting over the temples, under the plait, to the back
    nf = 5200 if not F_ else 2000; r0 = rng.random(nf); gf = rng.choice([1, -1], nf); f0 = rng.random(nf); j_ = lambda k: rng.normal(0, k, nf); FP = [sk.p(gf * (.012 + .05 * r0 + .30 * r0 * f0), .50 + .75 * f0 ** 1.2, 0 * r0)]
    for (az_, el_, h_), sp in zip(((.30, .43, .004), (.60, .17, .007), (.90, -.09, .009), (1.22, -.25, .011), (1.60, -.34, .0130), (2.05, -.42, .012)), (.10, .16, .20, .17, .13, .10)): FP.append(sk.p(gf * (az_ + .06 * f0 + j_(.014)), el_ + sp * 1.9 * (f0 - .12) + j_(.010), h_ * (.40 + 1.15 * r0) + .0016))
    for z, y, x in ((1.46, .078, -.045), (1.38, .102, -.075), (1.27, .116, -.10), (1.16, .112, -.095)): yy_ = gf * (y + j_(.010)); zz_ = z + j_(.012); FP.append(np.stack([np.minimum(back(yy_, zz_) - .010 - .014 * r0, x + .02 if z > 1.4 else 9), yy_, zz_], 1))
    FS, ft = two(bez(np.stack(FP, 1), t), rng, 60, 560 if not F_ else 300, .55, .0050, 8.); FS = fly(FS, rng, .0040, .08); al, tt, rad = [S, FS], [tint, np.clip(ft + .06, 0, 1)], [.000088, .000080]
    # long wavy locks that fall in front of the shoulders
    nl, nh0 = 9, 300 if not F_ else 110; lk = np.random.default_rng(77)
    for gg in (1, -1):
        for i in range(nl):
            c = i / (nl - 1); y0 = .088 + .036 * c + lk.normal(0, .003); end = 1.08 + .17 * lk.random(); zs = np.array([1.485, 1.43, 1.37, 1.30, 1.22, end]); ys = y0 + np.array([-.012, .0, .006, .002, -.006, -.010]) + lk.normal(0, .004, 6); xs = front(gg * ys, zs) + np.array([0, .002, .007, .009, .010, .011]) + .006 * lk.random(); xs[0] = -.012 + .018 * (1 - c); xs[1] = np.clip(xs[1], .004, .05)
            G = np.concatenate([sk.p(gg * np.array([1.05 + .28 * c, 1.32 + .24 * c, 1.62 + .16 * c]), np.array([.62 - .10 * c, .12, -.34]), np.array([.001, .006, .011])), np.stack([xs, gg * ys, zs], 1)]); T_ = np.linspace(0, 1, m); C = bez(G[None], T_)[0]; ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; T1 = unit(np.gradient(C, axis=0)); O = unit(C - [-.02, 0, 0] - C * [0, 0, 1]); X = unit(np.cross(T1, O)); O = np.cross(X, T1)
            env = sst(.10, .24, ln); A = .0110 * lk.uniform(.6, 1.35); wl = .082 * lk.uniform(.85, 1.25); ph = lk.uniform(0, 6.28) + ln / wl * 2 * np.pi + .8 * np.sin(ln * 17 + i); C = C + X * (A * env * np.sin(ph))[:, None] + O * (.55 * A * env * (1 + np.cos(ph)))[:, None]; nh = int(nh0 * lk.uniform(.45, 1.15)); pc = rng.uniform(-1, 1, (nh, 2)); pc /= np.maximum(1, np.linalg.norm(pc, axis=1))[:, None]; cc = rng.uniform(-.85, .85, (12, 2)); sub = ((pc[:, None] - cc[None]) ** 2).sum(-1).argmin(1); pw = pc + (cc[sub] - pc) * .5; rr = np.linalg.norm(pw, axis=1); th = np.arctan2(pw[:, 1], pw[:, 0]); wd = np.interp(T_, [0, .25, .55, .85, 1], [.55, .8, 1, .8, .35]); fl = .0095 * lk.uniform(.7, 1.4); H = C[None] + wd[None, :, None] * (rr[:, None, None] * (np.cos(th)[:, None, None] * X[None] * fl + np.sin(th)[:, None, None] * O[None] * .0042))
            off = rng.normal(0, 1, (12, 3)); H = H + off[sub][:, None] * (.0052 * sst(.15, .9, T_))[None, :, None] + (X[None] * np.sin(ph[None] + off[sub][:, :1] * 1.2)[..., None]) * (.0022 * env)[None, :, None]; cut = 1 - .38 * rng.random(nh) ** 1.8; H = bez(H, T_) if 0 else np.stack([np.stack([np.interp(T_ * cu, T_, h[:, k]) for k in range(3)], 1) for h, cu in zip(H, cut)]); al.append(fly(H, rng, .0045, .10)); tt.append(np.clip(.50 + .16 * lk.normal() + .32 * rng.normal(size=12)[sub] + rng.normal(0, .12, nh), 0, 1)); rad.append(.000085)
    # small hairs along the parting line and hairline, and a few that stand off all over
    n2 = 2200 if not F_ else 400; az2 = rng.uniform(-1.35, 1.35, n2); e0 = hairline(az2) - rng.uniform(-.02, .045, n2); t2 = np.linspace(0, 1, 8); Lb = rng.uniform(.05, .30, n2); g2 = np.sign(az2); B = np.stack([sk.p(az2 + g2 * (Lb * .9 * x + rng.normal(0, .02, n2) * x), e0 + Lb * (.5 * x - .9 * x * x) * np.where(np.abs(az2) < .8, 1, -.3), .0003 + .007 * x * rng.random(n2)) for x in t2], 1); al.append(fly(B, rng, .0045, .3)); tt.append(np.clip(rng.normal(.6, .15, n2), 0, 1)); rad.append(.000050)
    k = rng.choice(len(S), 500, replace=False); W = S[k] + (unit(S[k] - HC) * [1, 1, .4]) * (rng.uniform(.003, .013, 500)[:, None] * np.sin(np.pi * np.clip(tS * 1.15, 0, 1))[None])[..., None]; al.append(fly(W, rng, .010, .5)); tt.append(np.full(500, .8)); rad.append(.000040)
    for gg in (1, -1):                                                        # two thin plaits like a wreath: from behind the crown over the ears, meeting at the back
        A = np.array([(.74, .80), (.95, .60), (1.22, .42), (1.55, .28), (2.0, .13), (2.5, -.01), (2.85, -.09), (3.13, -.12)]); k = 190; x = np.linspace(0, 1, k); aa = bez(np.c_[A, A[:, 0] * 0][None], x)[0]; path = sk.p(gg * aa[:, 0], aa[:, 1], np.interp(x, [0, .10, .25, .85, 1], [.005, .0145, .0200, .0225, .022])); out = unit(path - HC); T = unit(np.gradient(path, axis=0)); W = np.cross(out, T); ln = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]); ph = ln / .042 * 2 * np.pi; sz = np.interp(x, [0, .14, .30, .85, 1], [.30, .72, .84, .86, .65])
        for j in range(3):
            q = ph + j * 2 * np.pi / 3; c = path + W * (np.sin(q) * .0108 * sz)[:, None] + out * (np.sin(2 * q) * .0058 * sz)[:, None]; nh = 300 if not F_ else 80; rr = .0066 * np.sqrt(rng.random(nh)); th = rng.uniform(0, 6.28, nh); T2 = unit(np.gradient(c, axis=0)); U = unit(out - (out * T2).sum(1, keepdims=True) * T2); X = np.cross(T2, U); tw = ph * .12; S3 = c[None] + sz[None, :, None] * (rr[:, None, None] * (np.cos(th[:, None] + tw[None])[..., None] * U[None] + 1.2 * np.sin(th[:, None] + tw[None])[..., None] * X[None])); wisp = np.round(th * 2.2 + rr * 500).astype(int) % 23; al.append(fly(S3, rng, .0022, .10)); tt.append(np.clip(.50 + .16 * (rng.normal(size=23)[wisp]) - .45 * (1 - rr / .0066) + .05 + rng.normal(0, .12, nh), 0, 1)); rad.append(.000080)
    mat = hair_material('lady.hair', *b.P['hair'], rough=.30, gloss=.42, root=.62, tip=b.P['hairtip']); o, V = strands('lady.locks', al, rad, b.col, mat, tt); hairweights(b, o, V); return sk
def hairweights(b, o, V):
    """Head at the top; below it the hair rests on neck, shoulders and back"""
    x, y, z = V.T; h = sst(1.385, 1.500, z); n = (1 - h) * sst(1.30, 1.42, z) * np.where(x > .0, .55, 1.); s = (1 - h - n) * sst(1.16, .98, z) * .5; c = 1 - h - n - s; setw(o, b.rig, ['head', 'neck', 'chest', 'spine'], np.stack([h, n, c, s], 1))
# ---------- dress ----------
def body_cloth(b, zmin, offset, sleeve):
    """Bodice and sleeves from the body itself: points, faces (all quads), bone weights, distance along the arm"""
    V, F, N = b.V.copy(), b.Fq, b.N; arm = sum(b.w(k + e) for k in ('uarm', 'farm', 'hand') for e in ('.L', '.R')); hand = sum(b.w(k + e) for k in ('hand', 'fing1', 'fing2', 'fing3', 'thumb1', 'thumb2') for e in ('.L', '.R')); tor = 1 - np.clip(arm, 0, 1); x, y, z = V.T
    # stretch the cloth over the chest: for every height the outline from above becomes convex
    k = (tor > .5) & (z > .84) & (z < 1.40) & (np.abs(y) < .19); idx = np.nonzero(k)[0]; H = V.copy(); an = np.linspace(-np.pi, np.pi, 73)[:-1]; c0 = np.array([.02, 0]); zs = np.arange(.84, 1.401, .012); tab = np.zeros((len(zs), 72)); D = np.stack([np.cos(an), np.sin(an)], 1)
    for i, q in enumerate(zs): p = V[idx][np.abs(z[idx] - q) < .012][:, :2] - c0; tab[i] = (p @ D.T).max(0) if len(p) else 0
    tab[tab == 0] = np.nan; tab = np.where(np.isfinite(tab), tab, np.nanmean(tab)); [tab.__setitem__(slice(None), np.pad(tab, ((1, 1), (0, 0)), 'edge')[2:] * .25 + np.pad(tab, ((1, 1), (0, 0)), 'edge')[:-2] * .25 + tab * .5) for _ in range(4)]
    p = V[idx][:, :2] - c0; a = np.arctan2(p[:, 1], p[:, 0]); r = np.hypot(*p.T); zi = np.clip((z[idx] - zs[0]) / .012, 0, len(zs) - 1.001); i0 = zi.astype(int); sup = tab[i0] * (1 - (zi - i0))[:, None] + tab[i0 + 1] * (zi - i0)[:, None]; dd = a[:, None] - an[None]; c = np.cos(dd); hull = np.where(c > .15, sup / np.maximum(c, .15), 9).min(1); w = sst(1.40, 1.33, z[idx]) * sst(.5, .9, tor[idx]); rn = r + (np.maximum(hull, r) - r) * w; H[idx, 0], H[idx, 1] = c0[0] + np.cos(a) * rn, c0[1] + np.sin(a) * rn
    keep = (z > zmin - .03) & (z < 1.46) & (hand < .55) & ((tor > .3) | (arm > .3)); keep |= (hand < .55) & (arm > .5); H = b.G.smooth(H, 14, .6, tor * sst(1.42, 1.36, z)); H = b.G.smooth(H, 4, .5, np.clip(arm, 0, 1)); Nn = lb_normals(H, b.G); H = H + Nn * (offset + (sleeve - offset) * np.clip(arm, 0, 1))[:, None]; f = F[keep[F].all(1)]; return H, f, arm, hand
from lady_body import normals as lb_normals
def refine(V, F, X):
    """Every square becomes four; X: other per-point values (n, k)"""
    A = np.concatenate([V, X], 1); e = np.stack([F, np.roll(F, -1, 1)], -1); s = np.sort(e.reshape(-1, 2), 1); u, inv = np.unique(s, axis=0, return_inverse=True); n = len(A); E = A[u].mean(1); C = A[F].mean(1); inv = inv.reshape(-1, 4) + n; c = np.arange(len(F)) + n + len(u); prev = np.roll(inv, 1, 1); Fn = np.concatenate([np.stack([F[:, k], inv[:, k], c, prev[:, k]], 1) for k in range(4)]); B = np.concatenate([A, E, C]); return B[:, :3], Fn, B[:, 3:]
def compact(V, F, *X): u = np.unique(F); m = np.full(len(V), -1); m[u] = np.arange(len(u)); return (V[u], m[F], *[x[u] for x in X])
def sleeve_folds(V, N, M, names, sk, amp=.0030):
    """Soft diagonal wrinkles, strongest at elbow and armpit; pulled smooth on the outside of the arm"""
    d = np.zeros(len(V)); cr = np.zeros(len(V))
    for e, g in (('.L', 1), ('.R', -1)):
        S, E, H = sk.rest['uarm' + e], sk.rest['farm' + e], sk.rest['hand' + e]; w = M[:, [names.index(k + e) for k in ('uarm', 'farm')]].sum(1); up = M[:, names.index('farm' + e)] < .5; ax = unit(H - S); L1 = np.linalg.norm(E - S); s = np.where(up, (V - S) @ unit(E - S), L1 + (V - E) @ unit(H - E)); q = np.array([1, 0, 0]) - ax * ax[0]; q = unit(q); r = np.cross(ax, q); pc = np.where(up[:, None], V - S - np.outer(s, unit(E - S)), V - E - np.outer(s - L1, unit(H - E))); a = np.arctan2(pc @ r, pc @ q); inner = .5 + .5 * np.cos(a)
        el = np.exp(-((s - L1) / .055) ** 2); ap = np.exp(-(s / .06) ** 2); fo = np.exp(-((s - L1 * 1.72) / .05) ** 2); ph = s / .034 * 2 * np.pi + 2.2 * np.sin(a + g) + 1.6 * np.sin(2 * a + s * 23) + np.sin(s * 31 + g) * 2.2; f = np.sin(ph / 2); ridge = (f * f + .012) ** .42; env = (.28 + 1.6 * el * (.35 + inner) + 1.0 * ap * (.4 + inner) + .9 * fo) * sst(-.7, .8, np.sin(s * 27 + 2.4 * np.sin(a * 2 + s * 9 + g)) + .4 * inner); d += w * (ridge - .6) * env * amp; d += w * .0022 * np.sin(a * 2 + s * 14 + g); cr += w * np.clip(.35 - ridge, 0, 1) * env
    return V + N * d[:, None], np.clip(cr, 0, 1)
BLUE, BLUE2 = (.108, .172, .285), (.066, .110, .196)
class Neck:
    """Square neckline: a place on the dress by side distance y and angle th (0 = front, pi/2 = top of the shoulder, pi = back)"""
    def __init__(s, V, F): s.B = bvh(V, F); s.c = np.array([-.008, 1.315])
    def at(s, y, th, h=0.):
        p, n = ray(s.B, (s.c[0], y, s.c[1]), (np.cos(th), 0, np.sin(th)), .4)
        if p is None: return None
        return p + np.array([np.cos(th), 0, np.sin(th)]) * h
def fillnan(P):
    P = np.array(P); ok = np.isfinite(P[..., 0]); 
    for j in range(P.shape[1]):
        i = np.arange(len(P)); o = ok[:, j]
        if o.any() and not o.all():
            for k in range(3): P[~o, j, k] = np.interp(i[~o], i[o], P[o, j, k])
    return P
def bodice_folds(V, N, arm, cr):
    """Tension folds of the fitted bodice: across the waist, and slanting from the armpits"""
    x, y, z = V.T; w = sst(.5, .1, arm); ay = np.abs(y); a = np.arctan2(y, x + .01); sd = sst(.35, 1.2, np.abs(a)) * sst(3.1, 2.3, np.abs(a)); ph = (z + .05 * np.sin(a * 2.2) * np.sign(y) + .012 * np.sin(a * 5 + 1.3)) / .024 * 2 * np.pi + 1.5 * np.sin(z * 37 + a * 3); wa = np.exp(-((z - 1.075) / .045) ** 2) * (.35 + .65 * sd) * sst(-.5, .7, np.sin(a * 3.1 + z * 29)); r = np.abs(np.sin(ph / 2)) ** .8; d = .0042 * wa * (r - .6)
    p2 = (z * .75 - ay * .66) / .021 * 2 * np.pi + 1.2 * np.sin(z * 41); w2 = np.exp(-((ay - .125) / .035) ** 2 - ((z - 1.275) / .045) ** 2); r2 = np.abs(np.sin(p2 / 2)) ** .8; d = d + .0040 * w2 * (r2 - .6); c2 = np.clip(.3 - r, 0, 1) * wa + np.clip(.3 - r2, 0, 1) * w2; return V + N * (d * w)[:, None], np.clip(cr + c2 * w * 1.6, 0, 1)
def princess_dress(b):
    names, sk, P = b.names, b.sk, b.P; ZW = .985; H, f, arm, hand = body_cloth(b, ZW, .0045, .0050); x, y, z = H.T; yo = .104; w = .036; sm = np.linspace(0, yo, 9)
    zf = lambda yy: 1.312 + .020 * (np.abs(yy) / yo) ** 2; zb = 1.345; top = (np.abs(y) < yo + .010) & np.where(x > -.008, z > zf(y) - .010, z > zb - .010) | (z > 1.455); whole = f; f = f[~top[f].any(1)]; f = f[(z[f] > ZW - .0295).all(1) | (arm[f] > .5).all(1)]; V, F, M, a2 = compact(H, f, b.M, arm); tree = Neck(H, whole); V, F, X = refine(V, F, np.c_[M, a2]); M, a2 = X[:, :-1], X[:, -1]; V[:, 2] = np.where(a2 < .3, np.maximum(V[:, 2], ZW - .012), V[:, 2]); G = Graph(len(V), [tuple(q) for q in F]); G.F = F; N = lb_normals(V, G); V, crease = sleeve_folds(V, N, M, names, sk, .0064); V, crease = bodice_folds(V, N, a2, crease); M = G.smooth(M, 6, .6); bmat = cloth_material('lady.bodice', BLUE, color2=BLUE2, sheen=.10, rough=.70, soft=.62, weave=.9, through=.08, seams=True)
    zz = V[:, 2]; lowb = sst(1.06, 1.0, zz) * (a2 < .3); ip = names.index('pelvis'); M = M * (1 - lowb[:, None]); M[:, ip] += lowb; gold = (.52, .36, .15); mat = cloth_material('lady.dress', BLUE, color2=BLUE2, gold=gold, sheen=.10, rough=.70, soft=.62, weave=.9, through=.08); n0 = G.smooth(V, 3); crease = np.clip(crease, 0, 1)
    o = obj('lady.bodice', V, F, b.col, bmat, attrs=dict(rest=V, crease=crease, seam1=np.where(a2 < .5, np.abs(V[:, 1]), 1.), seam2=np.where(a2 < .4, np.abs(V[:, 1]) - (.040 + .95 * np.clip(V[:, 2] - 1.13, 0, .3) ** 1.35 + .22 * np.clip(1.10 - V[:, 2], 0, .3)), 1.)), uv=np.c_[V[:, 1], np.full(len(V), -1.)]); setw(o, b.rig, names, M); o.modifiers.new('thick', 'SOLIDIFY').thickness = .0012; BV = V
    # embroidered band round the neckline
    rows = 9; loop = []; R = .115; yy = np.linspace(-yo, yo, 70)
    def th_of(yq, zq, back=False):
        T = np.linspace(-.5, 1.4, 60) if not back else np.pi - np.linspace(-.5, 1.4, 60); q = [tree.at(yq, t) for t in T]; ok = [(p[2], t) for p, t in zip(q, T) if p is not None]; Z = np.array(ok); i = np.argsort(Z[:, 0]); return np.interp(zq, Z[i, 0], Z[i, 1])
    tf = [th_of(q, zf(q)) for q in sm]; tb = [th_of(q, zb, True) for q in sm]; TF = lambda q: np.interp(abs(q), sm, tf); TB = lambda q: np.interp(abs(q), sm, tb); path = [('f', q) for q in yy] + [('l', t) for t in np.linspace(tf[-1], tb[-1], 60)[1:-1]] + [('b', q) for q in yy[::-1]] + [('r', t) for t in np.linspace(tb[-1], tf[-1], 60)[1:-1]]
    for kind, q in path:
        row = []
        for j in range(rows):
            d = j / (rows - 1) * w; hh = .0020 + .0012 * np.sin(np.pi * j / (rows - 1)) ** .3
            if kind in 'fb': k = 1 + d / yo; Y = q * k; t = (TF(q) - d / R) if kind == 'f' else (TB(q) + d / R)
            else: Y = (yo + d) * (1 if kind == 'l' else -1); lim0, lim1 = tf[-1] - d / R, tb[-1] + d / R; t = lim0 + (q - tf[-1]) / (tb[-1] - tf[-1]) * (lim1 - lim0)
            p = tree.at(Y, t, hh); row.append(p if p is not None else np.full(3, np.nan))
        loop.append(row)
    Q = fillnan(loop); n = len(Q)
    for _ in range(2): Q = Q + .3 * ((np.roll(Q, 1, 0) + np.roll(Q, -1, 0)) / 2 - Q)
    Q = Q.reshape(-1, 3); ln = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q[4::rows], axis=0), axis=1))]); u = ln - np.interp(35, range(n), ln); Fb = grid(n, rows); last = np.stack([(n - 1) * rows + np.arange(rows - 1), (n - 1) * rows + np.arange(1, rows), np.arange(1, rows), np.arange(rows - 1)], 1); Fb = np.concatenate([Fb, last]); o = obj('lady.neckband', Q, Fb, b.col, mat, attrs=dict(rest=Q, crease=np.zeros(len(Q))), uv=np.c_[np.repeat(u, rows), np.tile(np.linspace(.003, .997, rows), n)]); wb = spread(BV, F, M, Q); setw(o, b.rig, names, wb); o.modifiers.new('thick', 'SOLIDIFY').thickness = .0022
    # cuffs
    for e, g in (('.L', 1), ('.R', -1)):
        E, Hd = sk.rest['farm' + e], sk.rest['hand' + e]; ax = unit(Hd - E); L = np.linalg.norm(Hd - E); u0 = unit(np.cross(ax, [0, 1, 0])); u1 = np.cross(ax, u0); B = bvh(b.V, b.Fq); r_, c_ = 11, 48; Q = np.zeros((r_, c_, 3))
        for i in range(r_):
            s = L * .84 + i / (r_ - 1) * .040; c = E + ax * s; hit = [ray(B, c + (u0 * np.cos(q) + u1 * np.sin(q)) * .09, -(u0 * np.cos(q) + u1 * np.sin(q)), .09)[0] for q in np.linspace(0, 2 * np.pi, c_, endpoint=False)]; rad = np.array([np.linalg.norm(h - c) if h is not None else np.nan for h in hit]); rad = np.where(np.isfinite(rad), rad, np.nanmean(rad)); rad = np.convolve(np.r_[rad[-3:], rad, rad[:3]], np.ones(7) / 7, 'valid') + .0072 + .001 * (i == 0); q = np.linspace(0, 2 * np.pi, c_, endpoint=False); Q[i] = c + (u0[None] * np.cos(q)[:, None] + u1[None] * np.sin(q)[:, None]) * rad[:, None]
        Q = np.concatenate([Q, Q[-1:] - ax * .001 + (E + ax * (L * .84 + .040) - Q[-1:]) * .06, Q[-3:-2] + (E + ax * (L * .84 + .032) - Q[-3:-2]) * .12]); q = Q.reshape(-1, 3); vv = np.r_[np.linspace(.003, .997, r_), 1.5, 2.0]; o = obj('lady.cuff' + e, q, grid(r_ + 2, c_, True), b.col, mat, attrs=dict(rest=q, crease=np.zeros(len(q))), uv=np.c_[np.tile(np.arange(c_) / c_ * .32, r_ + 2), np.repeat(vv, c_)]); setw(o, b.rig, ['farm' + e, 'hand' + e], np.c_[np.full(len(q), .8), np.full(len(q), .2)])
    q = np.linspace(0, 2 * np.pi, 160, endpoint=False); Bw = bvh(BV, F); ring = []          # piping over the waist seam
    for a in q: h = [ray(Bw, (.012, 0, ZW + dz), (np.cos(a), np.sin(a), 0), .4)[0] for dz in (-.004, .002, .008)]; h = [np.hypot(p[0] - .012, p[1]) for p in h if p is not None]; ring.append(np.mean(h) if h else np.nan)
    ring = np.array(ring); ok = np.isfinite(ring); ring = np.interp(q, q[ok], ring[ok], period=2 * np.pi); ring = np.convolve(np.r_[ring[-4:], ring, ring[:4]], np.ones(9) / 9, 'valid'); C = np.stack([.012 + np.cos(q) * (ring + .0012), np.sin(q) * (ring + .0012), np.full(160, ZW - .011)], 1); v, g = tube(C, .0032 + .0004 * np.sin(q * 90), 8, True); o = obj('lady.waist', v, g, b.col, bmat, attrs=dict(rest=v, crease=np.zeros(len(v)), seam1=np.ones(len(v)), seam2=np.ones(len(v))), uv=np.c_[v[:, 1], np.full(len(v), -1.)]); one(o, b.rig, 'pelvis')
    skirt_ = skirt(b, BV, F, mat, ZW); belt(b, *skirt_); shoes(b); return BV, F, M, tree
def skirt(b, V, F, mat, ZW, hem=(.375, .335), nf=13, name='lady.skirt'):
    """Bell-shaped skirt in deep regular folds, open at the bottom, weighted between the hips and the feet so that it hangs straight"""
    B = bvh(V, F); nz, na = 96, 400; q = np.linspace(0, 2 * np.pi, na, endpoint=False); c = np.array([.012, 0]); top = []
    for a in q: h = [ray(B, (c[0], c[1], ZW + dz), (np.cos(a), np.sin(a), 0), .4)[0] for dz in (.004, .012, .02)]; h = [np.hypot(*(p[:2] - c)) for p in h if p is not None]; top.append(np.mean(h) if h else np.nan)
    top = np.array(top); i = np.arange(na); ok = np.isfinite(top); top = np.interp(i, i[ok], top[ok]); top = np.convolve(np.r_[top[-8:], top, top[:8]], np.ones(17) / 17, 'valid') + .0022; s = np.linspace(0, 1, nz) ** .92; z = ZW + .006 - s * (ZW + .006 - .010); r = np.random.default_rng(21); Q = np.zeros((nz, na, 3)); Cr = np.zeros((nz, na)); ph0 = r.uniform(-.25, .25, nf); jit = np.interp(q, np.arange(nf + 1) / nf * 2 * np.pi, np.r_[ph0, ph0[0]]); am = np.interp(q, np.arange(nf * 2 + 1) / (2 * nf) * 2 * np.pi, np.r_[w := r.uniform(.75, 1.2, 2 * nf), w[0]])
    bell = np.hypot(hem[0] * np.cos(q), hem[1] * np.sin(q)); bell = hem[0] * hem[1] / np.hypot(hem[1] * np.cos(q), hem[0] * np.sin(q))
    for k in range(nz):
        t = s[k]; prof = 1 - (1 - t) ** 1.55; R = top - .0060 * sst(.028, .012, t) + (bell - top) * (.30 * prof + .70 * t); drift = .10 * np.sin(t * 3 + q * 2) + .05 * np.sin(t * 7 + q * 5); f = np.cos(nf * q + jit * 2.2 + drift * 2); fold = np.sign(f) * np.abs(f) ** .75; f2 = np.cos(2.0 * nf * q + 1.3 + 2 * drift + jit * 4 + 1.8 * t); A = (.0040 * sst(.0, .03, t) + .048 * t ** .85) * am * (1 - .72 * np.exp(-(((q + np.pi) % (2 * np.pi) - np.pi) / .42) ** 2) * sst(.55, .1, t)); d = A * (fold * .8 - .25 * (1 - np.abs(f)) ** 2) + .0065 * t * f2 * sst(.15, .6, t) + .004 * np.sin(5 * q + 9 * t) * t; d = d * (1 - .35 * sst(.93, 1, t) * 0); R = R + d; sw = A * .35 * np.sin(nf * q + jit * 2.2 + drift * 2) * t; a = q + 1.3 * sw / np.maximum(R, .1); Q[k] = np.stack([c[0] + np.cos(a) * R, np.sin(a) * R, np.full(na, z[k]) + (.006 * np.cos(nf * q + 1) * t ** 6)], 1); Cr[k] = np.clip(-fold * .8 - .1, 0, 1) * sst(.0, .35, t) * .8
    Q[-1, :, 2] = np.maximum(Q[-1, :, 2], .006); per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q[-6], axis=0), axis=1))]); per *= np.round(per[-1] / .32) * .32 / (per[-1] + np.linalg.norm(Q[-6, 0] - Q[-6, -1])); hgt = np.concatenate([np.cumsum(np.linalg.norm(np.diff(Q[::-1], axis=0), axis=2).mean(1))[::-1], [0]]); band = (hgt - .006) / .062; vv = np.where((band > -.2) & (band < 1.6), band, np.where(band <= 0, -.2, 2.)); W, Fs, C = Q.reshape(-1, 3), grid(nz, na, True)[:, ::-1], Cr.ravel(); o = obj(name, W, Fs, b.col, mat, attrs=dict(rest=W, crease=C), uv=np.c_[np.tile(per, nz), np.repeat(vv, na)]); M = skirtweights(b, W, ZW); setw(o, b.rig, SK, M); o.modifiers.new('thick', 'SOLIDIFY').thickness = .0015; return W, Q, nz, na
SK = ['pelvis', 'thigh.L', 'thigh.R', 'foot.L', 'foot.R']
def skirtweights(b, V, ZW):
    x, y, z = V.T; t = sst(ZW, .02, z) * .35 + np.clip((ZW - .06 - z) / (ZW - .08), 0, 1) * .65; l = sst(-.24, .24, y); th = .28 * np.exp(-((z - .62) / .22) ** 2) * sst(-.05, .15, x); return np.stack([(1 - t) * (1 - th), (1 - t) * th * l, (1 - t) * th * (1 - l), t * l, t * (1 - l)], 1)
def belt(b, W, Q, nz, na):
    """Chain of small square links, low on the hips, one end hanging down in front"""
    q = np.linspace(0, 2 * np.pi, na, endpoint=False); gold = gold_material('lady.gold', (.58, .37, .14), .34); zt = lambda a: .984 - .052 * (.5 + .5 * np.cos(a)) ** 1.6; parts, bones = [], []
    def surf(a, z, h):
        i = int(round((a % (2 * np.pi)) / (2 * np.pi) * na)) % na; col = Q[:, i]; ks = np.argsort(-col[:, 2]); p = np.array([np.interp(-z, -col[:, 2], col[:, k]) for k in range(3)]); m = np.mean([Q[np.argmin(np.abs(col[:, 2] - z)), (i + d) % na] for d in (-7, 7)], 0); n = unit(np.array([p[0] - .012, p[1] * 1.15, 0])); r0 = max(np.hypot(*(p[:2] - [.012, 0])), np.hypot(*(m[:2] - [.012, 0]))); p[:2] = np.array([.012, 0]) + unit(p[:2] - [.012, 0]) * r0; return p + n * h, n
    def link(p, n, up, s):
        """Square plate with rim, boss and four dots"""
        n = unit(n); up = unit(up - (up @ n) * n); r = np.cross(up, n); f = np.stack([r, up, n], 1); pr = np.array([(1, 0), (1, .14), (.92, .20), (.80, .20), (.74, .12), (.30, .12), (.26, .26), (.12, .32), (0, .33)]) * [s, s]; ring = np.array([(1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0)], float); V = []; 
        for i, (a, h) in enumerate(pr): k = ring if a > s * .5 else ring / np.maximum(1, np.linalg.norm(ring, axis=1))[:, None]; V.append(np.c_[k * a, np.full(8, h)])
        V = np.concatenate(V); F = grid(len(pr), 8, True); L = [(V, F)]
        for a in ((1, 1), (-1, 1), (-1, -1), (1, -1)): v, g = ball(np.array([a[0] * s * .55, a[1] * s * .55, s * .14]), s * .15, 6, 8); L.append((v, g))
        v, g = join(L); return v @ f.T + p, g
    A = np.linspace(0, 2 * np.pi, 27, endpoint=False)[1:]; allp = []; path = []
    for a in np.linspace(0, 2 * np.pi, 200, endpoint=False): path.append(surf(a, zt(a), .004)[0])
    v, g = tube(np.array(path), .0014, 6, True); allp.append((v, g))
    for a in A: p, n = surf(a, zt(a), .004); p2, _ = surf(a + .05, zt(a + .05), .004); allp.append(link(p, n, np.cross(n, p2 - p), .0088))
    p, n = surf(0, zt(0), .006); 
    for r_, h in ((.0155, .0), (.0105, .003), (.005, .006)): v, g = ball(np.zeros(3), 1., 8, 24, (.004, r_, r_)); allp.append((v + p + n * h, g))
    pend = []; 
    for i in range(10):
        z = zt(0) - .036 - i * .040; p, n = surf(0, z, .007); s = .0085; pend.append((link(p, n, np.array([0, 0, 1.]), s) if i < 9 else ball(p, 1., 10, 10, (.004, .005, .011)), p)); v, g = tube(np.array([p + [0, 0, .031], p + [0, 0, .009]]), .0014, 6); pend[-1] = (join([pend[-1][0], (v, g)]), p)
    v, g = join(allp); o = obj('lady.belt', v, g, b.col, gold); one(o, b.rig, 'pelvis'); v, g = join([q[0] for q in pend]); C = np.concatenate([np.repeat(q[1][None], len(q[0][0]), 0) for q in pend]); o = obj('lady.pendant', v, g, b.col, gold); setw(o, b.rig, SK, skirtweights(b, C, .985))
def shoes(b):
    V, F = b.V, b.Fq; k = V[:, 2] < .105; H = b.G.smooth(V, 10, .6, k.astype(float)) + b.N * .004; H[:, 2] = np.maximum(H[:, 2], .003); f = F[k[F].all(1)]; H, f = compact(H, f); o = obj('lady.shoes', H, f, b.col, bl.material('lady.shoe', (.42, .43, .45), .7)); L = H[:, 1] > 0; t = sst(.01, .07, H[:, 0]); setw(o, b.rig, ['foot.L', 'toe.L', 'foot.R', 'toe.R'], np.stack([L * (1 - t), L * t, ~L * (1 - t), ~L * t], 1))
# ---------- jewels ----------
def tiara(b, sk):
    """Five slender points joined by curved wires, pearls, lying on the head"""
    gold, pearl = gold_material('lady.wire', (.62, .41, .16), .28), pearl_material(); parts, pearls = [], []; az = np.linspace(-1.42, 1.42, 81); el = .985 - .30 * (np.abs(az) / 1.42) ** 1.8; h = .0135; base = sk.p(az, el, np.full(81, h)); n = unit(base - HC); up = unit(np.array([.10, 0, 1.])); at = lambda a, z, o=0.: np.array([np.interp(a, az, base[:, k]) for k in range(3)]) + up * z + unit(np.array([np.cos(a), np.sin(a), 0])) * (o + z * .18)
    parts.append(tube(base, .0021, 8)); parts.append(tube(base + up * .0030, .0010, 6)); parts.append(tube(base - up * .0024, .0009, 6)); pts = [(-1.36, .020), (-.72, .030), (0, .043), (.72, .030), (1.36, .020)]
    for i in range(4):
        (a0, h0), (a1, h1) = pts[i], pts[i + 1]; x = np.linspace(0, 1, 40); c = a0 + (a1 - a0) * x; hh = .004 + np.where(x < .5, (h0 - .004) * (1 - 2 * x) ** 2.4, (h1 - .004) * (2 * x - 1) ** 2.4); parts.append(tube(np.array([at(p, q) for p, q in zip(c, hh)]), .0014, 6)); m = (a0 + a1) / 2; pearls.append(ball(at(m, .0075), .0026)); parts.append(ball(at(m, .0040), .0018, 8, 8))
    for a, hh in pts: parts.append(ball(at(a, hh + .001), .0021, 8, 10)); pearls.append(ball(at(a, hh + (.0062 if a else .0072)), .0042 if a else .0050)); parts.append(ball(at(a, hh + (.0106 if a else .0126)), .0012, 6, 8)); parts.append(tube(np.array([at(a, .002), at(a, hh)]), .0010, 6))
    parts.append(ball(at(0, .0125, .001), .0036)); 
    for (v, f), m, nm in ((join(parts), gold, 'lady.crown'), (join(pearls), pearl, 'lady.pearls')): one(obj(nm, v, f, b.col, m), b.rig, 'head')
    # clasp at the back where the braids meet
    p = sk.p(np.array([np.pi]), np.array([-.12]), np.array([.029]))[0]; one(obj('lady.clasp', *join([ball(p, 1., 10, 16, (.006, .010, .011)), ball(p + [-.005, 0, 0], .004)]), b.col, gold), b.rig, 'head')
def necklace(b):
    """Thin chain lying on neck and breastbone with a drop-shaped pearl"""
    B = bvh(b.V, b.Fq); q = np.linspace(0, 2 * np.pi, 220, endpoint=False); P = []
    for a in q:
        t = (.5 + .5 * np.cos(a)); z = 1.438 - .070 * t ** 1.5 + .004 * np.sin(a) ** 2; c = np.array([.0 + .0 * t, 0, z]); d = np.array([np.cos(a), np.sin(a) * 1.0, .0 + .25 * (1 - t)]); d = unit(d); p, n = ray(B, c + d * .3, -d, .3); P.append(p + n * .0016 if p is not None else np.full(3, np.nan))
    P = np.array(P); i = np.arange(220); ok = np.isfinite(P[:, 0]); P = np.stack([np.interp(i, i[ok], P[ok, k]) for k in range(3)], 1)
    for _ in range(8): P = P + .4 * ((np.roll(P, 1, 0) + np.roll(P, -1, 0)) / 2 - P)
    ln = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.r_[P, P[:1]], axis=0), axis=1))]); m = int(ln[-1] / .0026); s = np.linspace(0, ln[-1], m, endpoint=False); C = np.stack([np.interp(s, ln, np.r_[P, P[:1]][:, k]) for k in range(3)], 1); T = unit(np.roll(C, -1, 0) - np.roll(C, 1, 0)); L = []
    for j in range(m):
        o_ = unit(C[j] - [0, 0, C[j, 2]]); sd = np.cross(T[j], o_); w = o_ if j % 2 else sd; x = np.linspace(0, 2 * np.pi, 8, endpoint=False); L.append(tube(C[j] + np.cos(x)[:, None] * T[j] * .0019 + np.sin(x)[:, None] * w * .0011, .00036, 5, True))
    gold = bpy.data.materials['lady.gold']; v, f = join(L); o = obj('lady.chain', v, f, b.col, gold); wt = spread(b.V, b.Fq, b.M, np.repeat(C, 40, 0)); setw(o, b.rig, b.names, wt); p = P[0]; v, f = ball(np.zeros(3), 1., 20, 20, (.0052, .0052, .0085)); v[:, :2] *= (1 - .45 * np.clip(v[:, 2:] / .0085, 0, 1) ** 1.3); q = p + [.005, 0, -.015]; wp = spread(b.V, b.Fq, b.M, p[None]); o = obj('lady.drop', v + q, f, b.col, bpy.data.materials['pearl']); setw(o, b.rig, b.names, np.repeat(wp, len(v), 0)); x = np.linspace(0, 2 * np.pi, 12, endpoint=False); v, f = join([tube(p + [.002, 0, -.003] + np.stack([np.zeros(12), np.cos(x) * .0022, np.sin(x) * .0034], 1), .0005, 6, True), ball(q + [0, 0, .0085], .0018, 8, 8)]); o = obj('lady.loop', v, f, b.col, gold); setw(o, b.rig, b.names, np.repeat(wp, len(v), 0))
def dress(b, args):
    if b.who == 'lady':
        hand = sum(b.w(k + e) for k in ('hand', 'fing1', 'fing2', 'fing3', 'thumb1', 'thumb2') for e in ('.L', '.R')); vx, vy, vz = b.V[:, 0], np.abs(b.V[:, 1]), b.V[:, 2]; keep = (vz > np.where(vx > -.01, 1.285, 1.33)) & (vy < .122) | (vz > 1.45) & (vy < .13) | (hand > .02); b.skin(keep); b.eyes(); b.mouth(); V, F, M, tree = princess_dress(b); k = (V[:, 0] < .02) & (np.abs(V[:, 1]) < .2); B = bvh(V, F); yy, zz = np.linspace(-.18, .18, 37), np.linspace(.80, 1.52, 73); T = np.full((73, 37), np.nan); Bs = bvh(b.V, b.Fq); SKo = bpy.data.objects['lady.skirt'].data; q = np.empty(len(SKo.vertices) * 3); SKo.vertices.foreach_get('co', q); Bk = bvh(q.reshape(-1, 3), grid(96, 400, True))
        for i, z in enumerate(zz):
            for j, y in enumerate(yy):
                h = [ray(X, (-1, y, z), (1, 0, 0), 2)[0] for X in (B, Bs, Bk)]; h = [p[0] for p in h if p is not None and p[0] < .06]; T[i, j] = min(h) if h else np.nan
        for i in range(73): ok = np.isfinite(T[i]); T[i] = np.interp(yy, yy[ok], T[i][ok]) if ok.any() else -.05
        T = (np.pad(T, 1, 'edge')[2:, 1:-1] + np.pad(T, 1, 'edge')[:-2, 1:-1] + np.pad(T, 1, 'edge')[1:-1, 2:] + np.pad(T, 1, 'edge')[1:-1, :-2] + T) / 5
        def back(y, z): i = np.clip((z - .80) / .01, 0, 71.99); j = np.clip((y + .18) / .01, 0, 35.99); a, c = i.astype(int), j.astype(int); f, g = i - a, j - c; return (T[a, c] * (1 - f) + T[a + 1, c] * f) * (1 - g) + (T[a, c + 1] * (1 - f) + T[a + 1, c + 1] * f) * g
        FT = np.full((73, 37), np.nan)
        for i, z in enumerate(zz):
            for j, y in enumerate(yy): h = [ray(X, (1, y, z), (-1, 0, 0), 2)[0] for X in (B, Bs)]; h = [p[0] for p in h if p is not None]; FT[i, j] = max(h) if h else np.nan
        for i in range(73): ok = np.isfinite(FT[i]); FT[i] = np.interp(yy, yy[ok], FT[i][ok]) if ok.any() else .05
        def front(y, z): i = np.clip((z - .80) / .01, 0, 71.99); j = np.clip((y + .18) / .01, 0, 35.99); a, c = i.astype(int), j.astype(int); f, g = i - a, j - c; return (FT[a, c] * (1 - f) + FT[a + 1, c] * f) * (1 - g) + (FT[a, c + 1] * (1 - f) + FT[a + 1, c + 1] * f) * g
        sk = princess_hair(b, back, front); tiara(b, sk); necklace(b)
    else: import lady_queen; lady_queen.dress(b, args)
