"""Hair of the men as numbers (warped head space, k = 1): long hair and beards grow lock by lock and are pushed out of the skin; brows, lashes and stubble are short curves."""
import numpy as np
from scipy.spatial import cKDTree
from brute_shape import *
from brute_paint import beardzone, lipzone, scalpzone
U = lambda v: v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))
class Skin:
    """Warped surface with roots, uv, normals; b.P2 base-space, W2 warped"""
    def __init__(s, b, W2): s.b, s.W = b, W2; s.N = normals(W2, b.F2); s.F = b.F2; e = W2[s.F]; s.area = np.linalg.norm(np.cross(e[:, 2] - e[:, 0], e[:, 3] - e[:, 1]), axis=1) / 2; s.ok = ~np.isin(b.fs2, (5, 6, 7, 36, 77)) & ((b.UV2[:, :, 1].mean(1) < .82) | (np.abs(b.UV2[:, :, 0].mean(1) - .5) < .37)); s.tree = cKDTree(W2[~np.isin(np.arange(len(W2)), np.unique(s.F[~s.ok]))]); s.ti = np.nonzero(~np.isin(np.arange(len(W2)), np.unique(s.F[~s.ok])))[0]
    def sample(s, mask, n, seed=0):
        """n random points where mask(base points) is high -> positions, normals, uv, base positions"""
        rng = np.random.default_rng(seed); C = s.b.P2[s.F].mean(1); p = np.where(s.ok, s.area, 0) * np.clip(mask(C), 0, None); f = rng.choice(len(p), n, p=p / p.sum()); u, v = rng.random((2, n)); w = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1); q = lambda A: np.einsum('ij,ijk->ik', w, A[s.F[f]]); return q(s.W), U(q(s.N)), np.einsum('ij,ijk->ik', w, s.b.UV2[f]), q(s.b.P2)
    def nearest(s, p): d, i = s.tree.query(p); f = s.ti[i]; return f
def push(p, trees, clear):
    """Moves points out of the surfaces: trees = [(kdtree, points, normals, extra distance)]"""
    q = p.reshape(-1, 3); cl = np.broadcast_to(clear, p.shape[:-1]).reshape(-1)
    for t, V, N, ex in trees: d, i = t.query(q, workers=4); h = ((q - V[i]) * N[i]).sum(1); m = (h < cl + ex) & (d < .06); q = q + (np.where(m, cl + ex - h, 0))[:, None] * N[i]
    return q.reshape(p.shape)
def grow(sk, roots, locks, length, field, clear, trees, K=16, steps=34, wave=(.008, .06), clump=.85, spread=.0035, frizz=.0015, fly=.06, seed=1, layer=1.):
    """Locks are simulated first, every hair then belongs to one. field(p, d, s, r, x0) -> new direction (not normalised); s = length so far"""
    rng = np.random.default_rng(seed); P, N, uv, B = roots; n = len(P); pick = [int(rng.integers(n))]; dd = np.full(n, 9.)      # locks spread evenly
    for _ in range(locks - 1): dd = np.minimum(dd, np.linalg.norm(P - P[pick[-1]], axis=1)); pick.append(int(np.argmax(dd * rng.uniform(.6, 1, n))))
    g = np.array(pick); p0, n0 = P[g], N[g]; L = length(B[g]) * rng.uniform(.84, 1.1, locks); ds = L / steps; lay = rng.random(locks); p = p0.copy(); d = n0.copy(); G = [p0]
    for i in range(steps): s = ds * (i + 1); d = U(field(p, d, s, lay, p0, n0, rng)); q = p + d * ds[:, None]; q = push(q, trees, np.minimum(s * .8, clear(s, lay) * layer)); d = U(U(q - p) * .7 + d * .3); p = q; G.append(p)
    G = np.stack(G, 1); T = U(np.gradient(G, axis=1)); s = np.linspace(0, 1, steps + 1)[None] * L[:, None]; a = U(np.cross(T, [0.13, .2, 1.])); c = np.cross(T, a); lam = wave[1] * rng.uniform(.75, 1.35, locks)[:, None]; ph = rng.uniform(0, 6.28, locks)[:, None]; amp = wave[0] * rng.uniform(.55, 1.25, locks)[:, None] * np.clip(s / (.10 if L.max() > .2 else .05), 0, 1) ** 1.2; turn = rng.choice([-1, 1], locks)[:, None]
    # hairs
    dist, near = cKDTree(p0).query(P + rng.normal(0, .0022, P.shape), k=2); j = near[np.arange(n), (rng.random(n) < .25).astype(int)]; t = np.linspace(0, 1, K) ** 1.05; cut = rng.uniform(.72, 1.0, n) * np.where(rng.random(n) < .12, .7, 1); ti = t[None] * cut[:, None] * steps; i0 = np.minimum(ti.astype(int), steps - 1); f = (ti - i0)[..., None]; at = lambda A: A[j[:, None], i0] * (1 - f) + A[j[:, None], i0 + 1] * f
    X = at(G); aa, cc = at(a), at(c); S = at(s[..., None])[..., 0]; w = 2 * np.pi * S / lam[j] + ph[j] + rng.normal(0, .16, n)[:, None]; A = at(amp[..., None])[..., 0] * rng.uniform(.8, 1.2, n)[:, None]; X = X + aa * (A * np.cos(w))[..., None] + cc * (A * .7 * turn[j] * np.sin(w))[..., None]
    X -= (aa * (A * 0)[..., None]); k = t[None]; cl = clump * sst(.03, .55, k); delta = P - p0[j]; X += delta[:, None] * (1 - cl)[..., None]; r = rng.normal(0, 1, (n, 2)); rad = spread * np.sin(np.clip(k * 1.15, 0, 1) * np.pi * .72) ** .8 * sst(0, .2, k); X += (aa * r[:, :1, None] + cc * r[:, 1:, None]) * rad[..., None]
    z = np.cumsum(rng.normal(0, 1, (n, K, 3)), 1) / np.sqrt(K); z -= z[:, :1]; fl = np.where(rng.random(n) < fly, rng.uniform(2.5, 6, n), 1); X += z * (frizz * fl)[:, None, None] * np.sqrt(k)[..., None] * 1.6; X[:, 0] = P - N * .0008
    X[:, 1:] = push(X[:, 1:], trees, np.minimum(.0012, S[:, 1:] * .3)); return X.astype(np.float32), uv.astype(np.float32), j
def short(roots, direction, length, lift, bend, K=4, seed=2, jitter=.2):
    rng = np.random.default_rng(seed); P, N, uv, B = roots; d = direction(B); d = d - N * (d * N).sum(1, keepdims=True); d = U(U(d) + rng.normal(0, jitter, d.shape)); L = length(B) * rng.uniform(.65, 1.15, len(P)); t = np.linspace(0, 1, K)[None, :, None]; lf = np.broadcast_to(lift(B) if callable(lift) else lift, len(P))[:, None, None] * rng.uniform(.6, 1.4, len(P))[:, None, None]; X = P[:, None] - N[:, None] * .0004 + L[:, None, None] * t * (U(d)[:, None] * (1 - .3 * lf) + N[:, None] * lf * (1 - bend * t)); return X.astype(np.float32), uv.astype(np.float32)
BROW = dict(white=[(7, 10.0), (17, 12.0), (29, 14.6), (40, 14.3), (51, 9.8)], dark=[(6, 11.0), (15, 14.8), (28, 19.6), (40, 20.8), (52, 13.5)], king=[(9, 17.5), (18, 20.5), (29, 22.5), (40, 20.0), (50, 12.5)])
def browmask(who):
    q = np.array(BROW[who]) / 1000; f = Pch(*q.T); h = dict(white=.0034, dark=.0052, king=.0036)[who]
    def m(P): a = np.abs(P[:, 1]); t = np.clip((a - q[0, 0]) / (q[-1, 0] - q[0, 0]), -.2, 1.2); hh = h * np.interp(t, [-.1, .05, .3, .7, 1.], [.5, .95, 1.1, .85, .45]); return np.exp(-((P[:, 2] - f(np.clip(a, q[0, 0], q[-1, 0]))) / hh) ** 2) * sst(-.04, .06, t) * sst(1.06, .92, t) * (P[:, 0] > -.03) * (1 - (who == 'dark') * np.exp(-((P[:, 1] + .0432) / .0016) ** 2))
    return m
def brows(sk, who, n):
    q = np.array(BROW[who]) / 1000; f = Pch(*q.T)
    def dirs(P): a = np.abs(P[:, 1]); s = np.sign(P[:, 1]); t = np.clip((a - q[0, 0]) / (q[-1, 0] - q[0, 0]), 0, 1); above = np.clip((P[:, 2] - f(np.clip(a, q[0, 0], q[-1, 0]))) / .003, -1, 1); return np.stack([0 * a, s * (.25 + 1.1 * t), 1.15 - 1.75 * t - .55 * above], 1)
    L = dict(white=.0082, dark=.0105, king=.0150)[who]; return short(sk.sample(browmask(who), n, 11), dirs, lambda P: L * np.interp(np.abs(P[:, 1]), [.008, .02, .045], [.75, 1, .8]), dict(white=.22, dark=.50, king=.6)[who], .8, 5, 12, dict(white=.13, dark=.34, king=.28)[who])
def lashes(sk, b, who, nu=100, nl=45):
    rng = np.random.default_rng(4); out, uvs = [], []
    lv = np.full((len(sk.W), 2), np.nan); lv[sk.F[sk.ok].ravel()] = b.UV2[sk.ok].reshape(-1, 2)
    for sd, (C, Uq, Lq) in b.lid.items():
        for n, (az, el), up in ((nu, Uq, 1), (nl, Lq, -1)):
            a = rng.uniform(-.80, 1.32, n); e = np.interp(a, az, el); r = ER + .0016; p = C + r * np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a) * sd, np.sin(e)], 1); i = sk.nearest(p); L = (.0060 if up > 0 else .0032) * np.interp(a, [-.8, 0, .9, 1.3], [.5, .9, 1.15, .9]) * rng.uniform(.75, 1.1, n) * dict(white=1, dark=.75, king=.85)[who]; o = np.stack([np.cos(a) * .9, np.sin(a) * sd * 1.05 + rng.normal(0, .12, n), np.full(n, -.15 * up)], 1); o = U(o); t = np.linspace(0, 1, 6)[None, :, None]; X = sk.W[i][:, None] + (o[:, None] * t + np.array([0, 0, 1.]) * up * (.85 if up > 0 else .45) * t ** 2) * L[:, None, None]; out.append(X); uvs.append(lv[i])
    return np.concatenate(out).astype(np.float32), np.concatenate(uvs).astype(np.float32)
# ---------- styles ----------
def white_hair(sk, trees, n=34000):
    r = sk.sample(lambda P: scalpzone(P, 'white') * ~(np.abs(P[:, 1]) > .085), n, 21)
    def field(p, d, s, lay, p0, n0, rng):
        sg = np.where(np.abs(p0[:, 1]) < .0015, np.sign(lay - .5), np.sign(p0[:, 1])); early = np.exp(-s / .032)[:, None]; front = sst(-.05, .0, p0[:, 0]); top = sst(.035, .085, p0[:, 2])
        start = n0 * (.18 + .55 * top)[:, None] + np.stack([-.55 - .30 * front, sg * (.62 * top), -.55 + .75 * top], 1); g = np.stack([0 * s, 0 * s, -np.clip(s / .05, .25, 1.)], 1); q = d * 1.35 + start * early * 1.5 + g * .75
        low = sst(.06, .0, p[:, 2]); q[:, 0] -= low * np.clip((p[:, 0] + .050 + .014 * lay) / .03, 0, 1.2) * .8; q[:, 1] -= sg * .30 * np.clip((np.abs(p[:, 1]) - .080 - .016 * lay) / .02, 0, 1.5) * sst(-.16, -.12, p[:, 2]); q[:, 0] += sst(-.13, -.19, p[:, 2]) * np.where(p[:, 0] > -.095, .22, -.12); return q
    return grow(sk, r, 520, lambda B: np.interp(np.degrees(np.arctan2(np.abs(B[:, 1]), B[:, 0] + .075)), [0, 50, 100, 180], [.40, .36, .30, .27]) - .25 * np.clip(.02 - B[:, 2], 0, .1), field, lambda s, l: .002 + (.003 + .008 * l) * sst(.0, .045, s), trees, K=18, steps=38, wave=(.0075, .062), clump=.93, spread=.0030, frizz=.0008, fly=.05, seed=22)
def king_hair(sk, trees, n=8000):
    """White hair from under the crown over the ears to the collar, ends curl outward"""
    r = sk.sample(lambda P: scalpzone(P, 'king'), n, 21)
    def field(p, d, s, lay, p0, n0, rng): sg = np.sign(p0[:, 1]); e = np.exp(-s / .02)[:, None]; q = d * 1.4 + e * (n0 * .7 + np.stack([-.45 + 0 * s, sg * .25, -.2 + 0 * s], 1)) + np.stack([-.10 + 0 * s, 0 * s, -.62 + 0 * s], 1); q[:, 1] += sg * (.14 + .45 * sst(-.07, -.13, p[:, 2])); return q
    return grow(sk, r, 230, lambda B: np.interp(B[:, 2], [-.07, 0, .06, .1], [.080, .130, .170, .19]), field, lambda s, l: .004 + (.004 + .013 * l) * sst(.01, .05, s), trees, K=10, steps=24, wave=(.0065, .055), clump=.80, spread=.0042, frizz=.0020, fly=.10, seed=23)
def king_beard(sk, trees, n=12000):
    """Full, broad and wavy: from the ears over the cheeks, a rounded mass on the chest, a thick moustache over it"""
    def m(P): x, y, z = P.T; return beardzone(P) * sst(-.150, -.122, z) * (1 + 1.4 * np.exp(-(y / .03) ** 2)) + 2.2 * np.exp(-((z + .056) / .0075) ** 2) * (np.abs(y) < .033) * (x > 0) * (1 - lipzone(P, 1.05)) * sst(.0385, .0465, -z) * (np.abs(y) > .001)
    r = sk.sample(m, n, 31); chin = lambda B: np.exp(-(B[:, 1] / .045) ** 2) * sst(-.070, -.10, B[:, 2]) * sst(-.08, -.02, B[:, 0]); mou = lambda B: (np.abs(B[:, 1]) < .036) & (B[:, 2] > -.0705) & (B[:, 0] > 0)
    def length(B): return np.where(mou(B), np.interp(np.abs(B[:, 1]), [0, .012, .03], [.030, .052, .062]), .055 + .078 * chin(B) + .068 * sst(-.02, -.09, B[:, 2]))
    def field(p, d, s, lay, p0, n0, rng):
        mo = (np.abs(p0[:, 1]) < .037) & (p0[:, 2] > -.0745) & (p0[:, 0] > 0); sg = np.sign(p0[:, 1]); e = np.exp(-s / .024)[:, None]; wide = p0[:, 1] * (1.42 + .40 * lay); q = d * 1.15 + e * n0 * (.9 + .8 * lay)[:, None] + np.stack([.16 * np.exp(-s / .07), 7. * (wide - p[:, 1]) - sg * 2.2 * np.clip(s - .10, 0, 1), -.60 + 0 * s], 1); w = d * 1.05 + e * n0 * .55 + np.stack([.10 - 1.5 * s, sg * (.95 - 9 * s), -.36 - 9 * s], 1); return np.where(mo[:, None], w, q)
    return grow(sk, r, 460, length, field, lambda s, l: .0035 + (.006 + .026 * l) * sst(.004, .05, s), trees, K=10, steps=24, wave=(.0072, .040), clump=.74, spread=.0046, frizz=.0030, fly=.12, seed=32)
