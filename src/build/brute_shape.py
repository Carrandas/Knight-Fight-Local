"""Heads of the men as numbers: reshaped base head, shape keys, weights. Head space: origin between the eyes, X forward, Y left, Z up, size of the 1.684 m body mesh (k = 1)."""
import os, sys
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.interpolate import PchipInterpolator as Pch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EYE = .0323; ER = .0119          # eye centre (y), eyeball radius
def sst(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def gau(P, c, r): return np.exp(-(((P - np.asarray(c)) / np.asarray(r)) ** 2).sum(-1))
class Base: pass
def base():
    q = np.load(ROOT + '/assets/base/head_base.npz'); b = Base()
    v = q['head1.v']; b.P = np.stack([-(v[:, 1] + .1258), v[:, 0] - 1.4626, v[:, 2] - .7667], 1).astype(float); b.F = q['head1.L'].reshape(-1, 4); b.UV = q['head1.uv'].reshape(-1, 4, 2).astype(float); b.fs = q['head1.fs']; n = len(b.P)
    E = np.unique(np.sort(np.concatenate([b.F[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0); b.E = E
    b.A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); b.S, b.F2, b.UV2 = catmull(b.F, b.UV, n)
    # which vertices belong to which patch; bag = inside of mouth, socket = behind the lids
    b.sets = {s: np.unique(b.F[b.fs == s]) for s in np.unique(b.fs)}; b.bag = np.zeros(n, bool); b.bag[b.sets[7]] = 1; b.socket = np.zeros(n, bool); b.socket[b.sets[5]] = b.socket[b.sets[6]] = 1; b.ear = np.zeros(n, bool); b.ear[b.sets[3]] = b.ear[b.sets[4]] = 1
    u = np.full((n, 2), np.nan); outer = ~np.isin(b.fs, (3, 4, 5, 6, 7, 36)); mu, mv = b.UV.mean(1).T; outer &= (mv > .42) & ~((mv > .82) & (np.abs(mu - .5) > .37)); b.socket[b.F[(mv > .82) & (np.abs(mu - .5) > .37)].ravel()] = 1; u[b.F[outer].ravel()] = b.UV[outer].reshape(-1, 2); b.uv = u; b.skin = ~np.isnan(u[:, 0]); return b
def catmull(F, UV, n):
    m = len(F); E = np.sort(np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]), 1); U, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.reshape(4, m).T; ne = len(U); val = np.bincount(U.ravel(), minlength=n).astype(float)
    Fp = sp.coo_matrix((np.full(4 * m, .25), (np.repeat(np.arange(m), 4), F.ravel())), (m, n)).tocsr(); mid = sp.coo_matrix((np.full(2 * ne, .5), (np.repeat(np.arange(ne), 2), U.ravel())), (ne, n)).tocsr()
    ef = sp.coo_matrix((np.ones(4 * m), (inv.ravel(), np.repeat(np.arange(m), 4))), (ne, m)).tocsr(); Ep = .5 * mid + .25 * (ef @ Fp)
    vf = sp.coo_matrix((np.ones(4 * m), (F.ravel(), np.repeat(np.arange(m), 4))), (n, m)).tocsr(); ve = sp.coo_matrix((np.ones(2 * ne), (U.ravel(), np.repeat(np.arange(ne), 2))), (n, ne)).tocsr(); iv = sp.diags(1 / val)
    Vp = iv @ iv @ (vf @ Fp) + 2 * iv @ iv @ (ve @ mid) + sp.diags((val - 3) / val); S = sp.vstack([Vp, Ep, Fp]).tocsr()
    f = np.arange(m) + n + ne; e = inv + n; F2 = np.concatenate([np.stack([F[:, i], e[:, i], f, e[:, (i + 3) % 4]], 1) for i in range(4)]); c = UV.mean(1); h = [(UV[:, i] + UV[:, (i + 1) % 4]) / 2 for i in range(4)]; U2 = np.concatenate([np.stack([UV[:, i], h[i], c, h[(i + 3) % 4]], 1) for i in range(4)]); return S, F2, U2
def normals(P, F):
    a = np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]]); N = np.zeros_like(P)
    for i in range(4): np.add.at(N, F[:, i], a)
    return N / np.maximum(1e-12, np.linalg.norm(N, axis=1, keepdims=True))
def harmonic(b, fix, val):
    """Smooth field over the mesh with given values at fixed vertices"""
    n = len(b.P); L = sp.diags(np.asarray(b.A.sum(1)).ravel()) - b.A; free = ~fix; x = np.where(fix, val, 0.); L = L.tocsr(); x[free] = spl.spsolve(L[free][:, free].tocsc(), -(L[free][:, fix] @ val[fix])); return x
def poly(q): return Pch(*np.array(q, float).T, extrapolate=True)
# ---------- the three faces: tables of measured heights, widths and hand-placed moves ----------
# z: base height -> wanted height; w: width factor of the face at a height (front, not the ears); moves: (centre, radius, shift), mirrored when centre y > 0
WHO = {}
WHO['white'] = dict(
    z=[(-.30, -.318), (-.20, -.216), (-.118, -.1315), (-.082, -.0905), (-.071, -.0785), (-.043, -.0495), (-.02, -.024), (0, 0), (.018, .0155), (.05, .049), (.114, .110)],
    w=[(-.30, .8), (-.18, 1.05), (-.13, 1.08), (-.118, 1.08), (-.10, 1.06), (-.08, 1.05), (-.06, 1.03), (-.03, .99), (0, .965), (.03, .96), (.114, .97)],
    moves=[((.018, 0, -.108), (.02, .022, .014), (.0045, 0, 0)), ((.012, .018, -.112), (.016, .012, .012), (.002, .004, -.002)),           # chin: forward, square
           ((-.045, .056, -.082), (.03, .03, .022), (0, .003, -.005)),                                                                     # jaw corner
           ((.012, .05, -.022), (.02, .02, .014), (.002, .0028, 0)), ((.0, .05, -.052), (.022, .018, .018), (-.002, -.0055, 0)),              # cheekbones out, cheeks hollow
           ((.024, .024, .016), (.014, .022, .009), (.0060, 0, -.0050)), ((.019, 0, .012), (.012, .011, .010), (.0035, 0, -.001)), ((.016, .026, -.071), (.014, .012, .012), (0, -.0036, .0010)),                 # brow ridge heavier and lower
           ((.030, 0, -.012), (.014, .009, .014), (.002, 0, 0)), ((.044, 0, -.036), (.012, .012, .010), (.0008, 0, -.001)), ((.024, .016, -.040), (.01, .007, .008), (0, .0015, 0)), # nose
           ((.028, 0, -.064), (.012, .018, .006), (.0018, 0, .0006)), ((.026, 0, -.078), (.012, .016, .006), (.0026, 0, -.0008)), ((.016, .03, -.071), (.012, .008, .01), (0, .0015, -.0008)),
           ((.010, .038, .009), (.012, .016, .006), (.0030, 0, -.0030))],                                                                  # hooded lids
    asym=.8)
WHO['dark'] = dict(
    z=[(-.30, -.32), (-.20, -.217), (-.118, -.1345), (-.082, -.0925), (-.071, -.0790), (-.043, -.0480), (-.02, -.0220), (0, 0), (.018, .0150), (.05, .046), (.114, .108)],
    w=[(-.30, 1.2), (-.18, 1.50), (-.13, 1.50), (-.118, 1.48), (-.10, 1.40), (-.08, 1.30), (-.06, 1.20), (-.03, 1.10), (0, 1.03), (.03, 1.0), (.08, .97), (.114, .95)],
    moves=[((.016, 0, -.108), (.022, .03, .016), (.009, 0, -.001)), ((.01, .024, -.110), (.018, .014, .013), (.005, .006, -.002)), ((.022, 0, -.094), (.012, .024, .005), (-.0030, 0, 0)),            # broad chin forward, groove under the lip
           ((-.045, .06, -.082), (.035, .03, .024), (0, .007, -.006)), ((-.09, .05, -.10), (.05, .03, .04), (0, .006, 0)), ((-.005, .05, -.100), (.024, .02, .016), (.004, .003, -.004)),          # jaw corners, jowls
           ((.012, .05, -.024), (.02, .02, .012), (.0055, .003, .0005)), ((.004, .047, -.056), (.022, .016, .016), (-.002, -.002, 0)),                                                          # cheekbones out, hollow below
           ((.024, .021, .018), (.015, .026, .0095), (.0112, 0, -.0050)), ((.012, .046, .015), (.016, .014, .011), (.0044, .001, -.0044)), ((.019, 0, .014), (.014, .012, .010), (.0085, 0, -.002)), ((.012, 0, .045), (.02, .05, .012), (.002, 0, 0)), ((.014, 0, .032), (.02, .05, .007), (-.0025, 0, 0)),     # brow like a roof, dip above it
           ((.028, 0, -.008), (.012, .010, .009), (.0042, 0, 0)), ((.024, .010, -.012), (.014, .009, .018), (.0022, .0012, 0)), ((.042, 0, -.034), (.013, .011, .012), (.0004, 0, .0010)), ((.034, .013, -.031), (.012, .006, .008), (-.0014, -.0012, 0)), ((.026, .018, -.041), (.010, .008, .008), (.0034, .0044, .0016)), ((.026, 0, -.022), (.010, .008, .007), (-.0024, 0, 0)),   # hump, broad back, heavy tip, wide nostrils
           ((.026, .018, -.078), (.014, .016, .010), (-.0012, 0, 0)), ((.016, .030, -.073), (.014, .011, .012), (0, .0016, -.0040)),
           ((.006, .034, -.016), (.01, .013, .005), (.0026, 0, .0005)), ((-.17, 0, -.06), (.03, .06, .04), (-.012, 0, 0)), ((-.14, 0, -.12), (.04, .06, .03), (-.012, 0, 0))],
    crook=((.034, 0, -.014), (.016, .013, .010), (0, .0062, 0)), crook2=((.043, 0, -.038), (.015, .018, .012), (0, -.0040, .0006)), asym=2.3, mouth=.13, lips=.62, size=1.055)
WHO['king'] = dict(
    z=[(-.30, -.32), (-.20, -.216), (-.118, -.129), (-.082, -.0885), (-.071, -.077), (-.043, -.051), (-.02, -.025), (0, 0), (.018, .0165), (.05, .05), (.114, .112)],
    w=[(-.30, 1.0), (-.18, 1.2), (-.13, 1.2), (-.118, 1.20), (-.10, 1.18), (-.08, 1.14), (-.06, 1.15), (-.03, 1.10), (0, 1.03), (.03, 1.01), (.114, 1.0)],
    moves=[((.014, .03, -.055), (.018, .016, .018), (.002, .003, -.003)), ((.004, .045, -.075), (.02, .018, .018), (.002, .003, -.004)),
           ((.016, .035, -.024), (.016, .016, .012), (.003, .001, 0)), ((.041, 0, -.034), (.013, .014, .013), (.0042, 0, -.0030)), ((.026, .016, -.039), (.011, .009, .009), (.002, .0050, -.0005)), ((.030, 0, -.012), (.012, .010, .010), (.0022, 0, 0)),
           ((.022, .024, .017), (.013, .02, .009), (.003, 0, -.0015)), ((.010, .040, .009), (.012, .014, .006), (.0025, 0, -.0032)), ((.008, .031, -.0145), (.010, .013, .0052), (.0058, 0, -.0008)), ((.010, .034, -.0235), (.012, .015, .0040), (-.0022, 0, 0)), ((.012, .046, -.046), (.018, .014, .014), (.0045, .004, -.0040)), ((.012, .044, .013), (.014, .013, .008), (.0030, 0, -.0042)),
           ((.028, 0, -.0615), (.012, .02, .007), (-.0015, 0, -.001)), ((.026, 0, -.081), (.012, .018, .007), (-.0008, 0, .0008))],
    asym=1.3)
def warp(P, who, asym=True):
    """Any points of the base head -> this man's face"""
    q = WHO[who]; P = np.asarray(P, float); x, y, z = P.T; Q = P.copy(); s = np.sign(y)
    for c, r, d in q['moves']:
        c, r, d = map(np.array, (c, r, d)); m = gau(P, c, r)
        Q += m[:, None] * d
        if c[1] > 1e-6: m = gau(P, c * [1, -1, 1], r); Q += m[:, None] * (d * [1, -1, 1])
    for k in ('crook', 'crook2'):
        if k in q: c, r, d = q[k]; Q += gau(P, c, r)[:, None] * np.array(d)
    dz = poly(q['z'])(z) - z; Q[:, 2] += dz; f = poly(q['w'])(z); eyew = np.exp(-((np.abs(y) - EYE) / .016) ** 2 - (z / .014) ** 2) * (x > -.02); f = 1 + (f - 1) * (1 - eyew); Q[:, 1] *= f       # the eye itself keeps its size
    back = sst(-.02, -.09, x) * sst(-.13, -.16, z); r = 1 - .45 * sst(-.165, -.25, z); cx = -.10; Q[:, 1] *= r; Q[:, 0] = cx + (Q[:, 0] - cx) * r                                                       # shoulders shrink into a column that disappears in the collar
    if 'mouth' in q: Q[:, 1] *= 1 - q['mouth'] * np.exp(-((z + .074) / .013) ** 2) * np.exp(-(y / .036) ** 4) * sst(-.01, .006, x)
    if 'lips' in q: t = z + .0715 + .10 * np.clip(np.abs(y) - .012, 0, .02) ; Q[:, 2] -= q['lips'] * np.where(np.abs(t) < .02, t * np.exp(-(t / .0085) ** 2), 0) * np.exp(-(y / .030) ** 4) * sst(-.005, .008, x); Q[:, 0] -= .0042 * np.exp(-(t / .008) ** 2) * np.exp(-(y / .028) ** 4) * sst(.0, .012, x)
    if asym: a = q['asym'] * .001; Q += np.stack([0 * z, a * .9 * np.sin(z * 38 + .4) * sst(-.09, .03, x), a * (.9 * np.exp(-((z - .012) / .012) ** 2) * np.tanh(y / .02) + 1.0 * np.exp(-((z + .072) / .012) ** 2) * np.tanh(y / .015)) * sst(-.03, .01, x)], 1)
    return Q
def headweights(P):
    x, y, z = P.T; mid = -.150 + np.clip(-.04 - x, -.02, .12) * .55; h = sst(-.5, .5, (z - mid) / .055); c = sst(-.165, -.215, z); W = np.stack([h * (1 - c), (1 - h) * (1 - c), c], 1); return W / W.sum(1, keepdims=True)     # head, neck, chest
LIDS = dict(white=(.04, .11), dark=(.015, .045), king=(.05, .05))          # resting change of the upper and lower lid's edge, radians
def rims(b):
    """Vertices on the edge of the eyelids per side, as functions azimuth -> elevation of the upper and lower lid"""
    return {g: np.intersect1d(b.sets[s], np.nonzero(b.skin)[0]) for s, g in ((6, 1), (5, -1))}
def keys(b, W, who):
    """name -> shift of every base vertex. W: warped points"""
    P = b.P; x, y, z = P.T; n = len(P); K = {}; g = lambda c, r: gau(P, c, r); s = np.sign(y); u = b.uv; m2 = lambda c, r: (g(c, r), g((c[0], -c[1], c[2]), r)); front = sst(-.05, -.01, x) * ~b.ear
    zero = lambda: np.zeros((n, 3))
    # mouth line and which side of it
    lipline = np.intersect1d(b.sets[7], np.nonzero(b.skin)[0]); ly = P[lipline, 1]; o = np.argsort(np.abs(ly)); mz = Pch(np.linspace(0, .026, 8), [np.mean([P[i, 2] for i in lipline if abs(abs(P[i, 1]) - q) < .0035] or [-.0715]) for q in np.linspace(0, .026, 8)])(np.clip(np.abs(y), 0, .026)); upper = z > mz
    up = np.where(b.skin & (np.abs(y) < .06) & (x > -.03), u[:, 1] > .6505, upper)
    if not hasattr(b, 'lipside'):          # the rolled-in part of the lips and the inside of the mouth belong to the lip they grow from (walked over the mesh, not judged by height)
        from scipy.sparse.csgraph import dijkstra
        w = np.linalg.norm(P[b.E[:, 0]] - P[b.E[:, 1]], axis=1); A = sp.coo_matrix((w, (b.E[:, 0], b.E[:, 1])), (n, n)).tocsr(); q = b.skin & (np.abs(y) < .034) & (x > -.005); far = lambda m: dijkstra(A, directed=False, indices=np.nonzero(m)[0], min_only=True, limit=.06)
        dU, dL = far(q & (z > -.0655) & (z < -.052)), far(q & (z < -.0775) & (z > -.092)); b.inner = ~b.skin & np.isfinite(np.minimum(dU, dL)) & (np.abs(z + .0715) < .05) & (x > -.03); b.lipside = np.where((b.inner | (q & (np.abs(z + .0715) < .012))) & (dU != dL), np.where(dU < dL, 1, 0), -1)
    if who == 'dark' and not (b.fs == 77).any(): dm = np.minimum(dU, dL); deep = b.inner | (q & np.isfinite(dm) & (dm > .0072) & (np.abs(y) < .0275) & (np.abs(z + .0715) < .009)); b.fs = np.where((deep[b.F].sum(1) >= 3) & (b.fs != 7), 77, b.fs)          # 77 = inside of the lips: dark and wet
    up = np.where(b.lipside >= 0, b.lipside == 1, up); near = np.exp(-(np.clip(np.abs(y) - .012, 0, 9) / .009) ** 2)
    fix = np.zeros(n, bool); val = np.zeros(n); q = (np.abs(y) < .0165) & (x > -.03); fix |= q & up & ((z > -.072) | b.inner) & (x > .002); lo = q & ~up & ((z < -.0725) | b.inner) & (z > -.118) & (x > .002); fix |= lo; val[lo] = 1; fix |= (z > -.028) | b.ear | ((x < -.085)) | (z < -.19); jaw = harmonic(b, fix, val); b.jaw = jaw
    def hinge(a, w):
        c = np.array([-.078, 0, -.018]); d = W - c; ca, sa = np.cos(a * w), np.sin(a * w); r = np.stack([d[:, 0] * ca + d[:, 2] * sa, d[:, 1], -d[:, 0] * sa + d[:, 2] * ca], 1); return r + c - W
    K['jaw_open'] = hinge(np.radians(17), jaw); K['jaw_open'] += (g((.012, .028, -.073), (.012, .008, .010)) + g((.012, -.028, -.073), (.012, .008, .010)))[:, None] * np.stack([0 * s, -s * .0035, 0 * s], 1)
    lipU = np.exp(-(np.clip(z - mz, 0, 1) / .0075) ** 2) * up * near * front; lipL = np.exp(-(np.clip(mz - z, 0, 1) / .0085) ** 2) * ~up * near * front
    dU = np.minimum(z - mz, .012) * lipU; dL = np.minimum(mz - z, .012) * lipL
    v = zero(); v[:, 0] = -.0032 * (lipU + lipL); v[:, 2] = -.35 * dU + .38 * dL + .0012 * (lipL + g((.018, 0, -.095), (.012, .016, .010))) - .0006 * lipU; m, mm = m2((.014, .029, -.072), (.012, .008, .010)); v[:, 1] += -.0008 * (mm * -1 + m); jl, jr = m2((-.03, .055, -.07), (.02, .02, .018)); v[:, 1] += .0016 * (jl - jr); K['press'] = v                      # lips rolled in, jaw muscle
    v = zero()
    for sd, a in ((1, 1.12), (-1, .9)):                  # smile, a little stronger on one side
        c = lambda *q: (q[0], sd * q[1], q[2]); m = g(c(.015, .027, -.071), (.016, .014, .014)); v += (a * m)[:, None] * np.array([-.0045, sd * .0062, .0055]); m = g(c(.012, .038, -.040), (.018, .015, .016)); v += (a * m)[:, None] * np.array([.0030, sd * .0018, .0040]); m = g(c(.008, .036, -.015), (.012, .015, .006)); v += (a * m)[:, None] * np.array([.0010, 0, .0016]); m = g(c(.02, .017, -.040), (.012, .008, .008)); v += (a * m)[:, None] * np.array([0, sd * .0014, .0008])
        m = g(c(.012, .034, -.058), (.010, .005, .012)); v += (a * m)[:, None] * np.array([-.0014, 0, 0])
    v[:, 2] += -.18 * dU + .15 * dL; v[:, 0] -= .0012 * (lipU + lipL); K['smile'] = v
    v = zero()
    for sd, a in ((1, 1.), (-1, 1.15)):
        c = lambda *q: (q[0], sd * q[1], q[2]); m = g(c(.022, .013, .021), (.016, .012, .015)); v += (a * m)[:, None] * np.array([.0018, -sd * .0028, .0068]); m = g(c(.018, .042, .018), (.016, .014, .012)); v += (a * m)[:, None] * np.array([0, 0, -.0022]); m = g(c(.015, .026, -.072), (.012, .010, .009)); v += (a * m)[:, None] * np.array([0, sd * .0005, -.0022]); m = g(c(.012, .024, .008), (.01, .011, .005)); v += (a * m)[:, None] * np.array([0, 0, .0016])
    v[:, 2] += .0035 * g((.018, 0, .05), (.02, .035, .02)); K['worry'] = v
    v = zero()
    for sd, a in ((1, 1.05), (-1, .95)):
        c = lambda *q: (q[0], sd * q[1], q[2]); m = g(c(.022, .013, .018), (.016, .012, .012)); v += (a * m)[:, None] * np.array([.0028, -sd * .0036, -.0058]); m = g(c(.018, .036, .019), (.016, .016, .012)); v += (a * m)[:, None] * np.array([.0010, -sd * .0010, -.0032]); m = g(c(.010, .034, .008), (.01, .015, .004)); v += (a * m)[:, None] * np.array([0, 0, -.0012])
    v[:, 2] -= .0025 * g((.018, 0, .045), (.02, .035, .018)); K['brow_down'] = v * ([.8, .8, .30] if who == 'dark' else 1.)
    v = zero(); m = np.exp(-(np.clip(np.abs(y), 0, 1) / .055) ** 4) * np.exp(-((z - .024) / .018) ** 2) * sst(-.02, .005, x); v[:, 2] = .0072 * m * (1 + .12 * np.tanh(y / .02)); v[:, 0] = .0005 * m; K['brow_up'] = v
    v = zero()
    for sd, a in ((-1, 1.75), (1, .95)) if who == 'dark' else ((-1, 1.25), (1, .45)):                 # sneer: scarred side (his right) curls up
        c = lambda *q: (q[0], sd * q[1], q[2]); lin_ = b.inner & (who == 'dark'); f = up * front * np.where(lin_, 1.12, np.where(b.bag, .8 if who != 'dark' else 1., 1.)); m = np.exp(-((y - sd * .014) / .013) ** 2) * np.where(lin_ & (z - mz < .03), 1., np.exp(-(np.clip(z - mz, 0, 1) / .016) ** 2)) * f; v += (a * m)[:, None] * np.array([.0022, 0, .0072]); m = g(c(.022, .018, -.036), (.012, .009, .012)); v += (a * m)[:, None] * np.array([.0008, sd * .0014, .0038]); m = g(c(.014, .030, -.030), (.014, .012, .012)); v += (a * m)[:, None] * np.array([.0024, 0, .0028]); m = g(c(.024, .010, .012), (.012, .012, .010)); v += (a * m)[:, None] * np.array([.0010, 0, -.0022]); m = g(c(.008, .034, -.014), (.012, .014, .006)); v += (a * m)[:, None] * np.array([.0006, 0, .0016])
        m = np.exp(-((y - sd * .012) / .013) ** 2) * lipL; v += (a * m)[:, None] * np.array([.0008, 0, -.0022])
    if who == 'dark':
        for sd in (1, -1): m = g((.027, sd * .017, -.040), (.012, .009, .008)); v += m[:, None] * np.array([.0008, sd * .0016, .0012])
        m = np.exp(-(y / .020) ** 4) * np.where(b.inner & ~up & (z - mz > -.03) & (x > .005), 1.05, lipL); v += m[:, None] * np.array([.0004, 0, -.0034])
    K['sneer'] = v
    # lids: on the eyeball, in angles
    K['blink'], K['wide'], K['look_u'], K['look_d'] = zero(), zero(), zero(), zero(); b.lid = {}; b.rest = zero()
    for sd in (1, -1):
        C = np.array([0, sd * EYE, 0]); d = W - C; r = np.linalg.norm(d, axis=1); az = np.arctan2(d[:, 1] * sd, d[:, 0]); el = np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])); S = b.sets[10 if sd > 0 else 9]; S = S[b.skin[S]]; S = S[(r[S] < .021) & (d[S, 0] > -.004)]; isu = u[S, 1] > .7445; ag = np.linspace(-1.1, 1.45, 24)
        def margin(q, f): v = np.array([f(el[q][np.abs(az[q] - a) < .075]) if (np.abs(az[q] - a) < .075).any() else np.nan for a in ag]); ok = ~np.isnan(v); c = np.polyfit(ag[ok], v[ok], 4); return np.polyval(c, ag)
        U, Lw = (ag, margin(S[isu], np.min)), (ag, margin(S[~isu], np.max)); eu = np.interp(az, *U); lw = np.interp(az, *Lw); lw = np.minimum(lw, eu - .02); b.lid[sd] = (C, U, Lw); a0, a1 = -1.15, 1.45; win = sst(a0 - .25, a0 + .10, az) * sst(a1 + .25, a1 - .10, az) * sst(.032, .017, r) * (d[:, 0] > -.012); isup = np.where(b.skin & np.isin(np.arange(n), S), u[:, 1] > .7445, el > .5 * (eu + lw)); et = 1.15; eb = -1.25
        tu = np.clip((et - el) / np.maximum(.05, et - eu), 0, 1.) ** 1.3; tl = np.clip((el - eb) / np.maximum(.05, lw - eb), 0, 1.) ** 1.3
        def lids(cu, cl):
            """cu, cl: change of elevation of the upper and lower lid's edge"""
            e = el + win * np.where(isup, tu * cu, tl * cl); rr = np.maximum(r, np.where((np.abs(e) < .55) & (np.abs(az) < .55) & (win > .5), ER + .0016, 0)) if 0 else r; h = rr * np.cos(e); N = np.stack([h * np.cos(az), h * np.sin(az) * sd, rr * np.sin(e)], 1) + C; q = N - W; q[win < 1e-4] = 0; return q
        gap = eu - lw; L0 = lids(*LIDS[who]); b.rest += L0; Q = W + L0 - C; rq = np.linalg.norm(Q, axis=1); lo = ER + np.where(b.skin, .0007, .0004); m = (rq < lo) & (Q[:, 0] > -.004) & (rq > .006); b.rest[m] += (Q * (lo / np.maximum(rq, 1e-9) - 1)[:, None])[m]; K['blink'] += lids(-(gap * .86 - .015), gap * .13); K['wide'] += lids(.16 * np.clip(gap / .6, 0, 1), -.05 * np.clip(gap / .6, 0, 1)); K['look_u'] += lids(.16 * np.clip(gap / .6, 0, 1), .05); K['look_d'] += lids(-.36 * np.clip(gap / .6, 0, 1), -.10 * np.clip(gap / .6, 0, 1))
    K['wide'] += K['brow_up'] * .35; b.mz = mz; b.up = up; return K
