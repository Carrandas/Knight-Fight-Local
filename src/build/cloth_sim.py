"""Cloth and hair of the horses as numbers: builds the pattern of the covering and the guide strands on a horse's body, runs the solver (assets/cloth/solver.dll) through a shot. Used by src/cloth.py inside Blender (needs mathutils for ray casts)."""
import ctypes as ct, os, sys, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import skel
SUB, WARM = 20, 46
class A_(ct.Structure): _fields_ = [(k, ct.c_int) for k in 'N F sub M T K C iters ncol threads'.split()] + [(k, ct.c_float) for k in 'dt gravity drag skin bodydamp airdamp friction thick gust ground carry soft'.split()] + [(k, ct.c_void_p) for k in 'x0 w side ij rest comp col A An maxd back tie tielen tri sph sside cap lat wind air dts out'.split()]
_dll = None
CPP = os.path.dirname(os.path.abspath(__file__)) + '/cloth_solver.cpp'
def dllname(): return ROOT + '/assets/cloth/solver_' + hashlib.md5(open(CPP, 'rb').read()).hexdigest()[:8] + '.dll'      # one file per version: others may have the old one open
def solve(**k):
    global _dll
    if _dll is None: _dll = ct.CDLL(dllname())
    ints = ('side', 'ij', 'col', 'tie', 'tri', 'sside'); a = A_(); keep = []
    for n, v in k.items():
        if isinstance(v, np.ndarray): v = np.ascontiguousarray(v, np.int32 if n in ints else np.float32); keep.append(v); setattr(a, n, v.ctypes.data)
        else: setattr(a, n, v)
    out = np.zeros((a.F, a.N, 3), np.float32); a.out = out.ctypes.data; r = _dll.solve(ct.byref(a)); assert r == 0 and np.isfinite(out).all(), ('solver', r); return out

# ---------- motion before the shot ----------
def mend(M):
    """The first and last row are sometimes only copies: let them move on"""
    M = M.astype(float).copy(); d = lambda a, b: abs(M[a, :, :3, 3] - M[b, :, :3, 3]).max()
    if d(0, 1) < .3 * d(1, 2): M[0, :, :3, 3] = 2 * M[1, :, :3, 3] - M[2, :, :3, 3]
    if d(-1, -2) < .3 * d(-2, -3): M[-1, :, :3, 3] = 2 * M[-2, :, :3, 3] - M[-3, :, :3, 3]
    return M
def _mix(M, t):
    """Rows of M at broken row numbers t"""
    i = np.clip(np.floor(t).astype(int), 0, len(M) - 2); k = (t - i)[:, None, None, None]; W = M[i] * (1 - k) + M[i + 1] * k; x = unit(W[..., :3, 0]); y = W[..., :3, 1]; y = unit(y - (y * x).sum(-1, keepdims=True) * x); W[..., :3, 0], W[..., :3, 1], W[..., :3, 2] = x, y, np.cross(x, y); return W
def before(M, sk, n=WARM):
    """How the movement was before the first row: (broken row numbers, transforms, stride in rows) of n rows that lead into row 0. Repeats the gait if there is one, else rolls on with the first speed."""
    M = M.astype(float); j = sk.names.index('spine.004'); F = len(M)
    def flat(Q): R = Q[:, j, :3, :3]; P = Q[:, :, :3, 3]; a = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0])); G = mat4(rot('z', a), np.stack([P[:, j, 0], P[:, j, 1], 0 * a], -1)); return G, np.einsum('fab,fnb->fna', np.linalg.inv(G)[:, :3, :3], P - G[:, None, :3, 3])
    p = np.arange(6, F - 1.01, .125); best = (1e9, 0); v = M[1, j, :3, 3] - M[0, j, :3, 3]; v[2] = 0
    if len(p) and np.linalg.norm(v) > .012:
        G, rel = flat(M); Ga, a = flat(_mix(M, p)); Gb, b = flat(_mix(M, p + 1)); sv = np.linalg.norm(Gb[:, :2, 3] - Ga[:, :2, 3], axis=1); e = np.sqrt(((a - rel[0]) ** 2).sum(-1).mean(1)) + 1.5 * np.sqrt(((b - a - rel[1] + rel[0]) ** 2).sum(-1).mean(1)) + .3 * abs(sv - np.linalg.norm(v)) + .0005 * p; i = int(e.argmin()); best = (float(e[i]), float(p[i]))
    e, p = best
    if os.environ.get('CLOTH_TALK'): print('  stride', best)
    if e < .15:
        D = G[0] @ np.linalg.inv(Ga[i]); t, X = [], []
        for k in range(n, 0, -1): m = int(np.ceil(k / p)); t.append(m * p - k); X.append(np.linalg.matrix_power(D, m))
        return np.array(t), np.array(X), p
    return np.zeros(n), np.array([mat4(np.eye(3), -v * (n - i)) for i in range(n)]), 0
def extend(M, lead):
    t, X, p = lead; M = M.astype(float); W = np.einsum('fab,fnbc->fnac', X, _mix(M, t))
    if p: D = M[0] - np.einsum('ab,nbc->nac', X[-1], _mix(M, np.array([p]))[0]); W[:, :, :3, 3] += D[None, :, :3, 3] * (t / p)[:, None, None]      # the small difference between two strides is spread over the stride
    return np.concatenate([W, M])

# ---------- the horse's body ----------
class Body:
    """verts (n,3) in rest pose, tris, weights (n, bones of sk)"""
    def __init__(s, sk, v, tris, W):
        from mathutils.bvhtree import BVHTree
        s.sk, s.v, s.tris, s.W = sk, v.astype(float), tris, W / np.maximum(1e-9, W.sum(1, keepdims=True)); s.main = s.W.argmax(1); nm = np.array(sk.names); s.name = nm[s.main]; tx = sk.rest['tail.001'][0] - .235 * sk.rest['spine.004'][2] / 1.541; s.name = np.where(np.char.startswith(s.name, 'tail') & (s.v[:, 0] > tx), 'spine.001', s.name); fn = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]); s.n = np.zeros_like(s.v)
        for i in range(3): np.add.at(s.n, tris[:, i], fn)
        s.n = unit(s.n); s.k = sk.rest['spine.004'][2] / 1.541
        no = np.array([x.startswith(('tail', 'head', 'ear', 'eye', 'nose', 'jaw', 'skull', 'mane', 'neck.002', 'neck.003', 'neck.004')) for x in s.name]); s.trunk_t = tris[~no[tris].any(1)]; s.trunk = BVHTree.FromPolygons(s.v.tolist(), s.trunk_t.tolist()); nt = np.array([x.startswith('tail') for x in s.name]); s.all_t = tris[~nt[tris].any(1)]; s.all = BVHTree.FromPolygons(s.v.tolist(), s.all_t.tolist())
    def weights_at(s, p, tree=None):
        t = s.trunk_t if tree is None else s.all_t; tree = tree or s.trunk; out = np.zeros((len(p), s.W.shape[1]))
        for i, q in enumerate(p):
            c, n, f, d = tree.find_nearest(q.tolist()); t3 = t[f]; w = 1 / (np.linalg.norm(s.v[t3] - np.array(c), axis=1) + 1e-4); out[i] = (s.W[t3] * w[:, None]).sum(0) / w.sum()
        return out
    def spheres(s, spacing=.05, rmax=.075, skip=()):
        """Spheres inside the body that touch the skin: (centres, radii, weights, side)"""
        ok = np.array([not x.startswith(('ear', 'eye', 'nose', 'tail', 'mane', *skip)) for x in s.name]) & (np.linalg.norm(s.n, axis=1) > .5); ids = np.nonzero(ok)[0]; g = np.random.default_rng(5); g.shuffle(ids); cell = {}; pick = []
        for i in ids:
            k = tuple((s.v[i] // spacing).astype(int))
            if any(np.linalg.norm(s.v[i] - s.v[j]) < spacing for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) for j in cell.get((k[0] + a, k[1] + b, k[2] + c), ())): continue
            cell.setdefault(k, []).append(i); pick.append(i)
        c, r = [], []
        for i in pick:
            h = s.all.ray_cast((s.v[i] - s.n[i] * .004).tolist(), (-s.n[i]).tolist(), .3); q = min(rmax, (h[3] + .004) / 2 if h[0] is not None else rmax); q = max(q, .012); c.append(s.v[i] - s.n[i] * q); r.append(q)
        nm = s.name[pick]; return np.array(c), np.array(r), s.W[pick], np.array([1 if x.endswith(('.L', '.L.001')) and not x.startswith(('breast', 'pelvis', 'skull')) else -1 if x.endswith(('.R', '.R.001')) and not x.startswith(('breast', 'pelvis', 'skull')) else 0 for x in nm])
def skin(M, sk, p, W, vec=False):
    """Linear skinning: rest points (n,3) -> (F,n,3)"""
    use = np.nonzero(W.max(0) > 1e-4)[0]; rest = np.array([sk.rest[sk.names[i]] for i in use]); Mu = M[:, use]; R = Mu[..., :3, :3]; Wu = (W[:, use] / W[:, use].sum(1, keepdims=True)).astype(np.float32); T = Mu[..., :3, 3] - (R @ rest[None, :, :, None])[..., 0]; o = T[:, :1].mean(1, keepdims=True); G = np.concatenate([R, (T - o)[..., None]], -1).astype(np.float32).reshape(len(M), len(use), 12); p = p.astype(np.float32)
    B = np.matmul(Wu, G).reshape(len(M), len(p), 3, 4); q = B[..., 0] * p[:, :1] + B[..., 1] * p[:, 1:2] + B[..., 2] * p[:, 2:3]
    return unit(q) if vec else q.astype(float) + B[..., 3] + o

# ---------- the covering ----------
def smooth1(a, n, axis):
    for _ in range(n): b = np.moveaxis(a, axis, 0); c = b.copy(); c[1:-1] = (b[:-2] + 2 * b[1:-1] + b[2:]) / 4; a = np.moveaxis(c, 0, axis)
    return a
def covering(body, hem=.62, rows=50, step=.021, fold=.27, amp=.080, flare=.10, mass_=1.7, bend=.010, limp=5., scallop=0., collar_=0., slits=(), seed=1, offset=.016, over=None, front=.30, rear=.74, keepoff=.035, high=.06):
    """One grid per side: columns run from the chest along the flank to beside the tail, rows from the spine (or the collar) down to the hem. The cloth lies on back and rump, from the widest place of the body it hangs free, a little flared, in deep folds that begin at the hip and widen toward the hem. The folds are in the shape at rest (every length is measured on the folded cloth), so they come back after every blow; the solver only moves them"""
    k = body.k; f, m, r = int(.66 / step), int(.92 / step), int(.92 / step); cx, ang, collar = [], [], []; zc = 1.30 * k; g = np.random.default_rng(seed)
    for i in range(f): q = i / f; cx.append(.58 * (1 - q) + .40 * q); ang.append(np.pi / 2 * (front + (1 - front) * ease(q))); collar.append((1.40 - collar_ + (1.86 - 1.40) * q ** .8) * k)
    for i in range(m): q = i / m; cx.append(.40 - .90 * q); ang.append(np.pi / 2); collar.append(9)
    for i in range(r + 1): q = i / r; cx.append(-.50 - .36 * q); ang.append(np.pi / 2 * (1 + ease(q) * rear)); collar.append(9)
    behind = ease(clamp((-.48 - np.array(cx)) / .24)); n = len(cx); P = np.zeros((n, rows, 3));          # 0 beside the horse .. 1 behind it: there it stands off farther
    L = np.zeros(n); hang = np.zeros((n, rows)); prof = []
    for c, a in zip(cx, ang):
        d = np.array([np.cos(a), np.sin(a), 0]); C0 = np.array([c, 0, zc]); q = []
        for ph in np.linspace(np.pi / 2, 0, 46):
            u = d * np.cos(ph) + np.array([0, 0, np.sin(ph)]); h = body.trunk.ray_cast((C0 + u * 1.3).tolist(), (-u).tolist(), 1.3); rr = 1.3 - h[3] if h[0] is not None else (q[-1][2] if q else .3); q.append((rr * np.cos(ph), zc + rr * np.sin(ph), rr))
        q = [(x[0], x[1]) for x in q]; rm = max(x[0] for x in q)
        for z in np.linspace(zc, hem * k, 26)[1:]:
            h = body.trunk.ray_cast((C0 * [1, 1, 0] + d * 1.3 + [0, 0, z]).tolist(), (-d).tolist(), 1.3); rm = max(rm, min(rm + .010, 1.3 - h[3])) if h[0] is not None and z > .95 * k else rm; q.append((rm, z))
        q = np.array(q); q[:, 0] = np.maximum.accumulate(q[:, 0]); q[:, 1] = np.minimum.accumulate(q[:, 1]); prof.append(q)
    wide = np.array([q[-1, 0] for q in prof]); w1 = wide.copy()
    for _ in range(40): w1 = np.maximum(wide, smooth1(w1, 2, 0))          # no hollows between shoulder, belly and thigh: the cloth spans them
    for i, q in enumerate(prof):
        zw = q[np.argmax(q[:, 0] > q[-1, 0] - .010), 1]; dz = np.clip(zw - q[:, 1], 0, 9); q = q.copy(); q[:, 0] += (w1[i] - wide[i]) * ease(np.clip((zw + .10 - q[:, 1]) / .22, 0, 1)) + flare * (1 + 1.1 * behind[i]) * dz ** 1.25
        if collar[i] < 5: j = max(1, np.searchsorted(-q[:, 1], -collar[i])); t = (q[j - 1, 1] - collar[i]) / max(1e-6, q[j - 1, 1] - q[j, 1]); q = np.concatenate([[q[j - 1] + (q[j] - q[j - 1]) * np.clip(t, 0, 1)], q[j:]])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); L[i] = s[-1]; t = np.linspace(0, s[-1], rows); rr, zz = np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1]); d = np.array([np.cos(ang[i]), np.sin(ang[i])]); P[i, :, 0] = cx[i] + d[0] * rr; P[i, :, 1] = d[1] * rr; P[i, :, 2] = zz; hang[i] = np.maximum(0, zw - zz)
    P = smooth1(P, 3, 1); P = smooth1(P, 10, 0); P[f:, 0, 1] = 0; Ps = np.maximum(smooth1(P, 40, 0)[..., 2:], smooth1(P, 6, 0)[..., 2:]); cr = ease((-.36 - P[..., :1]) / .12) * (1 - ease((np.arange(rows) * L[:, None] / (rows - 1))[..., None] / .42)); P[..., 2:] = P[..., 2:] * (1 - cr) + (Ps + .006) * cr; hang = smooth1(smooth1(hang, 12, 0), 2, 1)          # hang: metres below the place where it leaves the body
    du = np.gradient(P, axis=0); dv = np.gradient(P, axis=1); nr = unit(np.cross(dv, du)); out = np.stack([np.cos(ang), np.sin(ang), 0 * np.array(ang)], -1); nr = np.where((nr * out[:, None]).sum(-1, keepdims=True) < -.05, -nr, nr); nr[f:, 0] = [0, 0, 1]; nr = unit(smooth1(smooth1(nr, 2, 0), 2, 1)); P = P + nr * offset; P[f:, 0, 1] = 0
    x = P[..., 0]; z = P[..., 2] / k; wv = np.linalg.norm(np.diff(P, axis=1), axis=-1); ln = np.concatenate([np.zeros((n, 1)), np.cumsum(wv, 1)], 1); drop = hang
    maxd = .006 + .035 * clamp((ln - .08) / .25); maxd = np.where(hang > .02, .05 + (hang - .02) * 3., maxd); maxd = np.where(hang > .12, -1, maxd); maxd[:, 0] = 0
    sad = (x > -.32) & (x < .09) & (z > 1.35); near = clamp((x + .42) / .1) * clamp((.20 - x) / .1) * clamp((z - 1.25) / .1); maxd = np.where(sad, .004, np.where((near > 0) & (maxd >= 0), maxd * (1 - near) + .004 * near, np.where(near > .3, .05, maxd)))
    plate = (x - .30) / .56 - (1.81 - z) / .99; pl = clamp(plate * 5) * clamp((z - 1.05) / .15); maxd = np.where(pl > .5, .012, maxd)     # under the chest plate
    if over is not None:                                     # saddle and chest plate lie on the cloth: it stays below them and moves with them
        tree, ot, OW = over; hit = np.full((n, rows), 9.); Wo = {}
        for i in range(n):
            for j in range(rows):
                st = .10 if x[i, j] > .28 else .03; h_ = tree.ray_cast((P[i, j] - nr[i, j] * st).tolist(), nr[i, j].tolist(), .13 + st)
                if h_[0] is not None: hit[i, j] = h_[3] - st; Wo[i, j] = OW[ot[h_[2]]].mean(0)
        cov = hit < 8; low_ = np.minimum(0, hit - .009); sh = np.where(cov, low_, 0.)
        for _ in range(20): s2 = sh.copy(); s2[:, 1:] = np.minimum(s2[:, 1:], sh[:, :-1] + .0035); s2[:, :-1] = np.minimum(s2[:, :-1], sh[:, 1:] + .012); s2[1:] = np.minimum(s2[1:], sh[:-1] + .005); s2[:-1] = np.minimum(s2[:-1], sh[1:] + .005); sh = np.where(x > .28, s2, sh)       # in front the cloth comes out from under the plate without a step
        P = P + nr * sh[..., None]; maxd = np.where(cov, np.clip(hit * .3, .002, .02), maxd); bib = (cov | (pl > .3)) & (x > .28); deep = smooth1(smooth1(bib.astype(float), 5, 0), 5, 1); P = P - nr * (.010 * deep)[..., None]; maxd = np.where(bib, np.where(maxd < 0, .004, np.minimum(maxd, .004)), maxd); cov = cov | bib; lim = np.where(cov, maxd, 9.); dr = np.where(np.arange(n)[:, None] < 14, .0035, .014)
        for _ in range(9): q_ = lim.copy(); q_[1:] = np.minimum(q_[1:], lim[:-1] + .012); q_[:-1] = np.minimum(q_[:-1], lim[1:] + .012); q_[:, 1:] = np.minimum(q_[:, 1:], lim[:, :-1] + dr); q_[:, :-1] = np.minimum(q_[:, :-1], lim[:, 1:] + dr); lim = q_
        maxd = np.where(lim < .12, np.where(maxd < 0, lim, np.minimum(maxd, lim)), maxd); maxd[:, 0] = 0
    calm = (pl > .3) | (lim < .02 if over is not None else np.zeros((n, rows), bool)); calm = clamp(1.6 * smooth1(smooth1(calm.astype(float), 7, 0), 7, 1))          # no folds under plates and saddle
    # ---- the folds: every one has its own width, depth, beginning and lean
    s0 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, int(rows * .75)], axis=0), axis=1))]); cuts = [0.]
    while cuts[-1] < s0[-1] + .5: cuts.append(cuts[-1] + fold * g.uniform(.66, 1.38))
    cuts = np.array(cuts); K = len(cuts); deepv = g.uniform(.70, 1.20, K); begin = g.uniform(-.16, high, K); lean = g.uniform(-.035, .035, K); widthf = np.diff(cuts, append=cuts[-1] + fold) / fold; down = clamp(hang / .60); at = s0[:, None] + np.interp(s0, cuts, lean)[:, None] * down * 1.6; ph = np.interp(at, cuts, np.arange(K)); fi = lambda a: np.interp(ph + .25, np.arange(K) + .5, a)
    A_f = amp * fi(deepv * widthf ** .7) * (ease(clamp((hang + fi(begin) + .13) / .62)) * .90 + .10 * clamp((ln - .22) / .3)) * ease((ln - .16) / .34) * (1 - calm); A_f = smooth1(smooth1(A_f, 2, 0), 2, 1); tg = unit(smooth1(np.gradient(P, axis=0), 4, 0)); two_pi = 2 * np.pi * ph
    small = noise(s0, seed + 7, 1.1)[:, None] * (1 - calm) * clamp((hang + .05) / .35) * np.sin(2 * np.pi * at / .115 + 2.2 * noise(s0, seed + 9, 1.7)[:, None]); small = smooth1(smooth1(small, 1, 0), 2, 1)
    P = P + nr * (A_f * (np.sin(two_pi) + .28 * np.sin(2 * two_pi + 1.1 + 1.5 * fi(lean) / .035) + .45 * down) + .013 * small)[..., None] + tg * (-.42 * A_f * np.sin(2 * two_pi))[..., None]; P[f:, 0, 1] = 0
    d3 = lambda a, b: np.maximum(np.linalg.norm(b - a, axis=-1), .003); wu = d3(P[:-1], P[1:]); wv = d3(P[:, :-1], P[:, 1:]); ln = np.concatenate([np.zeros((n, 1)), np.cumsum(wv, 1)], 1); h = ln[:, -1:] - ln; h = h * (1 - clamp(h / .5)) + smooth1(h, 20, 0) * clamp(h / .5); s_hem = np.concatenate([[0], np.cumsum(smooth1(wu, 3, 0)[:, -1])])
    back = np.where(hang < .04, offset - .004, keepoff * (1 + 1.3 * behind[:, None]) + .12 * hang) + .10 * hang * np.abs(out[:, :1]); back = np.where(calm > .5, np.maximum(back, .02), back)          # it hangs outside a smooth hull around the horse, not on its skin; before and behind it may swing farther
    base = np.arange(n * rows).reshape(n, rows); mir = np.array([1, -1, 1.]); V = np.concatenate([P.reshape(-1, 3), P.reshape(-1, 3) * mir]); N_ = np.concatenate([nr.reshape(-1, 3), nr.reshape(-1, 3) * mir]); right = base + n * rows; right[f:, 0] = base[f:, 0]       # both halves share the line of the back
    ij, rest, comp, quads, kind = [], [], [], [], []; cut = np.zeros((n, rows), bool)
    for c0, r0 in slits: c = int(np.argmin(np.where(np.arange(n) >= f - 4, np.abs(x[:, rows // 2] - c0), 9))); cut[c, z[c] < r0] = True      # slits: no link between column c and c+1
    STR, SHE, BEN = 1.5e-4, 2.5e-3, bend; two_ = np.full(2 * n * rows, -1); near4 = [two_.copy() for _ in range(4)]; stiff = np.where(h < .07, .35, 1.)          # the braid makes the hem stiffer
    for B, sg in ((base, 1), (right, -1)):
        def add(a, b, cm, ok, fam, hop, ax): o = ok.ravel(); a, b = a.ravel()[o], b.ravel()[o]; kind.append((fam * 2 + (np.indices(ok.shape)[ax] // hop).ravel()[o] % 2)); ij.append(np.stack([a, b], 1)); rest.append(d3(V[a], V[b])); comp.append((cm * np.ones(ok.shape)).ravel()[o])
        free = ~(cut[:-1, :-1] & cut[:-1, 1:]); add(B[:-1], B[1:], STR, ~cut[:-1], 0, 1, 0); add(B[:, :-1], B[:, 1:], STR * .6, np.ones((n, rows - 1), bool), 1, 1, 1); add(B[:-1, :-1], B[1:, 1:], SHE, free, 2, 1, 0); add(B[1:, :-1], B[:-1, 1:], SHE, free, 3, 1, 0)
        add(B[:-2], B[2:], BEN * stiff[1:-1], ~(cut[:-2] | cut[1:-1]), 4, 2, 0); add(B[:, :-2], B[:, 2:], BEN * limp, np.ones((n, rows - 2), bool), 5, 2, 1); add(B[:-4], B[4:], BEN * 2 * stiff[2:-2], ~(cut[:-4] | cut[1:-3] | cut[2:-2] | cut[3:-1]), 6, 4, 0); add(B[:, :-4], B[:, 4:], BEN * limp * 2, np.ones((n, rows - 4), bool), 7, 4, 1)
        for a, b, ok in ((B[:-1], B[1:], ~cut[:-1]), (B[:, :-1], B[:, 1:], np.ones((n, rows - 1), bool))): h_ = 0 if a.shape[0] < n else 2; near4[h_][b[ok]] = a[ok]; near4[h_ + 1][a[ok]] = b[ok]
        a, b, c, d = B[:-1, :-1], B[1:, :-1], B[1:, 1:], B[:-1, 1:]; Q = np.stack([a, b, c, d] if sg < 0 else [a, d, c, b], -1).reshape(-1, 4)[free.ravel()]; quads.append(Q)
    nm = body.sk.names; limb = np.array([b.startswith(('thigh', 'lower_leg', 'hind', 'r_', 'upper_arm', 'forearm', 'fore', 'f_', 'shoulder')) for b in nm]); Wt = body.weights_at(P.reshape(-1, 3)).reshape(n, rows, -1); jw = np.argmax(hang > .06, 1); jw = np.where(hang.max(1) > .06, jw, rows - 1)
    for i in range(n): Wt[i, jw[i]:] = Wt[i, jw[i]]
    off = clamp((hang + .05) / .12)[..., None]; hf = np.zeros(len(nm)); hf[nm.index('spine.001')] = hf[nm.index('spine.002')] = .5; hb = np.zeros(len(nm)); hb[nm.index('spine.006')] = .6; hb[nm.index('spine.005')] = .4; lost = (Wt * limb).sum(-1, keepdims=True) * off; Wt = Wt * (1 - limb * off) + lost * np.where(x[..., None] < 0, hf, hb)          # what hangs goes with the trunk, not with the legs
    for it in range(10): Wt = smooth1(smooth1(Wt, 1, 0), 1, 1)
    if over is not None:
        for (i, j), a_ in Wo.items(): Wt[i, j] = a_
        for it in range(3): Wt = smooth1(smooth1(Wt, 1, 0), 1, 1)
    swap = np.array([nm.index(b.replace('.L', '.R')) if '.L' in b else nm.index(b.replace('.R', '.L')) if '.R' in b else i for i, b in enumerate(nm)]); Wl = Wt.reshape(n * rows, -1); W2 = np.concatenate([Wl, Wl[:, swap]])
    quads = np.concatenate(quads); wu2 = np.zeros((n, rows)); wu2[:-1] += wu / 2; wu2[1:] += wu / 2; wv2 = np.zeros((n, rows)); wv2[:, :-1] += wv / 2; wv2[:, 1:] += wv / 2; mass = mass_ * wu2 * wv2; mass *= np.where(h < .07, 1.9, 1.); mass = np.maximum(mass, 2.5e-4); w = 1 / mass; w[:, 0] = 0
    col0 = np.argmax((maxd < 0) | (maxd > .02), 1); tie = np.where((np.arange(rows) > col0[:, None]) & (hang > 0), np.arange(n)[:, None] * rows + np.maximum(0, col0[:, None] - 1), -1); tl = np.where(tie >= 0, ln - np.take_along_axis(ln, np.maximum(0, col0[:, None] - 1), 1), 0) * 1.02
    two = lambda a: np.concatenate([a.ravel(), a.ravel()]); tie2 = np.concatenate([tie.ravel(), np.where(tie.ravel() >= 0, tie.ravel() + n * rows, -1)]); side = np.concatenate([np.ones(n * rows, int), -np.ones(n * rows, int)])
    used = np.unique(quads); new = -np.ones(len(V), int); new[used] = np.arange(len(used)); IJ = new[np.concatenate(ij)]; kind = np.concatenate(kind); good = (IJ >= 0).all(1); od = np.argsort(np.where(good, kind, 99), kind='stable')[:good.sum()]; colr = np.searchsorted(kind[od], np.arange(kind.max() + 2))
    q = dict(V=V[used], V0=V[used], N=N_[used], W=W2[used], quads=new[quads], ij=IJ[od], rest=np.concatenate(rest)[od], comp=np.concatenate(comp)[od], col=colr, w=two(w)[used], maxd=two(maxd)[used], back=two(back)[used], tie=np.where(tie2[used] >= 0, new[np.maximum(0, tie2[used])], -1), tielen=two(tl)[used], side=side[used])
    sh_ = s_hem[:, None] * np.ones((1, rows)); q['uv'] = np.stack([np.concatenate([sh_.ravel(), sh_.ravel() + 9]), two(h)], -1)[used]; q['hemlen'] = s_hem[-1]; q['near4'] = np.stack([np.where(a[used] >= 0, new[np.maximum(0, a[used])], -1) for a in near4]); q |= edging(s_hem, h, base, n * rows, new, scallop) if scallop else {}; q['out'] = np.concatenate([np.broadcast_to(out[:, None], (n, rows, 3)).reshape(-1, 3), np.broadcast_to(out[:, None], (n, rows, 3)).reshape(-1, 3) * mir])[used]; q['drop'] = two(clamp(hang + .1))[used]
    edge = np.minimum(s_hem, s_hem[-1] - s_hem); far = np.min([np.abs(x - c0) for c0, _ in slits], 0) if slits else np.ones((n, rows)); q['hide'] = two(((hang < .16) | ((x > .25) & (hang < .42))) & ((ln > .32) | (x < .37)) & (edge[:, None] > .06) & ((far > .09) | (z > 1.32)))[used]; q['bare'] = two((bib if over is not None else np.zeros((n, rows), bool)) & (ln > .16))[used]; rl = np.concatenate([np.zeros((1, rows)), np.cumsum(wu, 0)]); q['rim'] = two(np.where(np.arange(n)[:, None] > n // 2, rl[-1:] - rl, 9.))[used]; q['front'] = two(np.where(np.arange(n)[:, None] < n // 2, rl - .085 * ease((z - .78) / .34), 9.))[used]; q['top'] = two(np.where(np.arange(n)[:, None] >= f, ln, 9.))[used]; q['valley'] = two(clamp(.5 - .5 * np.sin(two_pi)) * clamp(A_f / amp))[used]; return q
def edging(s, h, base, off, new, w, r=.008):
    """The gold cord along the scalloped hem and up the rear edge, as places in the grid: four points and their shares for every point of the cord. s: metres along the hem per column, h: height above the hem (n, rows). The hem gets a whole number of scallops of width ~w: 'wave' is the stretch of the pattern"""
    n, rows = h.shape; k = max(1, round(s[-1] / w)); wave = k * w / s[-1]; R = w / 2 * 1.10; p = np.linspace(-.5, .5, 17)[:-1] * w; X = ((np.arange(k)[:, None] + .5) * w + p).ravel() / wave; Z = np.tile(R + .006 - np.sqrt(R * R - p * p), k); X = np.r_[X, np.full(44, s[-1] - .004)]; Z = np.r_[Z, np.linspace(.07, h[-1].max() - .02, 44)]; c = np.clip(np.searchsorted(s, X, side='right') - 1, 0, n - 2); u = np.clip((X - s[c]) / (s[c + 1] - s[c]), 0, 1); I, G = [], []
    for d, g in ((0, 1 - u), (1, u)):
        row = np.array([np.interp(-z, -h[a], np.arange(rows)) for a, z in zip(c + d, Z)]); j = np.clip(row.astype(int), 0, rows - 2); v = row - j; I += [base[c + d, j], base[c + d, j + 1]]; G += [g * (1 - v), g * v]
    I, G = np.stack(I, 1), np.stack(G, 1); return dict(cord_i=np.concatenate([new[I], new[I + off]]), cord_w=np.concatenate([G, G]), cord_s=np.r_[X, X], cord_n=len(X), cord_r=r, wave=wave)
def even(P, q, it=2):
    """Takes out what is smaller than a hand: along both directions of the weave, edges only along themselves. (F, N, 3)"""
    P = P.copy()
    for _ in range(it):
        for a, b in (q['near4'][:2], q['near4'][2:]): ok = np.nonzero((a >= 0) & (b >= 0) & (q['w'] > 0))[0]; P[:, ok] = P[:, ok] * .5 + (P[:, a[ok]] + P[:, b[ok]]) * .25
    return P
def folds(P, q, H, sk, dts, side=0.):
    """What hangs behind the saddle falls in deep folds that begin on the croup and widen toward the hem. The solver pulls them flat at a gallop, so they are laid on its result, outward only; they wander, the hem flaps and the whole swings from side to side with the stride (in real time; slower in slow motion). side: how much of it beside the horse too"""
    a, b, c, d = q['near4']; me = np.arange(P.shape[1]); f = lambda z: np.where(z >= 0, z, me); a, b, c, d = f(a), f(b), f(c), f(d)
    def nrm(X, it):
        n = np.cross(X[:, b] - X[:, a], X[:, d] - X[:, c])
        for _ in range(it): n = unit(n); n = n + n[:, a] + n[:, b] + n[:, c] + n[:, d]
        return unit(n)
    sg = np.sign((nrm(q['V'][None], 2)[0] * q['N']).sum(1)); sg[sg == 0] = 1; x = q['V'][:, 0]; m = np.maximum(ease(clamp((-.30 - x) / .30)), side * ease(clamp((.10 - x) / .25)) * (x > -.9)); hem = q['uv'][:, 1]; left = q['uv'][:, 0] < 8.5; s = np.where(left, q['uv'][:, 0], q['uv'][:, 0] - 9); top = np.minimum(q['top'], 3.); down = clamp((top - .16) / 1.05); A = m * (.046 * ease(clamp((top - .10) / .35)) + .054 * ease(clamp((top - .45) / .65)))
    j = sk.names.index('spine.002'); v = np.gradient(H[:, j, :3, 3], axis=0) / dts[:, None]; go = clamp(smooth1(np.linalg.norm(v, axis=1), 5, 0) / 6.); t = np.cumsum(dts); ph = np.cumsum(dts * 2 * np.pi * (.5 + 1.45 * go)); out = P.astype(float).copy(); lat = H[:, j, :3, 1]; n = nrm(P.astype(float), 3) * sg[None, :, None]; k = np.where(left, 0., 1.7)
    base = s / .205 + .30 * np.sin(s * 5.1 + k) + .16 * np.sin(s * 11.3 + 2 * k) + (.10 + .10 * np.sin(s * 3.3 + k)) * down; deep = .72 + .28 * np.sin(s * 7.7 + 3 * k + 1)
    g = go[:, None]; q1 = ph[:, None]; w = 2 * np.pi * base[None] + (.15 + .55 * g) * down[None] ** 1.3 * np.sin(q1 - 3.2 * down[None] + s[None] * 2 + k[None]); r = (.5 + .5 * np.sin(w)) ** 1.5; o = A[None] * deep[None] * r * (1 + .25 * g * np.sin(q1 * 1.31 - 4 * down[None] + s[None] * 3))
    o = o + m * down ** 2 * (.022 * g * (1 + np.sin(1.93 * q1 - 5 * down[None] + 4.2 * s[None] + k[None]))) + m * down * .02; o = np.where(q['w'] > 0, o, 0.); out += n * o[..., None]; return out + lat[:, None] * (.055 * (.12 + .88 * g) * np.sin(q1 + .8 - 1.6 * down[None]) * (m * down ** 1.6)[None])[..., None]
def cord(P, q, sides=6):
    """(F, points * sides, 3) of the cord along the edge"""
    I, G, n = q['cord_i'], q['cord_w'][None, ..., None].astype(np.float32), int(q['cord_n']); C = (P[:, I] * G).sum(2); nr = unit(np.cross(P[:, I[:, 2]] - P[:, I[:, 0]], P[:, I[:, 1]] - P[:, I[:, 0]])); out = []
    for a in (slice(0, n), slice(n, 2 * n)): c = C[:, a]; t = unit(np.gradient(smooth1(c, 1, 1), axis=1)); m = nr[:, a]; m = unit(m - (m * t).sum(-1, keepdims=True) * t); b = np.cross(t, m); an = np.linspace(0, 2 * np.pi, sides, endpoint=False); out.append((c[:, :, None] + (np.cos(an)[:, None] * m[:, :, None] + np.sin(an)[:, None] * b[:, :, None]) * float(q['cord_r'])).reshape(len(P), -1, 3))
    return np.concatenate(out, 1)
def triangles(q): return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
def riders_legs(R, rsk, H, sk):
    """(F, C, 8) legs of the rider as long as they are beside the horse, also when he is thrown out of the saddle; far away otherwise. R: rider's matrices"""
    P = {b: R[:, rsk.names.index(b), :3, 3] for b in ('pelvis', 'thigh.L', 'thigh.R', 'shin.L', 'shin.R', 'foot.L', 'foot.R', 'toe.L', 'toe.R')}; S = H[:, sk.names.index('spine.004')]; close = np.linalg.norm(P['pelvis'] - S[:, :3, 3], axis=1) < 2.; out = []; lat = lambda p: ((p - S[:, :3, 3]) * S[:, :3, 1]).sum(1)
    for g, sg in (('.L', 1), ('.R', -1)):
        for a, b, r1, r2 in (('thigh', 'shin', .09, .07), ('shin', 'foot', .065, .055), ('foot', 'toe', .055, .045)): q = np.concatenate([P[a + g], np.full((len(R), 1), r1), P[b + g], np.full((len(R), 1), r2)], 1); there = close & ((lat(P[a + g]) + lat(P[b + g])) * sg / 2 > .13); q[~there, 2] += 500; q[~there, 6] += 500; out.append(q)
    return np.stack(out, 1)
def stick(body, H, p, W, r=.035):
    """(F, 1, 8): a long stiff thing on the horse (scabbard) as one capsule; p, W: its points and weights"""
    a = p[np.argmax(p[:, 2])]; b = p[np.argmin(p[:, 2])]; q = skin(H, body.sk, np.array([a, b]), np.stack([W[np.argmax(p[:, 2])], W[np.argmin(p[:, 2])]])); o = np.full((len(H), 1), r); return np.concatenate([q[:, 0], o, q[:, 1], o], 1)[:, None]
def rods(body, H, caps, bones=('spine.004', 'spine.005')):
    """(F, C, 8): capsules fixed to the saddle (the leathers of the stirrups); caps (C, 8) in the rest pose"""
    c = np.asarray(caps, float).reshape(-1, 8); W = np.zeros((len(c), len(body.sk.names))); W[:, [body.sk.names.index(b) for b in bones]] = .5; o = np.ones((len(H), 1, 1)); return np.concatenate([skin(H, body.sk, c[:, :3], W), o * c[None, :, 3:4], skin(H, body.sk, c[:, 4:7], W), o * c[None, :, 7:]], -1)
def pace(H, sk, real):
    """How long every row really lasts, in seconds: in slow motion the horse covers less ground per row than it does at its real speed"""
    v = np.linalg.norm(np.diff(H[:, sk.names.index('spine.004'), :2, 3], axis=0), axis=1) * FPS; s = np.clip(v / real, .12, 1.) if real else np.ones(len(v)); return np.concatenate([s[:1], s]) / FPS
def air(H, sk, share, dts):
    """Speed of the air right beside the body: it is partly dragged along"""
    v = np.gradient(H[:, sk.names.index('spine.004'), :3, 3], axis=0) / dts[:, None]; v = smooth1(v, 6, 0); return v * share + np.array([.35, .5, 0])
def run_cloth(q, body, H, caps, sph, real=0, dts=None, drag=1.4, thick=.013, gust=.25, damp=2.5, grav=12., soft=.75):          # a little heavier than real and pulled along by the body: it reads as thick wool, not as silk
    sk = body.sk; dts = pace(H, sk, real) if dts is None else dts; A = skin(H, sk, q['V'], q['W']); jw = q['W']; An = skin(H, sk, q['N'], q['W'], True); d = clamp((q['drop'] - .1) / .2)[None, :, None]; An = unit(An * (1 - d) + skin(H, sk, q['out'], q['W'], True) * d); x0 = A[0] + (skin(H[:1], sk, q['V0'], q['W'])[0] - A[0])
    c, r, sw, ss = sph; S = np.concatenate([skin(H, sk, c, sw), np.broadcast_to(r[None, :, None], (len(H), len(r), 1))], -1); lat = H[:, sk.names.index('spine.004'), :3, 1]; T = triangles(q['quads'])
    return solve(N=len(x0), F=len(H), sub=SUB, M=len(q['ij']), T=len(T), K=len(r), C=caps.shape[1], iters=2, ncol=len(q['col']) - 1, col=q['col'], threads=1, dt=1 / FPS, gravity=grav, drag=drag, skin=.05, bodydamp=damp, airdamp=0., ground=.012, carry=.6 if real else .3, soft=soft, friction=.25, thick=thick, gust=gust, x0=x0, w=q['w'], side=q['side'], ij=q['ij'], rest=q['rest'], comp=q['comp'], A=A, An=An, maxd=q['maxd'], back=q['back'], tie=q['tie'], tielen=q['tielen'], tri=T, sph=S, sside=ss, cap=caps, lat=lat, wind=air(H, sk, .5, dts), dts=dts)

# ---------- hair ----------
def crest(body, u):
    """Points on the line of the mane, u = 0 between the ears .. 1 at the withers"""
    r = body.sk.rest; names = ['mane_base.06', 'mane_base.01', 'mane_base.02', 'mane_base.03', 'mane_base.04', 'mane_base.05']; q = np.array([r[b] for b in names]); t = np.array([r[b.replace('base', 'top')] for b in names]); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); s /= s[-1]; f = lambda z: np.stack([np.interp(u, s, z[:, k]) for k in range(3)], -1); p, up = f(q), unit(f(t) - f(q)); out = []
    for a, d in zip(p, up): h = body.all.ray_cast((a + d * .25).tolist(), (-d).tolist(), .5); out.append(np.array(h[0]) if h[0] is not None else a)
    return np.array(out), up
def grow(root, d0, d1, L, P, bend=1.):
    """Rest shape: starts along d0 and turns toward d1. (G,P,3)"""
    t = np.linspace(0, 1, P)[None, :, None]; k = 1 - np.exp(-t * 6 * np.reshape(bend, (-1, 1, 1))); d = unit(d0[:, None] * (1 - k) + d1[:, None] * k); step = np.asarray(L)[:, None, None] / (P - 1); q = np.cumsum(d * step, 1); return root[:, None] + np.concatenate([np.zeros((len(root), 1, 3)), q[:, :-1]], 1)
def mane(body, g, G, length, near, share, k, air, P=16, bend=2.2e-4):
    """A long heavy mane: most of it lies over one side of the neck (near), in locks of four to seven guides that share length, wave and lean. The rest shape goes round the neck, never through it"""
    lf = np.array([0, 1., 0]); down = np.array([0, 0, -1.]); fw = np.array([1., 0, 0]); u = np.sort(g.random(G)) * .98 + .01; sz = []
    while sum(sz) < G: sz.append(int(g.integers(4, 8)))
    c = np.repeat(np.arange(len(sz)), sz)[:G]; n = len(sz); r, up = crest(body, u); sd = np.where(g.random(n) < share, near, -near).astype(float)[c]; r = r + lf * (sd * g.uniform(.0, .016, G))[:, None]; L = g.uniform(*length, n)[c] * g.uniform(.86, 1.06, G) * (1 - .22 * u) * (.80 + .20 * clamp(u / .15)) * k; lean = g.normal(-.06, .13, n)[c] + g.normal(0, .035, G)
    p = grow(r, unit(up * .50 + lf * sd[:, None] * 1. + g.normal(0, .08, (G, 3))), unit(down + lf * sd[:, None] * .16 + fw * lean[:, None]), L, P, 1.25); t = np.linspace(0, 1, P); mean = np.stack([p[c == a].mean(0) if (c == a).any() else p[0] for a in range(n)])[c]
    p = p + (mean - p) * (.30 * ease(clamp((t - .30) / .7)))[None, :, None]; ph, tr, am = g.uniform(0, 6.28, n)[c], g.uniform(1.1, 1.9, n)[c], g.uniform(.010, .024, n)[c] * k; a = 2 * np.pi * tr[:, None] * t + ph[:, None]; e = am[:, None] * clamp(t * 3); p = p + fw * (e * np.sin(a))[..., None] + lf * (sd[:, None] * e * .6 * np.cos(a))[..., None]
    for i in range(G):
        for q in range(2, P):          # out of the neck, with room for the plates
            h, nr, _, d = body.all.find_nearest(p[i, q].tolist()); d = p[i, q] - np.array(h); o = np.array(nr); o = o if o[1] * sd[i] > -.2 else lf * sd[i]; far = float(d @ o); p[i, q] += o * max(0., .030 + .012 * t[q] - far) * min(1, (q - 1) / 3)
    return dict(name='mane', p=p, side=sd, W=body.weights_at(r, body.all), bend=bend, air=air, drape=1)
def drape(q, body, H, dts, Ak):
    """Where the hair of a mane would hang by itself, row by row: down in the world, blown back by the ride; the strands swing around that, at most `room` away, so they rise and fall but never stand upright. (F, G*P, 3), room (G*P)"""
    sk = body.sk; G, P = q['p'].shape[:2]; s = sk.names.index('spine.004'); x = H[:, s, :3, 0].copy(); x[:, 2] = 0; x = unit(x); y = np.stack([-x[:, 1], x[:, 0], 0 * x[:, 0]], 1); B = np.stack([x, y, np.tile([0, 0, 1.], (len(x), 1))], -1); v = np.gradient(H[:, s, :3, 3], axis=0) / dts[:, None]; v = smooth1((v * x).sum(1), 6, 0); A = Ak.reshape(len(H), G, P, 3); t = np.linspace(0, 1, P); o = q['p'] - q['p'][:, 1:2]; ln = np.linalg.norm(np.diff(q['p'], axis=1), axis=-1).sum(1)
    ang = .85 * np.clip(v / 9., 0, 1.1)[:, None, None] * (.75 + .5 * np.random.default_rng(5).random(G))[None, :, None] * clamp(t * 2.2)[None, None]; ox, oz = o[..., 0][None], o[..., 2][None]; ca, sa = np.cos(ang), np.sin(ang); loc = np.stack([ox * ca + oz * sa, np.broadcast_to(o[..., 1][None], ang.shape), oz * ca - ox * sa], -1)          # turns backward around its root
    W = A[:, :, 1:2] + np.einsum('fab,fgpb->fgpa', B, loc); w = ease(clamp((np.arange(P) - 1) / 5)) * .72; R = A + (W - A) * w[None, None, :, None]; return R.reshape(len(H), -1, 3), ((.015 + q.get('room', .40) * t ** 1.15) * ln[:, None]).ravel()
def strands(body, kind, long=1., seed=3):
    """Guide strands: dict(p (G,P,3) rest, W (G,bones), pin, bend, air, name)"""
    g = np.random.default_rng(seed); k = body.k; out = []; down = np.array([0, 0, -1.]); fw = np.array([1., 0, 0]); lf = np.array([0, 1., 0])
    if kind == 'white':
        out.append(mane(body, g, 128, (.56, .84), -1, .88, k * long, air=1.2))
        G = 16; r, up = crest(body, np.zeros(G)); sd = np.where(np.arange(G) % 2, 1, -1.); r = r + np.stack([g.uniform(0, .03, G), sd * g.uniform(.005, .035, G), 0 * sd], -1); out.append(dict(name='forelock', p=grow(r, unit(up * .8 + fw + g.normal(0, .2, (G, 3))), unit(down + fw * .5 + lf * sd[:, None] * .7), g.uniform(.2, .34, G) * k, 9, 1.), side=sd, W=body.weights_at(r, body.all), bend=1.6e-4, air=1.2, drape=1, room=.42))
    else:
        out.append(mane(body, g, 128, (.40, .62), 1, .80, k * long, air=1.3))
        G = 14; r, up = crest(body, np.zeros(G)); sd = np.where(np.arange(G) % 2, 1, -1.); r = r + np.stack([g.uniform(-.01, .03, G), sd * g.uniform(0, .04, G), 0 * sd], -1); out.append(dict(name='forelock', p=grow(r, unit(up + fw * .6 + g.normal(0, .3, (G, 3))), unit(down + fw * .6 + lf * sd[:, None] * .8), g.uniform(.16, .28, G) * k, 7, .8), side=sd, W=body.weights_at(r, body.all), bend=5e-5, air=1.4, drape=1, room=.42))
        low = np.array([b.startswith(('hind_foot', 'forefoot', 'f_toe', 'r_toe')) for b in body.name]) & (body.v[:, 2] < .50 * k) & (body.v[:, 2] > .085 * k); ids = np.nonzero(low)[0]; G = 420; z = body.v[ids, 2] / k; back = -body.n[ids, 0]; pr = np.exp(-((z - .16) / .17) ** 2) * (1 + .7 * back) + .10; pr = np.maximum(pr, .02); i = g.choice(ids, min(G, len(ids)), False, pr / pr.sum()); r = body.v[i]; z = r[:, 2] / k; G = len(i); L = (.055 + .11 * np.exp(-((z - .17) / .12) ** 2)) * g.uniform(.7, 1.25, G) * k; out.append(dict(name='feather', p=grow(r - body.n[i] * .004, unit(body.n[i] * .9 + down * .8), unit(down + body.n[i] * .28 - fw * .12), L, 6, .8), side=np.sign(r[:, 1]), W=body.W[i], bend=3e-5, air=3.))
    r = body.sk.rest; q = np.array([r[f'tail.00{i}'] for i in range(1, 6)]); G = 130; P = 26; u = np.concatenate([np.linspace(.35, 1.2, 46), 1.0 + g.random(G - 46) ** 1.2 * 1.35]); j = np.minimum(u.astype(int), 3); w = u - j; c = q[j] * (1 - w[:, None]) + q[j + 1] * w[:, None]; tg = unit(q[j + 1] - q[j]); a = g.uniform(-np.pi, np.pi, G); up = unit(np.cross(tg, lf)); up = np.where(up[:, 2:] < 0, -up, up); a = np.where(u < 1.3, a * .62, a); o = lf * np.sin(a)[:, None] + up * np.cos(a)[:, None]; c = c + o * (.016 * k); W = np.zeros((G, len(body.sk.names)))
    for i in range(G): W[i, body.sk.names.index(f'tail.00{j[i] + 1}')] = 1
    L = np.minimum((c[:, 2] - .07 * k), 1.6 * k) * np.where(g.random(G) < .30, g.uniform(.84, 1.04, G), g.uniform(.40, .86, G)) * (1. if kind == 'white' else .93); p = grow(c, unit(tg + o * .16), unit(down + o * .03 - fw * .14 + g.normal(0, .02, (G, 3))), L, P, .9); out.append(dict(name='tail', p=p, side=np.sign(o[:, 1]), W=W, bend=1.6e-4, air=2.5, spread=.38, flow=(.35, .45, .85, 1.35), bind=1)); return out
def breeze(dts, seed=6):
    """The air behind a horse goes up and down and from side to side about as fast as it strides; waves run down the hair from it. In the real time of the picture (slow motion: slower)"""
    t = np.cumsum(dts); g = np.random.default_rng(seed); q = lambda hz, k: np.sin(2 * np.pi * hz * t + k * 6.28); return np.stack([0 * t, 1.5 * q(.9, g.random()) + 1.1 * q(2.1, g.random()), 2.4 * q(1.7, g.random()) + 1.5 * q(2.9, g.random())], -1)
def run_hair(S, body, H, sph, real=0, sub=14, dts=None):
    sk = body.sk; dts = pace(H, sk, real) if dts is None else dts; c, r, sw, ss = sph; nk = np.array([b.startswith(('neck', 'spine.006', 'shoulder')) for b in sk.names]); r = r + .024 * sw[:, nk].sum(1); Sph = np.concatenate([skin(H, sk, c, sw), np.broadcast_to(r[None, :, None], (len(H), len(r), 1))], -1); x, W, w, ij, rest, comp, fam, tie, tl, air_, n = [], [], [], [], [], [], [], [], [], [], 0; ga = np.random.default_rng(8); mean = float(np.mean([q['air'] for q in S]))
    def bind(q, i):          # the hairs of the tail hold each other loosely, at the same distance from the dock; toward the ends they come apart
        G, P = q['p'].shape[:2]; root = -q['p'][:, 0, 0]; s0 = root - root.min(); ds = np.linalg.norm(q['p'][:, -1] - q['p'][:, -2], axis=1); o = np.argsort(np.argsort(np.argsort(q['p'][:, 0, 0] * 3 + q['side'] * .05 + np.random.default_rng(2).normal(0, .06, G))) * 9 // G + np.random.default_rng(3).random(G) * .99); arc = s0[:, None] + ds[:, None] * np.arange(P)
        for hop, r_, cm in ((1, .085, 5e-3), (11, .105, 8e-3)):
            for z in (0, 1):
                k = np.array([k for k in range(G - hop) if (k // hop) % 2 == z]); a, b = o[k], o[k + hop]; pb = np.rint((arc[a] - s0[b][:, None]) / ds[b][:, None]).astype(int); far = arc[a] / arc.max(); ok = (pb >= 2) & (pb < P) & (np.arange(P)[None] >= 2) & (far < (9. if hop == 1 else .38)); ij.append(np.stack([i[a][ok], i[b][:, 0:1].repeat(P, 1)[ok] + pb[ok]], 1)); rest.append((r_ * (1 + .2 * far + 2.6 * np.maximum(0, far - .45)))[ok]); comp.append((-cm * (1 + 12 * far ** 3))[ok]); fam.append(np.full(ok.sum(), 100 + hop * 2 + z))
    for q in S:
        G, P = q['p'].shape[:2]; i = np.arange(G * P).reshape(G, P) + n; n += G * P; x.append(q['p'].reshape(-1, 3)); W.append(np.repeat(q['W'], P, 0)); m = np.ones((G, P)); m[:, :2] = 0; w.append(m.ravel())
        for hop, cm in ((1, 1e-7), (2, q['bend']), (3, q['bend'] * 3)):
            a, b = i[:, :-hop], i[:, hop:]; t = np.linspace(1, 4, P)[None, :-hop] * np.ones((G, 1)); ij.append(np.stack([a.ravel(), b.ravel()], 1)); rest.append(np.linalg.norm(q['p'][:, hop:] - q['p'][:, :-hop], axis=-1).ravel()); comp.append((cm * (t if hop > 1 else 1)  * np.ones_like(t)).ravel()); fam.append((hop * 10 + (np.arange(P - hop) // hop) % 2 + 0 * a).ravel())
        bind(q, i) if q.get('bind') else None; e = q.get('spread', .35); lk = max(1, G // 8); cl_ = np.argsort(np.argsort(q['p'][:, 0, 0] * 3 + q['side'] * .05 + ga.normal(0, .06, G))) * lk // G; air_.append(np.repeat(q['air'] / mean * np.exp(ga.normal(0, e, lk)[cl_] + ga.normal(0, .035, G)).clip(.35, 2.2), P)); air_[-1] = (air_[-1].reshape(G, P) * np.interp(np.arange(P) / (P - 1), [0, .15, .45, 1], q['flow'])).ravel() if 'flow' in q else air_[-1]; tie.append(np.where(np.arange(P)[None] > 1, i[:, 1:2], -1).ravel()); s = np.concatenate([np.zeros((G, 1)), np.cumsum(np.linalg.norm(np.diff(q['p'], axis=1), axis=-1), 1)], 1); tl.append((s - s[:, 1:2]).ravel() * 1.01)
    cat = np.concatenate; fam = cat(fam); o = np.argsort(fam, kind='stable'); fs = np.unique(fam); col = np.concatenate([np.searchsorted(fam[o], fs), [len(o)]]); x = cat(x); W = cat(W); A = skin(H, sk, x, W); N = len(x); no = np.full(N, -1.); room = no.copy(); k0 = 0
    for q in S:
        k1 = k0 + q['p'].shape[0] * q['p'].shape[1]
        if q.get('drape'): A[:, k0:k1], room[k0:k1] = drape(q, body, H, dts, A[:, k0:k1])
        k0 = k1
    out = solve(N=N, F=len(H), sub=sub, M=len(o), T=0, K=len(r), C=0, iters=3, ncol=len(col) - 1, col=col, threads=1, dt=1 / FPS, gravity=20. if dts.min() < .5 / FPS else 9.81, drag=0., skin=0., bodydamp=.4, airdamp=mean, air=cat(air_), ground=.02, carry=0., soft=0., friction=.15, thick=.012, gust=.45, x0=A[0], w=cat(w), side=np.zeros(N, int), ij=cat(ij)[o], rest=cat(rest)[o], comp=cat(comp)[o], A=A, An=np.zeros_like(A), maxd=room, back=no, tie=cat(tie), tielen=cat(tl), tri=np.zeros(3, int), sph=Sph, sside=ss, cap=np.zeros((len(H), 1, 8)), lat=H[:, 3, :3, 1], wind=air(H, sk, .30, dts) + breeze(dts), dts=dts)
    return out
RAIL = .05
def rails(X, S):
    """Every guide point becomes three: itself and two beside it, turning along with the strand; children are placed between them. (F, 3 N, 3)"""
    out = []; n = 0
    for q in S:
        G, P = q['p'].shape[:2]; p = X[:, n:n + G * P].reshape(len(X), G, P, 3).astype(float); n += G * P; t = unit(np.gradient(p, axis=2)); a = np.zeros_like(p); ref = np.broadcast_to(np.array([0, 0, 1.]) + 0 * p[:, :, 0], p[:, :, 0].shape); h = unit(np.cross([.3, 1., .1], t[:, :, 0])); a[:, :, 0] = h
        for i in range(1, P): h = unit(h - (h * t[:, :, i]).sum(-1, keepdims=True) * t[:, :, i]); a[:, :, i] = h
        b = np.cross(t, a); out.append(np.stack([p, p + a * RAIL, p + b * RAIL], 3).reshape(len(X), -1, 3))
    return np.concatenate(out, 1).astype(np.float32)
LOOK = {('white', 'mane'): dict(n=5600, root=.014, tip=.021, wave=.0065, turns=2.1, fly=.018, open=.16), ('white', 'forelock'): dict(n=420, root=.012, tip=.016, wave=.004, turns=1.8, fly=.03), ('white', 'tail'): dict(n=6200, root=.014, tip=.035, wave=.004, turns=1.6, fly=.025, open=.25),
        ('dark', 'mane'): dict(n=5600, root=.013, tip=.019, wave=.0045, turns=1.8, fly=.02, open=.16), ('dark', 'forelock'): dict(n=450, root=.014, tip=.016, wave=.005, turns=2, fly=.05), ('dark', 'feather'): dict(n=7000, root=.012, tip=.012, wave=.004, turns=1.5, fly=.06), ('dark', 'tail'): dict(n=6200, root=.014, tip=.036, wave=.004, turns=1.5, fly=.03, open=.25)}
def children(S, kind, much=1., seed=11):
    """Hair curves: per point which guide points it follows and its place beside them"""
    g = np.random.default_rng(seed); sizes, I0, I1, WW, OA, OB, RR, TT, KK, n = [], [], [], [], [], [], [], [], [], 0
    for q in S:
        G, P = q['p'].shape[:2]; c = LOOK[kind, q['name']]; N = int(c['n'] * much); gi = g.integers(0, G, N); r = q['p'][:, 0]; D = np.linalg.norm(r[:, None] - r[None], axis=-1) + 9 * (q['side'][:, None] != q['side'][None]) + 9 * np.eye(G); D += .5 * np.linalg.norm(q['p'][:, -1][:, None] - q['p'][:, -1][None], axis=-1); near = np.argsort(D, 1)[:, :3]; gj = near[gi, g.integers(0, 3, N)]; dj = D[gi, gj]; w = g.random(N) ** 1.7 * .55 * (dj < .16)
        m = np.clip((P * 1.02 - .55 * g.random(N) ** 1.5).astype(int), 3, P); s = np.concatenate([[0], np.cumsum(m)]); cid = np.repeat(np.arange(N), m); k = np.arange(s[-1]) - s[cid]; t = k / (P - 1); clump = g.random((G, 4)); cl = g.integers(0, 4, N); ang = g.uniform(0, 2 * np.pi, N); rad = np.sqrt(g.random(N)) * np.where(g.random(N) < c['fly'], 2.6, 1.); sub_a = clump[gi, cl] * 2 * np.pi; ca, sa = np.cos(sub_a), np.sin(sub_a)       # four locks per guide
        sp = c['root'] * (1 - t) + c['tip'] * c.get('open', .30) * t; lock = np.minimum(t * 3, 1) * c['tip'] * .8; ph = 2 * np.pi * (clump[gi, (cl + 1) % 4] + .10 * g.normal(size=N)); wv = c['wave'] * np.minimum(1, t * 4) * (.7 + .6 * clump[gi, (cl + 2) % 4])[cid]; tw = 2 * np.pi * c['turns'] * (.8 + .4 * clump[gi, (cl + 3) % 4])[cid] * t + ph[cid]; tight = 1.
        oa = ca[cid] * lock + np.cos(ang)[cid] * rad[cid] * sp * tight + wv * np.cos(tw); ob = sa[cid] * lock + np.sin(ang)[cid] * rad[cid] * sp * tight + wv * np.sin(tw) * .7
        sizes.append(m); I0.append(3 * (n + gi[cid] * P + k)); I1.append(3 * (n + gj[cid] * P + k)); WW.append(w[cid]); OA.append(oa / RAIL); OB.append(ob / RAIL); e = k / (m[cid] - 1); RR.append((1 - .75 * e ** 2)); TT.append(np.repeat(g.random(N), m)); KK.append(np.repeat(g.random((G, 4))[gi, cl], m)); n += G * P
    c = np.concatenate; return dict(sizes=c(sizes), i0=c(I0), i1=c(I1), w=c(WW), oa=c(OA), ob=c(OB), r=c(RR), tint=c(TT), lock=c(KK))
if __name__ == '__main__' and sys.argv[-1] == 'install':
    import shutil; f = dllname(); shutil.copy(ROOT + '/work/cloth/solver.dll', f); print('OK', f)
