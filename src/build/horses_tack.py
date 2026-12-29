"""Tack for both horses, laid on the sculpted body by rays. make(G): G = the variables of horses.py"""
import numpy as np, bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from common import *
import bl
import horses_mat as hm
def make(G):
    WHITE, NAME, sk, K, V, F, col, rig, SJ, SEAT, A, NB = (G[k] for k in ('WHITE', 'NAME', 'sk', 'K', 'V', 'F', 'col', 'rig', 'SJ', 'SEAT', 'A', 'NB')); sm, nz, relax, gauss = G['sm'], G['nz'], G['relax'], G['gauss']; ear = G['ear']
    bodyF = F[~(ear[F].max(1) > .35)]; TREE = BVHTree.FromPolygons(V.tolist(), bodyF.tolist())
    def hit(p, d, far=1.6):
        """from outside toward p along -d: the outermost skin; nan when nothing is hit before p is far behind"""
        d = np.array(d, float) / np.linalg.norm(d); 
        if np.isnan(p).any(): return np.full(3, np.nan)
        for k in range(4):          # a ray exactly through an edge can slip through: try again a hair beside it
            q = TREE.ray_cast(Vector(np.asarray(p, float) + d * far + np.array([.0011, .0007, .0013]) * k), Vector(-d), far + .5)
            if q[0] is not None: return np.array(q[0])
        return np.full(3, np.nan)
    def near(p):
        if np.isnan(p).any(): return np.full(3, np.nan), np.full(3, np.nan)
        q = TREE.find_nearest(Vector(p)); return np.array(q[0]), np.array(q[1])
    # ---------- mesh collector ----------
    OB = {}
    def add(name, V, F, mat, bones, edge=None, smooth=True):
        """V (n,3), F lists, bones {bone: weight} or list of (bone, (n,) weights)"""
        o = OB.setdefault(name, dict(V=[], F=[], M=[], mats=[], W={}, E=[], n=0)); V = np.asarray(V, float); n0 = o['n']; o['V'].append(V); o['F'] += [tuple(int(i) + n0 for i in f) for f in F]; o['n'] += len(V)
        if mat not in o['mats']: o['mats'].append(mat)
        o['M'] += [o['mats'].index(mat)] * len(F); o['E'].append(np.zeros(len(V)) if edge is None else np.asarray(edge, float)); items = bones.items() if isinstance(bones, dict) else bones
        for b, w in items: o['W'].setdefault(b, []).append((n0, np.broadcast_to(np.asarray(w, float), (len(V),))))
    def finish(name, dq=True, prop=None):
        o = OB[name]; bad = sum(np.isnan(v).any() for v in o['V']); print('PART', name, sum(map(len, o['V'])), 'points', len(o['F']), 'faces', f'ERROR {bad} pieces with missing points' if bad else '')
        ob = bl.mesh(NAME + '.' + name, np.concatenate(o['V']), o['F'], col); [ob.data.materials.append(m) for m in o['mats']]; ob.data.polygons.foreach_set('material_index', o['M'])
        for b, l in o['W'].items():
            g = ob.vertex_groups.new(name=b)
            for n0, w in l:
                if np.ptp(w) < 1e-6: g.add(list(range(n0, n0 + len(w))), float(w[0]), 'REPLACE') if w[0] > 1e-4 else None
                else: [g.add([n0 + i], float(x), 'REPLACE') for i, x in enumerate(w) if x > 1e-4]
        G['attr'](ob, 'rest', np.concatenate(o['V']), 'FLOAT_VECTOR'); G['attr'](ob, 'edge', np.concatenate(o['E']), 'FLOAT'); ob.data.set_sharp_from_angle(angle=.9); bl.follow(ob, rig); ob.modifiers['rig'].use_deform_preserve_volume = dq
        if prop: ob['part'] = prop
        return ob
    def fill(P):
        """missing points of a grid from their neighbours"""
        P = P.copy(); P[np.isnan(P).any(-1)] = np.nan; bad = np.isnan(P[..., 0])
        for _ in range(60):
            if not bad.any(): break
            Q = np.pad(P, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan); S = np.stack([Q[:-2, 1:-1], Q[2:, 1:-1], Q[1:-1, :-2], Q[1:-1, 2:]]); m = np.nanmean(S, 0) if not np.isnan(S).all() else S[0]; ok = bad & ~np.isnan(m[..., 0]); P[ok] = m[ok]; bad = np.isnan(P[..., 0])
        return P
    def even(P, it, w=.5, rim=True):
        """smooths a grid; the rim only along itself"""
        P = P.copy()
        for _ in range(it):
            Q = P.copy(); Q[1:-1, 1:-1] += w * ((P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4 - P[1:-1, 1:-1])
            if rim:
                for s in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]): e = P[s]; q = e.copy(); q[1:-1] += w * ((e[:-2] + e[2:]) / 2 - e[1:-1]); Q[s] = q
            P = Q
        return P
    def gnormal(P, out):
        a = np.gradient(P, axis=0); b = np.gradient(P, axis=1); n = unit(np.cross(a, b)); return n if (n * out).sum() > 0 else -n
    def edges(ni, nj, width=3.): i, j = np.mgrid[:ni, :nj]; return np.clip(1 - np.minimum.reduce([i, ni - 1 - i, j, nj - 1 - j]) / width, 0, 1)
    def plate(name, P, N, thick, mat, bones, sides='lrtb'):
        """closed stiff sheet: P = outer face"""
        ni, nj = P.shape[:2]; e = edges(ni, nj); o = P.reshape(-1, 3); i = (P - N * thick).reshape(-1, 3); id = np.arange(ni * nj).reshape(ni, nj); q = np.stack([id[:-1, :-1], id[1:, :-1], id[1:, 1:], id[:-1, 1:]], -1).reshape(-1, 4); fl = (np.cross(P[1, 0] - P[0, 0], P[0, 1] - P[0, 0]) * N[0, 0]).sum() > 0; q = q if fl else q[:, ::-1]
        add(name, o, q, mat, bones, e.ravel()); add(name, i, q[:, ::-1], mat, bones, np.ones(len(i))); L = loop(ni, nj); a = P.reshape(-1, 3)[L]; b = (P - N * thick).reshape(-1, 3)[L]; n = len(L); add(name, np.concatenate([a, b]), [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)], mat, bones, np.ones(2 * n))
    def loop(ni, nj): id = np.arange(ni * nj).reshape(ni, nj); return np.concatenate([id[0, :-1], id[:-1, -1], id[-1, :0:-1], id[:0:-1, 0]])
    def tube(name, L, r, mat, bones, closed=False, n=8, flat=1., up=None, cap=True, edge=0.):
        """tube along points L; r number or list; flat < 1 presses it along `up`"""
        L = np.asarray(L, float); T = unit(np.roll(L, -1, 0) - np.roll(L, 1, 0)) if closed else unit(np.gradient(L, axis=0)); r = np.broadcast_to(r, len(L)); U = np.zeros_like(L)
        if up is None:
            u = np.cross(T[0], [0, 0, 1.] if abs(T[0][2]) < .9 else [1., 0, 0]); 
            for i in range(len(L)): u = unit(u - (u @ T[i]) * T[i]); U[i] = u
        else: U = np.broadcast_to(up, L.shape); U = unit(U - (U * T).sum(1)[:, None] * T)
        B = np.cross(T, U); q = np.linspace(0, 2 * np.pi, n, endpoint=False); R = L[:, None] + (np.cos(q)[None, :, None] * U[:, None] * flat + np.sin(q)[None, :, None] * B[:, None]) * r[:, None, None]; m = len(L); fs = [(i * n + j, i * n + (j + 1) % n, ((i + 1) % m) * n + (j + 1) % n, ((i + 1) % m) * n + j) for i in range(m if closed else m - 1) for j in range(n)]
        if not closed and cap: fs += [tuple(range(n)), tuple((m - 1) * n + j for j in range(n))[::-1]]
        w = bones if isinstance(bones, dict) else [(b, np.repeat(x, n)) for b, x in bones]; add(name, R.reshape(-1, 3), fs, mat, w, np.full(m * n, edge))
    def band(name, L, U, width, thick, mat, bones):
        """flat strap along points L lying on the skin with outward normals U; slightly rounded"""
        L = np.asarray(L, float); U = unit(U); T = unit(np.gradient(L, axis=0)); B = unit(np.cross(T, U)); s = np.array([(-1, 0), (-1, .7), (-.82, 1), (0, 1.12), (.82, 1), (1, .7), (1, 0)]); R = np.stack([L + B * a * width / 2 + U * b * thick for a, b in s], 1); m, n = R.shape[:2]; w = bones if isinstance(bones, dict) else [(b, np.repeat(x, n)) for b, x in bones]; e = np.tile([1, 1, .8, 0, .8, 1, 1], m)
        add(name, R.reshape(-1, 3), [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(m - 1) for j in range(n)] + [tuple(range(n))[::-1], tuple((m - 1) * n + j for j in range(n))], mat, w, e)
    def ball(name, c, r, mat, bones, scale=(1, 1, 1), R=np.eye(3), n=12, half=False):
        a = np.linspace(0, np.pi / (2 if half else 1), n // 2 + 1); b = np.linspace(0, 2 * np.pi, n, endpoint=False); P = np.stack([np.outer(np.cos(a), np.ones(n)), np.outer(np.sin(a), np.cos(b)), np.outer(np.sin(a), np.sin(b))], -1).reshape(-1, 3) * r * scale; m = len(a); add(name, P @ R.T + c, [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(m - 1) for j in range(n)], mat, bones)
    def ring(name, c, R, r, mat, bones, a, n=24): q = np.linspace(0, 2 * np.pi, n, endpoint=False); tube(name, c + np.outer(np.cos(q), a) * R + np.outer(np.sin(q), np.cross([0, 1., 0], a) if abs(a[1]) < .9 else [1, 0, 0]) * R, r, mat, bones, True, 8)
    def rivet(name, p, n, r, mat, bones): u = unit(np.cross(n, [.3, .2, .9])); ball(name, p - n * r * .3, r, mat, bones, (.6, 1, 1), np.stack([n, u, np.cross(n, u)], 1), 8, True)
    def curve(pts, n=40):
        """smooth line through points (Catmull-Rom by length)"""
        p = np.array(pts, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; m = np.gradient(p, d, axis=0); t = np.linspace(0, d[-1], n); i = np.clip(np.searchsorted(d, t, side='right') - 1, 0, len(d) - 2); h = (d[i + 1] - d[i])[:, None]; k = ((t - d[i])[:, None]) / h; return (1 + 2 * k) * (1 - k) ** 2 * p[i] + k * (1 - k) ** 2 * h * m[i] + k * k * (3 - 2 * k) * p[i + 1] + k * k * (k - 1) * h * m[i + 1]
    def onskin(L, off, it=6):
        """line of points -> on the skin with outward normals"""
        q = [near(p) for p in L]; P = np.array([a + b * off for a, b in q]); U = np.array([b for a, b in q])
        for k in range(it):
            P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4; U[1:-1] = unit(U[:-2] + 2 * U[1:-1] + U[2:])
            if k >= it - 3: q = [near(p) for p in P]; P = P + U * np.array([max(0, off - (p - a) @ b) for p, (a, b) in zip(P, q)])[:, None]
        return P, unit(U)
    def loopskin(c, a, b, off, n=48, rng_=(0, 2 * np.pi), it=4):
        """around the body at c in the plane a, b"""
        a, b = unit(a), unit(b); L = [];
        for q in np.linspace(*rng_, n): d = np.cos(q) * a + np.sin(q) * b; h = hit(c, d); L.append((h if not np.isnan(h[0]) else np.asarray(c) + d * .1) + d * off)
        L = np.array(L)
        for _ in range(it): L[1:-1] = (L[:-2] + 2 * L[1:-1] + L[2:]) / 4
        return L, unit(L - c)
    # ---------- materials ----------
    hm.WHITE = WHITE
    if WHITE: steel = hm.steel('h.steel', (.33, .335, .345), (.50, .50, .50), .27); trim = hm.steel('h.gold', (.62, .40, .13), (.80, .60, .28), .28, (.10, .05, .02)); lea = hm.leather('h.leather', (.048, .0125, .0068), .50); strap = hm.leather('h.strap', (.27, .215, .145), .60); lea2 = hm.leather('h.leather2', (.055, .018, .012), .45); wood = hm.leather('h.scabbard', (.062, .015, .010), .40); metal = hm.steel('h.iron', (.36, .36, .37), (.55, .55, .55), .32); gem = trim; grip = hm.leather('h.grip', (.05, .016, .010), .5); gtrim = trim
    else: steel = hm.steel('d.steel', (.040, .039, .041), (.17, .165, .16), .36, (.030, .018, .012)); trim = hm.steel('d.edge', (.13, .125, .12), (.30, .29, .28), .34); lea = hm.leather('d.leather', (.0105, .0082, .0068), .52); strap = hm.leather('d.strap', (.0110, .0080, .0062), .54); lea2 = hm.leather('d.leather2', (.018, .0115, .0080), .56); wood = hm.leather('d.scabbard', (.050, .027, .019), .46); metal = hm.steel('d.iron', (.30, .285, .27), (.5, .48, .45), .36); gem = hm.plain('d.gem', (.30, .006, .008), .08, 0., .3, 40., .0001); gem.node_tree.nodes['Principled BSDF'].inputs['Coat Weight'].default_value = 1.; grip = hm.leather('d.grip', (.012, .010, .010), .5); red = hm.plain('d.red', (.22, .012, .012), .6, 0., .4, 60., .001); gtrim = metal
    SB = {'spine.004': .5, 'spine.005': .5}; HEAD = {'head': 1.}
    # ---------- neck plates ----------
    J = np.array([sk.rest[b] for b in ('spine.006', 'neck.001', 'neck.002', 'neck.003', 'neck.004', 'head')]); J = J * [1, 0, 1]
    def axis(u): i = int(np.clip(np.floor(u), 0, 4)); return J[i] + (J[i + 1] - J[i]) * (u - i)
    def frame(u): t = unit(axis(min(5, u + .5)) - axis(max(0, u - .5))); return t, np.array([-t[2], 0, t[0]])
    def nweights(u):
        """fixed mix of the two neck bones around u (bone i covers u = i..i+1, i = 0: spine.006)"""
        x = np.clip(u - .5, 0, 4); i = int(min(3, np.floor(x))); k = float(sm(x - i, 0, 1)); q = {NB[i]: 1 - k, NB[i + 1]: k}; return {b: v for b, v in q.items() if v > .001}
    # one smooth surface around the neck: radius over (u, angle). Every plate is a piece of it, its lower end lifted over the upper end of the plate below, like roof tiles, so they cannot cut into each other
    n = 6 if WHITE else 7; us = np.linspace(1.12, 4.72, n + 1); T0, T1 = (9, 92) if WHITE else (13, 78); fu = np.linspace(0, 5, 251); AXL = np.array([axis(x) for x in fu]); FR = np.array([frame(x)[1] for x in fu])
    for _ in range(300): AXL[1:-1] = (AXL[:-2] + 2 * AXL[1:-1] + AXL[2:]) / 4; FR[1:-1] = unit(FR[:-2] + 2 * FR[1:-1] + FR[2:])
    ip = lambda A_, u: np.stack([np.interp(u, fu, A_[:, k]) for k in range(3)], -1); GU, GT = np.linspace(.55, 4.95, 70), np.linspace(T0 - 4, T1 + 6, 34); GR = np.full((2, 70, 34), np.nan); ray = lambda u, th, s: np.cos(th)[..., None] * ip(FR, u) + np.sin(th)[..., None] * np.array([0, s, 0.])
    for k, s in enumerate((1, -1)):
        for a in range(70):
            for b in range(34): u_, t_ = GU[a], np.radians(GT[b]); c = ip(AXL, u_); d = ray(np.array(u_), np.array(t_), s); GR[k, a, b] = np.linalg.norm(hit(c, d) - c)
    GR = np.nanmax(GR, 0); GR = fill(np.repeat(GR[..., None], 3, -1))[..., 0]; r1 = even(GR[..., None], 60)[..., 0]; sh = np.maximum(0, GR - r1)
    for _ in range(4): sh = np.maximum(sh, even(sh[..., None], 20)[..., 0])
    GR = even((r1 + sh * .9)[..., None], 6)[..., 0]
    def neck_r(u, th): x, y = np.clip((u - GU[0]) / (GU[1] - GU[0]), 0, 68.999), np.clip((np.degrees(th) - GT[0]) / (GT[1] - GT[0]), 0, 32.999); a, b = x.astype(int), y.astype(int); p, q = x - a, y - b; return (GR[a, b] * (1 - p) + GR[a + 1, b] * p) * (1 - q) + (GR[a, b + 1] * (1 - p) + GR[a + 1, b + 1] * p) * q
    nm = 'crinet'; PL = []; ni, nj = 17, 32; plateid = lambda i: PL.extend([i] * (sum(map(len, OB[nm]['V'])) - len(PL))); HC = ip(AXL, us) + ip(FR, us) * (neck_r(us, np.zeros(n + 1)) + .012)[:, None]
    for i in range(n):
        for s in (1, -1):
            k = i / (n - 1); t1 = T1 - (14 if WHITE else 10) * k - (16 if i == 0 else 0); v, f_ = np.meshgrid(np.linspace(0, 1, ni), np.linspace(0, 1, nj), indexing='ij'); th = np.radians(T0 + (t1 - T0) * f_); u0, u1 = us[i] - .32, us[i + 1] + .06; uu = u0 + (u1 - u0) * v - (.24 if WHITE else .12) * f_ ** 2 * (1 - .4 * v) - .14 * f_ * (1 - v) ** 2
            lift = .010 + .026 * (1 - v) + .005 * np.clip(1 - v / .12, 0, 1) ** 2 + (.004 * np.cos(np.pi * (v - .5)) ** 4); lift = lift + (.046, .050, .030, .014)[i] * sm(f_, .25, .75) * (1 - v) ** 1.3 - (.008 * f_ * v if i == 0 else 0) if i < 4 else lift; O = ray(uu, th, s); P = ip(AXL, uu) + O * (neck_r(uu, th) + lift)[..., None]; N_ = gnormal(P, O)
            B = nweights((us[i] + us[i + 1]) / 2 - .05); plate(nm, P, N_, .0028, steel, B); r = .0042 if WHITE else .0030; tube(nm, (P - N_ * .0014).reshape(-1, 3)[loop(ni, nj)], r, trim, B, True, 6)
            for a, b in ((4, 2), (4, nj - 3), (4, nj // 2)): rivet(nm, P[a, b], N_[a, b], .0055, metal if WHITE else trim, B)
        u = (us[i] + us[i + 1]) / 2; t, up = frame(u); L, U = loopskin(axis(u), up, [0, 1, 0], .010, 13, (-.35, .35), 2); band(nm, L, U, .025, .003, lea2, nweights(u)); plateid(i)          # leather that carries the plate over the crest (hidden in the mane)
    cr = finish(nm); G['attr'](cr, 'plate', np.array(PL, float), 'FLOAT'); cr['hinge'] = [float(x) for x in HC.ravel()]; cr['hingeu'] = [float(x) for x in us]
    ed = np.concatenate(OB[nm]['E']); fe = np.array([max(ed[list(q)]) if m == 0 else 1. for q, m in zip(OB[nm]['F'], OB[nm]['M'])]); t_ = BVHTree.FromPolygons(np.concatenate(OB[nm]['V']).tolist(), [q for q, e in zip(OB[nm]['F'], fe) if e < .5]); ids = np.nonzero((V[:, 0] > .3 * K[0]) & (V[:, 2] > 1.55 * K[2]) & (ear < .1))[0]; VN = np.zeros_like(V); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); [np.add.at(VN, F[:, q], fn) for q in range(4)]; VN = unit(VN); VN *= np.sign((VN * (V - V[ids].mean(0)))[ids].sum()); hid = []
    for q in ids:                          # skin well inside a plate is never seen; cloth.py leaves it out
        h_ = t_.ray_cast((V[q] + VN[q] * .001).tolist(), VN[q].tolist(), .075)
        hid += [int(q)] if h_[0] is not None else []
    g_ = G['body'].vertex_groups.new(name='plated'); g_.add(hid, 1., 'REPLACE'); print('PLATED', len(hid), 'of', len(ids))
    # ---------- head plate ----------
    X = lambda x, z: np.array([x, 0, z]) * K + (0 if WHITE else 0); HD = sk.rest['head']; line = curve([hit(np.array([x * K[0], 0, 1.9 * K[2]]), (0, 0, 1)) for x in (1.225, 1.28, 1.34, 1.40, 1.475, 1.55)], 30); ni, nj = 44, 33; P = np.zeros((ni, nj, 3)); O = np.zeros_like(P); S_ = np.linspace(0, 1, ni)
    phi = np.interp(S_, [0, .06, .14, .22, .30, .38, .46, .54, .64, .76, .88, 1.], [42, 62, 76, 74, 60, 50, 50, 60, 78, 86, 84, 72] if WHITE else [34, 58, 72, 70, 58, 50, 50, 56, 68, 74, 70, 58]); phi = np.convolve(np.pad(phi, 2, 'edge'), [.1, .2, .4, .2, .1], 'valid')
    for a in range(ni):
        for b in range(nj):
            g = b / (nj - 1) * 2 - 1; s = S_[a] * (1 - (.20 if WHITE else .15) * abs(g) ** 2. * (S_[a] ** 3)); s = s + (.05 * g * g if WHITE else -.05 * (1 - abs(g))) * (1 - S_[a]) ** 6; x = s * 29; i = int(np.clip(x, 0, 28)); c = line[i] + (line[i + 1] - line[i]) * (x - i); t = unit(line[min(29, i + 2)] - line[max(0, i - 2)]); up = np.array([-t[2], 0, t[0]]); th = np.radians(phi[a] * g); d = np.cos(th) * up + np.sin(th) * np.array([0, 1., 0]); P[a, b] = hit(c - up * .085, d, .4); O[a, b] = d
    P = fill(P); raw = P.copy(); P = even(P, 30, rim=False); P = even(P, 12); N_ = gnormal(P, O); short = np.maximum(0, ((raw - P) * N_).sum(-1)); short = even(short[..., None], 12)[..., 0]; g = np.linspace(-1, 1, nj)[None]; P = P + N_ * (.011 + short * 1.1 + .013 * np.exp(-(g / .10) ** 2) * sm(S_, 0, .1)[:, None])[..., None]; N_ = gnormal(P, O); nm = 'chanfron'; plate(nm, P, N_, .003, steel, HEAD); tube(nm, (P - N_ * .0015).reshape(-1, 3)[loop(ni, nj)], .0042 if WHITE else .003, trim, HEAD, True, 6)
    for a in (4, 16, 27, 38):
        for b in (2, nj - 3): rivet(nm, P[a, b], N_[a, b], .005, trim if WHITE else metal, HEAD)
    if not WHITE: a, b = 12, nj // 2; ball(nm, P[a, b] + N_[a, b] * .000, .030, gem, HEAD, (.55, 1, 1), frame_from(N_[a, b], [0, 0, 1.]), 20, True); e = np.stack([P[a, b] + N_[a, b] * .003 + .031 * (np.cos(q) * np.array([0, 1, 0]) + np.sin(q) * np.cross(N_[a, b], [0, 1, 0])) for q in np.linspace(0, 2 * np.pi, 24, endpoint=False)]); tube(nm, e, .005, metal, HEAD, True, 8)
    finish('chanfron')
    # ---------- bridle ----------
    nm = 'bridle'; k = K; off = .0065; RING = {}
    for s in (1, -1):
        p = lambda x, y, z: np.array([x, s * y, z]) * k + ((np.array([x, s * y, z]) * k - HD) * [.07, 0, .07] if not WHITE else 0)
        m = hit(p(1.445, 0, 1.865), (0, s, 0)); ringc = m + np.array([0, s * .012, 0]); RING[s] = ringc; ring(nm, ringc, .030, .0042, metal, HEAD, np.array([1., 0, 0])); ros = hit(p(1.225, 0, 2.185), (0, s, 0))
        L, U = onskin(curve([ros, p(1.255, .12, 2.09), p(1.315, .11, 1.995), p(1.385, .09, 1.925), ringc + [-.012, 0, .024]], 34), off); band(nm, L, U, .020, .0035, strap, HEAD); band(nm, *onskin(curve([p(1.13, .02, 2.32), p(1.175, .07, 2.27), ros], 14), off, 3), .020, .0035, strap, HEAD)
        L, U = onskin(curve([ros, p(1.17, .12, 2.08), p(1.165, .10, 1.98), p(1.195, .05, 1.90), p(1.20, 0, 1.895)], 30), off); band(nm, L, U, .016, .003, strap, HEAD); ball(nm, ros + [0, s * .006, 0], .022, trim if WHITE else metal, HEAD, (.45, 1, 1), np.stack([[0, s, 0], [1, 0, 0], [0, 0, 1.]], 1), 16, True)
        L, U = onskin(curve([ringc + [-.01, 0, .02], p(1.43, .07, 1.97), p(1.455, .04, 2.05), p(1.46, 0, 2.08)], 20), off); band(nm, L, U, .018, .003, strap, HEAD)
        for q in (.42, .70): i = int(q * 33); L2, U2 = onskin(curve([ros, p(1.255, .12, 2.09), p(1.315, .11, 1.995), p(1.385, .09, 1.925), ringc + [-.012, 0, .024]], 34), off + .004); t = unit(L2[i + 1] - L2[i - 1]); w_ = np.cross(t, U2[i]); tube(nm, [L2[i] + t * a + w_ * b for a, b in ((-.011, -.014), (.011, -.014), (.011, .014), (-.011, .014))], .0022, metal, HEAD, True, 6)
    tube(nm, curve([RING[1], RING[1] * [1, .4, 1] + [.012, 0, 0], RING[-1] * [1, .4, 1] + [.012, 0, 0], RING[-1]], 12), .006, metal, HEAD); finish(nm)
    # ---------- reins: from the bit ring along the neck to the rider's left hand ----------
    hand = SJ + np.array([.35, .03, .25]); nm = 'reins'
    for s in (1, -1):
        a = RING[s] + [-.02, s * .004, -.022]; b, c, d = (np.array(q) * K for q in ((1.10, s * .16, 1.885), (.90, s * .19, 1.895), (.68, s * .19, 1.93))); L = curve([a, (a + b) / 2 + [0, s * .02, -.045], b, c, d, hand + [.10, s * .035, -.02], hand + [0, s * .008, 0]], 90)
        need = np.array([abs(hit([p[0], 0, p[2]], (0, s, 0))[1]) for p in L]); need = np.where(np.isnan(need), 0, need) + np.interp(np.arange(90), [0, 12, 30, 60, 72, 89], [-.02, .03, .05, .055, .045, 0]); need[78:] = 0; y = np.abs(L[:, 1]); ex = np.maximum(0, need - y)
        for _ in range(40): q = ex.copy(); q[1:-1] = (ex[:-2] + ex[2:]) / 2; ex = np.maximum(q, np.maximum(0, need - y)); ex[0] = 0; ex[-1] = 0
        L[:, 1] += s * ex
        for _ in range(6): L[1:-1] = (L[:-2] + 2 * L[1:-1] + L[2:]) / 4
        u = np.linspace(0, 1, 90); lk = lambda c0, w0: np.clip(1 - abs(u - c0) / w0, 0, 1); knots = [(0., 'head'), (.30, 'head'), (.52, 'neck.003'), (.70, 'neck.001'), (.88, 'spine.005'), (1.01, 'spine.005')]; ww = {}
        for i in range(len(knots) - 1): (a0, b0), (a1, b1) = knots[i], knots[i + 1]; q = np.clip((u - a0) / (a1 - a0), 0, 1); on = (u >= a0) & (u < a1); ww.setdefault(b0, np.zeros(90)); ww.setdefault(b1, np.zeros(90)); ww[b0][on] += (1 - q)[on]; ww[b1][on] += q[on]
        for _ in range(12):
            for b_ in ww: x = ww[b_]; x[1:-1] = (x[:-2] + 2 * x[1:-1] + x[2:]) / 4
        U = np.tile([0, s, 0.], (90, 1)); W_ = list(ww.items())
        if WHITE: band(nm, L, U, .017, .0035, strap, W_)
        else:       # chain near the bit, then leather
            m_ = 16
            for i in range(m_): j = i; t = unit(L[j + 1] - L[j]); v = np.array([0, 1., 0]) if i % 2 else np.cross(t, [0, 1., 0]); v = unit(v - (v @ t) * t); c = (L[j] + L[j + 1]) / 2; h = np.linalg.norm(L[j + 1] - L[j]); q = np.linspace(0, 2 * np.pi, 12, endpoint=False); tube(nm, c + np.outer(np.cos(q), t) * h * .72 + np.outer(np.sin(q), v) * .0085, .0030, metal, {b_: float(x[j]) for b_, x in W_ if x[j] > .001}, True, 6)
            band(nm, L[m_:], U[m_:], .020, .004, strap, [(b_, x[m_:]) for b_, x in W_])
    finish(nm, dq=False)
    # ---------- chest plate ----------
    nm = 'peytral'; B6 = {'spine.006': 1.}; ni, nj = 46, 121; C0 = np.array([.42, 0, 0]) * K; al = np.radians(np.linspace(-118, 118, nj)); P = np.zeros((ni, nj, 3)); O = np.zeros_like(P); aa = np.abs(np.degrees(al))
    zt = np.interp(aa, [0, 20, 45, 75, 100, 118], [1.475, 1.50, 1.585, 1.70, 1.775, 1.80] if WHITE else [1.455, 1.48, 1.57, 1.69, 1.765, 1.79]) * K[2]; zb = np.interp(aa, [0, 8, 18, 30, 45, 60, 80, 100, 118], [.98, 1.02, 1.10, 1.215, 1.34, 1.43, 1.53, 1.60, 1.635] if WHITE else [1.14, 1.155, 1.19, 1.25, 1.34, 1.42, 1.51, 1.575, 1.61]) * K[2]
    sg = np.array([.05, .1, .7, .1, .05]); zt = np.convolve(np.pad(zt, 2, 'edge'), sg, 'valid'); zb = np.convolve(np.pad(zb, 2, 'edge'), sg, 'valid')
    for a in range(ni):
        for b in range(nj): z = zt[b] + (zb[b] - zt[b]) * a / (ni - 1); d = np.array([np.cos(al[b]), np.sin(al[b]), 0]); P[a, b] = hit([C0[0], 0, z], d); O[a, b] = d
    # under the chest the plate hangs on; a stiff sheet bridges the hollows between the muscles
    for b in range(nj):
        x = np.linalg.norm(P[:, b, :2] - C0[:2], axis=1); x = np.where(np.isnan(x), 0, x); top = np.maximum.accumulate(x); x = np.maximum(x, top - .30 * np.maximum(0, np.arange(ni) - np.argmax(x)) / ni * .5); P[:, b, 0] = C0[0] + np.cos(al[b]) * x; P[:, b, 1] = np.sin(al[b]) * x; P[:, b, 2] = zt[b] + (zb[b] - zt[b]) * np.linspace(0, 1, ni)
    raw = P.copy(); P = even(P, 70); rr = lambda Q: np.linalg.norm(Q[..., :2] - C0[:2], axis=-1); sh = np.maximum(0, rr(raw) - rr(P)); 
    for _ in range(3): sh = np.maximum(sh, even(sh[..., None], 25)[..., 0])
    P += O * (sh + .036)[..., None]; P = even(P, 8); N_ = gnormal(P, O); v = np.linspace(0, 1, ni)[:, None]
    if WHITE: fl = np.cos(np.degrees(al)[None] / 6.0 * 2 * np.pi) ; P += N_ * (.0055 * np.clip(fl, -.35, 1) ** 1 * sm(v, .30, .36) * (1 - sm(v, .95, 1.)) * (1 - sm(aa[None], 34, 42)) + .006 * np.exp(-((v - .27) / .02) ** 2))[..., None]
    else: P += N_ * (.016 * np.exp(-(np.degrees(al)[None] / 2.2) ** 2) + .003 * np.exp(-((v - .16) / .02) ** 2))[..., None]
    N_ = gnormal(P, O); plate(nm, P, N_, .003, steel, B6); tube(nm, (P - N_ * .0015).reshape(-1, 3)[loop(ni, nj)], .0062 if WHITE else .0045, trim, B6, True, 8); 
    if not WHITE: tube(nm, P[-1] - N_[-1] * .004 + [0, 0, -.010], .010, red, B6, False, 8, .5, O[-1])
    for b in range(4, nj - 3, 14): rivet(nm, P[3, b], N_[3, b], .006, metal if WHITE else trim, B6)
    for s, b in ((1, -3), (-1, 2)):         # strap from the plate to the saddle
        a = P[8, b]; e = hit([.09, 0, min(a[2] - .04, SEAT - .11)], (0, s, 0)) + [0, s * .030, 0]; L = curve([a, (a + e) / 2 + [0, s * .012, 0], e], 14); band('stirrups', L, np.tile([0, s, .2], (14, 1)), .034, .004, lea, [('spine.006', np.linspace(1, .3, 14)), ('spine.005', np.linspace(0, .7, 14))])
    finish(nm)
    # ---------- saddle ----------
    nm = 'saddle'; h = lambda x, z: np.array([SJ[0] + x, SEAT + z]); prof = [(-.325, .02), (-.345, .09), (-.355, .165), (-.335, .195), (-.305, .165), (-.265, .085), (-.20, .030), (-.12, .006), (0, 0), (.10, .010), (.165, .042), (.205, .110), (.235, .200), (.262, .268), (.288, .275), (.300, .235), (.298, .13), (.300, .02)] if WHITE else [(-.350, .02), (-.375, .10), (-.395, .20), (-.385, .245), (-.350, .235), (-.305, .150), (-.240, .060), (-.14, .012), (0, 0), (.10, .010), (.165, .045), (.205, .110), (.235, .185), (.262, .232), (.292, .228), (.302, .18), (.300, .10), (.302, .02)]
    pc = curve([h(*q) for q in prof], 80); nj = 41; g = np.linspace(-1, 1, nj); P = np.zeros((80, nj, 3)); rise = pc[:, 1] - SEAT; wd = .215 if WHITE else .250; front = pc[:, 0] > SJ[0]
    for i in range(80):
        ri = max(0, rise[i]); w_ = wd - (.045 if front[i] else .015) * min(1, ri / .2); y = g * w_; arch = (1 - np.abs(g) ** (2.6 if front[i] else 3.2)); drop = 1.15 * y ** 2 + 1.6 * np.maximum(0, abs(y) - .10) ** 2; lean = -.10 * (abs(g) ** 2) * min(1, ri / .2) * (1 if front[i] else -.8)
        P[i] = np.stack([pc[i, 0] + lean, y, SEAT - drop + ri * arch], -1)
    P = even(P, 5); O = np.zeros_like(P); O[..., 2] = 1; a = np.gradient(P, axis=0); b = np.gradient(P, axis=1); N_ = unit(np.cross(a, b)); N_ = N_ if N_[40, nj // 2, 2] > 0 else -N_; plate(nm, P, N_, .014, lea, SB); tube(nm, (P - N_ * .007).reshape(-1, 3)[loop(80, nj)], .0085, lea2, SB, True, 8)
    ridge = lambda i0, i1: P[int(np.argmax(np.where((np.arange(80) >= i0) & (np.arange(80) < i1), pc[:, 1], -9)))]; 
    for i0, i1 in ((0, 30), (50, 80)): tube(nm, ridge(i0, i1)[3:-3] + [0, 0, .001], .011 if WHITE else .015, lea2 if WHITE else lea, SB, False, 10)
    def flap(name, x0, x1, z0, z1, off, mat, s, ni=22, nj=20, it=20, round_=.03, thick=.006):
        P = np.zeros((ni, nj, 3))
        for a in range(ni):
            for b in range(nj):
                z = z0 + (z1 - z0) * a / (ni - 1); x = x0 + (x1 - x0) * b / (nj - 1); e = min(b, nj - 1 - b) / (nj - 1) * (x1 - x0); low = a / (ni - 1); z += round_ * max(0, 1 - e / round_) ** 2 * low ** 3 if round_ else 0; y = hit([x, 0, z], (0, s, 0))[1]; P[a, b] = [x, y, z]
        P = fill(P); y = np.abs(P[..., 1]); y[:, :] = np.maximum(y, np.maximum.accumulate(y, 0) - .0); P[..., 1] = s * y; P = even(P, it); O = np.tile([0, s, 0.], (ni, nj, 1)); P = P + O * off; N_ = gnormal(P, O); plate(name, P, N_, thick, mat, SB); return P, N_
    # the flap: short, flat on the covering and behind the rider's leg; thigh, knee, shin and foot lie outside it. Leathers, irons and girth are an object of their own ('stirrups'): the covering is pressed under them by the solver
    zs = SEAT - 1.15 * wd ** 2 - .02; zlow = 1.36 if WHITE else 1.45; hi = 'stirrups'; CAPS = []
    for s in (1, -1):
        flap(nm, SJ[0] - .315, SJ[0] + .085, zs + .015, zlow - .022, .019, lea2, s, thick=.007, round_=.05); P, N_ = flap(nm, SJ[0] - .280, SJ[0] + .055, zs + .035, zlow, .026, lea, s, round_=.05 if WHITE else .09); tube(nm, P.reshape(-1, 3)[loop(*P.shape[:2])] - N_.reshape(-1, 3)[loop(*P.shape[:2])] * .003, .0038, lea2, SB, True, 6)
        if WHITE: L = P[-1, 1:-1] + [0, s * .002, .010]; band(nm, L, N_[-1, 1:-1], .020, .002, metal, SB)
        for f in (.06, .94): L = np.array([P[a, int(f * 19)] for a in range(1, 21)]) + [0, s * .0016, 0]; [tube(nm, [L[i] + (L[i + 1] - L[i]) * a_, L[i] + (L[i + 1] - L[i]) * b_], .0013, strap if WHITE else lea2, SB, n=5) for i in range(19) for a_, b_ in ((.12, .42), (.62, .92))]
        # stirrup: the tread lies under the ball of the foot, the iron stands across the foot; the leather comes from under the flap and runs down inside the shin
        ft = G['horse_motion'].stirrup(G['skel'].Pose(sk, 1), '.L' if s > 0 else '.R')[0]; tread = ft - [0, 0, .048]; topi = tread + [0, 0, .178]; yy = lambda x, z: abs(hit([x, 0, z], (0, s, 0))[1]); fx = SJ[0] + .030; wide_ = lambda x, z: max(yy(x, zz) for zz in (z, z + .03, z + .06))
        way = lambda k: np.array([fx + .012, 0, zlow - .02]) * (1 - k) + (topi * [1, 0, 1]) * k; low_ = lambda k: [way(k)[0], s * ((yy(way(k)[0], way(k)[2]) + .016) * (1 - k ** 3) + abs(topi[1]) * k ** 3), way(k)[2]]
        L = curve([[fx, s * (wide_(fx, zlow + .06) + .019), zlow + .06], [fx + .012, s * (wide_(fx, zlow - .02) + .019), zlow - .02], low_(.33), low_(.66), topi + [0, -s * .004, .004]], 44); band(hi, L, np.tile([0, s, 0.], (44, 1)), .028, .0045, lea2, SB); CAPS += [[*L[i], .016, *L[k], .016] for i, k in ((0, 10), (10, 20), (20, 30))]
        R_ = rot('z', s * np.radians(72)); q = np.linspace(0, np.pi, 25); arc = np.array([[-.064, 0, 0]] + [[-np.cos(x) * .064 * (1 - .10 * np.sin(x)), 0, .050 + np.sin(x) * .110] for x in q] + [[.064, 0, 0]]) @ R_.T + tread; tube(hi, arc, np.interp(np.linspace(0, 1, 27), [0, .12, .5, .88, 1], [.0085, .0065, .0052, .0065, .0085]), metal, SB, False, 8, .8); add(hi, *box(tread + [0, 0, -.003], (.134, .044, .007), R_), metal, SB, np.ones(8)); add(hi, *box(topi + [0, 0, -.006], (.040, .012, .016), R_), metal, SB, np.ones(8)); bk = L[17]; tube(hi, [bk + [a, s * .006, b] for a, b in ((-.018, -.013), (.018, -.013), (.018, .013), (-.018, .013))], .0026, metal, SB, True, 6)
    L, U = loopskin(np.array([SJ[0] + .03, 0, 1.36 * K[2]]), (0, 0, -1), (0, 1, 0), .004, 50, (-1.05, 1.05), 3); band(hi, L, U, .075, .005, lea2, SB); L, U = loopskin(np.array([SJ[0] - .16, 0, 1.38 * K[2]]), (0, 0, -1), (0, 1, 0), .004, 50, (-1.05, 1.05), 3); band(hi, L, U, .045, .004, lea2, SB)
    finish(hi)['caps'] = [float(x) for c in CAPS for x in c]
    if not WHITE:       # housing plates of leather behind the saddle
        for s in (1, -1): flap(nm, SJ[0] - .52, SJ[0] - .315, zs + .06, 1.27 * K[2] + .10, .024, lea2, s, 16, 12, 12, .02)
    # ---------- scabbard and hilt on the right side ----------
    dirn = unit(np.array([-.34, -.035, -.94]) if WHITE else np.array([-.62, -.045, -.78])); top = np.array([SJ[0] - (.335 if WHITE else .27), 0, SJ[2] - (.155 if WHITE else .20)]); LEN = .975; ys = []
    for t in np.linspace(0, LEN, 24): p = top + dirn * t; q = hit(p, (0, -1, 0)); ys.append(abs(q[1]) - abs(dirn[1]) * t if not np.isnan(q[1]) else 0)
    top[1] = -(max(ys) + (.055 if WHITE else .058)); out = unit(np.array([0, -1., 0]) - np.array([0, -1., 0]) @ dirn * dirn); wide = np.cross(dirn, out); nm = 'scabbard'
    def sect(t, a, b, n=20): q = np.linspace(0, 2 * np.pi, n, endpoint=False); return top + dirn * t + np.outer(np.sign(np.cos(q)) * abs(np.cos(q)) ** .8, wide) * a + np.outer(np.sin(q), out) * b
    def skin(rows, mat, edge=0., flip=False): n = 20; R_ = np.concatenate(rows); m = len(rows); f = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(m - 1) for j in range(n)]; add(nm, R_, [q[::-1] for q in f] if flip else f, mat, SB, np.full(len(R_), edge))
    W0_, H0 = (.031, .0115) if WHITE else (.035, .013); wa = lambda t: W0_ * (1 - .30 * (max(0, t) / LEN) ** 1.3); skin([sect(t, wa(t), H0 + (0 if 0 < i < 39 else 0)) for i, t in enumerate(np.linspace(0, LEN - .07, 40))] + [sect(LEN - .05, .002, .002)], wood)
    inner = hm.plain('h.inside', (.004, .003, .003), .95, 0., .1); skin([sect(t, wa(t) - .0045, H0 - .0038) for t in np.linspace(-.002, .40, 8)] + [sect(.41, .001, .001)], inner, 0., True)
    skin([sect(-.004, W0_ - .004, H0 - .0035), sect(-.006, W0_ - .001, H0 - .001), sect(-.004, W0_ + .0025, H0 + .0025), sect(.0, W0_ + .0035, H0 + .0035), sect(.046, W0_ + .0032, H0 + .0032), sect(.050, W0_ + .002, H0 + .002), sect(.050, W0_ - .002, H0 - .002)], gtrim if WHITE else metal, .4); skin([sect(LEN - .13, wa(LEN - .13) - .001, H0 - .001), sect(LEN - .13, wa(LEN - .13) + .003, H0 + .003), sect(LEN - .05, wa(LEN - .05) + .002, H0 + .002), sect(LEN - .005, .010, .008), sect(LEN + .012, .003, .003), sect(LEN + .014, .0005, .0005)], metal, .5)
    ridge_ = [top + dirn * t + out * (H0 + .001) for t in np.linspace(.06, LEN - .14, 20)]; tube(nm, ridge_, .0022, wood, SB, n=6)
    for t, tgt in ((.085, .10), (.27, -.02)) if WHITE else ((.075, .12), (.30, .02)):
        skin([sect(t - .016, wa(t) + .001, H0 + .001), sect(t - .015, wa(t) + .0045, H0 + .0045), sect(t + .015, wa(t) + .0045, H0 + .0045), sect(t + .016, wa(t) + .001, H0 + .001)], lea2, .6); a = top + dirn * t + wide * (wa(t) + .004) * (1 if wide[0] > 0 else -1); rc = a + np.array([.016, 0, .004]); ring(nm, rc, .017, .0028, metal, SB, np.array([1., 0, 0])); e = np.array([SJ[0] - .235, 0, max(zlow + .035, min(rc[2] + tgt, SEAT - .10))]); e = hit(e, (0, -1, 0)) + [0, -.034, 0]; band(nm, curve([rc + [.012, 0, .004], (rc + e) / 2 + [0, -.012, -.004], e], 12), np.tile([0, -1, 0.], (12, 1)), .024, .004, lea2, SB); rivet(nm, e + [0, -.004, 0], np.array([0, -1., 0]), .006, metal, SB)
    finish(nm); nm = 'hilt'; up = -dirn; at = lambda t: top + up * t       # sword coordinates: crossguard 0.10, pommel -0.13; the guard rests on the scabbard's mouth
    q = np.linspace(-1, 1, 25); L = np.array([at(.018) + wide * .112 * x + up * (-.012 * x * x if WHITE else -.028 * abs(x) ** 1.8 + .004) for x in q]); tube(nm, L, .0075 + (.0025 if WHITE else .0045) * abs(q) ** 3, gtrim, SB, n=10); add(nm, *box(at(.018), (.040, .030, .026), np.stack([wide, out, up], 1)), gtrim, SB, np.ones(8))
    for x in (-1, 1): ball(nm, L[0 if x < 0 else -1], .0125 if WHITE else .013, gtrim if WHITE else gem, SB, n=12)
    t = np.linspace(.03, .205, 70); tube(nm, [at(x) for x in t], .0145 + .0022 * np.sin(np.pi * (t - .03) / .175) + .0011 * np.sin(t * 2 * np.pi / .0105), grip, SB, n=14, flat=.85, up=out); [tube(nm, [at(x - .004), at(x), at(x + .004)], [.0155, .0185, .0155], gtrim, SB, n=14) for x in (.032, .206)]
    if WHITE: ball(nm, at(.236), .0285, gtrim, SB, n=20); ball(nm, at(.266), .007, gtrim, SB)
    else: ball(nm, at(.234), .027, metal, SB, (.7, 1, 1), frame_from(out, up), 20); ball(nm, at(.234) + out * .012, .021, gem, SB, (.6, 1, 1), frame_from(out, up), 20, True); ball(nm, at(.234) - out * .012, .021, gem, SB, (.6, 1, 1), frame_from(-out, up), 20, True)
    finish(nm, prop='hilt'); finish('saddle')
def box(c, size, R=np.eye(3)):
    s = np.array(size) / 2; V = np.array([[x, y, z] for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * s; return V @ np.asarray(R).T + c, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
