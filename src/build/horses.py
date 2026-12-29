"""Both horses with tack: assets/actors/whiteHorse.blend and darkHorse.blend.
  blender -b --factory-startup --python src/build/horses.py -- whiteHorse|darkHorse [--body]
Body = the mesh of assets/base/horse_base.blend, sculpted by smooth fields, coats and mud by point attributes + procedural shaders (no pictures). Tack = own geometry laid on the body by rays.
All plates are stiff: every vertex of a plate has the same weights (one bone, or one fixed mix of two neighbours with dual quaternions)."""
import bpy, bmesh, sys, os, json, faulthandler; faulthandler.dump_traceback_later(50, repeat=True)        # says where a build hangs
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from common import *
import bl, skel, horse_motion
NAME = sys.argv[sys.argv.index('--') + 1]; WHITE = NAME == 'whiteHorse'; sk = skel.ACTORS[NAME]; K = np.array((1.0, 1.05, 1.0) if WHITE else (1.05, 1.22, 1.06))
rng = np.random.default_rng(5 if WHITE else 6)
def sm(x, a, b): k = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return k * k * (3 - 2 * k)
def bump(x, a, b, c, d): return sm(x, a, b) * (1 - sm(x, c, d))
def gauss(P, c, r): return np.exp(-(((P - np.array(c)) / np.array(r)) ** 2).sum(-1))
class adjacency:
    """A @ V: mean of the neighbours of every point"""
    def __init__(s, n, F):
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]); E = np.concatenate([E, E[:, ::-1]]); E = np.unique(E[:, 0].astype(np.int64) * n + E[:, 1]); a, b = E // n, E % n; d = np.bincount(a, minlength=n); k = np.arange(len(a)) - (np.cumsum(d) - d)[a]; s.t = np.tile(np.arange(n)[:, None], (1, d.max())); s.w = np.zeros(s.t.shape, np.float32); s.t[a, k] = b; s.w[a, k] = 1 / d[a]; s.w[d == 0, 0] = 1
        s.more = [(i, np.nonzero(s.w[:, i])[0]) for i in range(4, s.t.shape[1])]
    def __matmul__(s, V):
        V = V.astype(np.float32, copy=False); r = V[s.t[:, 0]] * s.w[:, 0, None]
        for i in range(1, min(4, s.t.shape[1])): r += V[s.t[:, i]] * s.w[:, i, None]
        for i, j in s.more: r[j] += V[s.t[j, i]] * s.w[j, i, None]
        return r
def relax(A, V, it, w=.5):
    V = V.copy(); w = w if np.ndim(w) == 0 else np.asarray(w)[:, None]
    for _ in range(it): V = V + (A @ V - V) * w
    return V
def normals(V, F):
    n = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); N = np.zeros_like(V)
    for i in range(4): np.add.at(N, F[:, i], n)
    return unit(N)
# ---------- body ----------
with bpy.data.libraries.load(ROOT + '/assets/base/horse_base.blend') as (f, t): t.objects = ['horse']
for o in list(bpy.data.objects):
    if o.name != 'horse': bpy.data.objects.remove(o)
col = bl.coll(NAME); rig = bl.armature(sk, col); src = t.objects[0]; src.shape_key_clear(); src.animation_data_clear(); src.modifiers.clear(); src.parent = None
A0 = np.array([[0, -1, 0, -.2], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]); src.data.transform(Matrix(A0)); src.matrix_world = Matrix(); col.objects.link(src)
GROUPS = [g.name.replace('DEF-', '') for g in src.vertex_groups]
me = src.data; V0 = np.array([v.co for v in me.vertices]); F0 = np.array([p.vertices[:] for p in me.polygons]); MI = np.array([p.material_index for p in me.polygons]); W0 = np.zeros((len(V0), len(GROUPS)))
for v in me.vertices:
    for g in v.groups: W0[v.index, g.group] = g.weight
IX = {g: i for i, g in enumerate(GROUPS)}; w = lambda *n: sum(W0[:, IX[k]] for k in n)
AX = np.array([[.30, 0, 1.52]] + [sk.rest[b] / K for b in ('neck.001', 'neck.002', 'neck.003', 'neck.004', 'head')]); NB = ['spine.006', 'neck.001', 'neck.002', 'neck.003', 'neck.004']
def along(P, L):
    """nearest place on the polyline L in the XZ plane: (parameter in segments, foot point, unit direction)"""
    best = np.full(len(P), 9e9); u = np.zeros(len(P)); Q = np.zeros((len(P), 3)); T = np.zeros((len(P), 3)); p = P * [1, 0, 1]
    for i in range(len(L) - 1):
        a, d = L[i] * [1, 0, 1], (L[i + 1] - L[i]) * [1, 0, 1]; k = (p - a) @ d / (d @ d); k = np.clip(k, 0 if i else -1, 1 if i < len(L) - 2 else 2); q = a + k[:, None] * d; e = np.linalg.norm(p - q, axis=1); m = e < best; best[m] = e[m]; u[m] = (i + k)[m]; Q[m] = q[m]; T[m] = unit(d)
    return u, Q, T
def sculpt(V):
    """the big shapes, in the coordinates of the base horse"""
    V = V.copy(); wn = np.clip(w('neck.001', 'neck.002', 'neck.003', 'neck.004'), 0, 1); wh = np.clip(w('head', 'skull', 'skull.L', 'skull.R', 'jaw', 'jaw.001', 'ear.L', 'ear.R', 'ear.L.001', 'ear.R.001', 'eye.L', 'eye.R', 'nose.L', 'nose.R'), 0, 1)
    # neck: heavier and arched. u: 0 between the shoulders, 1 first neck joint, 5 the poll
    u, Q, T = along(V, AX); up = np.stack([-T[:, 2], 0 * u, T[:, 0]], 1); up = np.where(up[:, 2:] < 0, -up, up); r = ((V - Q) * up).sum(1); m = bump(u, .2, 1.7, 4.1, 5.3) * (1 - sm(wh, .3, .9)); top = sm(r, .0, .10); low = sm(-r, .0, .09); cr, wd, th = (.058, .34, .045) if WHITE else (.090, .42, .062)
    V += up * (cr * m * top)[:, None]; V -= up * (th * bump(u, .5, 1.5, 3.4, 5.0) * low * (1 - sm(wh, .1, .7)))[:, None]; V[:, 1] *= 1 + wd * m * (1 - .35 * top)
    crest = m * sm(r, .06, .13) * np.exp(-(V[:, 1] / .05) ** 2); V += up * (.012 * crest)[:, None]
    # chest, shoulder, barrel, croup, thighs
    big = 1. if WHITE else 1.35; side = np.sign(V[:, 1]); legf = np.clip(w(*[a + s for a in ('upper_arm', 'forearm', 'forefoot', 'f_toe', 'f_hoof') for s in ('.L', '.R')], *[a + s + '.001' for a in ('upper_arm', 'forearm', 'forefoot') for s in ('.L', '.R')]), 0, 1); legh = np.clip(w(*[a + s for a in ('lower_leg', 'hind_foot', 'r_toe', 'r_hoof') for s in ('.L', '.R')], *[a + s + '.001' for a in ('lower_leg', 'hind_foot') for s in ('.L', '.R')]), 0, 1)
    g = gauss(V, (.80, 0, 1.33), (.22, .30, .26)); V[:, 0] += .050 * big * g; V[:, 1] *= 1 + .16 * big * gauss(V, (.72, 0, 1.38), (.30, 9, .30)); V[:, 2] -= .035 * big * gauss(V, (.62, 0, 1.06), (.32, .16, .10)) * (1 - sm(legf, .2, .8))
    V[:, 1] *= 1 + .10 * big * gauss(V, (-.05, 0, 1.30), (.55, 9, .30)); V[:, 2] -= .035 * big * gauss(V, (0, 0, 1.03), (.42, .4, .14)) * (1 - sm(legf + legh, .1, .6))
    V[:, 2] += .040 * big * gauss(V, (-.68, 0, 1.85), (.28, .26, .20)); V[:, 1] *= 1 + .15 * big * gauss(V, (-.76, 0, 1.52), (.30, 9, .26)) * sm(abs(V[:, 1]), .05, .2); V[:, 0] -= .045 * big * gauss(V, (-1.02, 0, 1.48), (.16, .4, .22)) * (1 - np.clip(w('tail.001', 'tail.002', 'tail.003', 'tail.004', 'tail.005'), 0, 1))
    V[:, 2] -= .016 * big * np.exp(-(V[:, 1] / .035) ** 2) * bump(V[:, 0], -.95, -.8, -.6, -.45) * sm(V[:, 2], 1.6, 1.7)        # groove along the croup
    # legs: around the middle of every slice
    for s in ('.L', '.R'):
        for names, leg, prof in ((('f_toe', 'f_hoof', 'forefoot', 'forefoot.001', 'forearm', 'forearm.001', 'upper_arm.001'), 0, [(0, .12, .02), (.09, .14, .02), (.135, .27, .05), (.175, .24, .06), (.22, .17, .08), (.30, .22, .08), (.42, .22, .08), (.55, .17, .08), (.62, .15, .06), (.75, .16, .08), (.95, .13, .06), (1.10, .07, .03), (1.28, 0, 0)]),
                                 (('r_toe', 'r_hoof', 'hind_foot', 'hind_foot.001', 'lower_leg', 'lower_leg.001', 'thigh.001'), 1, [(0, .12, .02), (.09, .14, .02), (.135, .27, .05), (.175, .24, .06), (.22, .17, .08), (.32, .22, .08), (.46, .20, .08), (.60, .15, .06), (.72, .13, .05), (.85, .16, .08), (1.00, .15, .08), (1.15, .08, .04), (1.35, 0, 0)])):
            lw = np.clip(sum(W0[:, IX[n[:-4] + s + '.001' if n.endswith('.001') else n + s]] for n in names), 0, 1); on = lw > .5; zz = np.arange(.01, 1.4, .02); c = np.array([(lambda q: [(q[:, 0].max() + q[:, 0].min()) / 2, (q[:, 1].max() + q[:, 1].min()) / 2] if len(q) > 5 else [np.nan] * 2)(V0[on & (abs(V0[:, 2] - z) < .022)]) for z in zz]); ok = ~np.isnan(c[:, 0]); c = np.stack([np.interp(zz, zz[ok], c[ok, i]) for i in (0, 1)], 1)
            for _ in range(4): c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4
            q = np.array(prof); base = q[:, 1] if WHITE else q[:, 1] * 1.0 + np.interp(q[:, 0], [0, .1, .2, .5, 1.1, 1.3], [.25, .24, .22, .20, .10, 0]); k = np.interp(V0[:, 2], q[:, 0], base) * sm(lw, .0, .8); cx, cy = np.interp(V0[:, 2], zz, c[:, 0]), np.interp(V0[:, 2], zz, c[:, 1])
            V[:, 0] += (V[:, 0] - cx) * k; V[:, 1] += (V[:, 1] - cy) * k * (1 if WHITE else .75)
    # head: broader cheeks and stronger bone for the draught horse
    if not WHITE: V[:, 0] = V[:, 0]; c = np.array([1.16, 0, 2.13]); V += (V - c) * (.07 * wh)[:, None] * [1, .2, 1]; V += np.outer(.016 * gauss(V, (1.47, 0, 2.12), (.14, .08, .10)), [.6, 0, .8]) * wh[:, None]
    else: V[:, 1] *= 1 + .05 * wh
    return V
KEEP = np.zeros(len(V0), bool); KEEP[np.unique(F0[np.isin(MI, (0, 1, 6))])] = True
A = adjacency(len(V0), F0); V = sculpt(V0)
# flat and smooth belly line (no sheath), later covered by the cloth
q = KEEP & (abs(V0[:, 1]) < .10) & (V0[:, 0] > -.56) & (V0[:, 0] < -.12) & (V0[:, 2] < 1.24); V = relax(A, V, 260, q * .9)
# the seat: the rider's hip joint decides how low he sits; the back makes room under the saddle
SJ = horse_motion.saddle(skel.Pose(sk, 1))[0][:3, 3]; SEAT = SJ[2] - .120; want = (SEAT - .045) / K[2]; xs = V[:, 0]; topz = np.interp(xs, [-.5, -.3, -.2, -.1, 0, .1, .2, .3, .5], [1.80, 1.76, 1.739, 1.73, 1.726, 1.741, 1.759, 1.81, 1.92]); drop = np.maximum(0, topz - want) * bump(xs, -.42, -.16, .16, .40)
V[:, 2] -= drop * sm(V[:, 2], 1.25, 1.62); V[:, 1] *= 1 - .16 * bump(xs, -.40, -.1, .16, .40) * sm(V[:, 2], 1.28, 1.52) * min(1, drop.max() / .10)
wall = KEEP & (V0[:, 2] > 1.0); V = relax(A, V, 3, wall * .4 * (1 - np.clip(w('head', 'skull', 'jaw', 'ear.L', 'ear.R', 'ear.L.001', 'ear.R.001', 'eye.L', 'eye.R', 'nose.L', 'nose.R', 'jaw.001', 'skull.L', 'skull.R'), 0, 1)))
ank = KEEP & (V0[:, 2] < .27) & (V0[:, 2] > .075); hv = np.zeros(len(V0), bool); hv[np.unique(F0[MI == 1])] = True; V = relax(A, V, 6, ank * ~hv * .5)     # the fetlock flows into the pastern
V *= K; me.vertices.foreach_set('co', V.ravel())
# ---------- weights: clean, smoother where the joints fold ----------
bones = [g for g in GROUPS if g in sk.rest]; W = W0[:, [IX[g] for g in bones]].copy(); W /= np.maximum(1e-9, W.sum(1, keepdims=True))
fold = np.zeros(len(V))
for b, r in (('upper_arm.L', .30), ('upper_arm.R', .30), ('forearm.L', .16), ('forearm.R', .16), ('thigh.L', .30), ('thigh.R', .30), ('lower_leg.L', .20), ('lower_leg.R', .20), ('head', .15), ('shoulder.L', .25), ('shoulder.R', .25), ('neck.001', .25)): fold = np.maximum(fold, np.exp(-(np.linalg.norm(V - sk.rest[b], axis=1) / r) ** 2))
fold *= KEEP * (1 - np.clip(sum(W[:, bones.index(b)] for b in ('eye.L', 'eye.R', 'nose.L', 'nose.R', 'ear.L', 'ear.R', 'ear.L.001', 'ear.R.001')), 0, 1)); W = relax(A, W, 14, fold * .8); W[W < .004] = 0; W /= W.sum(1, keepdims=True)
src.vertex_groups.clear()
for i, b in enumerate(bones):
    j = np.nonzero(W[:, i])[0]
    if len(j) == 0: continue
    g = src.vertex_groups.new(name=b)
    for k in j: g.add([int(k)], float(W[k, i]), 'REPLACE')
def part(name, mats, level):
    """copies the faces with these material slots to an object of their own, subdivided and applied"""
    o = src.copy(); o.data = src.data.copy(); o.name = name; col.objects.link(o); b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.delete(b, geom=[f for f in b.faces if f.material_index not in mats], context='FACES'); b.to_mesh(o.data); b.free()
    if level: m = o.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = level
    d = bpy.context.evaluated_depsgraph_get(); q = bpy.data.meshes.new_from_object(o.evaluated_get(d), preserve_all_data_layers=True, depsgraph=d); o.modifiers.clear(); o.data = q; q.name = name; q.shade_smooth(); return o
body = part(NAME + '.body', (0, 1, 6), 2); eyes = part(NAME + '.eyes', (5,), 2); mouth = part(NAME + '.mouth', (2, 3), 0); bpy.data.objects.remove(src)
def arr(o): m = o.data; v = np.empty(len(m.vertices) * 3); m.vertices.foreach_get('co', v); f = np.empty(len(m.loops), int); m.loops.foreach_get('vertex_index', f); mi = np.empty(len(m.polygons), int); m.polygons.foreach_get('material_index', mi); return v.reshape(-1, 3), f.reshape(-1, 4), mi
V, F, MI = arr(body); A = adjacency(len(V), F); hoofv = np.zeros(len(V), bool); hoofv[np.unique(F[MI == 1])] = True
gi = {g.name: g.index for g in body.vertex_groups}; WB = np.zeros((len(V), len(gi) + 1))
for v in body.data.vertices:
    for g in v.groups: WB[v.index, g.group] = g.weight
wb = lambda *n: np.clip(sum(WB[:, gi[k]] for k in n if k in gi), 0, 1)
head = wb('head', 'skull', 'skull.L', 'skull.R', 'jaw', 'jaw.001', 'ear.L', 'ear.R', 'ear.L.001', 'ear.R.001', 'eye.L', 'eye.R', 'nose.L', 'nose.R')
# ---------- fine sculpt: muscles stand out, tendons, wrinkles, chestnuts ----------
S1 = relax(A, V, 40, .8); far = relax(A, S1, 110, 1.); N = normals(V, F); B = V / K
muscle = (V - far); relief = (S1 - far); tor = sm(B[:, 2], .95, 1.2) * (1 - head); legs = 1 - sm(B[:, 2], .9, 1.15); dn = (relief * N).sum(1); limit = .010 if WHITE else .014
V += N * (np.clip(dn * .75, -limit, limit) * tor)[:, None]; fine = ((V - relax(A, V, 12, .5)) * N).sum(1); V += N * (np.clip(fine * .9, -.004, .004) * (1 - .3 * tor) * ~hoofv)[:, None]
def nz(P, f, s, seed): 
    r = np.random.default_rng(seed); q = 0
    for k in range(14): d = r.normal(size=3); d /= np.linalg.norm(d); q = q + np.sin(P @ d * f * (.6 + .9 * r.random()) * 2 * np.pi + r.random() * 9)
    return q / 14 ** .5 * s
V += N * (nz(B, 5., .0016, 1) + nz(B, 11., .0007, 2))[:, None] * (tor * .9 + .1 * ~hoofv)[:, None]
if not WHITE:       # heavy skin folds at the throat and between the forelegs
    u, Q, T = along(B, AX); V += N * (np.sin(u * 26 + 3 * nz(B, 2, 1, 3)) * .0022 * bump(u, 3.6, 4.2, 4.9, 5.2) * sm((Q - B)[:, 2], .02, .1) * (1 - sm(head, .3, .8)))[:, None]
body.data.vertices.foreach_set('co', V.ravel()); N = normals(V, F); B = V / K
def attr(o, name, val, kind):
    a = o.data.attributes.get(name) or o.data.attributes.new(name, kind, 'POINT'); a.data.foreach_set('vector' if kind == 'FLOAT_VECTOR' else 'color' if kind == 'FLOAT_COLOR' else 'value', np.asarray(val, np.float32).ravel())
# ---------- coat colours per point ----------
C = np.zeros((len(V), 3)); lerp = lambda C, c, k: C + (np.array(c) - C) * np.clip(k, 0, 1)[:, None]; z = B[:, 2]; low = nz(B, 1.6, 1, 11); mid = nz(B, 4.5, 1, 12); hi = nz(B, 14, 1, 13)
knee = np.maximum(np.exp(-((z - .60) / .10) ** 2) * sm(B[:, 0], .2, .3), np.exp(-((z - .72) / .13) ** 2) * (1 - sm(B[:, 0], -.6, -.4))); nose = head * sm(B[:, 0] - .35 * (B[:, 2] - 1.92), 1.36, 1.50); ec = arr(eyes)[0]; ec = ec[ec[:, 1] > 0].mean(0) / K; er = arr(eyes)[0][:, 1].max() / K[1] - ec[1]; de = np.linalg.norm(B * [1, 0, 1] + np.abs(B) * [0, 1, 0] - ec, axis=1) - er; print('EYE', ec, er, 'nearest skin', de.min())
under = sm(-N[:, 2], .3, .9); ear = wb('ear.L', 'ear.R', 'ear.L.001', 'ear.R.001')
if WHITE:
    C[:] = (.44, .437, .425); C = lerp(C, (.36, .358, .355), .45 * sm(low, .2, 1.4)); C = lerp(C, (.48, .465, .435), .35 * sm(mid, .5, 1.6)); C = lerp(C, (.095, .092, .092), .85 * knee * sm(mid + 1.3, 0, 1.6)); C = lerp(C, (.17, .163, .16), .75 * (1 - sm(z, .10, 1.0)) * sm(mid + .9, 0, 1.6)); C = lerp(C, (.12, .11, .11), .55 * np.exp(-((z - .2) / .07) ** 2)); C = lerp(C, (.30, .285, .27), .35 * under)
    C = lerp(C, (.105, .088, .086), .92 * nose); C = lerp(C, (.33, .185, .155), .9 * nose * sm(B[:, 0], 1.47, 1.56) * np.exp(-((B[:, 1] + .004 + .008 * mid) / .034) ** 2) * sm(mid + .5 * hi + 1.5, 0, 1)); C = lerp(C, (.27, .165, .145), .32 * nose * sm(hi + .8 * mid, .2, 1.1)); C = lerp(C, (.050, .045, .045), .92 * (1 - sm(de, .003, .042)) * (.75 + .25 * sm(mid, -.5, .8))); C = lerp(C, (.20, .185, .18), .6 * ear * sm(B[:, 2], 2.30, 2.40)); C = lerp(C, (.17, .15, .15), .4 * head * sm(mid, .2, 1.2)); dap = np.clip(.95 * (1 - sm(z, .7, 1.35)) + .45 * gauss(B, (-.75, 0, 1.5), (.35, 9, .4)) + .22 * sm(low, 0, 1.2) + .3 * head * (1 - nose), 0, 1)
else:
    C[:] = (.0125, .0098, .0085); C = lerp(C, (.026, .0165, .011), .5 * sm(low, .1, 1.3)); C = lerp(C, (.030, .019, .012), .6 * gauss(B, (-.45, 0, 1.25), (.22, 9, .2))); C = lerp(C, (.034, .022, .016), .6 * nose * sm(mid + .8, 0, 1.6)); C = lerp(C, (.009, .008, .008), .8 * (1 - sm(z, .5, .85))); C = lerp(C, (.028, .019, .013), .5 * (1 - sm(de, .0, .04))); C = lerp(C, (.012, .010, .010), .7 * sm(B[:, 0], 1.55, 1.64) * head); dap = .25 * sm(low, .3, 1.3) * tor
# scars: grooves with pale pink skin beside dark
scar = np.zeros(len(V))
def cut(a, b, width, depth, bend=.012):
    global V, scar
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); s = np.clip((B - a) @ (b - a) / L ** 2, 0, 1); q = a + s[:, None] * (b - a); q[:, 2] += bend * np.sin(s * 9); q[:, 0] += bend * .6 * np.sin(s * 17 + 1); d = np.linalg.norm((B - q) * [1, .35, 1], axis=1); on = np.sign(B[:, 1]) == np.sign(a[1]); prof = (.35 + .65 * np.sin(np.pi * np.clip(s * .92 + .04, 0, 1))) * width; k = np.exp(-(d / prof) ** 2) * on; scar = np.maximum(scar, k); V += N * (k * -depth + .5 * depth * np.exp(-((d - prof * 1.8) / prof) ** 2) * on)[:, None]
if not WHITE:
    y = .13
    for a, b, wi in (((.90, -y, 1.97), (1.00, -y, 1.80), .010), ((1.03, -y, 1.92), (.87, -y, 1.83), .0085), ((.86, -y, 1.93), (.92, -y, 1.70), .005), ((1.0, y, 2.02), (.86, y, 1.80), .008), ((.93, y, 2.02), (.98, y, 1.84), .005), ((1.42, -.1, 2.05), (1.36, -.1, 1.93), .005), ((-.72, -.3, 1.62), (-.60, -.3, 1.44), .008), ((-.80, .3, 1.55), (-.66, .3, 1.42), .008), ((.56, -.2, .98), (.60, -.2, .82), .006), ((-.93, -.2, 1.02), (-.88, -.2, .90), .006)): cut(a, b, wi, .0022)
    C = lerp(C, (.26, .11, .085), .85 * sm(scar, .35, .8)); C = lerp(C, (.10, .045, .035), .5 * sm(scar, .08, .4) * (1 - sm(scar, .4, .8))); body.data.vertices.foreach_set('co', V.ravel())
C = np.clip(C * (1 + .05 * hi[:, None]), .004, 1)
wet = np.clip(nose * sm(B[:, 0], 1.53, 1.60) * .7 + 1. * (1 - sm(de, .0, .008)), 0, 1); mudh = 1 - sm(z + .10 * mid + .04 * hi, .10, .95 if WHITE else 1.0); mudh = np.clip(mudh + .22 * under * sm(z, .9, 1.0) * (1 - sm(z, 1.2, 1.35)), 0, 1)
attr(body, 'coat', np.c_[C, np.ones(len(C))], 'FLOAT_COLOR'); attr(body, 'zone', np.c_[dap, 1 - sm(z, 1.0, 1.25), mudh, wet], 'FLOAT_COLOR'); attr(body, 'rest', B, 'FLOAT_VECTOR'); attr(body, 'vein', np.clip(.8 * head * (1 - nose * .3) * sm(1.45 - B[:, 0], 0, .1) + .8 * gauss(B, (.62, 0, 1.25), (.25, 9, .30)) + .7 * gauss(B, (0, 0, 1.12), (.6, 9, .12)) + .5 * legs * sm(z, .35, .5) + .6 * gauss(B, (-.78, 0, 1.15), (.25, 9, .25)), 0, 1), 'FLOAT')
for o in (eyes, mouth): v, f, _ = arr(o); attr(o, 'rest', v / K, 'FLOAT_VECTOR')
exec(open(ROOT + '/src/build/horses_mat.py').read()) if 0 else None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import horses_mat as hm
hm.EYE = (ec, er)
hm.WHITE = WHITE
body.data.materials.clear(); body.data.materials.append(hm.coat('coat.' + NAME)); body.data.materials.append(hm.hoof('hoof.' + NAME)); body.data.polygons.foreach_set('material_index', (MI == 1).astype(int))
for o, m in ((eyes, hm.eye('eye.' + NAME)), (mouth, hm.gum('gum.' + NAME))): o.data.materials.clear(); o.data.materials.append(m); o.data.polygons.foreach_set('material_index', np.zeros(len(o.data.polygons), int))
for o in (body, eyes, mouth): bl.follow(o, rig); o.modifiers['rig'].use_deform_preserve_volume = o is body; o['mud'] = .4
# ---------- tack ----------
if '--body' not in sys.argv:
    import horses_tack; horses_tack.make(globals())
for o in list(col.all_objects):
    if o.type == 'MESH' and 'mud' not in o: o['mud'] = .4
print('FACES', NAME, sum(len(o.data.polygons) for o in col.all_objects if o.type == 'MESH'))
for d in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
    for x in list(d):
        if x.users == 0: d.remove(x)
bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
if os.environ.get('HORSE_OUT'): bpy.ops.wm.save_as_mainfile(filepath=os.environ['HORSE_OUT'] + f'/{NAME}.blend', compress=True)          # a try, beside the real one
else: bl.save('actors', NAME)
