"""Makes the people of the stands: assets/crowd_people_<n>.npz = bodies (with clothes) and heads (face, hair, beard, hat) in rest pose, three levels of detail, with bone weights and colour slots.
  blender -b --factory-startup --python src/build/crowd_people.py -- crowd_people_<n>.npz
THEN ALWAYS crowd_heads.py -- crowd_people_<n>.npz crowd_people_<n+1>.npz (the good faces), set BAKE in src/crowd.py to the second file, then crowd_cloth.py 1,2,3,4,8,15,16,25,28 (folds).
src/crowd.py combines, colours and moves them. x = forward, y = left, z = up."""
import bpy, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mathutils.kdtree import KDTree
from common import ROOT, unit
BONES = ['pelvis', 'spine', 'chest', 'neck', 'head', 'jaw', 'clav.L', 'uarm.L', 'farm.L', 'hand.L', 'fA.L', 'fB.L', 'thumb.L', 'clav.R', 'uarm.R', 'farm.R', 'hand.R', 'fA.R', 'fB.R', 'thumb.R', 'thigh.L', 'shin.L', 'foot.L', 'thigh.R', 'shin.R', 'foot.R', 'smile.L', 'smile.R', 'brow', 'lid']
B = {b: i for i, b in enumerate(BONES)}; NB = len(BONES)
SKIN, MAIN, SECOND, HOSE, LEATHER, HAIR, HAT, TEETH, MOUTH, WHITE, IRIS, PUPIL, THIRD = range(13)
MSKIN, MCLOTH, MHAIR, MEYE = range(4)
rng = np.random.default_rng(7)
def sm(x, a, b): k = np.clip((x - a) / (b - a), 0, 1); return k * k * (3 - 2 * k)
def g(x, c, s): return np.exp(-((x - c) / s) ** 2)
# ---------- base ----------
with bpy.data.libraries.load(ROOT + '/assets/base/human_base.blend') as (s, d): d.objects = ['GEO-body_male_realistic', 'GEO-body_female_realistic']
def co(o): c = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get('co', c); c = c.reshape(-1, 3); return np.stack([-c[:, 1], c[:, 0], c[:, 2]], -1)
MALE, FEMALE = co(d.objects[0]), co(d.objects[1]); mm = d.objects[0].data
F0 = np.array([(list(p.vertices) * 2)[:4] if len(p.vertices) == 4 else [*p.vertices, p.vertices[2]] for p in mm.polygons]); FS = np.empty(len(F0), int); mm.attributes['.sculpt_face_set'].data.foreach_get('value', FS); NV = len(MALE)
Efull = np.unique(np.sort(np.concatenate([F0[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0); Efull = Efull[Efull[:, 0] != Efull[:, 1]]; DEG = np.bincount(Efull.ravel(), minlength=NV)[:, None]
def smooth(a, n, k=1.):
    a = a.astype(float)
    for _ in range(n): q = np.stack([np.bincount(Efull[:, 0], a[Efull[:, 1], j], NV) + np.bincount(Efull[:, 1], a[Efull[:, 0], j], NV) for j in range(a.shape[1])], -1); a = a + k * (q / DEG - a)
    return a
def normals(v, f=F0):
    n = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3 if f.shape[1] > 3 else 2]] - v[f[:, 1]]); r = np.zeros_like(v)
    for i in range(f.shape[1]): np.add.at(r, f[:, i], n)
    return unit(r)
def vs(*sets): return np.unique(F0[np.isin(FS, sets)])
def loop(a, b): return np.intersect1d(vs(*a), vs(*b))
# finger groups; right side = nearest mirrored vertex on the left
FI = {'little': range(64, 68), 'ring': range(68, 72), 'mid': range(72, 76), 'index': range(76, 80), 'thumb': range(80, 84)}
lab = np.zeros(NV, int) - 1; V = MALE
def lay(i, b): lab[i] = B[b]
z = V[:, 2]; lay(np.arange(NV), 'chest'); lay(vs(18), 'pelvis'); lay(vs(19), 'spine'); lay(vs(1), 'chest'); i = vs(1); lay(i[z[i] < 1.16], 'spine'); lay(i[(z[i] > 1.315) & (V[i, 1] > .05)], 'clav.L'); lay(vs(15), 'shin.L'); lay(vs(24), 'thigh.L'); lay(vs(14), 'foot.L'); lay(vs(21), 'uarm.L'); lay(vs(12), 'farm.L'); lay(vs(9), 'hand.L')
low = (V[:, 1] > .1) & (z < .045); lay(np.nonzero(low)[0], 'foot.L')
for k, r in FI.items(): r = list(r); lay(vs(*r), 'thumb.L') if k == 'thumb' else (lay(vs(r[0]), 'fA.L'), lay(vs(*r[1:]), 'fB.L'))
h = (z > 1.405) & (np.abs(V[:, 1]) < .11); lay(np.nonzero(h)[0], 'head'); lay(np.nonzero(h & (z < 1.455) & (V[:, 0] < .085))[0], 'neck'); lay(np.nonzero(h & (z >= 1.455) & (z < 1.49) & (V[:, 0] < .02))[0], 'neck')
kd = KDTree(NV); [kd.insert(p, i) for i, p in enumerate(MALE)]; kd.balance(); R = np.nonzero(V[:, 1] < -.0005)[0]; mir = np.array([kd.find((p[0], -p[1], p[2]))[1] for p in V[R]]); ll = lab[mir]
MIR = {B[a + '.L']: B[a + '.R'] for a in ('clav', 'uarm', 'farm', 'hand', 'fA', 'fB', 'thumb', 'thigh', 'shin', 'foot')}; lab[R] = [MIR.get(q, q) for q in ll]
W0 = np.eye(NB)[lab]; Ws = smooth(W0, 7, .8); Wh = smooth(W0, 1, .7); hand = np.isin(lab, [B[x + s] for x in ('fA', 'fB', 'thumb') for s in ('.L', '.R')]); W0 = np.where(hand[:, None], Wh, Ws)
EZM, EZF = 1.5737, 1.5344
def joints(v, ez):
    m = lambda a, b: v[loop(a, b)].mean(0); J = np.zeros((NB, 3)); k = v[loop((17,), (1,))].mean(0)
    J[0] = [.012, 0, v[loop((19,), (18,)), 2].mean() - .03]; J[1] = [.008, 0, v[loop((1,), (19,)), 2].mean()]; J[2] = [0, 0, J[1, 2] + .14]; J[3] = k + [-.028, 0, -.02]; J[4] = [.02, 0, ez - .075]; J[5] = [.052, 0, ez - .035]
    J[6] = [.005, .03, J[3, 2] - .015]; J[7] = m((21,), (1,)); J[8] = m((12,), (21,)); J[9] = m((9,), (12,)); q = [v[loop((a,), (9,))].mean(0) for a in (64, 76)]; J[10] = (q[0] + q[1]) / 2; q = [v[loop((a,), (a + 1,))].mean(0) for a in (64, 76)]; J[11] = (q[0] + q[1]) / 2; J[12] = v[loop((80,), (9,))].mean(0)
    J[20] = m((24,), (18,)) + [-.008, -.004, .07]; J[21] = m((24,), (15,)) + [0, 0, .015]; J[22] = m((15,), (14,)) + [0, 0, .015]
    J[28:30] = [.105, 0, ez]; J[:6, 1] = 0; J[13:20] = J[6:13] * [1, -1, 1]; J[23:26] = J[20:23] * [1, -1, 1]; across = v[vs(76)].mean(0) - v[vs(64)].mean(0); return J, unit(across)
# ---------- mesh pieces ----------
class Piece:
    """vertices, faces (quads, -1 = triangle), slots a and b with mix, tint, weights (all bones), material"""
    def __init__(s, v, f, w, a, m, b=None, mix=None, tint=None, lod=True):
        n = len(v); s.v = np.asarray(v, float); f = np.asarray(f, int); s.f = f if f.shape[1] == 4 else np.c_[f, -np.ones(len(f), int)]; s.w = np.asarray(w, float); s.a = np.full(n, a) if np.isscalar(a) else np.asarray(a); s.b = s.a.copy() if b is None else np.full(n, b) if np.isscalar(b) else np.asarray(b); s.mix = np.zeros(n) if mix is None else np.asarray(mix, float) * np.ones(n); s.tint = np.ones((n, 3)) if tint is None else np.asarray(tint, float) * np.ones((n, 3)); s.m = np.full(len(s.f), m); s.lod = lod
def sub(mask_f, v, w, a, m, **k):
    """Part of the body's faces as its own piece"""
    f = F0[mask_f]; i, q = np.unique(f, return_inverse=True); c = {x: (y[i] if isinstance(y, np.ndarray) and y.ndim and len(y) == NV else y) for x, y in k.items()}; p = Piece(v[i], q.reshape(-1, 4), w[i], a if np.isscalar(a) else a[i], m, **c); p.src = i; return p
def even(p, it=8):
    """Smooths the open edge of a cut piece"""
    f = p.f; e = np.concatenate([f[:, [i, (i + 1) % 4]] for i in range(4)]); key = np.sort(e, 1); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True); b = e[(cnt[inv.ravel()] == 1) & (e[:, 0] != e[:, 1])]
    for _ in range(it): a = np.zeros_like(p.v); c = np.zeros(len(p.v)); np.add.at(a, b[:, 0], p.v[b[:, 1]]); np.add.at(a, b[:, 1], p.v[b[:, 0]]); np.add.at(c, b.ravel(), 1); i = c == 2; p.v[i] = p.v[i] * .4 + .6 * a[i] / 2
    return p
def hem(p, depth=.012, drop=0.):
    """Turns open edges of cloth inward so it has thickness"""
    f = p.f; e = np.concatenate([f[:, [i, (i + 1) % 4]] for i in range(4)]); key = np.sort(e, 1); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True); b = e[(cnt[inv.ravel()] == 1) & (e[:, 0] != e[:, 1])]; i, q = np.unique(b, return_inverse=True); q = q.reshape(-1, 2); n = normals(p.v, f)[i]; nv = len(p.v)
    p.v = np.concatenate([p.v, p.v[i] - n * depth]); p.w = np.concatenate([p.w, p.w[i]]); p.a = np.concatenate([p.a, p.a[i]]); p.b = np.concatenate([p.b, p.b[i]]); p.mix = np.concatenate([p.mix, p.mix[i]]); p.tint = np.concatenate([p.tint, p.tint[i] * .45]); p.f = np.concatenate([f, np.c_[b[:, 1], b[:, 0], q[:, 0] + nv, q[:, 1] + nv]]); p.m = np.concatenate([p.m, np.full(len(b), p.m[0])]); return p
def grid(P, closed=True):
    m, n = P.shape[:2]; j = np.arange(n if closed else n - 1); f = np.concatenate([np.stack([i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j], -1) for i in range(m - 1)]); return P.reshape(-1, 3), f
def near_w(p, V, W, k=4, allow=None):
    t = KDTree(len(V)); [t.insert(q, i) for i, q in enumerate(V)]; t.balance(); r = []
    for q in p: h = t.find_n(q, k); c = np.array([1 / (x[2] + .004) for x in h]); r.append((W[[x[1] for x in h]] * c[:, None]).sum(0) / c.sum())
    r = np.array(r)
    if allow is not None: a = np.zeros(NB); a[[B[x] for x in allow]] = 1; r = r * a + 1e-9 * a; r /= r.sum(1, keepdims=True)
    return r
def one(n, b): w = np.zeros((n, NB)); w[:, B[b]] = 1; return w
def decimate(p, ratio):
    if ratio >= 1 or len(p.v) < 40: return p
    m = bpy.data.meshes.new('d'); m.from_pydata(p.v.tolist(), [], [list(dict.fromkeys(int(x) for x in f if x >= 0)) for f in p.f]); o = bpy.data.objects.new('d', m); bpy.context.scene.collection.objects.link(o); q = o.modifiers.new('d', 'DECIMATE'); q.ratio = ratio; q.use_collapse_triangulate = True; dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg).to_mesh()
    v = np.empty(len(e.vertices) * 3); e.vertices.foreach_get('co', v); v = v.reshape(-1, 3); e.calc_loop_triangles(); f = np.empty(len(e.loop_triangles) * 3, int); e.loop_triangles.foreach_get('vertices', f); f = f.reshape(-1, 3); bpy.data.objects.remove(o); bpy.data.meshes.remove(m)
    t = KDTree(len(p.v)); [t.insert(x, i) for i, x in enumerate(p.v)]; t.balance(); i = np.array([t.find(x)[1] for x in v]); r = Piece(v, f, p.w[i], p.a[i], p.m[0], b=p.b[i], mix=p.mix[i], tint=p.tint[i]); return r
FAR = [0]          # 1: also hats, hair and skirts are simplified (people of a few pixels)
def pack(ps, ratio, J, extra):
    ps = [decimate(p, ratio) if p.lod else p for p in ps]; ps = [decimate(p, .42) for p in ps] if FAR[0] else ps; n = np.cumsum([0] + [len(p.v) for p in ps]); f = np.concatenate([np.where(p.f >= 0, p.f + n[i], -1) for i, p in enumerate(ps)]); m = np.concatenate([p.m for p in ps]); q = f[:, 3] >= 0
    tri = np.concatenate([f[:, :3], f[q][:, [0, 2, 3]]]); mt = np.concatenate([m, m[q]]); ok = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2]); tri, mt = tri[ok], mt[ok]; w = np.concatenate([p.w for p in ps]); k = np.argsort(-w, 1)[:, :3]; ww = np.take_along_axis(w, k, 1); ww /= ww.sum(1, keepdims=True)
    c = lambda x: np.concatenate([getattr(p, x) for p in ps]); return dict(v=c('v').astype('f4'), f=tri.astype('i4'), m=mt.astype('i1'), k=k.astype('i1'), w=ww.astype('f4'), a=c('a').astype('i1'), b=c('b').astype('i1'), mix=c('mix').astype('f4'), tint=c('tint').astype('f4'), J=J.astype('f4'), x=np.array(extra, 'f4'))
# ---------- body with clothes ----------
def body(sex, fat, kind, seed, lod):
    """sex 0 man .. 1 woman; fat -.5 thin .. 1.5 stout"""
    r = np.random.default_rng(seed); fmix = .72 * sex; v = MALE * (1 - fmix) + FEMALE * fmix; ez = EZM * (1 - fmix) + EZF * fmix; muscle = smooth(v, 5, .6); soft_ = lab != -1; v = np.where((hand | np.isin(lab, [B['hand.L'], B['hand.R']]))[:, None], v, muscle)
    J, across = joints(v, ez); zz = v[:, 2]; n = normals(v); tw = J[1, 2]; arms = np.isin(lab, [B[x + s] for x in ('uarm', 'farm') for s in ('.L', '.R')]); torso = np.isin(lab, [0, 1, 2, B['clav.L'], B['clav.R']]); legs = np.isin(lab, [B[x + s] for x in ('thigh', 'shin') for s in ('.L', '.R')])
    v = v + n * (fat * (.012 * arms + .014 * legs + .022 * torso * g(zz, tw + .02, .2)))[:, None]; v[:, 0] += torso * (np.maximum(fat, 0) * .075 * g(zz, tw + .03, .13) * sm(v[:, 0], -.02, .1)); v = smooth(v, 2, .5) if fat > .4 else v
    n = normals(v); P = []; na = {0: 36, 1: 20, 2: 10}[lod]; ph = r.random(12) * 6.283
    # skin: hands, and the chest in the neckline
    hv = hand | np.isin(lab, [B['hand.L'], B['hand.R']]); tint = np.ones((NV, 3)); kn = np.isin(lab, [B['fA.L'], B['fA.R'], B['fB.L'], B['fB.R']]); tint[kn] = [1.02, .9, .88]; tint *= (.94 + .06 * np.sin(v[:, 2:3] * 160))
    P.append(sub((hv[F0].sum(1) >= 1), v, W0, SKIN, MSKIN, tint=tint)); nz = J[3, 2]
    P.append(sub((torso[F0].all(1)) & (zz[F0].min(1) > nz - .16) & (np.abs(v[:, 1])[F0].max(1) < .12), v + n * (.001 - .030 * sm(nz + .012 - kind.get('neck', .03) * sm(v[:, 0], .0, .08) * g(v[:, 1], 0, .1) - zz, .004, .035))[:, None], W0, SKIN, MSKIN))
    # legs, shoes
    trouser = kind.get('trousers', 0); long = kind['hem'] < .3; lv = v + n * (.006 + .012 * trouser + trouser * .0045 * np.sin(zz * 62 + 2.6 * np.sin(v[:, 0] * 45 + ph[0]) + 2 * np.sin(v[:, 1] * 38 + ph[1])) * (.4 + g(zz, .15, .1) + .6 * g(zz, J[21, 2], .07)))[:, None]; top = .62 if long else 1.0
    P.append(sub((legs | torso)[F0].all(1) & (zz[F0].max(1) < (top if long else J[0, 2] + .02)), lv, W0, HOSE, MCLOTH))
    ft = np.isin(lab, [B['foot.L'], B['foot.R']]) | (legs & (zz < .17 + .12 * kind.get('boots', 0))); sv = smooth(v, 60, .8); sv = sv + normals(sv) * .016; toe_ = np.isin(lab, [B['foot.L'], B['foot.R']]); sv[:, 0] += toe_ * .030 * sm(v[:, 0], .02, .10); k_ = sm(zz, .10, .16); sv = sv * (1 - k_[:, None]) + (smooth(v, 6, .7) + n * .014) * k_[:, None]; sv[:, 2] = np.maximum(sv[:, 2], .002); P.append(hem(sub(ft[F0].all(1), sv, W0, LEATHER, MCLOTH, tint=.8 + .2 * g(zz, .03, .03)[:, None])))
    # tunic top: smooth offset of the body with sleeves
    sleeve = kind.get('sleeve', 1.); ease_ = kind.get('ease', .016); sv = np.where(torso[:, None], smooth(v, 16, .7), smooth(v, 6, .7)); sv = smooth(sv, 2, .5); sv[hv] = v[hv]; sn = normals(sv); el = np.where(v[:, 1] > 0, 1, 0)[:, None] * J[8] + np.where(v[:, 1] > 0, 0, 1)[:, None] * J[15]; wr = np.where(v[:, 1:2] > 0, J[9], J[16]); al = np.linalg.norm(v - wr, axis=1); along = al / .25
    fold = np.sin(al * 95 + 2.8 * np.sin(v[:, 0] * 52 + ph[1]) + 1.5 * np.sin(al * 31 + ph[3])) * .0085 * arms * (.35 + .5 * g(al, .02, .05) + g(np.linalg.norm(v - el, axis=1), 0, .08)) + torso * .0085 * np.sin(zz * 45 + 9 * np.sin(v[:, 1] * 9 + ph[2]) + v[:, 0] * 25) * sm(zz, tw - .05, tw + .1)
    bell = kind.get('bell', 0) * arms * sm(-al, -.16, -.0); o = ease_ + .005 * arms + fold + .003 * r.normal() + bell * .03 + torso * (.016 * g(zz, tw + .035, .035) + .013 * np.sin(np.arctan2(v[:, 1], v[:, 0]) * 11 + ph[4] + 3 * np.sin(zz * 14 + ph[5])) * g(zz, tw + .06, .11)); tv = sv + sn * o[:, None]; tv[:, 2] -= bell * .05; wst = 1 - (.15 - .06 * max(fat, 0)) * torso * g(zz, tw + .04, .13); tv[:, 1] *= wst; tv[:, 0] = .01 + (tv[:, 0] - .01) * (wst * .5 + .5)
    neckline = kind.get('neck', .03); up = (zz < nz + .012 - neckline * sm(v[:, 0], .0, .08) * g(v[:, 1], 0, .1) * 1.); body_ = arms | (torso & up & (zz > tw - .075)); cuff = al > (.0 if sleeve >= 1 else .25 * (1 - sleeve) + .02)
    slot = np.where(arms & (al < kind.get('under', 0) * .26 + (.4 if kind.get('vest') else 0)), SECOND, MAIN); bm = (body_ & (torso | cuff))[F0].all(1); fslot = slot
    trim = kind.get('trim', 0) * np.maximum(arms * sm(-al, -.050, -.030), torso * sm(zz - (nz + .012 - neckline * sm(v[:, 0], .0, .08) * g(v[:, 1], 0, .1)), -.030, -.016)); P.append(hem(even(sub(bm, tv, W0, fslot, MCLOTH, b=SECOND, mix=trim, tint=1 - .34 * sm(-fold, -.002, .006)[:, None]))))
    if kind.get('patch') and lod < 2:    # mended places: chest or belly, elbow
        fm = tv[F0].mean(1); y1, z1 = r.uniform(.05, .10) * r.choice([-1, 1]), tw + r.uniform(.04, .17); q1 = bm & (np.abs(fm[:, 1] - y1) < .040) & (np.abs(fm[:, 2] - z1) < .045) & (fm[:, 0] > .03); q2 = bm & (np.linalg.norm(fm - (J[8] if r.random() < .5 else J[15]) - [-.03, 0, 0], axis=1) < .066)
        for q_ in (q1, q2) if kind['patch'] > 1 else ((q1,) if r.random() < .5 else (q2,)):
            if q_.any(): p_ = sub(q_, tv + sn * .0045, W0, THIRD, MCLOTH, tint=1.15); p_.lod = False; P.append(hem(p_, .006))
    if kind.get('vest'):
        vv = tv + sn * .012; vn = np.abs(v[:, 1]) < .012 + .28 * np.maximum(0, zz - (tw + .1)); inn = torso & (zz < nz - .012) & (zz > tw - .075) & ~(vn & (v[:, 0] > .03)) & (np.abs(v[:, 1]) < J[7, 1] + .02); P.append(hem(even(sub(inn[F0].all(1), vv, W0, THIRD, MCLOTH), 14), .016))
    # skirt of the tunic / gown
    T = tv[torso | legs]; a0 = np.arctan2(T[:, 1], T[:, 0] - .02); rad = np.hypot(T[:, 1], T[:, 0] - .02); q = np.linspace(-np.pi, np.pi, na, endpoint=False)
    def polar(z0, band=.035):
        i = np.abs(T[:, 2] - z0) < band; d = np.abs((a0[i][None] - q[:, None] + np.pi) % (2 * np.pi) - np.pi); x = np.where(d < .3, rad[i][None], 0).max(1); x = np.where(x == 0, x.max(), x)
        for _ in range(3 if na > 12 else 1): x = (x * 2 + np.roll(x, 1) + np.roll(x, -1)) / 4
        return x
    zt = tw - .045; rt, rh = polar(zt, .02), np.maximum(polar(.86), polar(.78)); nr = {0: 11, 1: 7, 2: 4}[lod]; t = np.linspace(0, 1, nr); hemz = kind['hem']; zr = zt + (hemz - zt) * t; fl = kind.get('flare', .08); hip = sm(zr, zt, .84)[:, None]
    f1 = sum(np.sin(q * k + p) / c for k, p, c in ((7, ph[3], 1.4), (11, ph[4], 1.2), (17, ph[5], 2.))) / 1.6 if na > 12 else np.zeros(na); rr = (rt - .010) * (1 - hip) + np.maximum(rh * .97, rt) * hip + fl * (t ** 1.1)[:, None] + (.009 + .055 * t * fl / .12)[:, None] * f1[None] * np.minimum(1, t * 4)[:, None]
    pz = np.repeat(zr[:, None], na, 1) + (t[:, None] * .018 * np.sin(q * 3 + ph[6])[None]); PP = np.stack([.02 + rr * np.cos(q), rr * np.sin(q) * 1.02, pz], -1); vv, ff = grid(PP); ff = ff[:, ::-1]; zz2 = vv[:, 2]; w = np.zeros((len(vv), NB)); wp = sm(zz2, .70, .93); side = .5 + .5 * np.tanh(vv[:, 1] / .055); kz = J[21, 2]; sh = sm(-zz2, -(kz + .06), -(kz - .10)); w[:, 0] = wp; w[:, 20] = (1 - wp) * side * (1 - sh); w[:, 23] = (1 - wp) * (1 - side) * (1 - sh); w[:, 21] = (1 - wp) * side * sh; w[:, 24] = (1 - wp) * (1 - side) * sh
    shade = 1 - .38 * sm(-np.tile(f1, nr), .1, .9) * np.repeat(t, na); s2 = Piece(vv, ff, w, MAIN, MCLOTH, tint=shade[:, None], lod=False); P.append(hem(s2) if lod < 2 else s2)
    if kind.get('apron') and lod < 2:
        i = np.nonzero(np.abs(q) < .75)[0]; A = PP[:-1, i] + np.stack([np.cos(q[i]), np.sin(q[i]), 0 * i], -1) * .008; av, af = grid(A, False); j = (np.arange(nr - 1)[:, None] * na + i[None]).ravel(); P.append(Piece(av, af[:, ::-1], w[j], THIRD, MCLOTH, tint=shade[j][:, None], lod=False))
    if kind.get('belt', 1):
        c = polar(tw - .03, .02) + .008; k = np.linspace(0, 2 * np.pi, 6, endpoint=False); Q = np.stack([np.stack([.02 + (c + .007 * np.cos(x)) * np.cos(q), (c + .007 * np.cos(x)) * np.sin(q) * 1.02, np.full(na, tw - .035 + .02 * np.sin(x))], -1) for x in k] + []); Q = np.concatenate([Q, Q[:1]]); bv, bf = grid(Q); P.append(Piece(bv, bf, near_w(bv, v[torso], W0[torso]), LEATHER, MCLOTH, lod=False))
        if lod == 0:                         # hanging belt end and a pouch
            y0 = r.choice([-.06, .07]); s = np.linspace(0, 1, 5); c0 = np.interp(np.arctan2(y0, .15), q, c) + .014; st = np.stack([np.stack([.02 + c0 + .01 * np.sin(s * 3) + s * .03, y0 + d + s * .01, tw - .03 - .2 * s], -1) for d in (-.011, .011)], 1); a, b = grid(st, False); P.append(Piece(a, b, one(len(a), 'pelvis'), LEATHER, MCLOTH, lod=False))
            y1 = r.choice([-1, 1]) * .16; k = np.linspace(0, 2 * np.pi, 10, endpoint=False); h = np.array([.25, .85, 1, 1, .92, .7, .4]); hz = np.linspace(-.17, -.035, 7); x1 = np.sqrt(max(.0001, np.interp(np.arctan2(y1, .1), q, c) ** 2 - y1 * y1)); a, b = grid(np.stack([np.stack([.045 + x1 + .028 * hh * np.cos(k), y1 + .045 * hh * np.sin(k), np.full(10, tw + u)], -1) for hh, u in zip(h, hz)])); P.append(Piece(a, b, one(len(a), 'pelvis'), LEATHER, MCLOTH, lod=False, tint=.8))
    # hood worn down, or a shawl: rings from the neck over the shoulders
    if kind.get('cape'):
        L = kind['cape']; m = {0: 10, 1: 6, 2: 4}[lod]; t = np.linspace(0, 1, m); S = tv[(torso | arms) & (zz > nz - .17)]; ang = np.arctan2(S[:, 1], S[:, 0]); rS = np.hypot(S[:, 0], S[:, 1]); edge = np.array([rS[np.abs((ang - a + np.pi) % (2 * np.pi) - np.pi) < .22].max() for a in q])
        edge = np.minimum(edge, np.hypot(.13 * np.cos(q), (J[7, 1] + .036) * np.sin(q)) + .016 + .02 * max(fat, 0))
        for _ in range(2): edge = np.maximum(edge * .9, (edge * 2 + np.roll(edge, 1) + np.roll(edge, -1)) / 4)
        back = .5 - .5 * np.cos(q); f2 = np.sin(q * 8 + ph[7] + 2 * np.sin(q * 2 + ph[8])) * .6 + .4 * np.sin(q * 13 + ph[8]); ring = []; roll = []
        for u in t: a1 = min(1, u / .55) * np.pi / 2; dn_ = max(0, u - .55) / .45; r_ = .080 + (edge + .010 - .080) * np.sin(a1) + dn_ * (.020 - .008 * np.cos(q) ** 2) + .010 * u + (.004 + .015 * u + .012 * dn_) * f2 * u; hz = nz + .045 - .125 * (1 - np.cos(a1)) - dn_ * (L - .10) * (1 + kind.get('point', 0) * 1.3 * back) * (.42 + .58 * np.abs(np.cos(q)) ** 1.2 + .07 * f2); ring.append(np.stack([r_ * np.cos(q), r_ * np.sin(q), hz + 0 * q], -1))
        ring = np.array(ring)
        for x in np.linspace(0, 1, 4 if lod else 6): roll.append(np.stack([(.080 + .030 * np.sin(x * 3.1) * (1 + .25 * np.sin(q * 3 + ph[9])) - .012 * (1 - x)) * np.cos(q) * (1 + .3 * (.5 - .5 * np.cos(q))), (.082 + .030 * np.sin(x * 3.1)) * np.sin(q), nz + .055 + .032 * np.cos(x * 3.1) + .008 * np.sin(q * 4 + ph[9]) + .02 * (.5 - .5 * np.cos(q))], -1))
        A = np.concatenate([np.array(roll), ring[1:]]); cv, cf = grid(A); w = near_w(cv, tv[(torso | arms)], W0[torso | arms], 6, ['chest', 'spine', 'neck', 'clav.L', 'clav.R', 'uarm.L', 'uarm.R']); w = w.reshape(len(A), na, NB); w = (w * 2 + np.roll(w, 1, 1) + np.roll(w, -1, 1)) / 4; w = w.reshape(-1, NB)
        for a_, b_ in (('uarm.L', 'clav.L'), ('uarm.R', 'clav.R')): w[:, B[b_]] += w[:, B[a_]] * .55; w[:, B[a_]] *= .45
        p = Piece(cv, cf[:, ::-1], w, THIRD, MCLOTH, lod=False); P.append(hem(p) if lod < 2 else p)
    return pack(P, {0: 1, 1: .30, 2: .085}[lod], J, [*across, *normals(v)[vs(9)].mean(0), sex, fat])
# ---------- heads ----------
def head(sex, age, hair, beard, hat, seed, lod):
    r = np.random.default_rng(seed); u = lambda a: r.uniform(-a, a); fm = np.clip(.05 + .85 * sex + u(.12), 0, 1); v = MALE * (1 - fm) + FEMALE * fm; ez = EZM * (1 - fm) + EZF * fm; J, _ = joints(v, ez); src = v.copy()
    hw = np.nonzero(v[:, 2] > ez - .30)[0]; lip0 = ez - (v[8004, 2] + v[7986, 2]) / 2; e = v[:, 2] - ez; e = np.where(e < 0, e * .0713 / lip0, e); y = v[:, 1].copy(); ay = np.abs(y); x = v[:, 0].copy(); face = sm(x, .06, .12) * sm(e, -.17, -.12)
    # everybody's own face
    v[:, 1] *= 1 + (u(.06) * sm(e, -.16, -.05)); jaw_ = g(e, -.10, .035) * sm(x, .0, .06); v[:, 1] *= 1 + (u(.10) - .05 * sex) * jaw_; v[:, 0] += face * (u(.007) * g(e, -.125, .022) * g(y, 0, .03)); v[:, 2] += face * u(.009) * sm(-e, .085, .125)
    nose = g(y, 0, .014 + .004 * r.random()) * sm(x, .135, .155); v[:, 0] += nose * u(.009) * g(e, -.034, .018) + nose * u(.006) * g(e, -.012, .012); v[:, 1] += y * face * g(e, -.045, .014) * g(y, 0, .02) * u(.35); v[:, 2] += nose * u(.007) * g(e, -.035, .015)
    v[:, 0] += face * (.004 * (1 - sex) + u(.004)) * g(e, .024, .012) * g(ay, .03, .03); ck = g(ay, .052, .02) * g(e, -.045, .025) * face; v += normals(v) * (ck * (u(.006) - .006 * age))[:, None]; v += normals(v) * ((g(ay, .045, .025) * g(e, -.095, .03) * face) * u(.007))[:, None]
    fat = np.maximum(0, r.normal() * .5); v += normals(v) * (.007 * fat * g(e, -.10, .05) * sm(np.abs(v[:, 1]) + (x < .1) * .02, .0, .05))[:, None]; lipz = -.0735
    v[:, 0] += face * g(e, lipz, .012) * g(y, 0, .02) * u(.003); skew = u(.004); v[:, 1] += skew * g(e, -.035, .02) * nose
    v[:, 2] -= (.0024 + .0008 * age) * g(e, .0065, .0045) * g(ay, .033, .014) * face; v[:, 2] += .0008 * g(e, -.0065, .004) * g(ay, .033, .014) * face
    n = normals(v)
    # the jaw turns below the lip line
    lipl = .0713; zl = (v[8004, 2] + v[7986, 2]) / 2; xl = v[8002, 0]; o = np.maximum(0, ay - .022); d = -(e + lipl); inner = np.isin(np.arange(NV), vs(8)) * 1. - np.isin(np.arange(NV), vs(7)) * 1.; bl = .0006 + o * .9; jw = np.where(inner != 0, inner > 0, sm(d, -bl, bl)) * sm(x, .055, .095) * sm(e, -.150, -.105); jw = np.where(e > -.045, 0, jw); W = W0.copy(); W[:, B['head']] += W[:, B['jaw']]; W[:, B['jaw']] = 0; k = jw * W[:, B['head']]; W[:, B['jaw']] = k; W[:, B['head']] -= k
    for c_, sg in (('smile.L', 1), ('smile.R', -1)): kk = np.clip(.95 * np.exp(-((sg * y - .027) / .013) ** 2 - ((e + .072) / .016) ** 2) + .55 * np.exp(-((sg * y - .044) / .017) ** 2 - ((e + .042) / .018) ** 2), 0, .95) * face * (sg * y > .004) * (inner == 0); q_ = kk[:, None] * W; W = W - q_; W[:, B[c_]] = q_.sum(1)
    eyec = np.array([.1213 * (1 - fm) + .1197 * fm, 0, ez]); rel = np.stack([v[:, 0] - eyec[0], ay - .0329, e], -1); de = np.linalg.norm(rel, axis=1)
    kb = .95 * face * (inner == 0) * sm(e, .008, .016) * sm(-e, -.050, -.030) * sm(-ay, -.066, -.050); kl = .95 * face * (inner == 0) * (1 - sm(de, .0165, .0225)) * (de > .010); kb = kb * (1 - kl)
    for c_, kk in (('brow', kb), ('lid', kl)): q_ = kk[:, None] * W; W = W - q_; W[:, B[c_]] += q_.sum(1)
    # skin tints
    tint = np.ones((NV, 3)); red = lambda m, c: tint.__imul__(1 - m[:, None] * (1 - np.array(c))); red(.6 * g(ay, .046, .022) * g(e, -.04, .024) * face, (1.04, .80, .76)); red(.7 * g(y, 0, .016) * g(e, -.036, .018) * sm(x, .14, .155), (1.02, .80, .76)); lip = sm(1.25 - (y / .0265) ** 2 - ((e + lipz) / .0135) ** 2, 0, .45) * sm(x, .12, .14); red(lip, (.74, .36, .33) if sex > .5 else (.74, .44, .40)); red(.5 * (ay > .078) * 1. * g(e, -.02, .05), (1, .75, .7)); red(.95 * g(ay, .033, .022) * g(e, .003, .0135) * face, (.46, .32, .27)); red(.55 * g(ay, .020, .007) * g(e, .004, .012) * face, (.55, .42, .38))
    lid_ = face * (1 - sm(de, .0148, .0172)) * (inner == 0); red(.92 * lid_ * sm(e, -.001, .002), (.20, .13, .11)); red(.60 * lid_ * sm(-e, -.0005, .002), (.50, .30, .27)); red(.55 * g(y, 0, .017) * g(e, -.050, .006) * sm(x, .12, .14), (.35, .22, .20)); red(.40 * g(e, -.0905, .006) * g(y, 0, .02) * face, (.62, .52, .5)); red((.25 + .3 * age) * face * g(e, -.012 - .10 * np.abs(ay - .03), .0035) * g(ay, .03, .014), (.6, .48, .46))
    if lod == 2: red(.85 * g(ay, .033, .013) * g(e, .001, .0065) * face, (.18, .12, .11)); red(age * .35 * g(ay, .033, .02) * g(e, -.02, .008) * face, (.7, .6, .6)); red(.35 * sm(-e, .11, .16), (.86, .78, .74)); red(.12 * (1 + np.sin(v[:, 1] * 210 + 5 * np.sin(e * 170))) * face, (.92, .8, .78))
    red((.18 + age * .55) * face * g(np.abs(ay - .022 - .35 * np.maximum(0, -(e + .035))), 0, .0045) * g(e, -.06, .022), (.6, .5, .5)); red((.10 + age * .5) * (.5 + .5 * np.sin(e * 780 + 1.5 * np.sin(y * 90))) ** 2 * g(e, .046, .013) * face, (.55, .45, .43))
    under_ = hat in ('hood', 'veil', 'coif')
    hl = np.interp(x, [-.06, -.02, .02, .05, .075, .10, .13], [-.085, -.08, -.055, -.0, .035, .055, .068]) + (.012 * age * (1 - sex) if hair != 'bald' else 0); scalp = sm(e - hl, -.004, .006) * (~((ay > .080) & (e < .03)) | (x < .0)); bald = hair == 'bald'
    if bald: scalp = scalp * sm(-e, -.05, -.02) * sm(-x, -.075, -.04)
    bm = face * sm(-e, .048, .062) * (1 - lip) * sm(ay + (e < -.085) * .05 + (e > -.062) * .03, .02, .032) + sm(-e, .02, .06) * g(x, .075, .03) * sm(ay, .05, .062); bm = np.clip(bm, 0, 1) * sm(e, -.15, -.125); red(.62 * scalp * under_, (.30, .24, .20)); mix = np.maximum(scalp * (.35 if under_ else .85), bm * {'none': .0, 'stubble': .17, 'short': .55, 'full': .85, 'long': .85}[beard] * (1 - sex))
    brow_ = g(e, .0215 + .004 * np.sin(np.clip((ay - .011) / .043, 0, 1) * 2.4), .0055) * sm(ay, .008, .014) * sm(-ay, -.058, -.048) * face; mix = np.maximum(mix, brow_ * (.9 if sex < .5 else .7)); low_ = sm(-v[:, 2], -(J[3, 2] + .035), -(J[3, 2] + .010)); v = v - normals(v) * (.007 * low_)[:, None]
    ff = F0[(v[:, 2][F0].min(1) > J[3, 2] - .02) & (np.abs(y)[F0].max(1) < .115)]; mk = (v[:, 2][F0].min(1) > J[3, 2] - .02) & (np.abs(y)[F0].max(1) < .115); a = np.where((inner != 0), MOUTH, SKIN); P = []
    eyes_in = np.isin(np.arange(NV), vs(7, 8)); mk = mk & ((e[F0].max(1) < .085) | (hat not in ('cap', 'brim'))); P.append(sub(mk, v, W, a, MSKIN, b=np.full(NV, HAIR), mix=np.where(inner != 0, 0, mix), tint=tint))
    if lod < 2:
        for s in (-1, 1):                 # eyes: rings from the pupil outward
            nn = 14 if lod == 0 else 8; q = np.linspace(0, 2 * np.pi, nn, endpoint=False); rg = np.radians([0.5, 12, 13, 28, 32, 50, 85]); sl = [PUPIL, PUPIL, IRIS, IRIS, WHITE, WHITE, WHITE]; c = np.array([.1213 * (1 - fm) + .1197 * fm, s * .0329 * (1 + (v[:, 1].max() * 0)), ez]); E = np.stack([np.stack([np.full(nn, np.cos(a_)), np.sin(a_) * np.cos(q), np.sin(a_) * np.sin(q)], -1) for a_ in rg]) * .0141 + c; ev, ef = grid(E); P.append(Piece(ev, ef, one(len(ev), 'head'), np.repeat(sl, nn), MEYE, lod=False, tint=(.22 + .78 * sm(-(ev[:, 2] - ez), -.0058, -.0018))[:, None] * (1 - .35 * sm(np.abs(ev[:, 1] - c[1]), .007, .012))[:, None]))
        q = np.linspace(-1.15, 1.15, 13 if lod == 0 else 7);                                             # teeth
        for z0, z1, b in ((zl + .004, zl - .0045, 'head'), (zl - .013, zl - .006, 'jaw')): E = np.stack([np.stack([xl - .049 + k_ + .037 * np.cos(q), .0245 * np.sin(q), np.full(len(q), z_)], -1) for z_, k_ in ((z0, 0), (z1, .001))]); ev, ef = grid(E, False); P.append(Piece(ev, ef, one(len(ev), b), TEETH, MSKIN, lod=False, tint=(.85 + .15 * np.cos(np.tile(np.arange(len(q)), 2) * 3.1))[:, None]))
        front = np.nonzero((x > .09) & (e > -.02) & (e < .06))[0]; arch = .004 + .004 * r.random(); th = (.0068 if sex < .5 else .0042) * (1 + .5 * (age > .6))
        for s in (-1, 1):
            t = np.linspace(0, 1, 8 if lod == 0 else 5); by = s * (.011 + .043 * t); bz = ez + .0185 + arch * np.sin(t * 2.4) + u(.0) - .003 * t; hh = th * np.sin(np.pi * np.clip(t * .85 + .12, 0, 1)) ** .6; pts = []
            for dz in (-1, 1):
                for yy, zz_ in zip(by, bz + dz * hh): dd = (v[front, 1] - yy) ** 2 + (v[front, 2] - zz_) ** 2; i = np.argsort(dd)[:5]; c = 1 / (dd[i] + 1e-6); pts.append([(v[front[i], 0] * c).sum() / c.sum() + .0020, yy, zz_])
            ev, ef = grid(np.array(pts).reshape(2, len(t), 3), False); P.append(Piece(ev, ef if s > 0 else ef[:, ::-1], one(len(ev), 'head') * .05 + one(len(ev), 'brow') * .95, HAIR, MHAIR, lod=False, b=SKIN, mix=.0, tint=.42))
    # ---- hair ----
    ctr = np.array([.035, 0, ez + .005]); covered = {'none': 0, 'cap': .055, 'coif': 9, 'hood': 9, 'veil': 9, 'brim': .05}[hat]
    def outside(p, extra=0.):
        """keeps hair outside the skull, neck and shoulders"""
        for c, ra in ((ctr, np.array([.108, .083, .113])),): q = (p - c) / (ra + extra); l = np.linalg.norm(q, axis=1); i = l < 1; p[i] = c + (p[i] - c) / np.maximum(l[i], .05)[:, None]
        nk = p[:, 2] < ez - .06; dd = p[:, :2] - [.012, 0]; l = np.linalg.norm(dd, axis=1); lim = np.where(p[:, 2] < J[3, 2] + .05, .115 + .7 * np.maximum(0, J[3, 2] + .03 - p[:, 2]), .072) + np.ravel(extra); lim = np.minimum(lim, .17); i = nk & (l < lim); p[i, :2] = [.012, 0] + dd[i] / np.maximum(l[i], 1e-3)[:, None] * lim[i][:, None]; return p
    def clumps(roots, nor, length, seg, width, curl, down, slot=HAIR, part=0., out=.5, thick=.35, front=0.):
        N = len(roots); p = roots.copy(); crown = np.array([-.035, .012, ez + .115]); flow = roots - crown; flow = flow - (flow * nor).sum(1, keepdims=True) * nor
        if front: flow = np.array([.25, 0, -1.]) - (nor @ np.array([.25, 0, -1.]))[:, None] * nor
        else: fr_ = sm(roots[:, 0], .0, .09)[:, None] * (length.mean() > .06); sd = np.where(np.abs(roots[:, 1:2]) < .012, np.sign(r.random((N, 1)) - .4), np.sign(roots[:, 1:2])); fs_ = np.concatenate([np.full((N, 1), -.45), sd, np.full((N, 1), -.15)], 1); fs_ = fs_ - (fs_ * nor).sum(1, keepdims=True) * nor; flow = unit(flow) * (1 - fr_) + unit(fs_) * fr_
        d_ = unit(unit(flow) + nor * out * (.5 + r.random((N, 1)))); d_[:, 1] += np.sign(roots[:, 1]) * part * (roots[:, 0] > .02); pts = [p.copy()]; st = (length / seg)[:, None]; ph = r.random((N, 3)) * 6.283
        for k in range(seg): d_ = unit(d_ + down * np.array([front * .5, 0, -1.]) * (.5 + k / seg) + curl * np.stack([np.sin(ph[:, 0] + k * 2.1), np.sin(ph[:, 1] + k * 1.7), .6 * np.sin(ph[:, 2] + k * 2.6)], -1)); p = p + d_ * st; p = outside(p, .002 + .014 * ph[:, :1] / 6.283) if front == 0 else p; fz = (p[:, 0] > .068) & (np.abs(p[:, 1]) < .086) & (p[:, 2] < ez + .052) & (front == 0) & (length > .06); p[fz, 1] = np.where(p[fz, 1] >= 0, 1, -1) * (.080 + .010 * r.random(fz.sum())); p[fz, 0] -= .010; pts.append(p.copy())
        X = np.array(pts)
        if N > 40 and length.mean() > .03:            # locks: neighbours run together toward their tips
            sd_ = r.choice(N, max(6, N // 9), replace=False); j_ = sd_[((roots[:, None] - roots[sd_][None]) ** 2).sum(-1).argmin(1)]; k_ = (np.linspace(0, 1, seg + 1) ** 1.3 * .42)[:, None, None]; X = X * (1 - k_) + (X[:, j_] + (X[:1] - X[:1, j_]) * .30) * k_
        tan = unit(np.gradient(X, axis=0)); rad_ = X - ctr; rad_[..., 2] *= .3; no = unit(rad_ - (rad_ * tan).sum(-1, keepdims=True) * tan); si = np.cross(tan, no); t = np.linspace(0, 1, seg + 1)[:, None, None]; w_ = width[None, :, None] * np.maximum(.06, np.sin(np.pi * np.clip(.30 + .70 * t, 0, 1)) ** .9); C = [X + si * w_, X + no * w_ * thick, X - si * w_]; C = np.stack(C, 2)      # seg+1, N, 3, 3
        vv = C.transpose(1, 0, 2, 3).reshape(-1, 3); fb = grid(np.zeros((seg + 1, 3, 3)), False)[1]; f_ = (fb[None] + (np.arange(N) * (seg + 1) * 3)[:, None, None]).reshape(-1, 4); wh = sm(vv[:, 2], J[3, 2] + .0, J[3, 2] + .10); w2 = np.zeros((len(vv), NB)); w2[:, B['head' if front == 0 else 'jaw']] = wh; w2[:, B['chest']] = 1 - wh
        if front: w2[:] = 0; w2[:, B['jaw']] = 1
        tn = np.repeat(.82 + .36 * r.random(N), (seg + 1) * 3) * np.tile(np.repeat(np.linspace(.8, 1.12, seg + 1), 3), N); P.append(Piece(vv, f_, w2, slot, MHAIR, tint=tn[:, None], lod=False))
    head_v = np.nonzero((e > -.16) & (np.abs(y) < .12))[0]; pool = head_v[(scalp[head_v] > .5) & ~((ay[head_v] > .079))]
    nc = {0: 1., 1: .24, 2: .06}[lod]; wd = {0: 1., 1: 2.1, 2: 4.2}[lod]; sg = {0: 6, 1: 4, 2: 3}[lod]
    if hair != 'none':
        vol = {'bald': .004, 'short': .007, 'mop': .022, 'curly': .024, 'jaw': .012, 'long': .010, 'tied': .008}[hair] * (.5 if covered > .1 else 1); sh = smooth(v, 3, .6); m_ = (scalp > .45) & ((e < .062) | (covered == 0) | (covered > 1)); sv = sh + normals(sh) * (vol * (.6 + .4 * np.sin(v[:, 0] * 130 + 3 * np.sin(v[:, 1] * 90)) ** 2) * sm(e - hl, -.002, .02) + .0015)[:, None]; stripe = .82 + .18 * np.sin(np.arctan2(v[:, 1], v[:, 2] - ez + .02) * 55 + 3 * np.sin(x * 40))
        if m_[F0].all(1).any(): P.append(sub(m_[F0].all(1), sv, W, HAIR, MHAIR, tint=stripe[:, None]))
        if covered > 1: pool = pool[(x[pool] < .02) & (e[pool] < .0)] if hat != 'veil' else pool[:0]
        elif covered: pool = pool[e[pool] < covered]
        cnt, ln, wi, cu, dn, pa, out_ = {'bald': (170, .04, .0026, .2, .6, 0, .12), 'short': (760, .040, .0024, .14, .35, .1, .20), 'mop': (980, .078, .0023, .16, .55, .1, .26), 'curly': (1000, .046, .0026, .8, .15, 0, .65), 'jaw': (900, .165, .0025, .07, 1.2, .25, .10), 'long': (900, .32, .0026, .07, 1.2, .25, .08), 'tied': (300, .06, .005, .08, .1, .1, .05)}[hair]
        if hair in ('jaw', 'long') and covered < 1:      # the mass of the hair under the locks: a curtain round the back of the head, down to the tips
            low = ez - (.10 if hair == 'jaw' else .235); kz = np.linspace(0, 1, {0: 10, 1: 6, 2: 4}[lod]); th_ = np.linspace(-1.78, 1.78, {0: 25, 1: 13, 2: 7}[lod]); cz = (ez + .045) + (low - ez - .045) * kz; ring = []
            for zz_ in cz: h_ = np.clip((zz_ - ctr[2]) / .113, -1, 1); k_ = np.sqrt(max(.42, 1 - h_ * h_)) if zz_ > ez - .06 else .80; ring.append(np.stack([.030 - .110 * k_ * np.cos(th_), .084 * k_ * np.sin(th_) * (1 + .03 * np.sin(th_ * 17)), zz_ + (0 if zz_ > low + .001 else .012) * np.sin(th_ * 9)], -1))
            cv_, cf_ = grid(np.array(ring), False); cv_ = outside(cv_.copy(), .003); wh_ = sm(cv_[:, 2], J[3, 2] + .0, J[3, 2] + .10)[:, None]; P.append(Piece(cv_, cf_, one(len(cv_), 'head') * wh_ + one(len(cv_), 'chest') * (1 - wh_), HAIR, MHAIR, lod=False, tint=(.62 + .16 * np.sin(np.tile(th_, len(cz)) * 23))[:, None]))
        if len(pool):
            cnt = max(6, int(cnt * nc * (len(pool) / 330 if covered else 1) ** .5)); i = r.choice(pool, cnt, replace=len(pool) < cnt); clumps(sv[i], n[i], ln * r.uniform(.7, 1.2, cnt), sg if ln > .06 else max(2, sg - 2), wi * wd * r.uniform(.7, 1.3, cnt), cu, dn, part=pa, out=out_)
        if hair == 'tied' and not covered: q = np.linspace(0, 2 * np.pi, 10, endpoint=False); hh = np.linspace(0, np.pi, 7); E = np.stack([np.stack([-.105 - .035 * np.cos(a_) + 0 * q, .042 * np.sin(a_) * np.cos(q), ez + .015 + .042 * np.sin(a_) * np.sin(q)], -1) for a_ in hh]); a_, b_ = grid(E); P.append(Piece(a_, b_, one(len(a_), 'head'), HAIR, MHAIR, lod=False))
    if beard in ('short', 'full', 'long') and sex < .5:
        L, c_, w_ = {'short': (.012, 520, .0018), 'full': (.036, 900, .0020), 'long': (.105, 900, .0023)}[beard]; pl = head_v[(bm[head_v] > .55)]; c = max(8, int(c_ * nc)); i = r.choice(pl, c); sh = v + n * (.004 if beard == 'short' else .009) * bm[:, None]; P.append(sub((bm > .5)[F0].all(1), sh, W, HAIR, MHAIR, tint=(.8 + .2 * np.sin(y * 420 + e * 60))[:, None])); ln = L * (.35 + .65 * sm(-e[i], .07, .115)) * r.uniform(.7, 1.2, c); clumps(sh[i], n[i], ln, max(2, sg - 2), w_ * wd * r.uniform(.7, 1.3, c), .28, .5, out=.40, front=1.)
        if lod < 2: q = np.linspace(-1, 1, 9); mz = [ez - .0475 - .010 * np.abs(q) ** 1.5 * 1.2, ez - .0605 - .014 * np.abs(q) ** 1.5]; pts = []; fr = np.nonzero((x > .09) & (e > -.1) & (e < -.03))[0]; [pts.append([(v[fr[i_], 0] * c2).sum() / c2.sum() + .0045, yy, zz_]) for row in mz for yy, zz_ in zip(q * .033, row) for dd in [(v[fr, 1] - yy) ** 2 + (v[fr, 2] - zz_) ** 2] for i_ in [np.argsort(dd)[:4]] for c2 in [1 / (dd[i_] + 1e-6)]]; a_, b_ = grid(np.array(pts).reshape(2, 9, 3), False); P.append(Piece(a_, b_, one(len(a_), 'head'), HAIR, MHAIR, lod=False, tint=(.85 + .15 * np.sin(np.arange(18) * 2.))[:, None]))
    # ---- hats ----
    na = {0: 28, 1: 16, 2: 9}[lod]; q = np.linspace(0, 2 * np.pi, na, endpoint=False); ph = r.random(8) * 6.283; hd = one(1, 'head')
    if hat in ('cap', 'brim'):
        tall = r.uniform(.05, .10) if hat == 'cap' else r.uniform(.07, .115); z0 = ez + .046 + u(.006); cx = .028; rx, ry = .119 + .004 * (hair in ('mop', 'curly')), .096 + .006 * (hair in ('mop', 'curly')); prof = [(1.0, 0), (1.02, .25), (.98, .55), (.8, .82), (.45, .98), (.02, 1.02)]; prof = prof if lod < 2 else prof[::2] + [prof[-1]]; ring = []
        if hat == 'brim': wb = r.uniform(.05, .085); ring += [np.stack([cx + (rx + wb * k_) * np.cos(q), (ry + wb * k_) * np.sin(q), z0 - .004 + .016 * k_ * np.sin(q * 2 + ph[0]) - .016 * k_ * np.cos(q) + .006 * k_ - s_], -1) for k_, s_ in ((0., .006), (.98, .006), (1., 0), (.5, 0), (.1, 0))]
        else: ring += [np.stack([cx + (rx + k_) * np.cos(q), (ry + k_) * np.sin(q), z0 + s_ + .004 * np.sin(q * 3 + ph[1])], -1) for k_, s_ in ((-.004, -.012), (.007, -.012), (.010, .004), (.006, .018))]
        slouch = u(.03); ring += [np.stack([cx - .012 * h_ + rx * k_ * np.cos(q) * (1 + .03 * np.sin(q * 5 + ph[2])), slouch * h_ + ry * k_ * np.sin(q) * (1 + .03 * np.sin(q * 4 + ph[3])), z0 + .012 + tall * h_ + .010 * np.sin(q * 2 + ph[4]) * h_], -1) for k_, h_ in prof]; X = np.array(ring); tilt = u(.12); d_ = X - [cx, 0, z0]; X = np.stack([X[..., 0] + .10 * d_[..., 2], X[..., 1], X[..., 2] + tilt * d_[..., 1] + .13 * (-d_[..., 0]) * -1 * .6], -1); a_, b_ = grid(X); P.append(Piece(a_, b_, np.repeat(hd, len(a_), 0), HAT, MCLOTH, lod=False, tint=(.94 + .06 * np.sin(a_[:, 0] * 70 + a_[:, 1] * 50))[:, None]))
    if hat == 'coif':
        cm = (e > np.interp(x, [-.06, .04, .06, .10, .13], [-.10, -.095, -.075, .05, .058])) & (v[:, 2] > ez - .10); sh = smooth(v, 10, .7); nh = normals(sh); wv = sh + nh * (np.maximum(.013, ((v - sh) * nh).sum(1) + .017) + .002 * np.sin(x * 90 + y * 60))[:, None]; P.append(hem(sub(cm[F0].all(1), wv, W, HAT, MCLOTH), .008))
    if hat in ('hood', 'veil'):
        m = {0: 9, 1: 6, 2: 4}[lod]; k = np.linspace(0, 1, m); ring = []; full = hat == 'veil'
        for t_ in k:                       # rings from the opening round the face to the back of the head
            xx = .098 - .225 * t_ + (.0 if full else .012); sh_ = np.sqrt(max(.0, 1 - (max(0, t_ - .35) / .66) ** 2)); top_ = .127 * (.93 + .07 * np.sin(t_ * 3)) * max(sh_, .12); wdt = .094 * max(sh_, .1) + .01 * np.sin(t_ * 9 + ph[5]); s_, c_ = np.sin(q), np.cos(q); up_ = c_ > 0; bot = (.165 if t_ < .75 else .15) + (.045 * t_ if full else .0); zz_ = np.where(up_, c_ * top_, c_ * bot); wy = np.where(up_, wdt, wdt * (1 - .32 * np.sin(np.clip(-c_, 0, 1) * 2.4)) + (.05 * t_ if full else .015) * np.maximum(0, -c_) ** 2); ring.append(np.stack([xx - .035 * np.maximum(0, -c_) * (1 - t_) * 1.3 - (.02 if not full else .03) * np.maximum(0, -c_) * t_, s_ * wy * (1 + .03 * np.sin(q * 7 + t_ * 5 + ph[6])), ez + .003 + zz_], -1))
        X = np.array(ring); 
        if not full: X[-1, :, 0] -= .03; X[-1, :, 2] = X[-1, :, 2] * .4 + (ez - .0) * .6
        a_, b_ = grid(X); wh = sm(a_[:, 2], J[3, 2] - .02, J[3, 2] + .085); w = np.zeros((len(a_), NB)); w[:, 4] = wh; w[:, 2] = (1 - wh) * .6; w[:, 3] = (1 - wh) * .4; a_, bb = a_, b_; cap = np.array([[*X[-1].mean(0)]]); a_ = np.concatenate([a_, cap]); w = np.concatenate([w, one(1, 'head')]); nl = (m - 1) * na; tri = np.stack([nl + np.arange(na), nl + (np.arange(na) + 1) % na, np.full(na, len(a_) - 1), np.full(na, -1)], -1); p = Piece(a_, np.concatenate([bb, tri])[:, :], w, HAT, MCLOTH, lod=False, tint=(.93 + .07 * np.sin(np.arange(len(a_)) * 2.1))[:, None])
        c_n = normals(p.v, p.f[:nl]); flip = ((p.v[:nl] - ctr) * c_n[:nl]).sum() < 0
        if flip: p.f[:nl] = p.f[:nl, ::-1]; p.f[nl:, :3] = p.f[nl:, 2::-1]
        P.append(p)
    return pack(P, {0: 1, 1: .25, 2: .05}[lod], J, [sex, age, {'none': 0, 'cap': 1, 'brim': 2, 'coif': 3, 'hood': 4, 'veil': 5}[hat], 0])
MEN = [dict(hem=.52, trousers=0, belt=1, patch=1), dict(hem=.66, trousers=1, belt=1, vest=1), dict(hem=.50, belt=1, cape=.30), dict(hem=.60, trousers=1, belt=1, boots=1, neck=.06, patch=2), dict(hem=.22, belt=1, flare=.10, bell=1, trim=1), dict(hem=.56, belt=1, vest=1, cape=.26), dict(hem=.68, trousers=1, belt=1, boots=1, cape=.34), dict(hem=.48, belt=1, flare=.12, under=1., patch=1, trim=1), dict(hem=.62, trousers=1, belt=0, vest=1, boots=1), dict(hem=.54, belt=1, under=1., neck=.08, patch=2), dict(hem=.20, belt=0, cape=.36, flare=.11)]
WOMEN = [dict(hem=.06, belt=1, flare=.16, neck=.08, trim=1), dict(hem=.08, belt=0, flare=.17, apron=1, under=1., neck=.07), dict(hem=.06, belt=0, flare=.15, cape=.34, point=.5), dict(hem=.07, belt=1, flare=.17, vest=1, neck=.09, patch=1), dict(hem=.07, belt=1, flare=.16, bell=1, neck=.06, trim=1), dict(hem=.10, belt=0, flare=.15, vest=1, apron=1), dict(hem=.07, belt=1, flare=.17, cape=.28), dict(hem=.06, belt=0, flare=.18, under=1., neck=.10)]
HEADS = [(0, .3, 'mop', 'short', 'none'), (0, .5, 'short', 'full', 'none'), (0, .2, 'curly', 'none', 'none'), (0, .8, 'mop', 'long', 'brim'), (0, .6, 'short', 'full', 'brim'), (0, .4, 'mop', 'stubble', 'cap'), (0, .7, 'bald', 'full', 'none'), (0, .3, 'short', 'short', 'cap'), (0, .5, 'short', 'full', 'hood'), (0, .2, 'mop', 'none', 'hood'), (0, .9, 'short', 'long', 'coif'), (0, .6, 'short', 'stubble', 'coif'), (0, .4, 'curly', 'full', 'none'), (0, .3, 'short', 'stubble', 'cap'), (0, .5, 'mop', 'none', 'brim'), (0, .8, 'short', 'stubble', 'cap'), (0, .4, 'jaw', 'short', 'none'), (0, .1, 'mop', 'none', 'none'), (0, .6, 'mop', 'full', 'cap'), (0, .5, 'curly', 'short', 'brim'),
         (1, .1, 'long', 'none', 'none'), (1, .4, 'short', 'none', 'veil'), (1, .3, 'tied', 'none', 'coif'), (1, .2, 'long', 'none', 'none'), (1, .8, 'short', 'none', 'veil'), (1, .5, 'tied', 'none', 'none'), (1, .3, 'jaw', 'none', 'none'), (1, .6, 'short', 'none', 'coif'), (1, .2, 'curly', 'none', 'none'), (1, .7, 'short', 'none', 'hood'), (1, .1, 'jaw', 'none', 'cap'), (1, .4, 'short', 'none', 'brim')]
if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True) if 0 else None; t0 = time.time(); D = {}; only = os.environ.get('CROWD_ONLY')
    fats = [0, .5, -.2, 1.1, .2, .1, .7, -.3, .3, 1.4, .6]; wf = [-.1, .6, .2, 0, .9, .4, -.2, .1]; k = 0
    for i, kd_ in enumerate(MEN + WOMEN):
        w = i >= len(MEN); f = wf[i - len(MEN)] if w else fats[i]
        for lod in range(4): FAR[0] = lod == 3; D.update({f'b{i}.{lod}.{a}': x for a, x in body(float(w), f, kd_, 100 + i, min(lod, 2)).items()})
    for i, h_ in enumerate(HEADS):
        for lod in range(4): FAR[0] = lod == 3; D.update({f'h{i}.{lod}.{a}': x for a, x in head(*h_, 300 + i, min(lod, 2)).items()})
    D['n'] = np.array([len(MEN), len(WOMEN), len(HEADS)]); D['hsex'] = np.array([h_[0] for h_ in HEADS]); D['hage'] = np.array([h_[1] for h_ in HEADS])
    for p in 'bh': print(p, [[len(D[f'{p}{i}.{l}.v']) for i in range(sum(x[0] == p and x.endswith('.0.v') for x in D))] for l in range(4)])
    f = ROOT + '/assets/' + sys.argv[sys.argv.index('--') + 1]; np.savez(f[:-4] + '.new.npz', **D)
    for q in range(100):                 # somebody may just be reading it
        try: os.replace(f[:-4] + '.new.npz', f); break
        except PermissionError: time.sleep(.3)
    print('SAVED', f, round(os.path.getsize(f) / 1e6, 1), 'MB', round(time.time() - t0, 1), 's')
