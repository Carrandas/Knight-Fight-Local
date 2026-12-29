"""Tools for the White knight's armour: surfaces as functions f(u, v) -> points, made into plates with thickness, rolled edges, gold beads and rivets. Everything is gathered per object and written once; every vertex keeps its rest place, dirt and mud weight as attributes."""
import bpy, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from common import *
D2R = np.pi / 180
def lerp(a, b, k): return a + (b - a) * k
def smooth(a, b, x): return ease((np.asarray(x, float) - a) / (b - a))
def table(rows):
    """rows of (s, a, b, c...) -> function(s) giving the smooth columns"""
    r = sorted(((q[0], list(q[1:])) for q in rows), key=lambda q: q[0]); return lambda s: spline(np.asarray(s, float), r)
def sell(th, f, b, o, i, n=2.25):
    """Point on a lopsided superellipse: front, back, out, in radii; th 0 = front, 90 deg = out"""
    c, s = np.cos(th), np.sin(th); x = np.sign(c) * np.abs(c) ** (2 / n); y = np.sign(s) * np.abs(s) ** (2 / n); return x * np.where(c > 0, f, b), y * np.where(s > 0, o, i)
class Limb:
    """A tube around the line A -> B. at(s, th, off): s metres along it"""
    def __init__(s, A, B, rows, front=(1, 0, 0), n=2.2, crease=0., cw=50): s.A = np.array(A, float); d = np.array(B, float) - A; s.L = np.linalg.norm(d); s.d = d / s.L; e = np.array(front, float); s.e1 = unit(e - s.d * (e @ s.d)); s.e2 = np.cross(s.e1, s.d); s.e2 = s.e2 if s.e2[1] > 0 else -s.e2; s.t = table(rows); s.n = n; s.crease = crease; s.cw = cw * D2R
    def at(s, z, th, off=0.):
        z, th, off = np.broadcast_arrays(np.asarray(z, float), np.asarray(th, float), np.asarray(off, float)); q = s.t(z); x, y = sell(th, q[..., 0] + off, q[..., 1] + off, q[..., 2] + off, q[..., 3] + off, s.n)
        if s.crease: a = np.abs((th + np.pi) % (2 * np.pi) - np.pi); x = x + s.crease * np.maximum(0, 1 - a / s.cw) ** 1.4
        return s.A + s.d * z[..., None] + s.e1 * x[..., None] + s.e2 * y[..., None]
    def rho(s, p):
        """how far out points lie: 1 = on the surface; and their s"""
        q = p - s.A; z = q @ s.d; x, y = q @ s.e1, q @ s.e2; r = s.t(np.clip(z, -.2, s.L + .2)); return (np.abs(x / np.where(x > 0, r[:, 0], r[:, 1])) ** s.n + np.abs(y / np.where(y > 0, r[:, 2], r[:, 3])) ** s.n) ** (1 / s.n), z
class Out:
    def __init__(s): s.o = {}; s.bones = []
    def add(s, obj, V, F, mat, w, along=None, mud=0., side=0):
        """w: bone name, {bone: share}, or (list of bones, (n, k) weights). side 1: also the mirrored one for .R; -1: only the mirrored one"""
        V = np.asarray(V, float).reshape(-1, 3); F = np.asarray(F, int).reshape(-1, 4)
        for g in ((1, -1) if side == 1 else (-1,) if side == -1 else (0,)):
            def nm(b): return b.replace('*', '.L' if g >= 0 else '.R')
            bw = ([nm(w)], np.ones((len(V), 1))) if isinstance(w, str) else ([nm(b) for b in w], np.tile(np.array(list(w.values()), float), (len(V), 1))) if isinstance(w, dict) else ([nm(b) for b in w[0]], np.asarray(w[1], float))
            s.o.setdefault(obj, []).append((V * [1, -1, 1] if g < 0 else V, F[:, ::-1] if g < 0 else F, mat, bw, np.zeros(len(V)) if along is None else along, mud, np.broadcast_to(mud, (len(V),))))
O = Out()
def grid_faces(nu, nv, closed=False, flip=False):
    i, j = np.meshgrid(np.arange(nu if closed else nu - 1), np.arange(nv - 1), indexing='ij'); k = (i + 1) % nu; F = np.stack([i * nv + j, k * nv + j, k * nv + j + 1, i * nv + j + 1], -1).reshape(-1, 4); return F[:, ::-1] if flip else F
def normals(f, u, v, e=1e-3):
    a = f(np.clip(u + e, 0, 1), v) - f(np.clip(u - e, 0, 1), v); b = f(u, np.clip(v + e, 0, 1)) - f(u, np.clip(v - e, 0, 1)); return unit(np.cross(a, b))
def sweep(P, N, r1, r2, n=8, closed=False, full=True, taper=True):
    """Tube (full) or half-round bead along P with surface normals N; r1 across, r2 high"""
    m = len(P); T = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else np.gradient(P, axis=0); T = unit(T); S = unit(np.cross(T, N)); N = np.cross(S, T); q = np.linspace(0, 2 * np.pi, n, endpoint=False) if full else np.linspace(-.35, np.pi + .35, n); k = np.ones(m)
    if not closed and taper: k[0] = k[-1] = .25
    r1 = np.broadcast_to(r1, (m,)) * k; r2 = np.broadcast_to(r2, (m,)) * k; V = P[:, None] + S[:, None] * np.cos(q)[None, :, None] * r1[:, None, None] + N[:, None] * np.sin(q)[None, :, None] * r2[:, None, None]
    i, j = np.meshgrid(np.arange(m if closed else m - 1), np.arange(n if full else n - 1), indexing='ij'); a, b = (i + 1) % m, (j + 1) % n; F = np.stack([i * n + j, a * n + j, a * n + b, i * n + b], -1).reshape(-1, 4); return V.reshape(-1, 3), F
class Plate:
    """A stiff plate. f(u, v) with u, v arrays in 0..1. c: a point (or function of points) inside, to know what is outside"""
    def __init__(s, obj, f, w, nu, nv, mat='steel', c=None, side=0, closed=False, t=.0016, roll=.0024, rollmat='steel', sides='uUvV', inner=True, matf=None, mud=0., vs=None, us=None):
        s.f, s.w, s.obj, s.side, s.closed, s.mud = f, w, obj, side, closed, mud; us = (np.linspace(0, 1, nu, endpoint=not closed) if us is None else us); vs = np.linspace(0, 1, nv) if vs is None else vs; nu, nv = len(us), len(vs); U, W = np.meshgrid(us, vs, indexing='ij'); P = f(U, W); N = normals(f, U, W)
        c = P.reshape(-1, 3).mean(0) - 0 if c is None else np.asarray(c, float); s.g = 1 if np.sum(N * (P - c)) > 0 else -1; N = N * s.g; s.c = c; F = grid_faces(nu, nv, closed, s.g < 0)
        if matf is None: O.add(obj, P, F, mat, w, mud=mud, side=side)
        else:
            i, j = np.meshgrid(np.arange(nu if closed else nu - 1), np.arange(nv - 1), indexing='ij'); m = matf(us[i.ravel()], (vs[j.ravel()] + vs[j.ravel() + 1]) / 2); m = np.asarray(m)
            for k in np.unique(m):
                G = F[m == k]; used, inv = np.unique(G, return_inverse=True); O.add(obj, P.reshape(-1, 3)[used], inv.reshape(-1, 4), str(k), w, mud=mud, side=side)
        if inner:
            a = np.unique(np.linspace(0, nu - 1, max(5, nu // 5)).round().astype(int)) if not closed else np.arange(0, nu, 2); b = np.unique(np.linspace(0, nv - 1, max(3, nv // 4)).round().astype(int)); Q = P[np.ix_(a, b)] - N[np.ix_(a, b)] * max(t, .0036); O.add(obj, Q, grid_faces(len(a), len(b), closed, s.g > 0), 'inside', w, mud=mud, side=side)
        if roll:
            if closed: loops = [(P[:, 0], N[:, 0], 'v'), (P[:, -1], N[:, -1], 'V')]
            elif sides == 'uUvV': loops = [(np.concatenate([P[:-1, 0], P[-1, :-1], P[:0:-1, -1], P[0, :0:-1]]), np.concatenate([N[:-1, 0], N[-1, :-1], N[:0:-1, -1], N[0, :0:-1]]), 'all')]
            else: loops = [x for x in ((P[0], N[0], 'u'), (P[-1], N[-1], 'U'), (P[:, 0], N[:, 0], 'v'), (P[:, -1], N[:, -1], 'V'))]
            for p, n, k in loops:
                if k != 'all' and k not in sides: continue
                keep = np.linalg.norm(p - np.roll(p, 1, 0), axis=1) > 1e-5; keep[0] = True; V, G = sweep(p[keep] - n[keep] * t * .5, n[keep], roll, roll, 7, closed or k == 'all'); O.add(obj, V, G, rollmat, w, mud=mud, side=side)
    def line(s, u, v, w=.0032, h=.0012, mat='gold', closed=False, n=None, lift=0.):
        """Gold bead along (u, v)"""
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float)); P = s.f(u, v); N = normals(s.f, u, v) * s.g; V, F = sweep(P + N * lift, N, w * (.66 if mat == 'gold' else .5), h * (1.25 if mat == 'gold' else 1), 6, closed, False); O.add(s.obj, V, F, mat, s.w, mud=s.mud, side=s.side); return s
    def rivet(s, u, v, r=.0036, mat='rivet'):
        for a, b in zip(np.atleast_1d(u), np.atleast_1d(v)):
            a, b = np.array([a * 1.]), np.array([b * 1.]); p = s.f(a, b)[0]; n = normals(s.f, a, b)[0] * s.g; dome(s.obj, p, n, r, r * .62, mat, s.w, s.side, s.mud)
        return s
def dome(obj, p, n, r, h, mat, w, side=0, mud=0., nu=10, prof=((1.08, -.2), (1, .1), (.87, .5), (.5, .87), (.0001, 1))):
    """Small turned shape: prof = (radius share, height share) from the rim to the middle"""
    n = unit(n); a = unit(np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [1., 0, 0])); b = np.cross(n, a); q = np.arange(nu) * 2 * np.pi / nu; ring = np.cos(q)[:, None] * a + np.sin(q)[:, None] * b; V = np.stack([p + ring * r * k + n * h * z for k, z in prof], 1); O.add(obj, V, grid_faces(nu, len(prof), True), mat, w, mud=mud, side=side)
def build(col, rig, mats, follow, ao=True, mudfn=None, parts={}, preserve=True):
    """Writes the gathered geometry into one object per name"""
    made = {}; allV, allF, base = [], [], 0; data = {}
    for obj, L in O.o.items():
        V = np.concatenate([q[0] for q in L]); n = np.cumsum([0] + [len(q[0]) for q in L]); F = np.concatenate([q[1] + k for q, k in zip(L, n)]); names = sorted({q[2] for q in L}); mi = np.concatenate([np.full(len(q[1]), names.index(q[2])) for q in L]); data[obj] = (L, V, F, n, names, mi); allV.append(V); allF.append(F + base); base += len(V)
    tree = BVHTree.FromPolygons(np.concatenate(allV).tolist(), np.concatenate(allF).tolist()) if ao else None
    r = np.random.default_rng(4); dirs = unit(r.normal(size=(400, 3)))
    for obj, (L, V, F, n, names, mi) in data.items():
        m = bpy.data.meshes.new(obj); m.from_pydata(V.tolist(), [], F.tolist()); o = bpy.data.objects.new(obj, m); col.objects.link(o); m.materials.clear(); [m.materials.append(mats[k]) for k in names]; m.polygons.foreach_set('material_index', mi); m.shade_smooth(); m.update(); N = np.empty(len(V) * 3); m.vertex_normals.foreach_get('vector', N); N = N.reshape(-1, 3)
        def attr(name, x, kind='FLOAT'): a = m.attributes.new(name, kind, 'POINT'); a.data.foreach_set('vector' if kind == 'FLOAT_VECTOR' else 'value', np.asarray(x, np.float32).ravel())
        attr('rest', V, 'FLOAT_VECTOR'); al = np.concatenate([q[4] for q in L]); 
        if al.any(): attr('along', al)
        extra = np.concatenate([q[6] for q in L]); attr('mudw', np.clip((mudfn(V, N) if mudfn else .5) + extra, 0, 1.3))
        A = np.ones(len(V))
        if ao and obj not in ('white.plume.001'):
            import hashlib; cf = f'{ROOT}/work/white/ao_{obj}_{hashlib.md5(np.concatenate([V, N], 1).round(5).tobytes()).hexdigest()[:12]}.npy'; have = os.path.exists(cf)
            if have: A = np.load(cf)
            for i in (() if have else range(len(V))):
                p, q = Vector(V[i]) + Vector(N[i]) * .0015, N[i]; d = dirs[(i * 7 + np.arange(9)) % 400]; d = d * np.where(d @ q < 0, -1, 1)[:, None]; h = 0
                for x in d:
                    if tree.ray_cast(p, x, .05)[0] is not None: h += 1
                A[i] = 1 - h / 9
            e = F[:, [0, 1, 1, 2, 2, 3, 3, 0]].reshape(-1, 2)
            if not have: os.makedirs(os.path.dirname(cf), exist_ok=True); np.save(cf, A)
            for _ in range(3): S, C = A * 2, np.full(len(A), 2.); np.add.at(S, e[:, 0], A[e[:, 1]]); np.add.at(C, e[:, 0], 1); A = S / C
        attr('ao', A); G = {}
        for q, k in zip(L, n):
            for j, b in enumerate(q[3][0]):
                x = q[3][1][:, j]; const = np.ptp(x) < 1e-9
                if const: G.setdefault(b, []).append((np.arange(k, k + len(x)), float(x[0])))
                else: [G.setdefault(b, []).append((np.nonzero(np.abs(x - y) < 1e-9)[0] + k, float(y))) for y in np.unique(x) if y > 1e-3]
        for b, L2 in G.items():
            g = o.vertex_groups.new(name=b); [g.add(i.tolist(), y, 'REPLACE') for i, y in L2]
        if rig: follow(o, rig); o.modifiers[0].use_deform_preserve_volume = preserve          # shared plates turn stiffly half-way instead of shrinking
        if obj in parts: o['part'] = parts[obj]
        o['mud'] = 0.; made[obj] = o; print(f'  {obj}: {len(F)} faces', flush=True)
    O.o.clear(); return made

def tree_strands(solid=False, stem=None):
    """Hair curves whose points sit where the points of a mesh (skeleton, shape keys) are. solid: and never inside the back: a cloud of points on the plates (Shell) and one a centimetre outside it (Shell2) tell where the outside is"""
    name = 'white.strands' + ('.solid' if solid else '.plume' if stem else ''); g = bpy.data.node_groups.get(name)
    if g: return g
    g = bpy.data.node_groups.new(name, 'GeometryNodeTree'); I = g.interface; I.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); I.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); [I.new_socket(k, in_out='INPUT', socket_type='NodeSocketObject') for k in ('Guide', *(('Shell', 'Shell2') if solid else ('Still',) if stem else ()))]; N, L = g.nodes.new, g.links.new; a, b = N('NodeGroupInput'), N('NodeGroupOutput'); pos = N('GeometryNodeInputPosition').outputs[0]
    def points(k, index):
        o, s = N('GeometryNodeObjectInfo'), N('GeometryNodeSampleIndex'); s.data_type = 'FLOAT_VECTOR'; s.domain = 'POINT'; o.transform_space = 'RELATIVE'; L(a.outputs[k], o.inputs[0]); L(o.outputs['Geometry'], s.inputs['Geometry']); L(pos, next(x for x in s.inputs if x.enabled and x.name == 'Value')); L(index, s.inputs['Index']); return next(x for x in s.outputs if x.enabled), o.outputs['Geometry']
    def vec(op, x, y, out=0): q = N('ShaderNodeVectorMath'); q.operation = op; [L(v, q.inputs[i]) if isinstance(v, bpy.types.NodeSocket) else None for i, v in enumerate((x, y))]; return q.outputs[out], q
    P, _ = points(1, N('GeometryNodeInputIndex').outputs[0])
    if solid:
        near = N('GeometryNodeSampleNearest'); near.domain = 'POINT'; S, geo = points(2, near.outputs[0]); L(geo, near.inputs[0]); L(P, near.inputs['Sample Position']); O2, _ = points(3, near.outputs[0]); d, _ = vec('SUBTRACT', O2, S); n, _ = vec('NORMALIZE', d, None); r, _ = vec('SUBTRACT', P, S); h, _ = vec('DOT_PRODUCT', r, n, 1)
        def num(op, x, y): q = N('ShaderNodeMath'); q.operation = op; [L(v, q.inputs[i]) if isinstance(v, bpy.types.NodeSocket) else setattr(q.inputs[i], 'default_value', v) for i, v in enumerate((x, y))]; return q.outputs[0]
        t = N('GeometryNodeInputNamedAttribute'); t.data_type = 'FLOAT'; t.inputs[0].default_value = 'lies'; push = num('MULTIPLY', num('MAXIMUM', num('SUBTRACT', t.outputs[0], h), 0.), num('GREATER_THAN', t.outputs[0], .0001)); m, q = vec('SCALE', n, None); L(push, q.inputs['Scale']); P, _ = vec('ADD', P, m)
    if stem:                                                    # a feather: fixed in its socket, the swing (the guide against the still copy, at foot or tip) grows toward the tip
        def at(k, i): c = N('FunctionNodeInputInt'); c.integer = i; return points(k, c.outputs[0])[0]
        D = [vec('SUBTRACT', at(1, i), at(2, i))[0] for i in stem]; D, _ = vec('ADD', *D); t = N('GeometryNodeInputNamedAttribute'); t.data_type = 'FLOAT'; t.inputs[0].default_value = 'bend'; m, q = vec('SCALE', D, None); L(t.outputs[0], q.inputs['Scale']); P, _ = points(2, N('GeometryNodeInputIndex').outputs[0]); P, _ = vec('ADD', P, m)
    q = N('GeometryNodeSetPosition'); L(a.outputs[0], q.inputs[0]); L(P, q.inputs['Position']); L(q.outputs[0], b.inputs[0]); return g
def strands(col, rig, follow, name, Q, W, mat, thick, along, tone=None, part=None, shell=None, lies=None, stem=None):
    """Q (hairs, points, 3); W {bone: (hairs, points) shares}. A mesh of loose points `name` moves with the bones (and swings: src/cloth.py), hair curves `name`_hair follow it"""
    n, S = Q.shape[:2]; f32 = lambda x: np.broadcast_to(x, (n, S)).astype(np.float32).ravel(); m = bpy.data.meshes.new(name); m.vertices.add(n * S); m.vertices.foreach_set('co', Q.astype(np.float32).ravel()); m.update(); o = bpy.data.objects.new(name, m); col.objects.link(o)
    for b, w in W.items():
        g = o.vertex_groups.new(name=b); w = np.broadcast_to(w, (n, S)).round(2).ravel(); [g.add(np.nonzero(w == y)[0].tolist(), float(y), 'REPLACE') for y in np.unique(w) if y > .005]
    follow(o, rig); c = bpy.data.hair_curves.new(name + '_hair'); c.add_curves([S] * n); c.attributes['position'].data.foreach_set('vector', Q.astype(np.float32).ravel()); c.materials.append(mat); h = bpy.data.objects.new(name + '_hair', c); col.objects.link(h); h.parent = rig
    for k, x in dict(along=along, radius=thick, tone=.5 if tone is None else tone, **({} if lies is None else {'bend' if stem else 'lies': lies})).items(): a = c.attributes.get(k) or c.attributes.new(k, 'FLOAT', 'POINT'); a.data.foreach_set('value', f32(x))
    a = c.attributes.new('rest', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', Q.astype(np.float32).ravel()); q = h.modifiers.new('strands', 'NODES'); q.node_group = tree_strands(shell is not None, stem); guides = {'Guide': o}
    if stem: u = guides['Still'] = bpy.data.objects.new(name + '_still', o.data.copy()); col.objects.link(u); [u.vertex_groups.new(name=g.name) for g in o.vertex_groups]; follow(u, rig)
    for k, x in zip(('Shell', 'Shell2'), shell or ()):
        m = bpy.data.meshes.new(f'{name}_{k}'); m.vertices.add(len(x)); m.vertices.foreach_set('co', x.astype(np.float32).ravel()); m.update(); u = guides[k] = bpy.data.objects.new(f'{name}_{k}', m); col.objects.link(u); u.vertex_groups.new(name='chest').add(range(len(x)), 1, 'REPLACE'); follow(u, rig)
    for x in q.node_group.interface.items_tree:
        if x.item_type == 'SOCKET' and x.name in guides: getattr(q.properties.inputs, x.identifier).value = guides[x.name]
    for x in (o, h):
        x['mud'] = 0.
        if part: x['part'] = part
    print(f'  {name}: {n} hairs', flush=True); return h
def only_muddy(o, least=.5):
    """The object is there only when its own property `mud` is above `least` (works with any show/hide animation)"""
    o.vertex_groups.new(name='gone'); m = o.modifiers.new('clean', 'MASK'); m.vertex_group = 'gone'; o.modifiers.move(len(o.modifiers) - 1, 0)
    for p in ('show_render', 'show_viewport'): d = m.driver_add(p).driver; v = d.variables.new(); v.name = 'm'; v.targets[0].id = o; v.targets[0].data_path = '["mud"]'; d.type = 'SCRIPTED'; d.expression = f'm < {least}'
def lumps(col, rig, follow, made, mats, want, straws, seed=8):
    """Clods and drips of mud and bits of straw stuck on the plates; each hangs on the bones of the plate under it"""
    r = np.random.default_rng(seed); VV, FF, MI, AL, WW = [], [], [], [], {}; base = 0
    def put(V, F, mi, al, w):
        nonlocal base
        VV.append(V); FF.append(np.asarray(F) + base); MI.append(np.full(len(F), mi)); AL.append(al); [WW.setdefault(b, []).append((np.arange(base, base + len(V)), y)) for b, y in w.items()]; base += len(V)
    nu, nv = 12, 7; th = np.arange(nu) * 2 * np.pi / nu; ph = np.linspace(0, 1, nv); BF = grid_faces(nu, nv, True)
    for obj, (n, ns) in want.items():
        o = made[obj]; me = o.data; k = len(me.vertices); P = np.empty(k * 3, np.float32); me.vertices.foreach_get('co', P); P = P.reshape(-1, 3).astype(float); N = np.empty(k * 3, np.float32); me.vertex_normals.foreach_get('vector', N); N = N.reshape(-1, 3).astype(float); w = np.empty(k, np.float32); me.attributes['mudw'].data.foreach_get('value', w); ao = np.empty(k, np.float32); me.attributes['ao'].data.foreach_get('value', ao); names = {g.index: g.name for g in o.vertex_groups}
        area = np.zeros(k); F = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', F); F = F.reshape(-1, 4); a = np.linalg.norm(np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]]), axis=1) / 8; [np.add.at(area, F[:, j], a) for j in range(4)]; good = (ao > .62)
        for kind, m, lo in ((0, n, .60), (1, ns, .55)):
            p = area * good * np.clip(w - lo, 0, .4) ** 1.2 * (1 if kind == 0 else np.where(P[:, 2] < .45, .30, 1.)); idx = r.choice(k, m, p=p / p.sum(), replace=False)
            for i in idx:
                c, nn = P[i], unit(N[i]); down = np.array([0, 0, -1.]) - nn * -nn[2]; down = down / max(1e-6, np.linalg.norm(down)) if np.linalg.norm(down) > .2 else unit(np.cross(nn, [0, 1., .1])); side = np.cross(nn, down); W = {names[g.group]: g.weight for g in me.vertices[int(i)].groups}
                if kind == 0:
                    s = np.exp(r.normal(np.log(.0075), .45)); s = min(s, .019 if c[2] > .16 else .008); lx, ly, h = s * r.uniform(.75, 1.1), s * r.uniform(.9, 1.7), s * r.uniform(.28, .55); e = r.normal(0, 1, (4, 2)); wob = 1 + .16 * np.cos(2 * th + e[0, 0]) * e[0, 1] + .10 * np.cos(3 * th + e[1, 0] * 3) * e[1, 1] + .07 * np.cos(5 * th + e[2, 0] * 3) * e[2, 1]; rr = np.sin(ph * np.pi / 2)[None] * wob[:, None]; hh = np.cos(ph * np.pi / 2)[None] ** .8 * (1 + .25 * np.cos(th * 2 + e[3, 0] * 4)[:, None] * np.sin(ph * np.pi)[None]); V = c + (rr * np.cos(th)[:, None] * lx)[..., None] * side + ((rr * np.sin(th)[:, None]) * ly + .25 * ly * rr ** 2)[..., None] * down + (hh * h - s * .10)[..., None] * nn; put(V.reshape(-1, 3), BF[:, ::-1], 0, np.zeros(nu * nv), W)
                else:
                    L = r.uniform(.035, .105); q = unit(down * r.normal(0, 1) + side * r.normal(0, 1)); t = np.linspace(-.5, .5, 7); bend = r.normal(0, .10); lift = r.uniform(.0008, .0028) + np.abs(t - r.uniform(-.3, .3)) * r.uniform(.0, 1.) ** 3 * .022; C = c + q * (t * L)[:, None] + np.cross(nn, q) * (bend * L * t ** 2)[:, None] + nn * lift[:, None]; V, G = sweep(C, np.tile(nn, (7, 1)), r.uniform(.0008, .0016), .0006, 4, False, True, False); put(V, G, 1, np.repeat(np.full(7, r.random()), 4), W)
    V = np.concatenate(VV); F = np.concatenate(FF); m = bpy.data.meshes.new('white.mudlumps'); m.from_pydata(V.tolist(), [], F.tolist()); o = bpy.data.objects.new('white.mudlumps', m); col.objects.link(o); m.materials.append(mats['lumps']); m.materials.append(mats['straw']); m.polygons.foreach_set('material_index', np.concatenate(MI).astype(np.int32)); m.shade_smooth()
    for k, x, t in (('rest', V, 'FLOAT_VECTOR'), ('along', np.concatenate(AL), 'FLOAT')): a = m.attributes.new(k, t, 'POINT'); a.data.foreach_set('vector' if t != 'FLOAT' else 'value', np.asarray(x, np.float32).ravel())
    a = m.attributes.new('ao', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.ones(len(V), np.float32))
    for b, L in WW.items(): g = o.vertex_groups.new(name=b); [g.add(i.tolist(), float(y), 'REPLACE') for i, y in L]
    follow(o, rig); o.modifiers[0].use_deform_preserve_volume = True; o['mud'] = 0.; only_muddy(o); print(f'  mud lumps: {len(F)} faces', flush=True); return o
def voider(name, A, B, col, rig, mat, follow, bones=('chest', 'uarm'), nv=18, sag=.012, attrs=()):
    """Sleeve of mail that closes the armhole of a breastplate: from the loop A (the plate's edge, left side) to the loop B (a ring round the upper arm), points in pairs. Seen when the arm is raised."""
    n = len(A); v = np.linspace(0, 1, nv); a = np.arange(n) / n * 2 * np.pi; P = A[:, None] + (B - A)[:, None] * v[None, :, None]; c = (A.mean(0) + (B.mean(0) - A.mean(0)) * v[:, None])[None]; q = P - c; d = q / np.maximum(1e-6, np.linalg.norm(q, axis=-1, keepdims=True)); b = np.sin(np.pi * v)[None, :]
    P = P - d * (b * (np.reshape(sag, (-1, 1)) + .0035 * np.sin(7 * a[:, None] + 2.5 * v[None]) + .0020 * np.sin(17 * a[:, None] - 4 * v[None])))[..., None]; V = P.reshape(-1, 3); F = grid_faces(n, nv, True); w = np.tile(smooth(.0, 1., v) * .55 + v * .45, n); V2 = np.concatenate([V, V * [1, -1, 1]]); F2 = np.concatenate([F, F[:, ::-1] + len(V)])
    import bpy, bl; o = bl.mesh(name, V2, [tuple(int(i) for i in f) for f in F2], col, mat, True); 
    for bone, k in ((bones[0], 1 - w), (bones[1] + '.L', w), (bones[1] + '.R', w)):
        g = o.vertex_groups.new(name=bone); r = range(len(V)) if bone.endswith('.L') else range(len(V), 2 * len(V)) if bone.endswith('.R') else range(2 * len(V))
        for i in r:
            if k[i % len(V)] > .002: g.add([i], float(k[i % len(V)]), 'REPLACE')
    follow(o, rig); o.modifiers[0].use_deform_preserve_volume = False; at = o.data.attributes.new('rest', 'FLOAT_VECTOR', 'POINT'); at.data.foreach_set('vector', V2.astype(np.float32).ravel())
    for nm, x in attrs: at = o.data.attributes.new(nm, 'FLOAT', 'POINT'); at.data.foreach_set('value', np.full(len(V2), x, np.float32))
    return o
