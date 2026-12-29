"""Everything soft on the horses: coverings, manes, tails, forelocks, feathers. add(ctx) simulates the shot's motion once (src/build/cloth_sim.py + assets/cloth/solver.dll), keeps the result in cache/cloth and puts it into the scene as real moving geometry (Mesh Cache modifier; hair curves follow guide strands with geometry nodes), so frames can be rendered in any order with motion blur."""
import bpy, os, sys, hashlib, glob, struct, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build'))
from common import *
from mathutils.bvhtree import BVHTree
import skel, bl, cloth_sim as cs, cloth_look
try: from horse_motion import REAL           # slow motion: shot -> how fast the horses really go
except Exception: REAL = {13: 8.5, 23: 8.6}
STORE = os.environ.get('CLOTH_STORE'); DIR = STORE or ROOT + '/cache/cloth'; PATS = STORE or ROOT + '/assets/cloth'; FURV = 6      # CLOTH_STORE: another folder for trials, so that they do not push out the film's own results
def digest(*a):
    h = hashlib.md5()
    for x in a: h.update(np.ascontiguousarray(x).tobytes() if isinstance(x, np.ndarray) else str(x).encode())
    return h.hexdigest()[:10]
def code(): return digest(*[open(f, 'rb').read().hex() for f in (cs.__file__, cs.CPP)])
VER = code()                      # taken when the module is loaded: the file on the disk may change while this runs
def clock(n, H, warm=0):
    """How long every row lasts in seconds: shot 23 has its own clock (src/anim/pace.py), others from the speed of the horse"""
    if n != 23: return cs.pace(H, skel.ACTORS['whiteHorse'], REAL.get(n, 0))
    from anim import pace; d = np.diff(pace.real(times(n))); return np.concatenate([np.full(warm, 1 / FPS), d[:1], d])
def body_of(rig, name):
    """The horse's skin: the biggest skinned mesh, preferably called ...body; made coarser once (assets/cloth/<horse>_<key>.npz)"""
    best = None
    for o in rig.children:
        if o.type == 'MESH' and len(o.vertex_groups) > 20 and not o.name.startswith('cloth.'): k = len(o.data.vertices) + (1e6 if 'body' in o.name else 0); best = max(best or (0, None), (k, o), key=lambda q: q[0])
    if not best: return None
    o = best[1]; me = o.data; v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); f = f'{ROOT}/assets/cloth/{name}_{digest(v)}.npz'
    if not os.path.exists(f):
        c = o.copy(); bpy.context.scene.collection.objects.link(c); c.parent = None; c.matrix_world.identity(); c.animation_data_clear(); [c.modifiers.remove(m) for m in list(c.modifiers)]; c.hide_viewport = c.hide_render = False
        if len(v) > 60000: m = c.modifiers.new('d', 'DECIMATE'); m.ratio = 14000 / (len(v) / 3)
        dg = bpy.context.evaluated_depsgraph_get(); e = c.evaluated_get(dg); me = e.to_mesh(); v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); me.calc_loop_triangles(); t = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get('vertices', t); t = t.reshape(-1, 3); sk = skel.ACTORS[name]; idx = {b: i for i, b in enumerate(sk.names)}; W = np.zeros((len(v), len(idx))); gi = [idx.get(g.name.replace('DEF-', ''), -1) for g in o.vertex_groups]
        for i, x in enumerate(me.vertices):
            for g in x.groups:
                if gi[g.group] >= 0: W[i, gi[g.group]] += g.weight
        e.to_mesh_clear(); bpy.data.objects.remove(c); ok = np.isfinite(v).all(1) & (W.sum(1) > .01); t = t[ok[t].all(1)]; new = np.cumsum(ok) - 1; tmp = f'{f}.{os.getpid()}.npz'; np.savez_compressed(tmp, v=v[ok], t=new[t], W=W[ok].astype(np.float32))
        try: os.replace(tmp, f)
        except OSError: pass
    q = np.load(f); return o, q['v'], q['t'], q['W'].astype(float), f
def parts(rig, name, *words):
    """Points, triangles and weights of armour that belongs to the horse (rest pose)"""
    V, F, W, n = [], [], [], 0; sk = skel.ACTORS[name]; idx = {b: i for i, b in enumerate(sk.names)}
    for o in rig.children:
        if o.type != 'MESH' or not any(w in o.name for w in words): continue
        me = o.data; v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); me.calc_loop_triangles(); t = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get('vertices', t); t = t.reshape(-1, 3); t = t[np.isfinite(v[t]).all((1, 2))]; w = np.zeros((len(v), len(idx)), np.float32); gi = [idx.get(g.name, -1) for g in o.vertex_groups]
        for i, x in enumerate(me.vertices):
            for g in x.groups:
                if gi[g.group] >= 0: w[i, gi[g.group]] = g.weight
        V.append(np.nan_to_num(v)); F.append(t + n); W.append(w); n += len(v)
    return (np.concatenate(V), np.concatenate(F), np.concatenate(W)) if V else None
def hide_skin(o, q, f):
    """Skin well under the cloth is left out of the picture, so that it cannot come through"""
    if not os.path.exists(f):
        from mathutils.kdtree import KDTree
        V = q['V']; k = KDTree(len(V)); [k.insert(p, i) for i, p in enumerate(V.tolist())]; k.balance(); me = o.data; v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); nr = np.empty(len(v) * 3, np.float32); me.vertices.foreach_get('normal', nr); nr = nr.reshape(-1, 3); near_ = np.array([k.find(p)[1:] if np.isfinite(p[0]) and -1.2 < p[0] < 1.1 and p[2] > .8 else (0, 9.) for p in v.tolist()]); i = near_[:, 0].astype(int); N = q['N'][i]; ok = q['hide'][i] & (near_[:, 1] < .075) & ((nr * N).sum(1) > .35) & (((v - V[i]) * N).sum(1) < np.where(v[:, 0] > .16, .07, .02)); ok |= (v[:, 0] > .12) & (v[:, 0] < .31) & (v[:, 2] > 1.45) & (near_[:, 1] < .045); bare = q['bare'][i] & (near_[:, 1] < .10) & ((nr * N).sum(1) > .2); np.save(f.replace('_hide', '_bare'), np.nonzero(bare)[0].astype(np.int32)); tmp = f'{f}.{os.getpid()}.npy'; np.save(tmp, np.nonzero(ok)[0].astype(np.int32))
        try: os.replace(tmp, f)
        except OSError: pass
    ids = np.load(f); tail = [g.index for g in o.vertex_groups if g.name in ('tail.003', 'tail.004', 'tail.005')]; stub = [v.index for v in o.data.vertices if sum(g.weight for g in v.groups if g.group in tail) > .55] if tail else []; pl = o.vertex_groups.get('plated'); plated = [v.index for v in o.data.vertices if any(g.group == pl.index for g in v.groups)] if pl else []; ids = np.concatenate([ids, stub, plated]).astype(int); g = o.vertex_groups.get('under_cloth') or o.vertex_groups.new(name='under_cloth'); g.add(ids.tolist(), 1., 'REPLACE'); m = o.modifiers.new('under', 'MASK'); m.vertex_group = 'under_cloth'; m.invert_vertex_group = True
def pc2(f, P, start=-1.):
    tmp = f'{f}.{os.getpid()}'
    with open(tmp, 'wb') as h: h.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, P.shape[1], start, 1., len(P))); h.write(np.ascontiguousarray(P, '<f4').tobytes())
    try: os.replace(tmp, f)
    except OSError: os.remove(tmp)                             # somebody else has just written the same
def tidy(prefix, keep=5):
    fs = sorted(glob.glob(prefix + '.pc2'), key=os.path.getmtime)[:-keep]
    for f in fs:
        try: os.remove(f)
        except OSError: pass
def cached(o, f):
    m = o.modifiers.new('cache', 'MESH_CACHE'); m.cache_format = 'PC2'; m.filepath = f; m.interpolation = 'LINEAR'; m.time_mode = 'FRAME'; m.play_mode = 'SCENE'; m.frame_start = -1; m.frame_scale = 1; m.deform_mode = 'OVERWRITE'; m.forward_axis = 'POS_Y'; m.up_axis = 'POS_Z'; return m
def cloth_object(name, q, f, col, mat, level):
    V, Q = q['V'], q['quads']; k = V[:, 2].max() / 1.80
    o = bl.mesh('cloth.' + name, V, Q, col, mat); uv = o.data.uv_layers.new(name='cloth'); li = np.empty(len(o.data.loops), int); o.data.loops.foreach_get('vertex_index', li); st = q['uv'].astype(np.float32); st[:, 0] = np.where(st[:, 0] > 8.5, 9.12 + (st[:, 0] - 9) * float(q.get('wave', 1.)), st[:, 0] * float(q.get('wave', 1.))); uv.data.foreach_set('uv', st[li].ravel()); [o.data.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', q[k].astype(np.float32)) for k in ('rim', 'front', 'top', 'valley')]; cached(o, f)
    if level: m = o.modifiers.new('fine', 'SUBSURF'); m.levels = m.render_levels = level; m.boundary_smooth = 'PRESERVE_CORNERS'
    return o
def cord_object(name, q, f, col, mat, sides=6):
    """The cord along the hem: a thin tube with its own cache"""
    n = int(q['cord_n']); F_ = [(b + i * sides + j, b + i * sides + (j + 1) % sides, b + (i + 1) * sides + (j + 1) % sides, b + (i + 1) * sides + j) for b in (0, n * sides) for i in range(n - 1) for j in range(sides)]; P0 = cs.cord(q['V'][None], q)[0]; o = bl.mesh('cloth.cord.' + name, P0, F_, col, mat); o.data.attributes.new('s', 'FLOAT', 'POINT').data.foreach_set('value', (np.repeat(q['cord_s'], sides) + np.tile(np.arange(sides) / sides * .016, 2 * n)).astype(np.float32)); cached(o, f); return o
def follower(guide):
    """Geometry nodes: every curve point sits between two guide strands (Mesh Cache mesh `guide`), at its own place beside them"""
    g = bpy.data.node_groups.new('hair.' + guide.name, 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); N, K = g.nodes, g.links; a, z = N.new('NodeGroupInput'), N.new('NodeGroupOutput'); ob = N.new('GeometryNodeObjectInfo'); ob.inputs['Object'].default_value = guide; ob.transform_space = 'RELATIVE'; pos = N.new('GeometryNodeInputPosition')
    def attr(n, t): x = N.new('GeometryNodeInputNamedAttribute'); x.data_type = t; x.inputs['Name'].default_value = n; return x.outputs['Attribute']
    def at(i, k):
        if k: m = N.new('FunctionNodeIntegerMath'); m.operation = 'ADD'; K.new(i, m.inputs[0]); m.inputs[1].default_value = k; i = m.outputs[0]
        x = N.new('GeometryNodeSampleIndex'); x.data_type = 'FLOAT_VECTOR'; x.domain = 'POINT'; K.new(ob.outputs['Geometry'], x.inputs['Geometry']); K.new(pos.outputs[0], x.inputs['Value']); K.new(i, x.inputs['Index']); return x.outputs[0]
    def mix(p, q, f): m = N.new('ShaderNodeMix'); m.data_type = 'VECTOR'; m.clamp_factor = False; K.new(f, m.inputs[0]); v = [s for s in m.inputs if s.type == 'VECTOR']; v = [s for s in v if s.name in 'AB']; K.new(p, v[0]); K.new(q, v[1]); return next(s for s in m.outputs if s.type == 'VECTOR')
    def vec(op, p, q): m = N.new('ShaderNodeVectorMath'); m.operation = op; K.new(p, m.inputs[0]); K.new(q, m.inputs[1]); return m.outputs[0]
    oa, ob_, w = attr('oa', 'FLOAT'), attr('ob', 'FLOAT'), attr('w', 'FLOAT'); ends = []
    for n in 'i0', 'i1': i = attr(n, 'INT'); p = at(i, 0); q = vec('ADD', mix(p, at(i, 1), oa), vec('SUBTRACT', mix(p, at(i, 2), ob_), p)); ends.append(q)
    s = N.new('GeometryNodeSetPosition'); K.new(a.outputs[0], s.inputs['Geometry']); K.new(mix(*ends, w), s.inputs['Position']); K.new(s.outputs[0], z.inputs[0]); return g
def hair_object(name, S, kind, f, npts, col, mat, much, thick):
    me = bpy.data.meshes.new('guides.' + name); me.vertices.add(npts); go = bpy.data.objects.new('guides.' + name, me); col.objects.link(go); cached(go, f); go.hide_render = True; c = cs.children(S, kind, much)
    h = bpy.data.hair_curves.new('hair.' + name); h.add_curves(c['sizes'].tolist()); o = bpy.data.objects.new('hair.' + name, h); col.objects.link(o)
    for n, t, v in (('i0', 'INT', c['i0']), ('i1', 'INT', c['i1']), ('w', 'FLOAT', c['w']), ('oa', 'FLOAT', c['oa']), ('ob', 'FLOAT', c['ob']), ('tint', 'FLOAT', c['tint']), ('lock', 'FLOAT', c['lock']), ('radius', 'FLOAT', c['r'] * thick)): a = h.attributes.get(n) or h.attributes.new(n, t, 'POINT'); a.data.foreach_set('value', v.astype(np.int32 if t == 'INT' else np.float32))
    h.materials.append(mat); m = o.modifiers.new('follow', 'NODES'); m.node_group = follower(go); return o
def fur_strands(o, sk, f, hidden):
    """The short coat as real hair: every strand sits at a place in a triangle of the skin and leans along the hair flow, all in coordinates of that triangle, so it follows the skin. Arrays in f (npz)"""
    if not os.path.exists(f):
        me = o.data; nv = len(me.vertices); v = np.empty(nv * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3).astype(float); vn = np.empty(nv * 3, np.float32); me.vertices.foreach_get('normal', vn); vn = vn.reshape(-1, 3).astype(float); me.calc_loop_triangles(); t = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get('vertices', t); t = t.reshape(-1, 3)
        def attr(n, k, what='value'): q = np.empty(nv * k, np.float32); me.attributes[n].data.foreach_get(what, q); return q.reshape(nv, k)
        coat, zone, rest = attr('coat', 4, 'color'), attr('zone', 4, 'color'), attr('rest', 3, 'vector'); names = [g.name for g in o.vertex_groups]; R = {k: np.zeros(nv) for k in ('head', 'neck', 'ear', 'leg', 'tail', 'eye')}
        def region(b): return 'tail' if b.startswith('tail') else 'ear' if b.startswith('ear') else 'eye' if b.startswith('eye') else 'head' if b.startswith(('head', 'skull', 'jaw', 'nose')) else 'neck' if b.startswith('neck') else 'leg' if b.startswith(('forearm', 'forefoot', 'f_', 'lower_leg', 'hind_foot', 'r_')) else None
        reg = [region(b) for b in names]
        for x in me.vertices:
            for g in x.groups:
                k = reg[g.group]
                if k: R[k][x.index] += g.weight
        ax = lambda a, b: unit(np.array(sk.rest[a]) - np.array(sk.rest[b])); neck = ax('neck.001', 'head') + [0, 0, -.25]; head = np.array([.66, 0, -.75]); D = np.array([-1., 0, -.55]) * np.ones((nv, 1)); D += R['neck'][:, None] * 1.5 * (neck - D); D += np.clip(R['head'], 0, 1)[:, None] * (head - D); D += np.clip(R['leg'], 0, 1)[:, None] * (np.array([-.25, 0, -1.]) - D); D += np.clip(R['ear'], 0, 1)[:, None] * (np.array([-.1, 0, 1.]) - D); w = np.exp(-(((rest - [.70, 0, 1.3]) / [.22, .25, .25]) ** 2).sum(1)); D[:, 1] += w * np.sign(v[:, 1]) * .8
        D -= (D * vn).sum(1, keepdims=True) * vn; D = unit(D + 1e-5); e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        for _ in range(12): S = D.copy(); np.add.at(S, e[:, 0], D[e[:, 1]]); np.add.at(S, e[:, 1], D[e[:, 0]]); S -= (S * vn).sum(1, keepdims=True) * vn; D = unit(S + 1e-6)
        p = v[t]; e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; nr = np.cross(e1, e2); ar = np.linalg.norm(nr, axis=1) / 2; nr = unit(nr); hid = np.zeros(nv, bool); hid[hidden] = True; hoof = np.empty(len(me.polygons), int); me.polygons.foreach_get('material_index', hoof); tp = np.empty(len(me.loop_triangles), int); me.loop_triangles.foreach_get('polygon_index', tp)
        m = lambda a: a[t].mean(1); hd, nk, er, lg = m(np.clip(R['head'], 0, 1)), m(R['neck']), m(np.clip(R['ear'], 0, 1)), m(R['leg']); wet = m(zone[:, 3]); den = 9e4 + 27e4 * hd + 11e4 * nk + 24e4 * er; den *= (hoof[tp] == 0) & ~hid[t].all(1) & (m(R['tail']) < .5) & (m(R['eye']) < .5) & (m(rest[:, 2]) > .05); den *= np.clip(1.1 - wet * 1.05, .30, 1); den = np.where(hid[t].any(1), den * .5, den); g = np.random.default_rng(4); want = den * ar; N = int(want.sum()); c = np.cumsum(want); fi = np.minimum(np.searchsorted(c, g.random(N) * c[-1]), len(t) - 1); fi = fi[g.permutation(N)]
        a, b = g.random(N), g.random(N); q = a + b > 1; a, b = np.where(q, 1 - a, a), np.where(q, 1 - b, b); bw = np.stack([1 - a - b, a, b], 1); at = lambda A: (A[t[fi]] * bw[..., None]).sum(1); d = at(D); r = at(rest); clump = np.sin(r[:, 0] * 95 + 7 * np.sin(r[:, 2] * 31)) * np.sin(r[:, 2] * 83 + 5 * np.sin(r[:, 0] * 37 + r[:, 1] * 23)); side = np.cross(nr[fi], d); d = unit(d + side * (.22 * clump + g.normal(0, .16, N))[:, None]); E1, E2 = e1[fi], e2[fi]; g11, g12, g22 = (E1 * E1).sum(1), (E1 * E2).sum(1), (E2 * E2).sum(1); b1, b2 = (d * E1).sum(1), (d * E2).sum(1); det = np.maximum(1e-16, g11 * g22 - g12 ** 2); al, be = (g22 * b1 - g12 * b2) / det, (g11 * b2 - g12 * b1) / det
        L = (.0115 - .0035 * hd[fi] - .003 * er[fi] + .003 * lg[fi]) * g.uniform(.65, 1.25, N) * (1 - .6 * np.clip(wet[fi] * 1.3, 0, 1)); L *= np.where(rest[t[fi]][:, 0, 0] > 1.42, .75, 1.); lift = g.uniform(.16, .34, N) * (1 + .3 * clump); wt = m(zone[:, 3]); rx, rz = m(rest[:, 0]), m(rest[:, 2]); face = m(np.clip(R['head'], 0, 1)) > .6; lid = np.nonzero(face & (wt > .55) & (rx < 1.42) & (vn[t][:, 0, 1] ** 2 > .1))[0]; lip = np.nonzero(face & (rx > 1.47) & (vn[t][:, 0, 2] < .55))[0]; k = 0      # lashes on the upper lid, whiskers on muzzle and chin: the first strands of all
        if len(lid): lid = lid[rz[lid] > np.median(rz[lid])]; c_ = g.choice(lid, min(260, len(lid) * 4)); n_ = len(c_); fi[:n_] = c_; k = n_
        if len(lip): c_ = g.choice(lip, 150, p=ar[lip] / ar[lip].sum()); fi[k:k + 150] = c_
        n_ = k + 150 * bool(len(lip)); f_ = np.arange(N) < n_; ey = np.arange(N) < k; bw_ = bw.copy(); E1, E2 = e1[fi], e2[fi]; dd = unit(np.where(ey[:, None], [.45, 0, -.35], D[t[fi, 0]] * .5 + g.normal(0, .25, (N, 3)))); g11, g12, g22 = (E1 * E1).sum(1), (E1 * E2).sum(1), (E2 * E2).sum(1); b1, b2 = (dd * E1).sum(1), (dd * E2).sum(1); det = np.maximum(1e-16, g11 * g22 - g12 ** 2); al = np.where(f_, (g22 * b1 - g12 * b2) / det * .7, al); be = np.where(f_, (g11 * b2 - g12 * b1) / det * .7, be); L = np.where(ey, g.uniform(.014, .024, N), np.where(f_, g.uniform(.022, .050, N), L)); lift = np.where(f_, .85, lift); r = np.where(f_[:, None], at(rest), r)
        tmp = f'{f}.{os.getpid()}.npz'; np.savez(tmp, tri=t[fi].astype(np.int32), **{k: np.asarray(x, np.float32) for k, x in dict(a=a, b=b, al=al * L, be=be * L, h=L * lift, coat=at(coat[:, :3]), zone=at(zone), rest=r, tint=g.random(N)).items()})
        try: os.replace(tmp, f)
        except OSError: pass
    q = np.load(f); return {k: q[k] for k in q.files}
def fur_nodes(guide):
    """root + along the skin (in edges of its triangle) + lift along its normal"""
    g = bpy.data.node_groups.new('fur.' + guide.name, 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); N, K = g.nodes, g.links; a, z = N.new('NodeGroupInput'), N.new('NodeGroupOutput'); ob = N.new('GeometryNodeObjectInfo'); ob.inputs['Object'].default_value = guide; ob.transform_space = 'RELATIVE'; pos = N.new('GeometryNodeInputPosition')
    def attr(n, t): x = N.new('GeometryNodeInputNamedAttribute'); x.data_type = t; x.inputs['Name'].default_value = n; return x.outputs['Attribute']
    def at(n): x = N.new('GeometryNodeSampleIndex'); x.data_type = 'FLOAT_VECTOR'; x.domain = 'POINT'; K.new(ob.outputs['Geometry'], x.inputs['Geometry']); K.new(pos.outputs[0], x.inputs['Value']); K.new(attr(n, 'INT'), x.inputs['Index']); return x.outputs[0]
    def vec(op, p, q=None, s=None):
        m = N.new('ShaderNodeVectorMath'); m.operation = op; K.new(p, m.inputs[0])
        if q is not None: K.new(q, m.inputs[1])
        if s is not None: K.new(s, m.inputs['Scale'])
        return m.outputs[0]
    A = at('ia'); e1, e2 = vec('SUBTRACT', at('ib'), A), vec('SUBTRACT', at('ic'), A); n = vec('NORMALIZE', vec('CROSS_PRODUCT', e1, e2)); p = vec('ADD', vec('ADD', A, vec('SCALE', e1, s=attr('ca', 'FLOAT'))), vec('ADD', vec('SCALE', e2, s=attr('cb', 'FLOAT')), vec('SCALE', n, s=attr('ch', 'FLOAT')))); s = N.new('GeometryNodeSetPosition'); K.new(a.outputs[0], s.inputs['Geometry']); K.new(p, s.inputs['Position']); K.new(s.outputs[0], z.inputs[0]); return g
def fur(name, rig, skin_, sk, f, hidden, col, share, thick):
    q = fur_strands(skin_, sk, f, hidden); long = 410; q = q if thick < .00025 else {k: v[long:] for k, v in q.items()}; N = int(len(q['a']) * share); fine = np.repeat(np.where((np.arange(N) < long) & (thick < .00025), .45, 1.), 3);          # lashes and whiskers come first, only for heads close up
    go = skin_.copy(); go.name = 'skin.' + name; [go.modifiers.remove(m) for m in list(go.modifiers) if m.type != 'ARMATURE']; col.objects.link(go); go.hide_render = True; go.animation_data_clear()
    h = bpy.data.hair_curves.new('fur.' + name); h.add_curves([3] * N); o = bpy.data.objects.new('fur.' + name, h); col.objects.link(o); rep = lambda x: np.repeat(x[:N], 3); s = np.tile([0., .5, 1.], N); lift = np.tile([-.06, .72, 1.], N)
    for n, t, v in (('ia', 'INT', rep(q['tri'][:, 0])), ('ib', 'INT', rep(q['tri'][:, 1])), ('ic', 'INT', rep(q['tri'][:, 2])), ('ca', 'FLOAT', rep(q['a']) + rep(q['al']) * s), ('cb', 'FLOAT', rep(q['b']) + rep(q['be']) * s), ('ch', 'FLOAT', rep(q['h']) * lift), ('radius', 'FLOAT', np.tile([1., .8, .22], N) * thick * fine)): a = h.attributes.get(n) or h.attributes.new(n, t, 'POINT'); a.data.foreach_set('value', np.asarray(v, np.int32 if t == 'INT' else np.float32))
    for n, t, k in (('coat', 'FLOAT_COLOR', 'color'), ('zone', 'FLOAT_COLOR', 'color'), ('rest', 'FLOAT_VECTOR', 'vector'), ('tint', 'FLOAT', 'value')): v = q[n][:N]; v = np.c_[v, np.ones(N)] if n == 'coat' else v; h.attributes.new(n, t, 'CURVE').data.foreach_set(k, np.asarray(v, np.float32).ravel())
    import horses_mat as hm; hm.WHITE = name == 'whiteHorse'; h.materials.append(bpy.data.materials.get('fur.' + name) or hm.fur('fur.' + name)); m = o.modifiers.new('follow', 'NODES'); m.node_group = fur_nodes(go); return o
def pattern(f, make):
    if not os.path.exists(f):
        q = make(); tmp = f'{f}.{os.getpid()}.npz'; np.savez(tmp, **q)
        try: os.replace(tmp, f)
        except OSError: pass
    q = np.load(f)
    if 'near4' not in q.files: q.close(); os.remove(f); return pattern(f, make)          # made by an older version
    return {k: q[k] for k in q.files}
def reins(rig, name, sk, H, R, rsk, f, frames):
    """The rider's end of the reins goes to his left hand, wherever it is"""
    for o in rig.children:
        if o.type != 'MESH' or 'reins' not in o.name: continue
        me = o.data; v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3).astype(float); ok = np.isfinite(v).all(1); v = np.nan_to_num(v); W = np.zeros((len(v), len(sk.names))); gi = [sk.names.index(g.name) if g.name in sk.names else -1 for g in o.vertex_groups]
        for x in me.vertices:
            for g in x.groups:
                if gi[g.group] >= 0: W[x.index, gi[g.group]] = g.weight
        f = f.replace('_reins', f'_{digest(v, W)[:4]}_reins')
        if os.path.exists(f): [o.modifiers.remove(m) for m in list(o.modifiers) if m.type == 'ARMATURE']; cached(o, f); o.modifiers.move(len(o.modifiers) - 1, 0); continue
        W[W.sum(1) < 1e-6, 0] = 1; P = cs.skin(H, sk, v, W); x1 = v[ok, 0].min(); x0 = 1.05 * v[ok, 0].max() / 1.38; end = v[ok & (v[:, 0] < x1 + .02)].mean(0); w = np.clip((x0 - v[:, 0]) / max(.1, x0 - x1 - .02), 0, 1) ** 1.6; We = W[np.argmin(np.where(ok, v[:, 0], 9))][None]; E = cs.skin(H, sk, end[None], We)[:, 0]
        M = R[:, rsk.names.index('hand.L')]; q = (np.array(rsk.rest['fing1.L']) - np.array(rsk.rest['hand.L'])) * .9; G = M[:, :3, 3] + np.einsum('fab,b->fa', M[:, :3, :3], q); D = G - E; far = np.linalg.norm(D, axis=1); D = D * clamp((.78 - far) / .22)[:, None]; lat = H[:, sk.names.index('neck.001'), :3, 1]; Dl = (D * lat).sum(1, keepdims=True) * lat; P = P + (D - Dl)[:, None] * w[None, :, None] + Dl[:, None] * (np.clip((w ** .625 - .62) / .38, 0, 1) ** 1.5)[None, :, None]; pc2(f, P)
        [o.modifiers.remove(m) for m in list(o.modifiers) if m.type == 'ARMATURE']; m = cached(o, f); o.modifiers.move(len(o.modifiers) - 1, 0); o.matrix_parent_inverse.identity(); print(f'    reins {name}: hand {np.median(far):.2f} m from the resting end', flush=True)
def plates(rig, name, sk, H, f):
    """The neck plates: every plate is stiff and hinged to the next one on the crest, as on the real thing. So the rows turn against each other around the crest and their wings slide over one another"""
    for o in rig.children:
        if o.type != 'MESH' or 'hinge' not in o: continue
        me = o.data; v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3).astype(float); k = np.empty(len(v), np.float32); me.attributes['plate'].data.foreach_get('value', k); k = k.astype(int); C = np.array(o['hinge']).reshape(-1, 3); u = np.array(o['hingeu']); f = f.replace('_plates', f'_{digest(v, C)[:4]}_plates')
        if not os.path.exists(f):
            NB = [sk.names.index(b) for b in ('spine.006', 'neck.001', 'neck.002', 'neck.003', 'neck.004')]; W = np.zeros((len(u), len(sk.names))); x = np.clip(u - .5, 0, 4); i = np.minimum(3, x.astype(int)); q = x - i; q = q * q * (3 - 2 * q); W[np.arange(len(u)), np.array(NB)[i]] = 1 - q; W[np.arange(len(u)), np.array(NB)[i + 1]] += q; c = cs.skin(H, sk, C, W); lat = cs.skin(H, sk, np.tile([0, 1., 0], (len(u), 1)), W, True)
            def fr(p, l): a = unit(p[:, 1:] - p[:, :-1]); b = l[:, 1:] + l[:, :-1]; b = unit(b - (b * a).sum(-1, keepdims=True) * a); return np.stack([a, b, np.cross(a, b)], -1), (p[:, 1:] + p[:, :-1]) / 2
            R1, m1 = fr(c, lat); R0, m0 = fr(C[None], np.tile([0, 1., 0], (1, len(u), 1))); R = R1 @ np.swapaxes(R0, -1, -2); P = np.zeros((len(H), len(v), 3), np.float32)
            for i in range(len(u) - 1): j = k == i; P[:, j] = np.einsum('fab,nb->fna', R[:, i], v[j] - m0[0, i]) + m1[:, i, None]
            pc2(f, P)
            for r in [r for r in rig.children if r.type == 'MESH' and 'reins' in r.name and r.modifiers.get('cache')]: over_plates(r, o, v, R, m1, m0[0])
        [o.modifiers.remove(m) for m in list(o.modifiers) if m.type == 'ARMATURE']; cached(o, f); o.modifiers.move(len(o.modifiers) - 1, 0); o.matrix_parent_inverse.identity()
def over_plates(r, o, v, R, m1, m0):
    """The reins lie on the neck plates, never in them: every point is looked at from the plate it is next to and moved outward if it is too deep"""
    g = r.modifiers['cache'].filepath
    with open(g, 'rb') as h: head = h.read(32); n, F = struct.unpack('<12siiffi', head)[2], struct.unpack('<12siiffi', head)[5]; P = np.frombuffer(h.read(), '<f4').reshape(F, n, 3).astype(float)
    t = BVHTree.FromPolygons(v.tolist(), [tuple(p.vertices) for p in o.data.polygons]); hp = np.array(o['hinge']).reshape(-1, 3); ax = unit(hp[1:] - hp[:-1]); L = np.linalg.norm(hp[1:] - hp[:-1], axis=1); X = np.arange(0, n - n % 7, 7)
    for f_ in range(F):
        C = P[f_, :n - n % 7].reshape(-1, 7, 3).mean(1); q = np.stack([(C - m1[f_, i]) @ R[f_, i] + m0[i] for i in range(len(m0))]); a = np.abs(((q - m0[:, None]) * ax[:, None]).sum(-1)) / L[:, None]; k = a.argmin(0); need = np.zeros(len(C)); D = np.zeros_like(C)
        for j in range(len(C)):
            i = k[j]
            if a[i, j] > 1.1: continue
            up = np.cross(ax[i], [0, 1., 0]); up = up * np.sign(up[2]); p = q[i, j]; al = (p - m0[i]) @ ax[i]; c = m0[i] + ax[i] * al - up * .17; d = p - c; d = d - (d @ ax[i]) * ax[i]; rr = np.linalg.norm(d); d = d / max(1e-6, rr); h = t.ray_cast((c + d * .6).tolist(), (-d).tolist(), .55)
            if h[0] is not None and d @ up > -.3: need[j] = max(0, .6 - h[3] + .010 - rr); D[j] = R[f_, i] @ d
        for z in ((0, len(C) // 2), (len(C) // 2, len(C))):
            e = need[z[0]:z[1]]; w = e.copy()
            for _ in range(14): x = w.copy(); x[1:-1] = (w[:-2] + w[2:]) / 2; w = np.maximum(x * (np.arange(len(x)) < len(x) - 1), e)
            dd = D[z[0]:z[1]]; ok = np.nonzero(np.linalg.norm(dd, axis=1) > .5)[0]
            if len(ok): dd = dd[ok[np.abs(np.arange(len(dd))[:, None] - ok[None]).argmin(1)]]; dd = unit(cs.smooth1(dd, 6, 0)); P[f_, X[z[0]]:X[z[1] - 1] + 7] += np.repeat(dd * np.minimum(w, .16)[:, None], 7, 0)
    pc2(g, P)
def near(n, H, sk):
    """Smallest distance of the camera to the horse, scaled to a 35 mm lens"""
    M, lens = camera(n); return float(np.min(np.linalg.norm(M[:, :3, 3] - H[:, sk.names.index('spine.004'), :3, 3], axis=1)) * 35 / lens)
def add(ctx):
    os.makedirs(DIR, exist_ok=True); T, n, look = ctx['T'], ctx['n'], ctx['look']; jobs = []; ver = VER; col = bl.coll('soft')
    for name, rider in (('whiteHorse', 'white'), ('darkHorse', 'dark')):
        if name not in ctx['rigs'] or not T.d['v/' + name].any(): continue
        b = body_of(ctx['rigs'][name], name)
        if not b: continue
        o, v, t, W, bf = b; sk = skel.ACTORS[name]; H = cs.mend(T.d['a/' + name]); R = T.d.get('a/' + rider); R = R if R is None else cs.mend(R); rig = ctx['rigs'][name]; ov = parts(rig, name, 'saddle', 'peytral'); sc = parts(rig, name, 'scabbard'); st = next((list(c['caps']) for c in rig.children if 'stirrups' in c.name and c.get('caps')), None); pk = digest(ver, bf, SETS[name], ov[0] if ov else '', sc[0] if sc else '', st or ''); key_ = digest(pk, H.round(4), R.round(3) if R is not None else ''); body = cs.Body(sk, v, t, W); over = (BVHTree.FromPolygons(ov[0].tolist(), ov[1].tolist()), ov[1], ov[2]) if ov else None; jobs.append(dict(name=name, pk=pk, rider=rider, sk=sk, H=H, R=R, f=f'{DIR}/{n:02d}_{name}_{key_}', body=body, q=pattern(f'{PATS}/{name}_{pk}_pattern.npz', lambda: cs.covering(body, over=over, **SETS[name])), sc=sc, st=st, skin=(o, f'{PATS}/{name}_{pk}_hide5.npy'), S=cs.strands(body, name[:-5]), d=near(n, H, sk)))
    def bake(j):
        if os.path.exists(j['f'] + '_cloth.pc2') and os.path.exists(j['f'] + '_hair.pc2'): return
        t0 = time.time(); body, H, R, sk = j['body'], j['H'], j['R'], j['sk']; lead = cs.before(H, sk); X = cs.extend(H, lead); dts = clock(n, X, cs.WARM); C = cs.riders_legs(cs.extend(R, lead), skel.ACTORS[j['rider']], X, sk) if R is not None else np.full((len(X), 1, 8), 500.); C = np.concatenate([C, cs.stick(body, X, j['sc'][0], j['sc'][2])], 1) if j['sc'] else C; C = np.concatenate([C, cs.rods(body, X, j['st'])], 1) if j['st'] else C; sph = body.spheres(skip=('jaw', 'r_hoof', 'f_hoof'))
        h = pool.submit(lambda: pc2(j['f'] + '_hair.pc2', cs.rails(cs.run_hair(j['S'], body, X, sph, REAL.get(n, 0), dts=dts)[cs.WARM:], j['S']))); P = cs.run_cloth(j['q'], body, X, C, sph, REAL.get(n, 0), dts=dts)[cs.WARM:]; P = cs.even(P, j['q']); P = cs.folds(P, j['q'], H, sk, dts[cs.WARM:], .55 if n == 23 else 0.); (pc2(j['f'] + '_cord.pc2', cs.cord(P, j['q'])) if 'cord_i' in j['q'] else None); pc2(j['f'] + '_cloth.pc2', P); h.result(); [tidy(f"{DIR}/{n:02d}_{j['name']}_*_{k}") for k in ('cloth', 'cord', 'hair', 'reins', 'plates')]; print(f"    baked {j['name']}: {time.time() - t0:.1f} s", flush=True)
    with ThreadPoolExecutor(2) as pool, ThreadPoolExecutor(2) as two: list(two.map(bake, jobs))
    sway(ctx); mud = MUD(n)
    for j in jobs:
        name, d = j['name'], j['d']; kind = name[:-5]; (reins(ctx['rigs'][name], name, j['sk'], j['H'], j['R'], skel.ACTORS[j['rider']], j['f'] + '_reins.pc2', ctx['frames']) if j['R'] is not None else None); plates(ctx['rigs'][name], name, j['sk'], j['H'], j['f'] + '_plates.pc2'); npts = 3 * sum(q['p'].shape[0] * q['p'].shape[1] for q in j['S']); c = cloth_object(name, j['q'], j['f'] + '_cloth.pc2', col, MATS[name](), 0 if look or d > 45 else 1 if d > 6 else 2); h = hair_object(name, j['S'], kind, j['f'] + '_hair.pc2', npts, col, HAIR[kind](), .35 if look else 1. if d < 12 else .5 if d < 40 else .25, .0007 if d < 12 else .0010 if d < 40 else .0018); c['mud'] = mud; [o.__setitem__('mud', mud) for o in ctx['rigs'][name].children if o.type == 'MESH']; hide_skin(j['skin'][0], j['q'], j['skin'][1]); soft = [c, h]; cd = cord_object(name, j['q'], j['f'] + '_cord.pc2', col, cloth_look.gold_cord()) if 'cord_i' in j['q'] else None; [(o.__setitem__('mud', mud), soft.append(o)) for o in (cd,) if o]
        if not look and d < 16:
            t0 = time.time(); w = fur(name, ctx['rigs'][name], j['skin'][0], j['sk'], f"{PATS}/{name}_{j['pk']}_fur{FURV}.npz", np.union1d(np.load(j['skin'][1]), np.load(j['skin'][1].replace('_hide', '_bare'))), col, 1. if d < 5 else .6 if d < 9 else .35, .00021 if d < 5 else .00030 if d < 9 else .00042); w['mud'] = mud; soft.append(w); print(f"    fur {name}: {len(w.data.curves)} strands, distance {d:.1f}, {time.time() - t0:.1f} s", flush=True)
        ctx['show'](soft, T.d['v/' + name], ctx['frames'])
SWAY = {'white.plume': ('head', 4.2, .22, 1.7, .55), 'white.bowtails': ('uarm.R', 2.4, .22, 1.3, .8), 'white.helmethair': ('head', 2.6, .28, 1.5, .55), 'dark.plume': ('head', 6., .25, 2., .3), 'lady.hair': ('head', 2.2, .4, 1.6, .5)}      # object: (bone, own swings per second, damping, how the bend grows toward the tip, how much the air pulls)
def sway(ctx):
    """Plume, tails of the bow, hair under the helmet: they bend behind the movement and swing back. Shape keys x, y, z with values from a damped pendulum."""
    T = ctx['T']
    for full, (bone, hz, damp, power, pull) in SWAY.items():
        name = full.split('.')[0]; rig = ctx['rigs'].get(name)
        for o in (rig.children if rig else ()):
            if o.type != 'MESH' or o.name.split('.0')[0] != full or o.data.shape_keys: continue
            sk = skel.ACTORS[name]; M = cs.mend(T.d['a/' + name])[:, sk.names.index(bone)]; v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', v); v = v.reshape(-1, 3); ok = np.isfinite(v).all(1); top = 'plume' in full; z = v[ok, 2]; root = np.array([0, 0, z.min()]) if top else np.array([0, 0, z.max()]); root[:2] = v[ok][np.argsort(abs(z - root[2]))[:max(8, len(z) // 60)], :2].mean(0); d = np.linalg.norm(np.nan_to_num(v) - root, axis=1); L = np.percentile(d, 98); tip = v[ok][d[ok] > .8 * L].mean(0); w = clamp(d / L, 0, 1.15) ** power
            X = M[:, :3, 3] + M[:, :3, :3] @ ((tip - sk.raw[bone]) * sk.size.get(bone, (1, 1, 1))); H_ = T.d.get('a/whiteHorse' if 'white' in name else 'a/darkHorse'); ps = clock(T.n, cs.mend(H_)) if H_ is not None and T.n in REAL else np.full(len(X), 1 / FPS); vel = np.gradient(X, axis=0) / ps[:, None]; k = (2 * np.pi * hz) ** 2; down = np.array([0, 0, -9.81]) * (.25 if top else 1.); rest_down = np.array([0, 0, -9.81]) * (.25 if top else 1.); y = np.zeros(3); u = np.zeros(3); D = []; g = np.random.default_rng(len(full)); acc = np.gradient(vel, axis=0) / ps[:, None]; acc = cs.smooth1(acc, 2, 0)
            for i in [0] * 40 + list(range(len(X))):
                dt = ps[i] / 12
                for s_ in range(12): t = (i + s_ / 12) / FPS; wind = np.array([.5, .8, 0]) - vel[i] * (1 + .25 * np.sin(23 * t) + .2 * np.sin(37 * t + 1)); pullf = wind * np.linalg.norm(wind) * pull * .55; pullf *= min(1, 60 / max(1e-6, np.linalg.norm(pullf))); g_eff = down - M[i, :3, :3] @ rest_down; a = -k * y - 2 * damp * np.sqrt(k) * u - acc[i] * .8 + pullf + g_eff; u = u + a * dt; y = y + u * dt
                n_ = np.linalg.norm(y); D.append(y * min(1, .42 * L / max(1e-6, n_)))
            D = np.array(D[40:]); loc = np.einsum('fba,fb->fa', M[:, :3, :3], D); o.shape_key_add(name='Basis', from_mix=False); ks = o.data.shape_keys
            for a in range(3):
                b = o.shape_key_add(name='sway_' + 'xyz'[a], from_mix=False); q = v.copy(); q[:, a] += w; b.data.foreach_set('co', q.ravel()); b.slider_min, b.slider_max = -2, 2; ctx['curves'](ks, f'key_blocks["{b.name}"].value', loc[:, a], ctx['frames'])
MUD = lambda n: .06 if n < 9 else .32 if n < 11 else .50 if n < 14 else .55 if n < 20 else .75       # the dirt of the day climbs up the horses
MATS = {'whiteHorse': cloth_look.white, 'darkHorse': cloth_look.dark}; HAIR = {'white': cloth_look.white_hair, 'dark': cloth_look.dark_hair}
SETS = {'whiteHorse': dict(scallop=.24), 'darkHorse': dict(collar_=.055, hem=.64, fold=.32, amp=.066, mass_=1.2, slits=((-.20, 1.25), (.16, 1.25)), high=.26, seed=4)}
