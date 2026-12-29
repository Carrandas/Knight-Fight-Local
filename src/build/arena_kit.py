"""Mesh and material helpers of the arena (used by src/build/arena.py inside Blender)"""
import bpy, sys, os
import numpy as np
from common import *
import bl
def npmesh(name, V, F, col, mat, smooth=True, uv=None, **attr):
    """V (n,3); F: one index array (m,k) or a list of them; uv: per corner, in the order of the faces; attr: one value per vertex"""
    F = [np.asarray(f, np.int32) for f in (F if isinstance(F, (list, tuple)) else [F]) if len(f)]; m = bpy.data.meshes.new(name); m.vertices.add(len(V)); m.vertices.foreach_set('co', np.asarray(V, np.float32).ravel()); L = np.concatenate([f.ravel() for f in F]); m.loops.add(len(L)); m.loops.foreach_set('vertex_index', L); cnt = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in F]); m.polygons.add(len(cnt)); m.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int32)); m.update(calc_edges=True)
    m.polygons.foreach_set('use_smooth', np.full(len(cnt), smooth)); 
    if uv is not None: m.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(uv, np.float32).ravel())
    for k, v in attr.items(): m.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', np.broadcast_to(np.asarray(v, np.float32), (len(V),)).copy())
    if mat: m.materials.append(mat)
    o = bpy.data.objects.new(name, m); col.objects.link(o); return o
def inst(o, name, M, col):
    q = bpy.data.objects.new(name, o.data); q.matrix_world = Matrix(M); col.objects.link(q); return q
from mathutils import Matrix
# ---------- many planks in one mesh ----------
def _boxtop():
    S = np.array([(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]); P = np.repeat(S, 3, 0) * .9; ax = np.tile([0, 1, 2], 8); P[np.arange(24), ax] = np.repeat(S, 3, 0)[np.arange(24), ax]; k = lambda s, a: int(np.nonzero((S == s).all(1))[0][0]) * 3 + a; Q, T, A = [], [], []
    def fix(f): f = list(f); q = P[f]; n = np.cross(q[1] - q[0], q[2] - q[0]); return f if n @ q.mean(0) > 0 else f[::-1]
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for s in (-1, 1): Q.append(fix([k([s if i == a else (u if i == b else w) for i in range(3)], a) for u, w in ((-1, -1), (1, -1), (1, 1), (-1, 1))])); A.append(a)
        for u in (-1, 1):
            for w in (-1, 1): lo = [0] * 3; lo[a], lo[b], lo[c] = -1, u, w; hi = list(lo); hi[a] = 1; Q.append(fix([k(lo, b), k(hi, b), k(hi, c), k(lo, c)])); A.append(b)
    for s in S: T.append(fix([k(list(s), 0), k(list(s), 1), k(list(s), 2)]))
    return np.repeat(S, 3, 0), ax, np.array(Q), np.array(A), np.array(T)
BOX = _boxtop()
class Planks:
    """Collects boxes (length along the local X) and makes one mesh with bevelled edges, wood coordinates and a tone per plank"""
    def __init__(s, seed=0): s.c, s.h, s.r, s.t, s.rng = [], [], [], [], np.random.default_rng(seed)
    def add(s, c, size, R=None, tone=None, jit=0.):
        s.c.append(c); s.h.append(np.array(size) / 2); R = np.eye(3) if R is None else np.asarray(R); 
        if jit: R = R @ rot('x', s.rng.normal(0, jit)) @ rot('y', s.rng.normal(0, jit)) @ rot('z', s.rng.normal(0, jit))
        s.r.append(R); s.t.append(s.rng.random() if tone is None else tone); return s
    def beam(s, a, b, w, t, up=(0, 0, 1.), **k): a, b = np.array(a, float), np.array(b, float); d = b - a; return s.add((a + b) / 2, (np.linalg.norm(d), w, t), frame_from(d, up) if abs(unit(d) @ np.array(up)) < .99 else frame_from(d, [1., 0, 0]), **k)
    def run(s, a, b, w, t, up=(0, 0, 1.), piece=3., jit=.004, gap=.006, **k):
        """A long plank made of pieces"""
        a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); n = max(1, round(L / piece)); q = np.linspace(0, 1, n + 1); q[1:-1] += s.rng.uniform(-.15, .15, n - 1) / n
        for i in range(n): d = (b - a) / L * gap / 2; s.beam(a + (b - a) * q[i] + d, a + (b - a) * q[i + 1] - d, w, t, up, jit=jit / piece, **k)
        return s
    def build(s, name, col, mat, bevel=.006):
        S, ax, Q, A, T = BOX; c, h, R = np.array(s.c), np.array(s.h), np.array(s.r); n = len(c); b = np.minimum(bevel, h.min(1) * .5)[:, None, None]; loc = S[None] * (h[:, None] - b); I = np.arange(24); loc[:, I, ax] = S[I, ax] * h[:, ax]; V = np.einsum('nij,nkj->nki', R, loc) + c[:, None]
        off = s.rng.random((n, 2)) * 7; fuv = lambda F, a: np.stack([np.where(a[None, :, None] == 0, loc[:, F, 1] * .4, loc[:, F, 0]) * .5 + off[:, None, None, 0], np.where(a[None, :, None] == 2, loc[:, F, 1], np.where(a[None, :, None] == 1, loc[:, F, 2] + .37, loc[:, F, 2])) + off[:, None, None, 1]], -1)
        k = (np.arange(n) * 24)[:, None, None]; uv = np.concatenate([fuv(Q, A).reshape(-1, 2), fuv(T, np.full(len(T), 2)).reshape(-1, 2)]); return npmesh(name, V.reshape(-1, 3), [(Q[None] + k).reshape(-1, 4), (T[None] + k).reshape(-1, 3)], col, mat, False, uv, tone=np.repeat(s.t, 24))
def lathe(prof, n=24, at=(0, 0, 0), wave=None, close=True):
    """Turned shape around Z from (radius, height) points"""
    p = np.array(prof, float); q = np.linspace(0, 2 * np.pi, n, endpoint=False); r = p[:, 0][:, None] * np.ones(n) if wave is None else wave(p[:, 0][:, None], q[None], p[:, 1][:, None]); V = np.stack([r * np.cos(q), r * np.sin(q), np.repeat(p[:, 1][:, None], n, 1)], -1) + np.array(at); m = len(p); i = np.arange(m - 1)[:, None] * n; j = np.arange(n)[None]; j2 = (j + 1) % n
    return V.reshape(-1, 3), np.stack([i + j, i + j2, i + n + j2, i + n + j], -1).reshape(-1, 4)
def merge(parts):
    V, F, k = [], {}, 0
    for v, f in parts:
        V.append(np.asarray(v)); f = np.asarray(f); F.setdefault(f.shape[1], []).append(f + k); k += len(v)
    return np.concatenate(V), [np.concatenate(x) for x in F.values()]
def grid(nx, ny): i = np.arange(ny - 1)[:, None] * nx; j = np.arange(nx - 1)[None]; return np.stack([i + j, i + j + 1, i + nx + j + 1, i + nx + j], -1).reshape(-1, 4)
def pipes(P, R, n=6):
    """Tubes along point rows: P (m, k, 3), R (m, k)"""
    P, R = np.asarray(P, float), np.asarray(R, float); m, k = P.shape[:2]; d = unit(np.gradient(P, axis=1)); u = unit(np.cross(d, np.where(abs(d[..., 2:]) < .9, [0, 0, 1.], [1., 0, 0]))); w = np.cross(d, u); q = np.linspace(0, 2 * np.pi, n, endpoint=False); V = P[:, :, None] + R[:, :, None, None] * (np.cos(q)[:, None] * u[:, :, None] + np.sin(q)[:, None] * w[:, :, None]); a = (np.arange(m)[:, None, None] * k + np.arange(k - 1)[None, :, None]) * n; j = np.arange(n); j2 = (j + 1) % n; return V.reshape(-1, 3), np.stack([a + j, a + j2, a + n + j2, a + n + j], -1).reshape(-1, 4)
# ---------- node trees written as sums ----------
class S:
    """A socket you can calculate with"""
    def __init__(s, g, o): s.g, s.o = g, o
    def _m(s, op, *b): return s.g.math(op, s, *b)
    def __add__(s, b): return s._m('ADD', b)
    def __radd__(s, b): return s._m('ADD', b)
    def __sub__(s, b): return s._m('SUBTRACT', b)
    def __rsub__(s, b): return s.g.math('SUBTRACT', b, s)
    def __mul__(s, b): return s._m('MULTIPLY', b)
    def __rmul__(s, b): return s._m('MULTIPLY', b)
    def __truediv__(s, b): return s._m('DIVIDE', b)
    def __rtruediv__(s, b): return s.g.math('DIVIDE', b, s)
    def __pow__(s, b): return s._m('POWER', b)
    def __neg__(s): return s._m('MULTIPLY', -1.)
class Nodes:
    def __init__(s, tree, kind='Shader'): s.t, s.k = tree, kind
    def node(s, type, _in=None, **props):
        n = s.t.nodes.new(type)
        for k, v in props.items(): setattr(n, k, v)
        for k, v in (_in or {}).items():
            i = n.inputs[k]
            if isinstance(v, S): s.t.links.new(v.o, i)
            elif v is not None: i.default_value = v
        return n
    def math(s, op, *a, clamp=False):
        n = s.t.nodes.new('ShaderNodeMath'); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate(a):
            if isinstance(v, S): s.t.links.new(v.o, n.inputs[i])
            else: n.inputs[i].default_value = v
        return S(s, n.outputs[0])
    def sin(s, a): return s.math('SINE', a)
    def exp(s, a): return s.math('EXPONENT', a)
    def ss(s, a, b, x, lo=0., hi=1.): n = s.node('ShaderNodeMapRange', {0: x, 1: a, 2: b, 3: lo, 4: hi}, interpolation_type='SMOOTHSTEP'); return S(s, n.outputs[0])
    def lin(s, a, b, x, lo=0., hi=1.): n = s.node('ShaderNodeMapRange', {0: x, 1: a, 2: b, 3: lo, 4: hi}); return S(s, n.outputs[0])
    def attr(s, name, kind='GEOMETRY'): return S(s, s.node('ShaderNodeAttribute', attribute_name=name, attribute_type=kind).outputs['Fac'])
    def col(s, c): n = s.node('ShaderNodeRGB'); n.outputs[0].default_value = (*c, 1); return S(s, n.outputs[0])
    def mix(s, a, b, f, blend='MIX'):
        n = s.t.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'; n.blend_type = blend
        for i, v in ((0, f), (6, a), (7, b)):
            if isinstance(v, S): s.t.links.new(v.o, n.inputs[i])
            else: n.inputs[i].default_value = (*v, 1) if isinstance(v, tuple) and len(v) == 3 else v
        return S(s, n.outputs[2])
    def pos(s): return S(s, s.node('ShaderNodeNewGeometry').outputs['Position'])
    def obj(s): return S(s, s.node('ShaderNodeTexCoord').outputs['Object'])
    def uv(s): return S(s, s.node('ShaderNodeTexCoord').outputs['UV'])
    def scale(s, v, k, off=(0, 0, 0)): k = (k, k, k) if np.isscalar(k) else k; n = s.node('ShaderNodeMapping', {'Vector': v, 'Scale': k, 'Location': off}); return S(s, n.outputs[0])
    def xyz(s, v): n = s.node('ShaderNodeSeparateXYZ', {0: v}); return [S(s, o) for o in n.outputs]
    def vec(s, x, y, z): return S(s, s.node('ShaderNodeCombineXYZ', {0: x, 1: y, 2: z}).outputs[0])
    def noise(s, v, scale, detail=2., rough=.5): n = s.node('ShaderNodeTexNoise', {'Vector': v, 'Scale': scale, 'Detail': detail, 'Roughness': rough}); return S(s, n.outputs[0])
    def image(s, file, v, non=True, ext='REPEAT'):
        im = bpy.data.images.load(file, check_existing=True); im.colorspace_settings.name = 'Non-Color' if non else 'sRGB'; n = s.node('ShaderNodeTexImage', {'Vector': v}); n.image = im; n.extension = ext; q = s.node('ShaderNodeSeparateColor', {0: S(s, n.outputs[0])}); return S(s, n.outputs[0]), [S(s, o) for o in q.outputs]
    def bump(s, h, dist, strength=1., normal=None): return S(s, s.node('ShaderNodeBump', {'Height': h, 'Distance': dist, 'Strength': strength, **({'Normal': normal} if normal else {})}).outputs[0])
    def bsdf(s, **k): return S(s, s.node('ShaderNodeBsdfPrincipled', {a.replace('_', ' '): v for a, v in k.items()}).outputs[0])
    def mixs(s, a, b, f): n = s.node('ShaderNodeMixShader', {0: f, 1: a, 2: b}); return S(s, n.outputs[0])
    def haze(s, sh, far=2600.): d = S(s, s.node('ShaderNodeCameraData').outputs['View Distance']); return s.mixs(sh, S(s, s.node('ShaderNodeEmission', {0: (.36, .52, .80, 1), 1: .5}).outputs[0]), 1. - s.exp(d * (-1. / far)))
    def out(s, sh): s.t.links.new(sh.o, next(n for n in s.t.nodes if n.type == 'OUTPUT_MATERIAL').inputs[0])
def mat(name, look, make):
    """A material from a function make(Nodes) that returns the shader; look = plain colour for the grey looks"""
    m = bpy.data.materials.get(name)
    if m: return m
    m = bpy.data.materials.new(name); m.use_nodes = True; m.diffuse_color = (*look, 1); t = m.node_tree
    for n in list(t.nodes):
        if n.type != 'OUTPUT_MATERIAL': t.nodes.remove(n)
    g = Nodes(t); g.out(make(g)); return m
