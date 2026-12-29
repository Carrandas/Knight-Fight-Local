"""Objects and materials for the ladies: Blender side helpers."""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from lady_body import *
import bl
# ---------- meshes ----------
def obj(name, V, F, col, mat=None, smooth=True, attrs=None, uv=None, mats=None, midx=None):
    """Fast mesh from arrays. F: (n,4) or list; attrs: name -> per point values (1 or 3 wide); uv: per point (n,2)"""
    V = np.asarray(V, np.float32); m = bpy.data.meshes.new(name); m.vertices.add(len(V)); m.vertices.foreach_set('co', V.ravel()); F = [list(dict.fromkeys(f)) for f in (F.tolist() if isinstance(F, np.ndarray) else F)]; n = np.array([len(f) for f in F]); L = np.concatenate(F) if len(F) else np.zeros(0, int); m.loops.add(len(L)); m.loops.foreach_set('vertex_index', L); m.polygons.add(len(F)); m.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(n)[:-1]]))
    m.update(calc_edges=True); m.polygons.foreach_set('use_smooth', np.full(len(F), smooth)); [attr(m, k, v) for k, v in (attrs or {}).items()]
    if uv is not None: q = m.uv_layers.new(name='UVMap'); q.data.foreach_set('uv', np.asarray(uv, np.float32)[L].ravel())
    for x in (mats or ([mat] if mat else [])): m.materials.append(x)
    if midx is not None: m.polygons.foreach_set('material_index', np.asarray(midx, int))
    o = bpy.data.objects.new(name, m); col.objects.link(o); return o
def attr(m, k, v):
    v = np.asarray(v, np.float32); a = m.attributes.new(k, 'FLOAT' if v.ndim == 1 else 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('value' if v.ndim == 1 else 'vector', v.ravel())
def setw(o, rig, names, M):
    """Weights fast: points with the same rounded weight in one go"""
    M = np.asarray(M, float); M = np.where(M < .01, 0, M); M = M / np.maximum(1e-9, M.sum(1, keepdims=True)); o.vertex_groups.clear(); Q = np.round(M * 100).astype(int)
    for i, b in enumerate(names):
        q = Q[:, i]; 
        if not q.any(): continue
        g = o.vertex_groups.new(name=b); order = np.argsort(q, kind='stable'); s = q[order]
        for k in np.unique(s[s > 0]): g.add(order[np.searchsorted(s, k):np.searchsorted(s, k, 'right')].tolist(), k / 100, 'REPLACE')
    return bl.follow(o, rig)
def one(o, rig, bone): return setw(o, rig, [bone], np.ones((len(o.data.vertices), 1)))
def keys(o, D):
    """Shape keys: name -> points"""
    o.shape_key_add(name='Basis', from_mix=False)
    for k, V in D.items(): b = o.shape_key_add(name=k, from_mix=False); b.data.foreach_set('co', np.asarray(V, np.float32).ravel()); b.value = 0; b.slider_max = 1.5
def grid(n, m, wrap=False):
    """Faces of a sheet of n rows and m columns"""
    c = np.arange(m if wrap else m - 1); i, j = np.meshgrid(np.arange(n - 1), c, indexing='ij'); j2 = (j + 1) % m; return np.stack([i * m + j, i * m + j2, (i + 1) * m + j2, (i + 1) * m + j], -1).reshape(-1, 4)
def tube(P, r, n=8, closed=False, up=(0, 0, 1)):
    """Round tube along points P with radius r (number or per point)"""
    P = np.asarray(P, float); T = np.gradient(P, axis=0) if not closed else np.roll(P, -1, 0) - np.roll(P, 1, 0); T = unit(T); r = np.broadcast_to(r, (len(P),)); N = np.zeros_like(P); u = np.array(up, float); u = u if abs(u @ T[0]) < .95 else np.array([1., 0, 0]); 
    for i in range(len(P)): u = unit(u - (u @ T[i]) * T[i]); N[i] = u
    B = np.cross(T, N); q = np.linspace(0, 2 * np.pi, n, endpoint=False); V = (P[:, None] + r[:, None, None] * (np.cos(q)[None, :, None] * N[:, None] + np.sin(q)[None, :, None] * B[:, None])).reshape(-1, 3); F = grid(len(P), n, True)
    if closed: a = (len(P) - 1) * n + np.arange(n); b = np.arange(n); F = np.concatenate([F, np.stack([a, np.roll(a, -1), np.roll(b, -1), b], 1)])
    return V, F
def ball(c, r, n=14, m=20, sq=(1, 1, 1)): u = np.linspace(0, np.pi, n); v = np.linspace(0, 2 * np.pi, m, endpoint=False); V = np.stack([np.outer(np.sin(u), np.cos(v)), np.outer(np.sin(u), np.sin(v)), np.outer(np.cos(u), np.ones(m))], -1).reshape(-1, 3) * r * np.array(sq) + c; return V, grid(n, m, True)[:, ::-1]
def join(parts):
    V, F, k = [], [], 0
    for v, f in parts: V.append(v); F.append(np.asarray(f) + k); k += len(v)
    return np.concatenate(V), np.concatenate(F)
def bvh(V, F): return BVHTree.FromPolygons([tuple(v) for v in V], [tuple(dict.fromkeys(f)) for f in (F.tolist() if isinstance(F, np.ndarray) else F)])
def ray(B, p, d, far=1.):
    h = B.ray_cast(Vector(p), Vector(d), far); return (np.array(h[0]), np.array(h[1])) if h[0] is not None else (None, None)
def spread(V, F, M, P):
    """Weights (or any point values) of the nearest place on a mesh for points P"""
    from mathutils.kdtree import KDTree
    t = KDTree(len(V)); [t.insert(v, i) for i, v in enumerate(V)]; t.balance(); I, D = [], []
    for p in P: q = t.find_n(p, 4); I.append([x[1] for x in q]); D.append([x[2] for x in q])
    I = np.array(I); w = 1 / (np.array(D) + 1e-4) ** 2; w /= w.sum(1, keepdims=True); return (M[I] * w[..., None]).sum(1)
# ---------- strands: a mesh of edges that carries bones and shape keys, and a hair object that turns it into curves (hair can only be drawn from a Curves object) ----------
def strand_nodes(name, mat, src):
    g = bpy.data.node_groups.new('strands.' + name, 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); N = g.nodes; i, o = N.new('GeometryNodeObjectInfo'), N.new('NodeGroupOutput'); i.transform_space = 'ORIGINAL'; i.inputs['Object'].default_value = src; c = N.new('GeometryNodeMeshToCurve'); r = N.new('GeometryNodeSetCurveRadius'); a = N.new('GeometryNodeInputNamedAttribute'); a.data_type = 'FLOAT'; a.inputs[0].default_value = 'r'; s = N.new('GeometryNodeSetMaterial'); s.inputs['Material'].default_value = mat
    L = g.links.new; L(i.outputs['Geometry'], c.inputs[0]); L(c.outputs[0], r.inputs[0]); L(a.outputs[0], r.inputs['Radius']); L(r.outputs[0], s.inputs[0]); L(s.outputs[0], o.inputs[0]); return g
def strands(name, S, r, col, mat, tint=None):
    """S: list of (hairs, points, 3); r: root radius; thins toward the tip"""
    V, E, R, T, H, k = [], [], [], [], [], 0; rng = np.random.default_rng(5)
    for j, s in enumerate(S):
        n, m = s.shape[:2]; V.append(s.reshape(-1, 3)); i = k + np.arange(n * m).reshape(n, m); E.append(np.stack([i[:, :-1], i[:, 1:]], -1).reshape(-1, 2)); t = np.linspace(0, 1, m); rr = r[j] if isinstance(r, (list, tuple)) else r; R.append(np.tile(rr * (1 - .75 * t ** 3), n)); T.append(np.tile(t, n)); H.append(np.repeat(rng.random(n) if tint is None else tint[j], m)); k += n * m
    V, E, R, T, H = map(np.concatenate, (V, E, R, T, H)); m = bpy.data.meshes.new(name); m.vertices.add(len(V)); m.vertices.foreach_set('co', V.astype(np.float32).ravel()); m.edges.add(len(E)); m.edges.foreach_set('vertices', E.ravel()); m.materials.append(mat); [attr(m, a, b) for a, b in (('r', R), ('t', T), ('tint', H))]; o = bpy.data.objects.new(name, m); col.objects.link(o); h = bpy.data.objects.new(name + '.hair', bpy.data.hair_curves.new(name + '.hair')); h.data.materials.append(mat); col.objects.link(h); q = h.modifiers.new('strands', 'NODES'); q.node_group = strand_nodes(name, mat, o); return o, V
# ---------- materials ----------
class Mat:
    """Small helper to write shader nodes in one line"""
    def __init__(s, name): s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear(); s.out = s.t.nodes.new('ShaderNodeOutputMaterial')
    def n(s, kind, out=0, props=None, **i):
        q = s.t.nodes.new('ShaderNode' + kind); [setattr(q, k, v) for k, v in (props or {}).items()]
        for k, v in i.items():
            k = k.replace('_', ' '); a = q.inputs[int(k[1:])] if k[0] == 'i' and k[1:].isdigit() else q.inputs[k]
            if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, a)
            else: a.default_value = (*v, 1) if hasattr(a.default_value, '__len__') and len(a.default_value) == 4 and len(v) == 3 else v
        return q.outputs[out]
    def attr(s, name, out='Fac'): q = s.t.nodes.new('ShaderNodeAttribute'); q.attribute_name = name; return q.outputs[out]
    def math(s, op, a, b=0., c=0.): return s.n('Math', props={'operation': op}, i0=a, i1=b, i2=c)
    def mix(s, f, a, b, mode='MIX'):
        q = s.t.nodes.new('ShaderNodeMix'); q.data_type = 'RGBA'; q.blend_type = mode; q.clamp_factor = True
        for k, v in ((0, f), (6, a), (7, b)):
            if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, q.inputs[k])
            else: q.inputs[k].default_value = (*v, 1) if k else v
        return q.outputs[2]
    def ramp(s, f, lo, hi, a=0., b=1.): return s.n('MapRange', props={'interpolation_type': 'SMOOTHSTEP'}, Value=f, From_Min=lo, From_Max=hi, To_Min=a, To_Max=b)
    def noise(s, vec, scale, detail=3., rough=.5, out=0): return s.n('TexNoise', out, Vector=vec, Scale=scale, Detail=detail, Roughness=rough)
    def bump(s, h, dist, strength=1., normal=None): return s.n('Bump', Height=h, Distance=dist, Strength=strength, **({'Normal': normal} if normal else {}))
    def end(s, shader, color=(.6, .5, .4)): s.t.links.new(shader, s.out.inputs[0]); s.m.diffuse_color = (*color, 1); return s.m
def skin_material(name, P):
    M = Mat(name); p = M.attr('rest', 'Vector'); base = M.mix(M.ramp(M.noise(p, 38, 5, .6), .35, .68), np.array(P['skin']) * [1.05, 1.06, 1.06], np.array(P['skin']) * [1.0, .84, .78]); mot = P.get('mottle', 0.); base = M.mix(M.ramp(M.noise(p, 95, 4, .62), .50, .72, 0, .55 * mot), base, np.array(P['skin']) * [.98, .74, .66]); base = M.mix(M.ramp(M.noise(p, 70, 3, .6), .52, .30, 0, .40 * mot), base, np.array(P['skin']) * [1.02, .98, .86]); base = M.mix(M.ramp(M.noise(p, 210, 3, .6), .52, .70, 0, .35 * mot), base, np.array(P['skin']) * [.94, .66, .58]); base = M.mix(M.math('MULTIPLY', M.attr('blush'), M.ramp(M.noise(p, 110, 4, .65), .20, .80, .70, 1.)), base, P['blush']); base = M.mix(M.attr('shade'), base, P['shade'])
    fr = M.n('TexVoronoi', Vector=p, Scale=P.get('frecksize', 330.)); base = M.mix(M.math('MULTIPLY', M.math('MULTIPLY', M.ramp(fr, .30, .12), M.ramp(M.noise(p, 90, 2), .42, .60)), M.math('MULTIPLY', M.attr('freckle'), P['freckle'])), base, np.array(P['skin']) * P.get('freckcolor', [.62, .45, .36]))
    sp2 = M.n('TexVoronoi', Vector=p, Scale=620.); base = M.mix(M.math('MULTIPLY', M.ramp(sp2, .35, .10), M.ramp(M.noise(p, 140, 3), .45, .7, 0, .20)), base, np.array(P['skin']) * [.86, .62, .55]); base = M.mix(M.ramp(M.noise(p, 420, 4, .7), .38, .70, 0, .22), base, np.array(P['skin']) * [.92, .74, .68]); base = M.mix(M.attr('line'), base, (.12, .055, .042)); base = M.mix(M.math('MULTIPLY', M.attr('browskin'), P.get('browpaint', .58)), base, np.array(P['skin']) * [.42, .38, .36])
    lipc = M.mix(M.ramp(M.noise(p, 260, 3), .3, .7), P['lip'], np.array(P['lip']) * [.82, .66, .68]); lip = M.math('MULTIPLY', M.attr('lips'), 1.); base = M.mix(M.ramp(lip, .25, .75), base, lipc); base = M.mix(M.attr('mole'), base, (.09, .035, .02)); base = M.mix(M.attr('inside'), base, P.get('mouthin', (.20, .035, .03))); base = M.mix(M.attr('nail'), base, np.array(P['skin']) * [1.30, 1.22, 1.30])
    pore = M.n('TexVoronoi', Vector=p, Scale=1500., props={'feature': 'SMOOTH_F1'}); fine = M.noise(p, 900, 5, .6); lines = M.n('TexVoronoi', Vector=p, Scale=700., props={'feature': 'DISTANCE_TO_EDGE'}); liph = M.n('TexNoise', Vector=M.n('Mapping', Vector=p, Scale=(300, 900, 90)), Scale=1., Detail=2.)
    h = M.math('ADD', M.math('MULTIPLY', M.ramp(pore, .0, .45), .55), M.math('ADD', M.math('MULTIPLY', fine, .5), M.math('MULTIPLY', M.ramp(lines, 0, .12), .10))); b = M.bump(h, .00022, P.get('pores', .55)); b = M.bump(M.noise(p, 260, 4, .6), .0007, P.get('uneven', .25), b); b = M.bump(M.math('MULTIPLY', liph, lip), .0006, .7, b)
    if P.get('wrinklemap'):
        sp = M.t.nodes.new('ShaderNodeSeparateXYZ'); M.t.links.new(p, sp.inputs[0]); q = M.n('CombineXYZ', X=M.math('MULTIPLY_ADD', sp.outputs[1], 5., .5), Y=M.math('MULTIPLY_ADD', sp.outputs[2], 1 / .26, (.17 - EYE[2]) / .26)); tx = M.t.nodes.new('ShaderNodeTexImage'); tx.image = P['wrinklemap']; tx.extension = 'CLIP'; tx.interpolation = 'Cubic'; M.t.links.new(q, tx.inputs[0]); fr = M.ramp(sp.outputs[0], .045, .065); wh = M.math('ADD', M.math('MULTIPLY', M.math('SUBTRACT', tx.outputs[0], .5), fr), .5); b = M.bump(wh, .0019, 1., b); base = M.mix(M.ramp(wh, .47, .25, 0, .22), base, np.array(P['skin']) * [.62, .42, .38])
    rough = M.math('ADD', M.ramp(M.noise(p, 120, 3), .3, .7, P['rough'][0], P['rough'][1]), M.math('MULTIPLY', lip, -.10)); rough = M.math('SUBTRACT', rough, M.math('MULTIPLY', M.attr('oil'), P.get('oil', .09))); rough = M.math('SUBTRACT', rough, M.math('MULTIPLY', M.attr('wet'), .28))
    s = M.n('BsdfPrincipled', Base_Color=base, Roughness=rough, IOR=1.42, Subsurface_Weight=1., Subsurface_Radius=P.get('ssr', (1., .42, .27)), Subsurface_Scale=P.get('sss', .0026), Normal=b, Coat_Weight=M.math('ADD', M.math('MULTIPLY', M.attr('wet'), .6), M.math('MULTIPLY', M.attr('oil'), .06)), Coat_Roughness=.22); return M.end(s, P['skin'])
def eye_materials(P):
    M = Mat('iris'); q = M.attr('polar', 'Vector'); sep = M.t.nodes.new('ShaderNodeSeparateXYZ'); M.t.links.new(q, sep.inputs[0]); r, y, z = sep.outputs; d = M.n('CombineXYZ', X=M.math('MULTIPLY', y, 9.), Y=M.math('MULTIPLY', z, 9.), Z=M.math('MULTIPLY', r, 1.3)); fib = M.noise(d, 2.2, 5, .65); f2 = M.noise(d, 5.5, 3, .6); c = M.mix(M.ramp(fib, .35, .68), np.array(P['iris']) * .45, P['iris']); c = M.mix(M.ramp(f2, .55, .75), c, np.array(P['iris']) * 1.7 + .03); c = M.mix(M.ramp(M.math('ADD', r, M.math('MULTIPLY', fib, .16)), .62, .40), c, P['iris_in']); c = M.mix(M.ramp(r, .78, 1.0), c, P['iris_ring']); c = M.mix(M.ramp(r, P.get('pupil', .33) + .025, P.get('pupil', .33)), c, (.002, .002, .002))
    v = M.noise(M.n('CombineXYZ', X=y, Y=z, Z=r), 5., 6, .7); white = M.mix(M.ramp(r, 1.1, 2.2), P.get('white', (.40, .375, .35)), (.36, .25, .21)); white = M.mix(M.ramp(z, .35, 1.25, 0, .55), white, (.20, .13, .11)); white = M.mix(M.math('MULTIPLY', M.ramp(M.math('ABSOLUTE', M.math('SUBTRACT', v, .5)), .022, .0), M.ramp(r, 1.15, 2., 0, .35)), white, (.55, .12, .09)); c = M.mix(M.ramp(z, .2, .95, 0, .55), c, (.01, .012, .012)); c = M.mix(M.ramp(r, .95, 1.15), c, white)
    ball_ = M.end(M.n('BsdfPrincipled', Base_Color=c, Roughness=.5, IOR=1.3, Specular_IOR_Level=.2, Subsurface_Weight=.25, Subsurface_Radius=(1., .5, .35), Subsurface_Scale=.002), P['iris'])
    M = Mat('cornea'); f = M.n('Fresnel', IOR=1.376); lp = M.t.nodes.new('ShaderNodeLightPath'); k = M.math('MULTIPLY', M.math('MULTIPLY', f, P.get('wet', 1.)), M.math('SUBTRACT', 1., lp.outputs['Is Shadow Ray'])); cor = M.end(M.n('MixShader', i0=k, i1=M.n('BsdfTransparent'), i2=M.n('BsdfGlossy', Roughness=.03)), (.9, .9, .9)); cor.surface_render_method = 'BLENDED'
    M = Mat('tear'); f = M.n('Fresnel', IOR=1.34); lp = M.t.nodes.new('ShaderNodeLightPath'); k = M.math('MULTIPLY', M.math('ADD', f, .06), M.math('SUBTRACT', 1., lp.outputs['Is Shadow Ray'])); tear = M.end(M.n('MixShader', i0=k, i1=M.n('BsdfTransparent'), i2=M.n('BsdfGlossy', Roughness=.06)), (.9, .9, .9)); M = Mat('caruncle'); p = M.attr('rest', 'Vector'); car = M.end(M.n('BsdfPrincipled', Base_Color=M.mix(M.ramp(M.noise(p, 700, 3), .3, .7), (.44, .20, .17), (.36, .15, .125)), Roughness=.22, IOR=1.4, Subsurface_Weight=.5, Subsurface_Scale=.0015, Coat_Weight=.5, Coat_Roughness=.08), (.5, .2, .17)); return ball_, cor, tear, car
def tooth_material(P):
    M = Mat('teeth'); p = M.attr('rest', 'Vector'); g = M.attr('gum'); c = M.mix(M.ramp(M.noise(p, 300, 3), .3, .7), P['teeth'], np.array(P['teeth']) * [.95, .90, .80]); c = M.mix(g, (.42, .13, .12), c); return M.end(M.n('BsdfPrincipled', Base_Color=c, Roughness=.22, IOR=1.5, Subsurface_Weight=.6, Subsurface_Radius=(1, .6, .4), Subsurface_Scale=.002, Normal=M.bump(M.noise(p, 700, 3), .0002, .3)), (.8, .75, .7))
def hair_material(name, light, dark, root=.55, rough=.30, gloss=.42, tip=None):
    M = Mat(name); t, h = M.attr('t'), M.attr('tint'); c = M.mix(M.ramp(h, .05, .95), dark, light); c = M.mix(M.ramp(t, .0, .22, root, 0), c, np.array(dark) * .8); c = c if tip is None else M.mix(M.math('MULTIPLY', M.ramp(t, .18, .85, 0, .75), M.ramp(h, -.2, .8, .35, 1.)), c, tip); s = M.n('BsdfHairPrincipled', props={'model': 'CHIANG', 'parametrization': 'COLOR'}, Color=c, Roughness=rough, Radial_Roughness=gloss, Coat=0., IOR=1.5, Random_Roughness=.2); s = s if tip is None else M.n('MixShader', i0=.42, i1=s, i2=M.n('BsdfDiffuse', Color=c)); return M.end(s, light)          # blond hair lives from many bounces of light; the film allows few, so part of it scatters at once
def gold_material(name='gold', color=(.62, .38, .13), rough=.32, wear=.5):
    M = Mat(name); p = M.n('TexCoord', 'Object'); n = M.noise(p, 180, 5, .65); d = M.noise(p, 45, 4); c = M.mix(M.ramp(d, .45, .75, 0, wear), color, np.array(color) * [.45, .38, .30]); return M.end(M.n('BsdfPrincipled', Base_Color=c, Metallic=1., Roughness=M.ramp(n, .3, .75, rough * .75, rough * 1.5), Normal=M.bump(M.noise(p, 420, 4), .0003, .35)), color)
def pearl_material(): M = Mat('pearl'); p = M.n('TexCoord', 'Object'); return M.end(M.n('BsdfPrincipled', Base_Color=M.mix(M.ramp(M.noise(p, 120, 2), .3, .7), (.80, .75, .68), (.74, .66, .62)), Roughness=.20, IOR=1.6, Subsurface_Weight=.4, Subsurface_Scale=.002, Coat_Weight=.6, Coat_Roughness=.08, Sheen_Weight=.2), (.8, .76, .7))
# ---------- embroidery: height and cover painted once, 32 cm by 4 cm ----------
def embroidery(kind='vine'):
    n = 'embroidery.' + kind; im = bpy.data.images.get(n)
    if im: return im
    W, H = 3072, 384; u, v = np.meshgrid((np.arange(W) + .5) / W * 8, (np.arange(H) + .5) / H, indexing='xy'); h = np.zeros((H, W)); un = lambda a: h.__setitem__(slice(None), np.maximum(h, a)); per = lambda x: (x + 4) % 8 - 4
    rope = lambda c, w: np.sqrt(np.clip(1 - ((v - c) / w) ** 2, 0, 1)) * (.75 + .25 * np.cos(2 * np.pi * (u * 14 + (v - c) / w * .5))); un(rope(.055, .04)); un(rope(.135, .022) * .8); un(rope(.945, .04)); un(rope(.865, .022) * .8)
    mid = .5 + .13 * np.sin(np.pi * u); un(np.sqrt(np.clip(1 - ((v - mid) / .016) ** 2 / (1 + .16), 0, 1)) * .8); th = lambda a: .82 + .18 * np.cos(a * 2 * np.pi)
    def leaf(cx, cy, ang, L, w): 
        x, y = per(u - cx), v - cy; a, b = x * np.cos(ang) + y * np.sin(ang), -x * np.sin(ang) + y * np.cos(ang); t = np.clip(a / L, 0, 1); hw = w * np.sin(np.pi * t ** .8) ** .8 + 1e-6; q = np.where((a > 0) & (a < L), np.clip(1 - (b / hw) ** 2, 0, 1), 0); un(np.sqrt(q) * th((np.abs(b) * .7 + a * .6) * 22) * np.where(np.abs(b) < .008, .55, 1))
    def flower(cx, cy, R):
        x, y = per(u - cx), v - cy; r, a = np.hypot(x, y), np.arctan2(y, x)
        for k in range(5): c = np.pi / 2 + k * 2 * np.pi / 5; px, py = x - np.cos(c) * R * .58, y - np.sin(c) * R * .58; aa, bb = px * np.cos(c) + py * np.sin(c), -px * np.sin(c) + py * np.cos(c); q = np.clip(1 - (aa / (R * .46)) ** 2 - (bb / (R * .37)) ** 2, 0, 1); un(np.sqrt(q) * th(np.arctan2(bb, aa + R * .7) * 7) * .95)
        un(np.sqrt(np.clip(1 - (r / (R * .2)) ** 2, 0, 1)) * 1.1)
    for i in range(4):
        flower(i * 2, .5, .24 if i % 2 == 0 else .17); s = 1
        for k, (du, sg) in enumerate(((.42, 1), (.62, -1), (.88, 1), (1.12, -1), (1.38, 1), (1.6, -1))): x = i * 2 + du; y = .5 + .13 * np.sin(np.pi * x); slope = np.arctan(.13 * np.pi * np.cos(np.pi * x)); leaf(x, y, slope + sg * .85, .22, .055); leaf(x + .05, y, slope + sg * 1.7, .13, .035)
    im = bpy.data.images.new(n, W, H, alpha=False, float_buffer=False, is_data=True); h = np.clip(h, 0, 1).astype(np.float32); px = np.ones((H, W, 4), np.float32); px[..., :3] = h[..., None]; im.pixels.foreach_set(px.ravel()); im.update(); im.pack(); return im
def cloth_material(name, color, color2=None, sheen=.25, rough=.75, weave=1., through=.12, gold=None, velvet=0., trim=None, seams=False, soft=.34):
    """Woven cloth; UV map 'UVMap': u metres along a trimmed edge, v 0..1 across the embroidery (outside 0..1: none)"""
    M = Mat(name); p = M.attr('rest', 'Vector'); lum = M.noise(p, 7, 4); c = M.mix(M.ramp(lum, .3, .7), np.array(color) * .96, np.array(color) * 1.04); thr = M.n('TexNoise', Vector=M.n('Mapping', Vector=p, Scale=(900, 900, 90)), Scale=1., Detail=2.); thw = M.n('TexNoise', Vector=M.n('Mapping', Vector=p, Scale=(110, 110, 1000)), Scale=1., Detail=2.); th = M.math('ADD', thr, thw); c = M.mix(M.ramp(th, .75, 1.3, 0, .40 * weave), c, np.array(color2 if color2 is not None else color) * .72); b = M.bump(th, .00018, .6 * weave); b = M.bump(M.noise(M.n('Mapping', Vector=p, Scale=(1, 1, .45)), 26, 4, .6), .006, soft, b); ro, me = rough, 0.
    if seams:
        sm = M.math('MINIMUM', M.math('ABSOLUTE', M.attr('seam1')), M.math('ABSOLUTE', M.attr('seam2'))); c = M.mix(M.ramp(sm, .0016, .0003, 0, .6), c, np.array(color) * .35); b = M.bump(M.ramp(sm, .0002, .0045), .0011, 1., b)
    cr = M.attr('crease'); c = M.mix(M.math('MULTIPLY', cr, .55), c, np.array(color) * .45)
    if gold is not None:
        uv = M.t.nodes.new('ShaderNodeUVMap'); uv.uv_map = 'UVMap'; sp = M.t.nodes.new('ShaderNodeSeparateXYZ'); M.t.links.new(uv.outputs[0], sp.inputs[0]); q = M.n('CombineXYZ', X=M.math('DIVIDE', sp.outputs[0], .32), Y=sp.outputs[1]); tx = M.t.nodes.new('ShaderNodeTexImage'); tx.image = embroidery(); M.t.links.new(q, tx.inputs[0]); on = M.math('MULTIPLY', M.math('GREATER_THAN', sp.outputs[1], .001), M.math('LESS_THAN', sp.outputs[1], .999)); h = M.math('MULTIPLY', tx.outputs[0], on); k = M.ramp(h, .18, .42); g = M.mix(M.ramp(h, .35, .95), np.array(gold) * .42, gold); c = M.mix(M.math('MULTIPLY', on, .35), c, np.array(color) * [.55, .62, .62] + [.02, .02, .0]); c = M.mix(k, c, g); me = M.math('MULTIPLY', k, .75); ro = M.math('SUBTRACT', rough, M.math('MULTIPLY', k, rough - .42)); b = M.bump(h, .0016, .9, b); b = M.bump(M.math('MULTIPLY', M.noise(p, 1500, 2), k), .0003, .6, b)
    s = M.n('BsdfPrincipled', Base_Color=c, Roughness=ro, Metallic=me, Sheen_Weight=sheen, Sheen_Roughness=.35 if velvet else .5, Sheen_Tint=np.array(color) ** .5 if not velvet else np.array(color) ** .45, Normal=b, Specular_IOR_Level=.35)
    if through: s = M.n('MixShader', i0=M.math('MULTIPLY', M.math('SUBTRACT', 1., me), through) if not isinstance(me, float) else through, i1=s, i2=M.n('BsdfTranslucent', Color=c, Normal=b))
    return M.end(s, color)
