"""Blender side of men.py: meshes with shape keys, materials, hair curves with their node trees; saves assets/actors/<who>_head.blend or king.blend and makes still pictures."""
import bpy, sys, os, math, faulthandler; faulthandler.enable()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
from mathutils import Matrix, Vector
import bl, skel
from common import ROOT
CACHE = os.environ.get('MEN_CACHE') or ROOT + '/cache/men'; TEX = os.environ.get('MEN_TEX') or ROOT + '/assets/actors/tex'; SCALE = dict(white=1.86 / 1.684, dark=2.0 / 1.684, king=1.80 / 1.684); TO = np.array([.122, 0, 1.574])
KEYS = 'smile worry blink wide brow_down brow_up jaw_open press sneer look_l look_r look_u look_d'.split()
class G:
    """Small helper for node trees"""
    def __init__(s, nt): s.nt = nt; s.x = 0
    def n(s, t, **k):
        o = s.nt.nodes.new(t); s.x += 160; o.location = (s.x % 2400, -(s.x // 2400) * 300)
        for a, v in k.items():
            if a.startswith('i_'): o.inputs[a[2:].replace('_', ' ')].default_value = v
            else: setattr(o, a, v)
        return o
    def l(s, a, b): s.nt.links.new(a, b); return b
    def val(s, x, sock):
        if hasattr(x, 'links') or hasattr(x, 'is_output'): s.nt.links.new(x, sock)
        else: sock.default_value = x
    def m(s, op, a, b=0., c=0., clamp=False): o = s.n('ShaderNodeMath', operation=op, use_clamp=clamp); [s.val(v, o.inputs[i]) for i, v in enumerate((a, b, c)) if i < len(o.inputs)]; return o.outputs[0]
    def v(s, op, a, b=(0, 0, 0), c=None, scale=None):
        o = s.n('ShaderNodeVectorMath', operation=op); s.val(a, o.inputs[0]); s.val(b, o.inputs[1]) if op not in ('NORMALIZE', 'LENGTH') and scale is None else None
        if scale is not None: s.val(scale, o.inputs['Scale'])
        return o.outputs['Value' if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else 'Vector']
    def mix(s, f, a, b, mode='MIX'): o = s.n('ShaderNodeMix', data_type='RGBA', blend_type=mode); s.val(f, o.inputs[0]); s.val(a, o.inputs[6]); s.val(b, o.inputs[7]); return o.outputs[2]
def mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); g = G(nt); out = g.n('ShaderNodeOutputMaterial'); return m, g, out
def image(f, data=False): i = bpy.data.images.load(f, check_existing=True); i.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; return i
def setk(b, k, v): b.inputs[k].default_value = v
# ---------- materials ----------
def skin(who):
    m, g, out = mat(who + '.skin'); p = g.n('ShaderNodeBsdfPrincipled'); uv = g.n('ShaderNodeUVMap', uv_map='UVMap'); tx = lambda n, d: g.n('ShaderNodeTexImage', image=image(f'{TEX}/{who}_{n}.png', d), interpolation='Linear'); col, hgt, msk = tx('color', 0), tx('height', 1), tx('mask', 1); [g.l(uv.outputs[0], t.inputs[0]) for t in (col, hgt, msk)]
    sep = g.n('ShaderNodeSeparateColor'); g.l(msk.outputs[0], sep.inputs[0]); at = lambda n: g.n('ShaderNodeAttribute', attribute_type='OBJECT', attribute_name=n).outputs['Fac']; sweat, cut = at('sweat'), at('cut'); C = col.outputs[0]; rough = sep.outputs[0]
    if who == 'white': f = g.m('MULTIPLY', sep.outputs[1], cut, clamp=True); C = g.mix(f, C, (.20, .012, .010, 1)); rough = g.m('SUBTRACT', rough, g.m('MULTIPLY', f, .22))
    mud = at('mud'); no = g.n('ShaderNodeTexNoise', i_Scale=70., i_Detail=6., i_Roughness=.6); tc = g.n('ShaderNodeTexCoord'); g.l(tc.outputs['Object'], no.inputs[0]); mm = g.m('MULTIPLY', g.m('MULTIPLY', g.m('SUBTRACT', no.outputs[0], .54), 14., clamp=True), mud); C = g.mix(mm, C, (.045, .028, .018, 1)); g.l(C, p.inputs['Base Color'])
    rough = g.m('SUBTRACT', rough, g.m('MULTIPLY', sweat, .10)); g.l(rough, p.inputs['Roughness'])
    # sweat: fine drops as relief under a wet coat
    vo = g.n('ShaderNodeTexVoronoi', i_Scale=420.); g.l(tc.outputs['Object'], vo.inputs[0]); nz = g.n('ShaderNodeTexNoise', i_Scale=38., i_Detail=2.); g.l(tc.outputs['Object'], nz.inputs[0]); drop = g.m('MULTIPLY', g.m('SUBTRACT', 1., g.m('MULTIPLY', vo.outputs[0], 2.6), clamp=True), g.m('MULTIPLY', g.m('SUBTRACT', nz.outputs[0], .5), 9., clamp=True), clamp=True); drop = g.m('POWER', drop, .5); wet = g.m('MULTIPLY', drop, sweat)
    rp = g.n('ShaderNodeAttribute', attribute_name='rest_position').outputs['Vector']; pv = g.n('ShaderNodeTexVoronoi', i_Scale=1150.); g.l(rp, pv.inputs[0]); ce = g.n('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE', i_Scale=1900.); wn = g.n('ShaderNodeTexNoise', i_Scale=500., i_Detail=2.); g.l(rp, wn.inputs[0]); g.l(g.v('ADD', rp, g.v('SCALE', g.v('SUBTRACT', wn.outputs['Color'], (.5, .5, .5)), scale=.0012)), ce.inputs[0]); area = g.n('ShaderNodeTexNoise', i_Scale=60., i_Detail=3.); g.l(rp, area.inputs[0]); k = dict(white=.8, dark=1.5, king=1.15)[who]; pit = g.m('MULTIPLY', g.m('SUBTRACT', 1., g.m('MULTIPLY', pv.outputs[0], 2.6), clamp=True), g.m('MULTIPLY', area.outputs[0], -.00011 * k)); cr = g.m('MULTIPLY', g.m('SUBTRACT', 1., g.m('MULTIPLY', ce.outputs[0], 9.), clamp=True), -.000030 * k)
    h = g.m('ADD', g.m('ADD', g.m('MULTIPLY', g.m('SUBTRACT', hgt.outputs[0], .5), .004), g.m('MULTIPLY', wet, .00022)), g.m('ADD', pit, cr)); bu = g.n('ShaderNodeBump', i_Strength=1., i_Distance=1.); g.l(h, bu.inputs['Height']); g.l(bu.outputs[0], p.inputs['Normal'])
    setk(p, 'Subsurface Weight', 1.); g.l(g.m('SUBTRACT', 1., g.m('MULTIPLY', sep.outputs[2], .85)), p.inputs['Subsurface Weight']) if who == 'white' else None; setk(p, 'Subsurface Radius', (1., .38, .20)); setk(p, 'Subsurface Scale', .0021 if who == 'white' else .0050); setk(p, 'IOR', 1.42); setk(p, 'Specular IOR Level', .5); setk(p, 'Coat Roughness', .22); setk(p, 'Coat IOR', 1.4); g.l(g.m('ADD', .04, g.m('MULTIPLY', sweat, g.m('ADD', .12, g.m('MULTIPLY', drop, .8))), clamp=True), p.inputs['Coat Weight']); g.l(bu.outputs[0], p.inputs['Coat Normal']); p.subsurface_method = 'RANDOM_WALK'; g.l(p.outputs[0], out.inputs[0]); return m
def simple(name, col, rough, spec=.5, attr=None, sss=0., coat=0.):
    m, g, out = mat(name); p = g.n('ShaderNodeBsdfPrincipled'); setk(p, 'Base Color', (*col, 1)); setk(p, 'Roughness', rough); setk(p, 'Specular IOR Level', spec); setk(p, 'Subsurface Weight', sss); setk(p, 'Subsurface Scale', .002); setk(p, 'Coat Weight', coat); setk(p, 'Coat Roughness', .08)
    if attr: a = g.n('ShaderNodeAttribute', attribute_name=attr); g.l(a.outputs['Color'], p.inputs['Base Color'])
    g.l(p.outputs[0], out.inputs[0]); return m
def eyemat(who):
    m, g, out = mat(who + '.eye'); p = g.n('ShaderNodeBsdfPrincipled'); t = g.n('ShaderNodeTexImage', image=image(f'{TEX}/{who}_eye.png')); g.l(t.outputs[0], p.inputs['Base Color']); setk(p, 'Roughness', .5); setk(p, 'Specular IOR Level', .15); setk(p, 'Subsurface Weight', .25); setk(p, 'Subsurface Scale', .0018); setk(p, 'Subsurface Radius', (1, .5, .35)); g.l(p.outputs[0], out.inputs[0]); return m
def wetmat(name, rough=.03, k=1.):
    """Clear and wet: lets light through, only mirrors. Cheap and never makes the iris black."""
    m, g, out = mat(name); tr = g.n('ShaderNodeBsdfTransparent'); gl = g.n('ShaderNodeBsdfAnisotropic') if False else g.n('ShaderNodeBsdfGlossy' if hasattr(bpy.types, 'ShaderNodeBsdfGlossy') else 'ShaderNodeBsdfAnisotropic'); gl.inputs['Roughness'].default_value = rough; fr = g.n('ShaderNodeFresnel', i_IOR=1.376); mx = g.n('ShaderNodeMixShader'); lp = g.n('ShaderNodeLightPath'); g.l(g.m('MULTIPLY', g.m('MULTIPLY', fr.outputs[0], k), g.m('SUBTRACT', 1., lp.outputs['Is Shadow Ray'])), mx.inputs[0]); g.l(tr.outputs[0], mx.inputs[1]); g.l(gl.outputs[0], mx.inputs[2]); g.l(mx.outputs[0], out.inputs[0]); return m
def manemat(name):
    """White's hair: dark roots, dark blond lengths, light tips; every lock its own depth and warmth"""
    m, g, out = mat(name); p = g.n('ShaderNodeBsdfHairPrincipled'); p.parametrization = 'COLOR'; hi = g.n('ShaderNodeHairInfo'); at = lambda n: g.n('ShaderNodeAttribute', attribute_name=n).outputs['Fac']; t = at('along'); step = lambda a, b: g.m('SMOOTHSTEP', 0, 0) if 0 else g.m('MULTIPLY', g.m('SUBTRACT', t, a), 1 / (b - a), clamp=True)
    gold = g.mix(step(.05, .33), g.mix(step(.003, .040), (*MANE['root'], 1), (*MANE['mid'], 1)), (*MANE['tip'], 1)); C = g.mix(g.m('MULTIPLY', at('ash'), .06), gold, g.mix(.5, gold, (.30, .235, .165, 1))); f = g.m('ADD', .14, g.m('ADD', g.m('MULTIPLY', g.m('POWER', at('tone'), 1.3), 1.55), g.m('MULTIPLY', hi.outputs['Random'], .24))); hs = g.n('ShaderNodeHueSaturation', i_Saturation=1.); g.l(f, hs.inputs['Value']); g.l(C, hs.inputs['Color']); g.l(hs.outputs[0], p.inputs['Color']); setk(p, 'Roughness', .20); setk(p, 'Radial Roughness', .30); setk(p, 'IOR', 1.47); setk(p, 'Random Roughness', .25); g.l(p.outputs[0], out.inputs[0]); return m
MANE = dict(root=(.115, .058, .022), mid=(.375, .172, .050), tip=(.500, .222, .058))
def hairmat(name, tip, root, rough=.32, radial=.45, spread=.18, shift=None, gloss=1.):
    """Hair from a wished colour (chiang model); root and tip colour, every hair a little different"""
    m, g, out = mat(name); p = g.n('ShaderNodeBsdfHairPrincipled'); p.parametrization = 'COLOR'; hi = g.n('ShaderNodeHairInfo'); a = g.mix(g.m('POWER', hi.outputs['Intercept'], .8), (*root, 1), (*tip, 1)); lk = g.n('ShaderNodeAttribute', attribute_name='tone').outputs['Fac']; f = g.m('ADD', 1. - spread, g.m('ADD', g.m('MULTIPLY', hi.outputs['Random'], spread), g.m('MULTIPLY', lk, spread * 1.6))); hs = g.n('ShaderNodeHueSaturation', i_Saturation=1.); g.l(f, hs.inputs['Value']); g.l(a, hs.inputs['Color']); g.l(hs.outputs[0], p.inputs['Color']); setk(p, 'Roughness', rough); setk(p, 'Radial Roughness', radial); setk(p, 'IOR', 1.55); setk(p, 'Coat', 0.) if 'Coat' in p.inputs else None; setk(p, 'Random Roughness', .3); g.l(p.outputs[0], out.inputs[0]); return m
# ---------- objects ----------
def newmesh(name, v, f, col, m, uv=None, keys=None, group=None):
    v = np.asarray(v, float); assert np.asarray(f).max() < len(v) and np.asarray(f).min() >= 0, name + ' faces'; assert np.isfinite(v).all(), name + ' not finite'; assert uv is None or np.asarray(uv).size == np.asarray(f).size * 2, name + ' uv'
    me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co', np.asarray(v, 'f').ravel()); f = np.asarray(f, 'i'); me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel()); me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(len(f), dtype='i') * f.shape[1]); me.update(calc_edges=True)
    if uv is not None: me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(uv, 'f').ravel())
    me.shade_smooth(); me.materials.append(m) if m else None; o = bpy.data.objects.new(name, me); col.objects.link(o)
    if keys:
        o.shape_key_add(name='Basis'); 
        for k, d in keys.items(): s = o.shape_key_add(name=k, from_mix=False); s.data.foreach_set('co', np.asarray(v + d, 'f').ravel()); s.value = 0; s.slider_min = -1; s.slider_max = 1.5
    me.validate(); return o
def weights(o, W, names=('head', 'neck', 'chest')):
    for i, b in enumerate(names):
        g = o.vertex_groups.new(name=b); w = W[:, i]
        for q in np.unique(np.round(w, 3)):
            if q > .002: g.add(np.nonzero(np.round(w, 3) == q)[0].tolist(), float(q), 'REPLACE')
def roundeye():
    """Keeps the eye round while a look key turns it halfway: every point goes back to its own distance from the centre"""
    ng = bpy.data.node_groups.get('men.roundeye')
    if ng: return ng
    ng = bpy.data.node_groups.new('men.roundeye', 'GeometryNodeTree'); ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); g = G(ng); i, o = g.n('NodeGroupInput'), g.n('NodeGroupOutput'); pos = g.n('GeometryNodeInputPosition').outputs[0]
    def attr(n, t): a = g.n('GeometryNodeInputNamedAttribute', data_type=t); a.inputs[0].default_value = n; return a.outputs[0]
    c = attr('eye_c', 'FLOAT_VECTOR'); r = attr('eye_r', 'FLOAT'); d = g.v('NORMALIZE', g.v('SUBTRACT', pos, c)); sp = g.n('GeometryNodeSetPosition'); g.l(i.outputs[0], sp.inputs[0]); g.l(g.v('ADD', c, g.v('SCALE', d, scale=r)), sp.inputs['Position']); g.l(sp.outputs[0], o.inputs[0]); return ng
def curves(name, X, r, col, m, uv=None, surface=None):
    assert np.isfinite(X).all() and (uv is None or (np.isfinite(uv).all() and len(uv) == len(X))), name + ' hair'
    n, k = X.shape[:2]; c = bpy.data.hair_curves.new(name); c.add_curves([k] * n); c.attributes['position'].data.foreach_set('vector', X.astype('f').ravel()); t = np.linspace(0, 1, k); rad = np.tile(r[0] * (1 - (1 - r[1]) * t ** 1.5), n) if r.ndim == 1 else r.ravel(); a = c.attributes.get('radius') or c.attributes.new('radius', 'FLOAT', 'POINT'); a.data.foreach_set('value', rad.astype('f')); c.materials.append(m); o = bpy.data.objects.new(name, c); col.objects.link(o)
    if uv is not None: u = c.attributes.new('surface_uv_coordinate', 'FLOAT2', 'CURVE'); u.data.foreach_set('vector', uv.astype('f').ravel())
    if surface is not None: c.surface = surface; c.surface_uv_map = 'UVMap'
    return o
def onskin():
    ng = bpy.data.node_groups.get('men.onskin')
    if ng: return ng
    ng = bpy.data.node_groups.new('men.onskin', 'GeometryNodeTree'); ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); g = G(ng); i, o = g.n('NodeGroupInput'), g.n('NodeGroupOutput'); d = g.n('GeometryNodeDeformCurvesOnSurface'); g.l(i.outputs[0], d.inputs[0]); g.l(d.outputs[0], o.inputs[0]); return ng
def modifier(o, ng, **inp):
    m = o.modifiers.new(ng.name, 'NODES'); m.node_group = ng
    for s in ng.interface.items_tree:
        if s.item_type == 'SOCKET' and s.in_out == 'INPUT' and s.name in inp: getattr(m.properties.inputs, s.identifier).value = inp[s.name]
    return m
def frame(rig, sk, col, bones, who):
    """Four points per bone, stiff: from these the hair nodes read how a bone moves"""
    V = np.concatenate([sk.raw[b] + np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]]) for b in bones]); o = newmesh(who + '.hairframe', V, np.array([[i * 4, i * 4 + 1, i * 4 + 2] for i in range(len(bones))]), col, None); W = np.zeros((len(V), len(bones)))
    for i in range(len(bones)): W[i * 4:i * 4 + 4, i] = 1
    weights(o, W, bones); bl.follow(o, rig); o.hide_render = True; o.display_type = 'WIRE'; return o
def shellmesh(who, R, col, rig):
    """The outside of the armour as distances per direction (men_mane.Shell), read by the hair nodes"""
    o = newmesh(who + '.hairshell', np.zeros((R.size, 3)) + np.arange(R.size)[:, None] * 1e-6, np.array([[0, 1, 2]]), col, None); o.data.attributes.new('R', 'FLOAT', 'POINT').data.foreach_set('value', R.astype('f').ravel()); o.hide_render = True; o.display_type = 'WIRE'; o.parent = rig; return o
def onbones(who, rest, fr, shell=None):
    """Long hair: every point follows a mixture of head, neck and chest. Lower down it follows the turn of the head for the greater part and keeps its distance from the neck, so nothing gets wrung; it slides over the armour (shell = object, centre, size), and the wind plays with the ends"""
    ng = bpy.data.node_groups.new('men.onbones.' + who, 'GeometryNodeTree'); I = ng.interface; I.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); I.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); w = I.new_socket('Wind', in_out='INPUT', socket_type='NodeSocketFloat'); w.default_value = 1.; g = G(ng); i, o = g.n('NodeGroupInput'), g.n('NodeGroupOutput'); pos = g.n('GeometryNodeInputPosition').outputs[0]
    def info(x): q = g.n('GeometryNodeObjectInfo'); q.transform_space = 'RELATIVE'; q.inputs[0].default_value = x; return q.outputs['Geometry']
    def attr(n): a = g.n('GeometryNodeInputNamedAttribute', data_type='FLOAT'); a.inputs[0].default_value = n; return a.outputs[0]
    geo = info(fr); one = lambda S: next(x for x in S if x.enabled and x.name == 'Value')
    def pt(k): s = g.n('GeometryNodeSampleIndex', data_type='FLOAT_VECTOR', domain='POINT'); g.l(geo, s.inputs['Geometry']); g.l(g.n('GeometryNodeInputPosition').outputs[0], one(s.inputs)); s.inputs['Index'].default_value = k; return one(s.outputs)
    def xyz(v): q = g.n('ShaderNodeSeparateXYZ'); g.l(v, q.inputs[0]); return q.outputs[0], q.outputs[1], q.outputs[2]
    def comb(x, y, z): q = g.n('ShaderNodeCombineXYZ'); [g.val(v, q.inputs[n]) for n, v in enumerate((x, y, z))]; return q.outputs[0]
    add = lambda *v: v[0] if len(v) == 1 else add(g.v('ADD', v[0], v[1]), *v[2:]); dot = lambda a, b: g.v('DOT_PRODUCT', a, b); F = []
    for k in range(3): O = pt(4 * k); F.append((O, [g.v('SUBTRACT', pt(4 * k + 1 + q), O) for q in range(3)]))
    def place(p, k): d = xyz(g.v('SUBTRACT', p, tuple(rest[k]))); return add(F[k][0], *[g.v('SCALE', F[k][1][q], scale=d[q]) for q in range(3)])
    ax = (.122 - .085) * SCALE[who]; px, py, pz = xyz(pos); axis = comb(ax, 0., pz); wn, wc = attr('w_neck'), attr('w_chest'); P = A = None
    for k, w in enumerate((g.m('SUBTRACT', g.m('SUBTRACT', 1., wn), wc), wn, wc)):
        p = pos
        if k: r = g.n('ShaderNodeVectorRotate', rotation_type='Z_AXIS'); g.l(pos, r.inputs['Vector']); r.inputs['Center'].default_value = (ax, 0, 0); g.l(g.m('MULTIPLY', g.m('ARCTAN2', dot(F[0][1][0], F[k][1][1]), dot(F[0][1][0], F[k][1][0])), .72), r.inputs['Angle']); p = r.outputs[0]
        a, b = g.v('SCALE', place(p, k), scale=w), g.v('SCALE', place(axis, k), scale=w); P = a if P is None else add(P, a); A = b if A is None else add(A, b)
    P = add(A, g.v('SCALE', g.v('NORMALIZE', g.v('SUBTRACT', P, A)), scale=g.v('LENGTH', g.v('SUBTRACT', pos, axis))))
    t = g.n('GeometryNodeInputSceneTime').outputs['Seconds']; no = g.n('ShaderNodeTexNoise', noise_dimensions='4D', i_Scale=7., i_Detail=1.); g.l(pos, no.inputs['Vector']); g.l(g.m('MULTIPLY', t, .20), no.inputs['W'])          # W counts in cells times the scale: about 1.4 swings per second
    wi = g.v('SUBTRACT', no.outputs['Color'], (.5, .5, .5)); free = attr('free'); P = add(P, g.v('SCALE', g.v('ADD', g.v('SCALE', wi, scale=g.m('ADD', .062, g.m('MULTIPLY', g.m('SINE', g.m('MULTIPLY', t, 2.3)), .020))), (-.006, .007, .001)), scale=g.m('MULTIPLY', free, i.outputs['Wind'])))
    if shell:
        so, C, (NA, NB) = shell; sg = info(so); d = g.v('SUBTRACT', P, F[2][0]); L = g.v('SUBTRACT', g.v('ADD', comb(*[dot(d, F[2][1][q]) for q in range(3)]), tuple(rest[2])), tuple(C)); x, y, z = xyz(L); r = g.v('LENGTH', L); a = g.m('ADD', g.m('MULTIPLY', g.m('ADD', g.m('DIVIDE', g.m('ARCTAN2', y, x), 2 * math.pi), .5), float(NA)), float(NA) - .5); b = g.m('MINIMUM', g.m('MAXIMUM', g.m('SUBTRACT', g.m('MULTIPLY', g.m('ARCCOSINE', g.m('DIVIDE', z, r)), NB / (.72 * math.pi)), .5), 0.), NB - 1.001); a0, b0 = g.m('FLOOR', a), g.m('FLOOR', b); fa, fb = g.m('SUBTRACT', a, a0), g.m('SUBTRACT', b, b0); T = {}
        for u in (0, 1):
            for v in (0, 1): s = g.n('GeometryNodeSampleIndex', data_type='FLOAT', domain='POINT'); g.l(sg, s.inputs['Geometry']); g.l(attr('R'), one(s.inputs)); g.l(g.m('ADD', g.m('MULTIPLY', g.m('MODULO', g.m('ADD', a0, float(u)), float(NA)), float(NB)), g.m('ADD', b0, float(v))), s.inputs['Index']); T[u, v] = one(s.outputs)
        mixf = lambda p, q, f: g.m('ADD', g.m('MULTIPLY', p, g.m('SUBTRACT', 1., f)), g.m('MULTIPLY', q, f)); R = mixf(mixf(T[0, 0], T[0, 1], fb), mixf(T[1, 0], T[1, 1], fb), fa); h = g.m('MULTIPLY', g.m('MINIMUM', g.m('MAXIMUM', g.m('SUBTRACT', g.m('ADD', R, attr('lift')), r), 0.), .08), g.m('GREATER_THAN', wc, .02)); D = g.v('SCALE', g.v('NORMALIZE', L), scale=h); dx = xyz(D); P = add(P, *[g.v('SCALE', F[2][1][q], scale=dx[q]) for q in range(3)])
    sp = g.n('GeometryNodeSetPosition'); g.l(i.outputs[0], sp.inputs[0]); g.l(P, sp.inputs['Position']); g.l(sp.outputs[0], o.inputs[0]); return ng
HAIR = dict(white=dict(hair=((.62, .345, .125), (.20, .095, .036)), brows=((.072, .043, .023), (.045, .027, .015)), lashes=((.03, .02, .014), (.02, .014, .01)), stubble=((.170, .100, .055), (.110, .062, .034))),
    dark=dict(brows=((.035, .028, .024), (.02, .015, .012)), lashes=((.03, .02, .015), (.02, .015, .01)), stubble=((.42, .40, .38), (.22, .20, .19)), scalp=((.35, .33, .31), (.20, .18, .17))),
    king=dict(hair=((.86, .84, .80), (.74, .71, .66)), beard=((.88, .86, .82), (.72, .68, .63)), brows=((.85, .83, .79), (.66, .62, .58)), lashes=((.35, .31, .28), (.25, .2, .18))))
def head(who, col, rig, sk):
    k = SCALE[who]; D = dict(np.load(f'{CACHE}/{who}_shape.npz')); H = dict(np.load(f'{CACHE}/{who}_hair.npz')); C = lambda v: (np.asarray(v, float) + TO) * k; keys = lambda p: {q[len(p) + 3:]: D[q] * k for q in D if q.startswith(p + '.k.')}; O = {}
    s = O['skin'] = newmesh(who + '.skin', C(D['skin.v']), D['skin.f'], col, skin(who), D['skin.uv'], keys('skin')); weights(s, D['skin.w']); bl.follow(s, rig); s.add_rest_position_attribute = True
    for a, v in (('cut', 0.), ('sweat', 0.), ('mud', 0.)): s[a] = v
    rg = roundeye()
    for n, m in (('ball', eyemat(who)), ('cornea', wetmat('men.cornea'))):
        o = O[n] = newmesh(f'{who}.{n}', C(D[n + '.v']), D[n + '.f'], col, m, D[n + '.uv'], keys(n)); o.data.attributes.new('eye_c', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', C(D[n + '.c']).astype('f').ravel()); o.data.attributes.new('eye_r', 'FLOAT', 'POINT').data.foreach_set('value', (D[n + '.r'] * k).astype('f')); modifier(o, rg); o.vertex_groups.new(name='head').add(range(len(o.data.vertices)), 1, 'REPLACE'); a = o.modifiers.new('rig', 'ARMATURE'); a.object = rig; o.parent = rig
    o = O['tear'] = newmesh(who + '.tear', C(D['tear.v']), D['tear.f'], col, wetmat('men.tear', .05, 1.), None, keys('tear')); bl.rigid(o, rig, 'head')
    o = O['teeth'] = newmesh(who + '.teeth', C(D['teeth.v']), D['teeth.f'], col, simple(who + '.teeth', (1, 1, 1), .25, .5, 'col', .3, .3), None, keys('teeth')); a = o.data.attributes.new('col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[D['teeth.col'], np.ones(len(D['teeth.col']))].astype('f').ravel()); bl.rigid(o, rig, 'head')
    fr = None
    for n in [q[:-2] for q in H if q.endswith('.x')]:
        tip, root = HAIR[who][n]; X = C(H[n + '.x']); m = manemat('white.hair') if n + '.s' in H else hairmat(f'{who}.{n}', tip, root, *(dict(hair=(.30, .40), beard=(.42, .5)).get(n, (.4, .5)))); o = O[n] = curves(f'{who}.{n}', X, H[n + '.r'] * k, col, m, H[n + '.uv'], s); rng = np.random.default_rng(3); j = H.get(n + '.lock'); tone = rng.random(len(X)) * .3 + (rng.random(j.max() + 1)[j] * .7 if j is not None else .35); tone = H.get(n + '.tone', tone); o.data.attributes.new('tone', 'FLOAT', 'CURVE').data.foreach_set('value', tone.astype('f'))
        if n + '.s' in H: o.data.attributes.new('lift', 'FLOAT', 'CURVE').data.foreach_set('value', H[n + '.lift'].astype('f') * k); o.data.attributes.new('ash', 'FLOAT', 'CURVE').data.foreach_set('value', H[n + '.ash'].astype('f')); o.data.attributes.new('along', 'FLOAT', 'POINT').data.foreach_set('value', H[n + '.s'].astype('f').ravel())
        if n == 'hair':
            fr = fr or frame(rig, sk, col, ('head', 'neck', 'chest'), who); z = H[n + '.x'][:, :, 2]; t = np.linspace(0, 1, X.shape[1])[None] * np.ones((len(X), 1)); h = np.clip((z + .20) / .14, 0, 1); h = h * h * (3 - 2 * h); c = np.clip((-.13 - z) / .13, 0, 1); c = (1 - h) * c * c * (3 - 2 * c)
            for a, v in (('w_neck', 1 - h - c), ('w_chest', c), ('free', np.clip((t - .25) / .75, 0, 1) ** 1.6 * (.6 + .8 * rng.random(len(X))[:, None]))): o.data.attributes.new(a, 'FLOAT', 'POINT').data.foreach_set('value', v.astype('f').ravel())
            modifier(o, onbones(who, [sk.raw[b] for b in ('head', 'neck', 'chest')], fr, (shellmesh(who, H['hair.shell'] * k, col, rig), (H['hair.centre'] + TO) * k, H['hair.shell'].shape) if 'hair.shell' in H else None), Wind=1.); o['part'] = 'hair'
        else: modifier(o, onskin())
        o.parent = rig
    return O
# ---------- still pictures ----------
def still(who, views, size, light, sets):
    S = bpy.context.scene; k = SCALE[who]; eye = Vector((.122 * k, 0, 1.574 * k)); w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']
    def area(at, e, s, c=(1, 1, 1)): l = bpy.data.lights.new('a', 'AREA'); l.energy = e; l.size = s; l.color = c; o = bpy.data.objects.new('a', l); S.collection.objects.link(o); o.location = eye + Vector(at); o.rotation_euler = (-Vector(at)).to_track_quat('-Z', 'Y').to_euler()
    if light == 'studio': bg.inputs[0].default_value = (.36, .36, .37, 1); area((1.6, -.7, 1.0), 24, .9); area((1.2, 1.4, .5), 7, 1.2)
    else:                  # the film's light: sun from behind the camera's left shoulder, sky
        nt = w.node_tree; s = nt.nodes.new('ShaderNodeTexSky'); s.sun_disc = False if hasattr(s, 'sun_disc') else None; nt.links.new(s.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = .12; l = bpy.data.lights.new('sun', 'SUN'); l.energy = 4.; l.angle = .01; l.color = (1, .93, .82); o = bpy.data.objects.new('sun', l); S.collection.objects.link(o); o.rotation_euler = Vector((-.45, -.55, .75) if light == 'film' else (.45, -.55, .75)).to_track_quat('Z', 'Y').to_euler()
    for q in sets.split(',') if sets else []:
        a, v = q.split('=')
        for o in bpy.data.objects:
            ks = getattr(o.data, 'shape_keys', None)
            if a in ('cut', 'sweat', 'mud'): o[a] = float(v)
            if ks and a in ks.key_blocks: ks.key_blocks[a].value = float(v)
            if a.startswith('bone_') and o.type == 'ARMATURE': b, ax = a[5:].rsplit('_', 1); pb = o.pose.bones[b]; pb.rotation_mode = 'XYZ'; e = list(pb.rotation_euler); e['xyz'.index(ax)] = math.radians(float(v)); pb.rotation_euler = e
    import cardqueue; import assemble; assemble.renderer(S, size, 64, False); S.render.resolution_y = int(size * 1.15); S.render.use_motion_blur = False; cardqueue.acquire(); cd = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cd); S.collection.objects.link(co); S.camera = co; cd.clip_start = .01; os.makedirs(ROOT + '/work/men/still', exist_ok=True); V = dict(f=(0, 0, .52, -.03), q=(-38, 0, .52, -.03), l=(38, 4, .52, -.03), s=(-90, 0, .56, -.03), b=(180, 0, .7, -.06), e=(-14, 2, .19, -.02), m=(-20, 0, .16, -.07), w=(-25, 8, 1.1, -.15), B=(-30, 5, 2.2, -.55), F=(0, 5, 2.2, -.55))
    for v in views: az, el, wd, dz = V[v]; az, el = math.radians(az), math.radians(el); d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))); t = eye + Vector((0 if v in 'emf' else -.05, 0, dz * k)); dist = 1.5 if wd < 1 else 4.; co.location = t + d * dist; co.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); cd.sensor_width = 36; cd.lens = 36 * dist / (wd * k); S.render.filepath = f'{ROOT}/work/men/still/{who}_{v}.png'; bpy.ops.render.render(write_still=True); print('OK', S.render.filepath)
def main():
    a = sys.argv[sys.argv.index('--') + 1:]; who = a[0]; opt = lambda n, d='': a[a.index(n) + 1] if n in a else d; bpy.ops.wm.read_factory_settings(use_empty=True); sk = skel.ACTORS[who]; name = who if who == 'king' else who + '_head'; col = bl.coll(name); rig = bl.armature(sk, col); O = head(who, col, rig, sk)
    if who == 'king' and os.path.exists(HERE + '/men_king.py'): import men_king; men_king.add(col, rig, sk, O)
    if '--to' in a: f = opt('--to'); bpy.ops.wm.save_as_mainfile(filepath=f, compress=False); print('SAVED', f)          # a trial version beside the real one
    elif '--nosave' not in a: bl.save('actors', name)
    no = opt('--no').split(',')
    for n, o in O.items(): o.hide_render = o.hide_render or n in no
    if opt('--still'): still(who, opt('--still').split(','), int(opt('--size', '800')), opt('--light', 'studio'), opt('--set'))
if __name__ == '__main__': main()
