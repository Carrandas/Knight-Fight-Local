"""Blender side of men.py: meshes with shape keys, materials, hair curves with their node trees; saves assets/actors/<who>_head.blend or king.blend and makes still pictures."""
import bpy, sys, os, math, faulthandler; faulthandler.enable()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
from mathutils import Matrix, Vector
import bl, skel
from common import ROOT
CACHE = ROOT + '/cache/brute'; TEX = ROOT + '/assets/actors/tex'; SCALE = dict(white=1.86 / 1.684, dark=2.0 / 1.684, king=1.80 / 1.684); TO = np.array([.122, 0, 1.574]); SIZE = dict(white=1., dark=1.055, king=1.); PIV = np.array([-.021, 0, -.095])          # SIZE: whole head larger, about the neck joint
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
    rp = g.n('ShaderNodeAttribute', attribute_name='rest_position').outputs['Vector']; pv = g.n('ShaderNodeTexVoronoi', i_Scale=1150.); g.l(rp, pv.inputs[0]); ce = g.n('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE', i_Scale=1900.); wn = g.n('ShaderNodeTexNoise', i_Scale=500., i_Detail=2.); g.l(rp, wn.inputs[0]); g.l(g.v('ADD', rp, g.v('SCALE', g.v('SUBTRACT', wn.outputs['Color'], (.5, .5, .5)), scale=.0012)), ce.inputs[0]); area = g.n('ShaderNodeTexNoise', i_Scale=60., i_Detail=3.); g.l(rp, area.inputs[0]); k = dict(white=.8, dark=2.6, king=1.15)[who]; pit = g.m('MULTIPLY', g.m('SUBTRACT', 1., g.m('MULTIPLY', pv.outputs[0], 2.6), clamp=True), g.m('MULTIPLY', area.outputs[0], -.00011 * k)); cr = g.m('MULTIPLY', g.m('SUBTRACT', 1., g.m('MULTIPLY', ce.outputs[0], 9.), clamp=True), -.000030 * k)
    h = g.m('ADD', g.m('ADD', g.m('MULTIPLY', g.m('SUBTRACT', hgt.outputs[0], .5), .004), g.m('MULTIPLY', wet, .00022)), g.m('ADD', pit, cr)); bu = g.n('ShaderNodeBump', i_Strength=1., i_Distance=1.); g.l(h, bu.inputs['Height']); g.l(bu.outputs[0], p.inputs['Normal'])
    setk(p, 'Subsurface Weight', dict(white=1., dark=.35, king=.5)[who]); setk(p, 'Subsurface Radius', (1., .32, .17)); setk(p, 'Subsurface Scale', dict(white=.005, dark=.0030, king=.0035)[who]); setk(p, 'IOR', 1.42); setk(p, 'Specular IOR Level', .5); setk(p, 'Coat Roughness', .22); setk(p, 'Coat IOR', 1.4); g.l(g.m('ADD', .04, g.m('MULTIPLY', sweat, g.m('ADD', .12, g.m('MULTIPLY', drop, .8))), clamp=True), p.inputs['Coat Weight']); g.l(bu.outputs[0], p.inputs['Coat Normal']); p.subsurface_method = 'RANDOM_WALK'; g.l(p.outputs[0], out.inputs[0]); return m
def simple(name, col, rough, spec=.5, attr=None, sss=0., coat=0.):
    m, g, out = mat(name); p = g.n('ShaderNodeBsdfPrincipled'); setk(p, 'Base Color', (*col, 1)); setk(p, 'Roughness', rough); setk(p, 'Specular IOR Level', spec); setk(p, 'Subsurface Weight', sss); setk(p, 'Subsurface Scale', .002); setk(p, 'Coat Weight', coat); setk(p, 'Coat Roughness', .08)
    if attr: a = g.n('ShaderNodeAttribute', attribute_name=attr); g.l(a.outputs['Color'], p.inputs['Base Color'])
    g.l(p.outputs[0], out.inputs[0]); return m
def eyemat(who):
    m, g, out = mat(who + '.eye'); p = g.n('ShaderNodeBsdfPrincipled'); t = g.n('ShaderNodeTexImage', image=image(f'{TEX}/{who}_eye.png')); g.l(t.outputs[0], p.inputs['Base Color']); setk(p, 'Roughness', .5); setk(p, 'Specular IOR Level', .15); setk(p, 'Subsurface Weight', .25); setk(p, 'Subsurface Scale', .0018); setk(p, 'Subsurface Radius', (1, .5, .35)); g.l(p.outputs[0], out.inputs[0]); return m
def wetmat(name, rough=.03, k=1.):
    """Clear and wet: lets light through, only mirrors. Cheap and never makes the iris black."""
    m, g, out = mat(name); tr = g.n('ShaderNodeBsdfTransparent'); gl = g.n('ShaderNodeBsdfAnisotropic') if False else g.n('ShaderNodeBsdfGlossy' if hasattr(bpy.types, 'ShaderNodeBsdfGlossy') else 'ShaderNodeBsdfAnisotropic'); gl.inputs['Roughness'].default_value = rough; fr = g.n('ShaderNodeFresnel', i_IOR=1.376); mx = g.n('ShaderNodeMixShader'); lp = g.n('ShaderNodeLightPath'); g.l(g.m('MULTIPLY', g.m('MULTIPLY', fr.outputs[0], k), g.m('SUBTRACT', 1., lp.outputs['Is Shadow Ray'])), mx.inputs[0]); g.l(tr.outputs[0], mx.inputs[1]); g.l(gl.outputs[0], mx.inputs[2]); g.l(mx.outputs[0], out.inputs[0]); return m
def hairmat(name, tip, root, rough=.32, radial=.45, spread=.18, shift=None, gloss=1.):
    """Hair from a wished colour (chiang model); root and tip colour, every hair a little different"""
    m, g, out = mat(name); p = g.n('ShaderNodeBsdfHairPrincipled'); p.parametrization = 'COLOR'; hi = g.n('ShaderNodeHairInfo'); a = g.mix(g.m('POWER', hi.outputs['Intercept'], .8), (*root, 1), (*tip, 1)); lk = g.n('ShaderNodeAttribute', attribute_name='tone').outputs['Fac']; f = g.m('ADD', 1. - spread, g.m('ADD', g.m('MULTIPLY', hi.outputs['Random'], spread), g.m('MULTIPLY', lk, spread * 1.6))); hs = g.n('ShaderNodeHueSaturation', i_Saturation=1.); g.l(f, hs.inputs['Value']); g.l(a, hs.inputs['Color']); g.l(hs.outputs[0], p.inputs['Color']); setk(p, 'Roughness', rough); setk(p, 'Radial Roughness', radial); setk(p, 'IOR', 1.55); setk(p, 'Coat', 0.) if 'Coat' in p.inputs else None; setk(p, 'Random Roughness', .3); g.l(p.outputs[0], out.inputs[0]); return m
def whitehair(name, tip, root):
    """White hair seen from some metres: scatters like snow, so that it stays white in the shade"""
    m, g, out = mat(name); p = g.n('ShaderNodeBsdfPrincipled'); hi = g.n('ShaderNodeHairInfo'); lk = g.n('ShaderNodeAttribute', attribute_name='tone').outputs['Fac']; hs = g.n('ShaderNodeHueSaturation', i_Saturation=1.); g.l(g.m('ADD', .72, g.m('ADD', g.m('MULTIPLY', hi.outputs['Random'], .10), g.m('MULTIPLY', lk, .24))), hs.inputs['Value']); g.l(g.mix(hi.outputs['Intercept'], (*root, 1), (*tip, 1)), hs.inputs['Color']); g.l(hs.outputs[0], p.inputs['Base Color']); setk(p, 'Roughness', .42); setk(p, 'Specular IOR Level', .35); setk(p, 'Sheen Weight', .25); tl = g.n('ShaderNodeBsdfTranslucent'); g.l(hs.outputs[0], tl.inputs[0]); mx = g.n('ShaderNodeMixShader'); mx.inputs[0].default_value = .30; g.l(p.outputs[0], mx.inputs[1]); g.l(tl.outputs[0], mx.inputs[2]); g.l(mx.outputs[0], out.inputs[0]); return m
def darkhair(name, tip, root):
    """Short dark bristles: dull, no silver shine in the sun"""
    m, g, out = mat(name); p = g.n('ShaderNodeBsdfPrincipled'); hi = g.n('ShaderNodeHairInfo'); g.l(g.mix(hi.outputs['Random'], (*root, 1), (*[min(1, x * 1.3) for x in tip], 1)), p.inputs['Base Color']); setk(p, 'Roughness', .6); setk(p, 'Specular IOR Level', .18); g.l(p.outputs[0], out.inputs[0]); return m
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
def onbones(who, rest, fr):
    """Long hair: every point follows a mixture of head, neck and chest, and the wind plays with the ends"""
    ng = bpy.data.node_groups.new('men.onbones.' + who, 'GeometryNodeTree'); I = ng.interface; I.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); I.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); w = I.new_socket('Wind', in_out='INPUT', socket_type='NodeSocketFloat'); w.default_value = 1.; g = G(ng); i, o = g.n('NodeGroupInput'), g.n('NodeGroupOutput'); pos = g.n('GeometryNodeInputPosition').outputs[0]
    ob = g.n('GeometryNodeObjectInfo'); ob.transform_space = 'RELATIVE'; ob.inputs[0].default_value = fr
    def attr(n): a = g.n('GeometryNodeInputNamedAttribute', data_type='FLOAT'); a.inputs[0].default_value = n; return a.outputs[0]
    def pt(k): s = g.n('GeometryNodeSampleIndex', data_type='FLOAT_VECTOR', domain='POINT'); g.l(ob.outputs['Geometry'], s.inputs['Geometry']); g.l(g.n('GeometryNodeInputPosition').outputs[0], next(x for x in s.inputs if x.name == 'Value' and x.enabled)); s.inputs['Index'].default_value = k; return next(x for x in s.outputs if x.enabled)
    wn, wc = attr('w_neck'), attr('w_chest'); total = None
    for k, w in enumerate((g.m('SUBTRACT', g.m('SUBTRACT', 1., wn), wc), wn, wc)):
        O = pt(4 * k); d = g.n('ShaderNodeSeparateXYZ'); g.l(g.v('SUBTRACT', pos, tuple(rest[k])), d.inputs[0]); s = O
        for q in range(3): s = g.v('ADD', s, g.v('SCALE', g.v('SUBTRACT', pt(4 * k + 1 + q), O), scale=d.outputs[q]))
        s = g.v('SCALE', s, scale=w); total = s if total is None else g.v('ADD', total, s)
    t = g.n('GeometryNodeInputSceneTime').outputs['Seconds']; no = g.n('ShaderNodeTexNoise', noise_dimensions='4D', i_Scale=7., i_Detail=1.); g.l(pos, no.inputs['Vector']); g.l(g.m('MULTIPLY', t, 1.7), no.inputs['W']); wi = g.v('SUBTRACT', no.outputs['Color'], (.5, .5, .5)); free = attr('free'); off = g.v('SCALE', g.v('ADD', g.v('SCALE', wi, scale=.055), (-.004, .006, 0)), scale=g.m('MULTIPLY', free, i.outputs['Wind'])); sp = g.n('GeometryNodeSetPosition'); g.l(i.outputs[0], sp.inputs[0]); g.l(g.v('ADD', total, off), sp.inputs['Position']); g.l(sp.outputs[0], o.inputs[0]); return ng
HAIR = dict(white=dict(hair=((.62, .345, .125), (.20, .095, .036)), brows=((.075, .046, .026), (.055, .034, .02)), lashes=((.03, .02, .014), (.02, .014, .01)), stubble=((.13, .075, .04), (.08, .045, .025))),
    dark=dict(brows=((.034, .025, .019), (.018, .013, .010)), lashes=((.03, .02, .015), (.02, .015, .01)), stubble=((.085, .07, .06), (.03, .024, .02)), scalp=((.07, .06, .052), (.04, .032, .028))),
    king=dict(hair=((.90, .87, .79), (.80, .75, .66)), beard=((.92, .89, .82), (.80, .75, .67)), brows=((.86, .82, .75), (.66, .60, .53)), lashes=((.35, .31, .28), (.25, .2, .18))))
def head(who, col, rig, sk):
    k = SCALE[who]; D = dict(np.load(f'{CACHE}/{who}_shape.npz')); H = dict(np.load(f'{CACHE}/{who}_hair.npz')); C = lambda v: ((np.asarray(v, float) - PIV) * SIZE[who] + PIV + TO) * k; kk = k * SIZE[who]; keys = lambda p: {q[len(p) + 3:]: D[q] * kk for q in D if q.startswith(p + '.k.')}; O = {}
    s = O['skin'] = newmesh(who + '.skin', C(D['skin.v']), D['skin.f'], col, skin(who), D['skin.uv'], keys('skin')); weights(s, D['skin.w']); bl.follow(s, rig); s.add_rest_position_attribute = True
    for a, v in (('cut', 0.), ('sweat', 0.), ('mud', 0.)): s[a] = v
    rg = roundeye()
    for n, m in (('ball', eyemat(who)), ('cornea', wetmat('men.cornea.' + who, .05 if who == 'dark' else .03, .45 if who == 'dark' else 1.))):
        o = O[n] = newmesh(f'{who}.{n}', C(D[n + '.v']), D[n + '.f'], col, m, D[n + '.uv'], keys(n)); o.data.attributes.new('eye_c', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', C(D[n + '.c']).astype('f').ravel()); o.data.attributes.new('eye_r', 'FLOAT', 'POINT').data.foreach_set('value', (D[n + '.r'] * kk).astype('f')); modifier(o, rg); o.vertex_groups.new(name='head').add(range(len(o.data.vertices)), 1, 'REPLACE'); a = o.modifiers.new('rig', 'ARMATURE'); a.object = rig; o.parent = rig
    o = O['tear'] = newmesh(who + '.tear', C(D['tear.v']), D['tear.f'], col, wetmat('men.tear', .05, 1.), None, keys('tear')); bl.rigid(o, rig, 'head')
    o = O['teeth'] = newmesh(who + '.teeth', C(D['teeth.v']), D['teeth.f'], col, simple(who + '.teeth', (1, 1, 1), .25, .5, 'col', .3, .3), None, keys('teeth')); a = o.data.attributes.new('col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[D['teeth.col'], np.ones(len(D['teeth.col']))].astype('f').ravel()); bl.rigid(o, rig, 'head')
    fr = None
    for n in [q[:-2] for q in H if q.endswith('.x')]:
        tip, root = HAIR[who][n]; X = C(H[n + '.x']); m = whitehair(f'{who}.{n}', tip, root) if who == 'king' and n != 'lashes' else darkhair(f'{who}.{n}', tip, root) if who == 'dark' else hairmat(f'{who}.{n}', tip, root, *(dict(hair=(.30, .40), beard=(.42, .5)).get(n, (.7, .8) if who == 'dark' else (.4, .5)))); o = O[n] = curves(f'{who}.{n}', X, H[n + '.r'] * k, col, m, H[n + '.uv'], s); rng = np.random.default_rng(3); j = H.get(n + '.lock'); tone = rng.random(len(X)) * .3 + (rng.random(j.max() + 1)[j] * .7 if j is not None else .35); o.data.attributes.new('tone', 'FLOAT', 'CURVE').data.foreach_set('value', tone.astype('f'))
        if n == 'hair' or (who, n) == ('king', 'beard'):          # these follow the bones, not the skin: no strand can be lost
            fr = fr or frame(rig, sk, col, ('head', 'neck', 'chest'), who); z = H[n + '.x'][:, :, 2]; t = np.linspace(0, 1, X.shape[1])[None] * np.ones((len(X), 1)); h = np.clip((z + .20) / .14, 0, 1); h = h * h * (3 - 2 * h); c = np.clip((-.13 - z) / .13, 0, 1); c = (1 - h) * c * c * (3 - 2 * c)
            for a, v in (('w_neck', 1 - h - c), ('w_chest', c), ('free', np.clip((t - .25) / .75, 0, 1) ** 1.6 * (.6 + .8 * rng.random(len(X))[:, None]))): o.data.attributes.new(a, 'FLOAT', 'POINT').data.foreach_set('value', v.astype('f').ravel())
            modifier(o, bpy.data.node_groups.get('men.onbones.' + who) or onbones(who, [sk.raw[b] for b in ('head', 'neck', 'chest')], fr), Wind=dict(white=1., king=.25)[who]); o['part'] = 'hair'
            if n == 'beard': h = np.ones_like(z) * (1 - .30 * np.clip((-.16 - z) / .10, 0, 1)); c = 1 - h; [o.data.attributes[a].data.foreach_set('value', v.astype('f').ravel()) for a, v in (('w_neck', 0 * h), ('w_chest', c))]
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
    import cardqueue; import assemble; assemble.renderer(S, size, 64, False); S.render.resolution_y = int(size * 1.15); S.render.use_motion_blur = False; cardqueue.acquire(); cd = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cd); S.collection.objects.link(co); S.camera = co; cd.clip_start = .01; os.makedirs(ROOT + '/work/brute/still', exist_ok=True); V = dict(f=(0, 0, .52, -.03), q=(-38, 0, .52, -.03), l=(38, 4, .52, -.03), s=(-90, 0, .56, -.03), b=(180, 0, .7, -.06), e=(-14, 2, .19, -.02), m=(-20, 0, .16, -.07), w=(-25, 8, 1.1, -.15), B=(-30, 5, 2.2, -.55), F=(0, 5, 2.2, -.55))
    for v in views: az, el, wd, dz = V[v]; az, el = math.radians(az), math.radians(el); d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))); t = eye + Vector((0 if v in 'emf' else -.05, 0, dz * k)); dist = 1.5 if wd < 1 else 4.; co.location = t + d * dist; co.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); cd.sensor_width = 36; cd.lens = 36 * dist / (wd * k); S.render.filepath = f'{ROOT}/work/brute/still/{who}_{v}.png'; bpy.ops.render.render(write_still=True); print('OK', S.render.filepath)
def main():
    a = sys.argv[sys.argv.index('--') + 1:]; who = a[0]; opt = lambda n, d='': a[a.index(n) + 1] if n in a else d; bpy.ops.wm.read_factory_settings(use_empty=True); sk = skel.ACTORS[who]; name = who if who == 'king' else who + '_head'; col = bl.coll(name); rig = bl.armature(sk, col); O = head(who, col, rig, sk)
    if who == 'king' and os.path.exists(HERE + '/brute_king.py'): import brute_king; brute_king.add(col, rig, sk, O)
    if '--nosave' not in a: bl.save('actors', name)
    no = opt('--no').split(',')
    for n, o in O.items(): o.hide_render = o.hide_render or n in no
    if opt('--still'): still(who, opt('--still').split(','), int(opt('--size', '800')), opt('--light', 'studio'), opt('--set'))
if __name__ == '__main__': main()
