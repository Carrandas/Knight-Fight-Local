"""Materials of the horses: coat, hoof, eye, steel, leather, all procedural in the coordinates of the resting horse (attribute 'rest')"""
import bpy
class N:
    """small helper: n = N('name'); x = n.noise(vec, scale)...; everything is a socket"""
    def __init__(s, name):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.b = next(q for q in s.t.nodes if q.type == 'BSDF_PRINCIPLED'); s.rest = s.attr('rest', 'Vector')
    def new(s, kind, **k):
        q = s.t.nodes.new(kind)
        for a, v in k.items(): setattr(q, a, v)
        return q
    def put(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
        else: sock.default_value = (*v, 1) if isinstance(v, tuple) and len(v) == 3 and sock.type == 'RGBA' else v
    def attr(s, name, out='Fac', kind='GEOMETRY'): return s.new('ShaderNodeAttribute', attribute_name=name, attribute_type=kind).outputs[out]
    def split(s, c): q = s.new('ShaderNodeSeparateColor'); s.put(q.inputs[0], c); return q.outputs
    def math(s, op, a, b=0., c=None, clamp=False):
        q = s.new('ShaderNodeMath', operation=op, use_clamp=clamp); s.put(q.inputs[0], a); s.put(q.inputs[1], b)
        if c is not None: s.put(q.inputs[2], c)
        return q.outputs[0]
    def add(s, a, b): return s.math('ADD', a, b)
    def mul(s, a, b): return s.math('MULTIPLY', a, b)
    def ramp(s, x, a, b, c=0., d=1.): q = s.new('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', clamp=True); [s.put(q.inputs[i], v) for i, v in enumerate((x, a, b, c, d))]; return q.outputs[0]
    def mix(s, k, a, b, mode='MIX'): q = s.new('ShaderNodeMix', data_type='RGBA', blend_type=mode); s.put(q.inputs[0], k); s.put(q.inputs[6], a); s.put(q.inputs[7], b); return q.outputs[2]
    def fmix(s, k, a, b): q = s.new('ShaderNodeMix'); s.put(q.inputs[0], k); s.put(q.inputs[2], a); s.put(q.inputs[3], b); return q.outputs[0]
    def map(s, scale, rot=(0, 0, 0), v=None): q = s.new('ShaderNodeMapping'); s.put(q.inputs[0], v or s.rest); q.inputs['Scale'].default_value = scale; q.inputs['Rotation'].default_value = rot; return q.outputs[0]
    def noise(s, scale, detail=3., rough=.55, v=None, dist=0.): q = s.new('ShaderNodeTexNoise'); s.put(q.inputs['Vector'], v or s.rest); q.inputs['Scale'].default_value = scale; q.inputs['Detail'].default_value = detail; q.inputs['Roughness'].default_value = rough; q.inputs['Distortion'].default_value = dist; return q.outputs[0]
    def cells(s, scale, v=None, feature='F1', out=0, rnd=1.): q = s.new('ShaderNodeTexVoronoi', feature=feature); s.put(q.inputs['Vector'], v or s.rest); q.inputs['Scale'].default_value = scale; q.inputs['Randomness'].default_value = rnd; return q.outputs[out]
    def bump(s, h, dist, strength=1., n=None):
        q = s.new('ShaderNodeBump'); q.inputs['Strength'].default_value = strength; s.put(q.inputs['Distance'], dist); s.put(q.inputs['Height'], h)
        if n: s.put(q.inputs['Normal'], n)
        return q.outputs[0]
    def set(s, **k):
        for a, v in k.items(): s.put(s.b.inputs[a.replace('_', ' ')], v)
        return s
WHITE = True
def mud(n, height, amount=1.):
    """(mask, thick) of wet mud; height: socket 0..1, 1 = right above the ground. The object's 'mud' adds more"""
    o = n.attr('mud', 'Fac', 'OBJECT'); big = n.noise(7., 5., .62); drop = n.cells(34., n.map((1, 1, .55))); fine = n.cells(85., n.map((1, 1, .6)))
    lvl = n.mul(height, n.add(n.mul(o, .9), .35)); a = n.ramp(n.add(lvl, n.mul(n.add(big, -.5), 1.1)), .50, .66); r = n.add(n.mul(lvl, .42), n.mul(n.add(n.noise(5.), -.5), .5)); b = n.ramp(n.add(r, n.mul(drop, -1.)), .0, .05); c = n.ramp(n.add(n.mul(r, .85), n.mul(fine, -1.)), .0, .05); k = n.math('MAXIMUM', a, n.math('MAXIMUM', b, c)); return n.mul(k, n.ramp(height, .0, .10)), big
def mud_on(n, k, big, color, rough, spec=.5):
    c = n.mix(n.ramp(n.add(n.mul(big, .7), n.mul(n.noise(45., 4., .7), .3)), .36, .64), (.024, .016, .010), (.092, .062, .040)); return n.mix(n.mul(k, .96), color, c), n.fmix(k, rough, n.ramp(big, .35, .65, .22, .62))
def coat_color(n, hair=False):
    """The colour of the coat, for the skin and for every hair on it: dapples, flecks, strands"""
    c = n.attr('coat', 'Color'); z = n.split(n.attr('zone', 'Color'))
    d = n.cells(19., n.map((1, 1, 1), v=None), 'SMOOTH_F1'); d = n.add(d, n.mul(n.add(n.noise(18.), -.5), .5)); net = n.mul(n.ramp(d, .20, .50), n.ramp(n.noise(3.2), .28, .52)); c = n.mix(n.mul(net, n.mul(z[0], .95 if WHITE else .5)), c, (.105, .100, .100) if WHITE else (.0045, .0036, .0032))
    if WHITE: c = n.mix(n.mul(n.ramp(n.noise(4.6, 4., .6), .50, .74), .40), c, (.30, .27, .235)); c = n.mix(n.mul(n.ramp(n.noise(230., 1.), .60, .68), .55), c, (.16, .13, .11))
    else: c = n.mix(n.mul(n.ramp(n.noise(2.6, 4., .6), .46, .72), .65), c, (.030, .0155, .0080))
    return c, z
def fur(name):
    """Every hair of the short coat"""
    n = N(name); c, z = coat_color(n, True); c = c if WHITE else n.mix(1., c, (.36, .32, .29), 'MULTIPLY'); t = n.attr('tint'); c = n.mix(1., c, n.mix(t, (.62, .60, .58), (1.42, 1.40, 1.36)), 'MULTIPLY'); k, big = mud(n, z[2]); c, r = mud_on(n, k, big, c, .4); h = n.new('ShaderNodeBsdfHairPrincipled'); n.put(h.inputs['Color'], c); n.put(h.inputs['Roughness'], n.fmix(k, .36 if WHITE else .30, .55)); h.inputs['Radial Roughness'].default_value = .65 if WHITE else .50; h.inputs['IOR'].default_value = 1.50 if WHITE else 1.45; o = next(q for q in n.t.nodes if q.type == 'OUTPUT_MATERIAL'); n.t.links.new(h.outputs[0], o.inputs[0]); n.m.diffuse_color = (.62, .59, .54, 1) if WHITE else (.03, .022, .018, 1); return n.m
def coat(name):
    n = N(name); c, z = coat_color(n); leg = z[1]; wet = n.attr('zone', 'Alpha')
    a = n.noise(1., 4., .6, n.map((24, 260, 210), (0, -.35, 0))); a2 = n.noise(1., 3., .6, n.map((60, 640, 520), (0, -.35, 0))); b = n.noise(1., 4., .6, n.map((260, 260, 22))); b2 = n.noise(1., 3., .6, n.map((640, 640, 60)))
    s = n.fmix(leg, a, b); s2 = n.fmix(leg, a2, b2); st = n.add(n.mul(s, .55), n.mul(s2, .45))
    c = n.mix(1., c, n.mix(n.ramp(st, .28, .72), (.70, .68, .66) if WHITE else (.40, .38, .36), (1.12, 1.10, 1.07) if WHITE else (.85, .80, .75)), 'MULTIPLY')
    k, big = mud(n, z[2]); c, r = mud_on(n, k, big, c, n.fmix(wet, n.ramp(s, .3, .7, .46, .62) if WHITE else n.ramp(s, .3, .7, .50, .66), .40))
    v = n.noise(1., 1.5, .45, n.map((9., 9., 3.2)), .5); rid = n.ramp(n.math('ABSOLUTE', n.add(v, -.5)), .0, .030, 1., 0.); vein = n.mul(n.mul(rid, n.ramp(n.noise(4.3), .48, .62)), n.attr('vein')); h = n.bump(vein, .0035, .38); h = n.bump(st, n.fmix(k, .0016, .0003), .5 if WHITE else .38, h); h = n.bump(n.add(n.mul(k, .8), n.mul(k, big)), .004, .8, h)
    n.set(Base_Color=c, Roughness=r, Normal=h, Sheen_Weight=.22 if WHITE else .05, Sheen_Roughness=.4, Specular_IOR_Level=.4 if WHITE else .30, Coat_Weight=n.mul(wet, .22), Coat_Roughness=.28); n.b.inputs['Sheen Tint'].default_value = (.9, .87, .82, 1) if WHITE else (.30, .24, .20, 1); n.m.diffuse_color = (.62, .59, .54, 1) if WHITE else (.03, .022, .018, 1); return n.m
def hoof(name):
    n = N(name); ring = n.noise(1., 3., .5, n.map((6, 6, 130))); fib = n.noise(1., 3., .6, n.map((190, 190, 12))); c = n.mix(n.ramp(ring, .35, .65), (.045, .041, .038) if WHITE else (.060, .046, .034), (.10, .088, .078) if WHITE else (.13, .10, .074)); c = n.mix(n.mul(n.ramp(fib, .4, .7), .5), c, (.03, .026, .023)); q = n.split(n.attr('zone', 'Color')); k, big = mud(n, q[2]); c, r = mud_on(n, k, big, c, n.ramp(fib, .3, .7, .30, .5)); h = n.bump(ring, .004, .6); h = n.bump(fib, .001, .4, h); h = n.bump(n.mul(k, big), .006, .8, h); n.set(Base_Color=c, Roughness=r, Normal=h); n.m.diffuse_color = (.1, .09, .08, 1); return n.m
def eye(name):
    """dark brown iris, long level pupil, wet"""
    n = N(name); q = n.new('ShaderNodeSeparateXYZ'); n.put(q.inputs[0], n.rest); x, z = float(EYE[0][0]), float(EYE[0][2]); d = n.math('POWER', n.add(n.math('POWER', n.math('ABSOLUTE', n.mul(n.add(q.outputs[0], -x), 1 / .0135)), 2.), n.math('POWER', n.math('ABSOLUTE', n.mul(n.add(q.outputs[2], -z), 1 / .0075)), 2.)), .5); fib = n.noise(140., 3.); iris = n.mix(fib, (.010, .0042, .0020), (.040, .017, .0065)) if WHITE else n.mix(fib, (.007, .0028, .0014), (.026, .010, .004)); r = n.math('POWER', n.add(n.math('POWER', n.math('ABSOLUTE', n.mul(n.add(q.outputs[0], -x), 1 / .027)), 2.), n.math('POWER', n.math('ABSOLUTE', n.mul(n.add(q.outputs[2], -z), 1 / .024)), 2.)), .5)
    c = n.mix(n.ramp(d, .85, 1.2), (.002, .002, .002), iris); c = n.mix(n.ramp(r, .85, 1.05), c, (.012, .008, .007)); n.set(Base_Color=c, Roughness=.35, Specular_IOR_Level=.3, Coat_Weight=1., Coat_Roughness=.015); n.m.diffuse_color = (.01, .006, .004, 1); return n.m
def cornea(name):
    n = N(name); t = n.t; gl = n.new('ShaderNodeBsdfGlossy'); gl.inputs['Roughness'].default_value = .02; tr = n.new('ShaderNodeBsdfTransparent'); fr = n.new('ShaderNodeFresnel'); fr.inputs[0].default_value = 1.38; mx = n.new('ShaderNodeMixShader'); t.links.new(fr.outputs[0], mx.inputs[0]); t.links.new(tr.outputs[0], mx.inputs[1]); t.links.new(gl.outputs[0], mx.inputs[2]); out = next(q for q in t.nodes if q.type == 'OUTPUT_MATERIAL'); t.links.new(mx.outputs[0], out.inputs[0]); n.m.diffuse_color = (.01, .006, .004, 1); return n.m
def gum(name): n = N(name); n.set(Base_Color=(.22, .10, .08), Roughness=.3); return n.m
def plain(name, color, rough, metal=0., var=.25, scale=30., bump=.0006, spec=.5):
    n = N(name); q = n.noise(scale, 4.); q2 = n.noise(scale * .22, 3.); c = n.mix(n.ramp(q2, .3, .7), tuple(x * (1 - var) for x in color), tuple(x * (1 + var) for x in color)); c = n.mix(n.mul(n.ramp(q, .52, .75), .45), c, tuple(x * .4 for x in color)); n.set(Base_Color=c, Roughness=n.ramp(q, .3, .7, max(.05, rough - .1), rough + .12), Metallic=metal, Normal=n.bump(q, bump, .6)); n.m.diffuse_color = (*color, 1); return n.m
def steel(name, color, worn, rough=.26, dirt=(.03, .022, .016)):
    """polished or blackened plate: dents, scratches both ways, smudges, dirt near the edges (attribute 'edge' 1 at the rim), wear on the ridges"""
    n = N(name); e = n.attr('edge'); dent = n.noise(9., 2.); ham = n.cells(38., None, 'SMOOTH_F1'); s1 = n.ramp(n.noise(1., 3., .7, n.map((7, 420, 420), (.3, .5, .2))), .60, .72); s2 = n.ramp(n.noise(1., 3., .7, n.map((460, 460, 9), (.5, .2, .9))), .61, .73); s3 = n.ramp(n.noise(1., 3., .7, n.map((400, 8, 400), (.9, .1, .4))), .62, .74); scr = n.math('MAXIMUM', s1, n.math('MAXIMUM', s2, s3)); scr = n.mul(scr, n.ramp(n.noise(7.), .45, .65)); smu = n.noise(5., 6., .7)
    wear = n.mul(n.ramp(n.add(n.mul(e, .40), n.noise(16., 6., .75)), .62, .95), .75); c = n.mix(wear, color, worn); c = n.mix(n.mul(scr, .22), c, worn); dk = n.mul(n.ramp(n.add(n.mul(e, .35), n.noise(11., 6., .7)), .62, .86), .55); c = n.mix(dk, c, dirt)
    r = n.add(n.ramp(smu, .25, .75, rough - .03, rough + .13), n.mul(dk, .3)); r = n.add(r, n.mul(scr, .08)); h = n.bump(dent, .010, .30); h = n.bump(ham, .0011, .35, h); n.set(Base_Color=c, Metallic=n.ramp(dk, .0, 1., 1., .35), Roughness=r, Normal=h); n.m.diffuse_color = (*color, 1); return n.m
def leather(name, color, rough=.42):
    n = N(name); e = n.attr('edge'); g = n.cells(430., None, 'DISTANCE_TO_EDGE'); g2 = n.noise(26., 5., .65); g3 = n.noise(5., 3.); wr = n.noise(1., 3., .6, n.map((30, 120, 24))); c = n.mix(n.ramp(g3, .3, .7), tuple(x * .62 for x in color), tuple(x * 1.35 for x in color)); c = n.mix(n.mul(n.ramp(g2, .55, .8), .6), c, tuple(x * .3 for x in color)); c = n.mix(n.mul(n.ramp(n.add(n.mul(e, .5), g2), .72, 1.0), .5), c, tuple(min(1, x * 2.2 + .3 * max(color)) for x in color)); s = n.ramp(n.noise(1., 2., .7, n.map((260, 260, 14), (.6, .3, .2))), .64, .72); c = n.mix(n.mul(s, .3), c, tuple(min(1, x * 2.4 + .25 * max(color)) for x in color))
    h = n.bump(n.ramp(g, .0, .14), .00022, .4); h = n.bump(wr, .0022, .45, h); h = n.bump(g2, .002, .35, h); edge = n.mul(n.ramp(e, .55, 1.), .35); c = n.mix(edge, c, tuple(min(1, x * 1.9 + .15 * max(color)) for x in color)); n.set(Base_Color=c, Roughness=n.ramp(g2, .3, .75, rough - .08, rough + .20), Normal=h, Specular_IOR_Level=.34 if WHITE else .20); n.m.diffuse_color = (*color, 1); return n.m
