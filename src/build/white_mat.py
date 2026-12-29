"""Materials of the White knight and his things. All patterns hang on the rest place of every point (attribute `rest`), so nothing swims when he moves. Object attribute `mud`: 0 clean .. 1 after the fall."""
import bpy
class G:
    """Small helper to write node trees as sums"""
    def __init__(s, name):
        m = bpy.data.materials.get(name)
        if m: bpy.data.materials.remove(m)
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear(); s.out = s.t.nodes.new('ShaderNodeOutputMaterial')
    def n(s, kind, ins={}, out=0, **props):
        q = s.t.nodes.new('ShaderNode' + kind)
        for k, v in props.items(): setattr(q, k, v)
        for k, v in ins.items(): s.put(q.inputs[k], v)
        return q.outputs[out]
    def put(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
        elif isinstance(v, tuple) and len(v) == 3 and sock.type == 'RGBA': sock.default_value = (*v, 1)
        else: sock.default_value = v
    def math(s, op, a, b=0., c=0.): return s.n('Math', {0: a, 1: b, 2: c}, operation=op)
    def add(s, *a):
        r = a[0]
        for b in a[1:]: r = s.math('ADD', r, b)
        return r
    def mul(s, *a):
        r = a[0]
        for b in a[1:]: r = s.math('MULTIPLY', r, b)
        return r
    def step(s, x, a, b, c=0., d=1., kind='SMOOTHSTEP'): return s.n('MapRange', {0: x, 1: a, 2: b, 3: c, 4: d}, interpolation_type=kind)
    def mix(s, f, a, b): return s.n('Mix', {0: f, 6: a, 7: b}, 2, data_type='RGBA')
    def attr(s, name, kind='GEOMETRY', out='Fac'): q = s.t.nodes.new('ShaderNodeAttribute'); q.attribute_name = name; q.attribute_type = kind; return q.outputs[out]
    def at(s, scale=(1, 1, 1), rot=(0, 0, 0)): return s.n('Mapping', {'Vector': s.pos, 'Scale': scale, 'Rotation': rot})
    def noise(s, scale=1., detail=3., rough=.55, vec=None, dist=0.): return s.n('TexNoise', {'Vector': vec or s.pos, 'Scale': scale, 'Detail': detail, 'Roughness': rough, 'Distortion': dist})
    def bump(s, height, dist, strength=1., normal=None): return s.n('Bump', {'Height': height, 'Distance': dist, 'Strength': strength, **({'Normal': normal} if normal else {})})
    def principled(s, color, rough, metal=0., normal=None, **more): return s.n('BsdfPrincipled', {'Base Color': color, 'Roughness': rough, 'Metallic': metal, **({'Normal': normal} if normal else {}), **{k.replace('_', ' '): v for k, v in more.items()}})
    def done(s, bsdf, color=(.5, .5, .5)): s.t.links.new(bsdf, s.out.inputs[0]); s.m.diffuse_color = (*color, 1); return s.m
    def done_dark(s): return s.done(s.principled((.004, .0035, .003), .8), (.01, .01, .01))
    def start(s, prop=False): s.pos = s.attr('rest', out='Vector'); s.ao = s.attr('ao'); return s
    def soil(s, q, fine, strength=1.):
        """Wet mud, dark as the churned field: q = how much of it (a film below .5, thick above .7). Uneven gleam: smooth where water stands on it, dull on the crumbs"""
        lump = s.noise(34., 4., .52, dist=.7); grain = s.noise(230., 3., .6); wet = s.noise(11., 4., .6); h = s.add(s.mul(lump, .9), s.mul(grain, .13)); nm = s.bump(h, .0046 * strength, 1.)
        col = s.mix(s.step(lump, .34, .68), (.0150, .0072, .0033), (.0390, .0192, .0090)); col = s.mix(s.mul(s.step(grain, .60, .74), .35), col, (.052, .0265, .0130))
        return s.principled(col, s.add(s.step(wet, .44, .64, .56, .27), s.mul(s.step(grain, .50, .72), .14)), 0., nm, Specular_IOR_Level=.42, Specular_Tint=(1., .94, .88), Coat_Weight=s.mul(s.step(wet, .54, .68), .16), Coat_Roughness=.15)
    def muddy(s, clean, normal=None, amount=0., strength=1.):
        """Wet mud over the clean material. `mudw` (per point, white_mud.py) is the finished field: above .5 mud (there the coat with real thickness lies on it), below it the steel stays neutral, with specks; the edge runs out in streaks"""
        mud = s.attr('mud', 'OBJECT'); w = s.add(s.attr('mudw'), amount); fine = s.noise(95., 4., .62); q = s.add(w, s.mul(s.add(fine, -.5), .16), s.mul(s.add(mud, -1.), 1.2)); some = s.step(mud, .3, .8)
        streak = s.noise(1., 5., .65, s.at((60, 60, 4.5))); thick = s.step(s.add(q, s.mul(s.add(streak, -.5), .16)), .43, .56); near = s.mul(s.step(w, .06, .46), .085)
        sp = s.step(s.add(s.noise(48., 2., .5), near), .765, .785); sp2 = s.step(s.add(s.noise(125., 1.5, .5), near), .775, .80); spots = s.mul(s.math('MAXIMUM', sp, sp2), some)
        return s.n('MixShader', {0: s.math('MAXIMUM', thick, spots), 1: clean, 2: s.soil(s.math('MAXIMUM', q, s.mul(spots, .6)), fine, strength)})
def lumps():
    """Loose lumps of mud that stand up from the plates"""
    g = G('white.lumps').start(); return g.done(g.soil(1., None), (.05, .025, .013))
def coat():
    """The coat of mud with real thickness: while `mud` grows it spreads from the thickest places"""
    g = G('white.mudcoat').start(); q = g.add(g.attr('mudw'), g.mul(g.add(g.attr('mud', 'OBJECT'), -1.), 1.2)); return g.done(g.n('MixShader', {0: g.step(g.add(q, g.mul(g.add(g.noise(1., 5., .65, g.at((60, 60, 4.5))), -.5), .16)), .43, .56), 1: g.n('BsdfTransparent'), 2: g.soil(q, None)}), (.05, .025, .013))
def straw():
    g = G('white.straw').start(); a = g.attr('along'); c = g.mix(a, (.40, .27, .11), (.24, .15, .06)); c = g.mix(g.step(g.noise(60., 3.), .42, .60), c, (.04, .021, .010)); return g.done(g.principled(c, .5, 0., Specular_IOR_Level=.4), (.6, .45, .2))
def steel(name='white.steel', tone=1., rough=0., dirt=1.):
    """Worn polished plate: cloudy polish, smudges, fine scratches in four directions, shallow dents, dark seams, a little rust"""
    g = G(name).start(); broad = g.noise(4.2, 5., .62, dist=.4); smudge = g.noise(17., 6., .68, dist=.9); wipe = g.noise(1., 5., .66, g.at((14, 70, 8), (.5, .3, .2))); film = g.mul(g.step(wipe, .46, .70), g.step(broad, .62, .36))
    scr = [g.noise(1., 2.5, .6, g.at(sc, ro)) for sc, ro in (((420, 420, 7), (.5, .25, 0)), ((8, 380, 380), (.2, 0, .7)), ((340, 6, 340), (.9, .4, -.5)), ((520, 520, 16), (-.8, .6, .3)))]; fresh = g.add(*[g.step(x, a, a + .035) for x, a in zip(scr, (.665, .675, .68, .69))]); haze = g.add(g.step(scr[0], .45, .70), g.step(scr[1], .47, .72), g.step(scr[2], .47, .72))
    hammer = g.noise(21., 1.2, .4); dent = g.step(g.noise(9.5, .6, .4), .66, .82); nick = g.step(g.noise(70., 1., .4), .74, .80); pit = g.noise(150., 2., .5); corner = g.step(g.ao, .97, .42); deep = g.step(g.ao, .62, .25)
    base = g.mix(g.step(broad, .3, .7), tuple(x * tone for x in (.375, .365, .35)), tuple(x * tone for x in (.55, .535, .505))); base = g.mix(g.mul(g.step(smudge, .48, .70), .52), base, tuple(x * tone for x in (.225, .21, .185))); base = g.mix(g.mul(film, .50), base, tuple(x * tone for x in (.20, .175, .145))); base = g.mix(g.mul(fresh, .42), base, (.72, .70, .67)); base = g.mix(g.mul(corner, .72 * dirt), base, (.085, .068, .052)); base = g.mix(g.mul(deep, .45 * dirt), base, (.018, .013, .010)); rust = g.mul(g.step(pit, .67, .75), g.step(broad, .62, .42)); base = g.mix(g.mul(rust, .7), base, (.125, .075, .045))
    r = g.add(.245 + rough, g.mul(film, .12), g.mul(g.step(broad, .28, .72), .13), g.mul(g.step(smudge, .42, .74), .20), g.mul(g.step(wipe, .42, .66), .09), g.mul(haze, .04), g.mul(corner, .20), g.mul(rust, .2)); h = g.add(hammer, g.mul(dent, -1.7), g.mul(nick, -.35), g.mul(fresh, -.030), g.mul(haze, .006), g.mul(rust, -.03)); nm = g.bump(h, .0021, .62)
    return g.done(g.muddy(g.principled(base, r, 1., nm)), (.62, .62, .64))
def gold(name='white.gold'):
    g = G(name).start(); a = g.noise(38., 4., .6); b = g.noise(7., 3., .5); corner = g.step(g.ao, .9, .4); c = g.mix(g.step(a, .35, .7), (.40, .225, .055), (.62, .385, .115)); c = g.mix(g.mul(g.step(g.noise(60., 3., .6), .62, .72), .6), c, (.42, .38, .32)); c = g.mix(g.mul(corner, .7), c, (.09, .05, .02))
    return g.done(g.muddy(g.principled(c, g.add(.26, g.mul(a, .2), g.mul(corner, .2)), 1., g.bump(a, .0006, .5)), amount=-.06), (.7, .47, .17))
def rivet(): g = G('white.rivet').start(); return g.done(g.muddy(g.principled(g.mix(g.step(g.ao, .95, .5), (.55, .54, .53), (.10, .08, .065)), .3, 1.)), (.5, .5, .5))
def inside(): g = G('white.inside').start(); return g.done(g.principled(g.mix(g.noise(20.), (.095, .087, .077), (.21, .19, .17)), .50, .8), (.10, .10, .10))
def enamel(name='white.enamel', color=(.69, .61, .485), amount=0., under=(.17, .14, .11)):
    """White enamel and painted wood: hair cracks, stains, chips at the edges"""
    g = G(name).start(); a = g.noise(4.5, 5., .6); st = g.noise(16., 6., .7, dist=.5); corner = g.step(g.ao, .95, .5); d = tuple(x * .80 for x in color); c = g.mix(g.step(a, .3, .7), color, (color[0] * .88, color[1] * .87, color[2] * .82)); c = g.mix(g.mul(g.step(st, .48, .78), .55), c, (.30, .22, .13)); c = g.mix(g.mul(corner, .6), c, (.12, .085, .05)); chip = g.step(g.add(g.noise(55., 5., .7), g.mul(corner, .10)), .70, .715); c = g.mix(chip, c, under)
    return g.done(g.muddy(g.principled(c, g.add(.36, g.mul(st, .25)), 0., g.bump(g.add(g.mul(chip, -1.), g.mul(g.noise(18., 2.), .8)), .0007, .8), Coat_Weight=.15, Coat_Roughness=.22), amount=amount), color)
def leather(name, color, rough=.5, bump=1., mud=0.):
    g = G(name).start(); a = g.noise(9., 5., .6); f = g.noise(230., 3., .6); c = g.mix(g.step(a, .3, .75), color, tuple(x * .62 for x in color)); c = g.mix(g.mul(g.step(g.ao, .95, .45), .7), c, tuple(x * .22 for x in color))
    return g.done(g.muddy(g.principled(c, g.add(rough, g.mul(a, .15)), 0., g.bump(g.add(f, g.mul(g.noise(30., 3.), 1.6)), .0008 * bump, .8), Specular_IOR_Level=.45), amount=mud), color)
def mail():
    g = G('white.mail').start(); q = g.t.nodes.new('ShaderNodeTexVoronoi'); q.feature = 'DISTANCE_TO_EDGE'; q.inputs['Scale'].default_value = 128.; q.inputs['Randomness'].default_value = .55; g.t.links.new(g.pos, q.inputs['Vector']); e = q.outputs[0]; ring = g.step(e, .20, .06); core = g.step(e, .0, .11, .55, 1.); c = g.mix(ring, (.006, .0055, .005), g.mix(g.noise(40.), (.16, .155, .15), (.36, .35, .34)))
    return g.done(g.muddy(g.principled(c, .36, g.step(ring, .2, .7), g.bump(g.mul(ring, core), .0022, 1.))), (.06, .06, .06))
def silk():
    g = G('white.silk').start(); w = g.noise(1., 2., .5, g.at((900, 900, 60))); c = g.mix(g.step(g.noise(14., 3.), .3, .7), (.60, .125, .205), (.50, .088, .155)); c = g.mix(g.mul(g.step(g.ao, .9, .35), .5), c, (.20, .022, .05)); n = g.bump(g.add(g.mul(w, .3), g.mul(g.noise(60., 3., .55, dist=1.2), .9)), .0011, .7); b = g.principled(c, .47, 0., n, Specular_IOR_Level=.38, Sheen_Weight=.5, Sheen_Roughness=.4, Sheen_Tint=(1., .62, .70), Anisotropic=.5)
    t = g.n('BsdfTranslucent', {'Color': (.75, .16, .25)}); return g.done(g.muddy(g.n('MixShader', {0: .14, 1: b, 2: t}), amount=-.12, strength=.35), (.62, .14, .23))
def feather():
    g = G('white.feather').start(); a = g.attr('along'); c = g.mix(g.noise(40.), (.86, .84, .80), (.74, .71, .66)); b = g.principled(c, .62, 0., Sheen_Weight=.4); t = g.n('BsdfTranslucent', {'Color': (.86, .83, .78)}); cl = g.n('MixShader', {0: .42, 1: b, 2: t})
    mud = g.attr('mud', 'OBJECT'); q = g.add(g.mul(a, .62), g.mul(g.add(g.noise(16., 4., .6), -.5), 1.3), g.mul(g.add(mud, -1.), 1.6)); f = g.mul(g.step(q, .24, .42), .95); d = g.principled(g.mix(g.noise(30.), (.018, .009, .0045), (.055, .028, .014)), .4); return g.done(g.n('MixShader', {0: f, 1: cl, 2: d}), (.85, .84, .81))
def hair():
    g = G('white.locks'); a, al = g.attr('tone'), g.attr('along'); g.pos = g.attr('rest', out='Vector'); hi = g.t.nodes.new('ShaderNodeHairInfo').outputs['Random']; c = g.mix(g.step(al, .05, .6), (.13, .056, .018), (.42, .200, .060)); c = g.mix(g.step(a, .45, 1.), c, (.56, .310, .108)); c = g.mix(g.step(a, .38, .0), c, (.12, .060, .022)); c = g.mix(g.mul(hi, .30), c, (.24, .125, .048)); mud = g.attr('mud', 'OBJECT'); q = g.add(g.mul(al, .45), g.mul(g.add(g.noise(13., 4., .6), -.5), 1.4), g.mul(g.add(mud, -1.), 1.6)); f = g.step(q, .24, .44)
    clean = g.n('BsdfHairPrincipled', {'Color': c, 'Roughness': .26, 'Radial Roughness': .36, 'IOR': 1.55, 'Random Roughness': .25}, parametrization='COLOR'); d = g.principled((.045, .025, .014), .42); return g.done(g.n('MixShader', {0: g.mul(f, .85), 1: clean, 2: d}), (.45, .28, .12))
def all_():
    return {'steel': steel(), 'gold': gold(), 'rivet': rivet(), 'inside': inside(), 'enamel': enamel(), 'mail': mail(), 'silk': silk(), 'feather': feather(), 'hair': hair(), 'lumps': lumps(), 'coat': coat(), 'straw': straw(), 'hole': G('white.hole').done_dark(), 'belt': leather('white.belt', (.60, .52, .41), .45, 1., .10), 'glove': leather('white.glove', (.035, .026, .02), .6), 'strap': leather('white.strap', (.06, .035, .02), .55)}
