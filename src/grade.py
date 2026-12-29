"""Director of photography: lens and focus per shot, haze, extra light (what a film crew does with reflectors), exposure and contrast. add(ctx) is called last."""
import bpy
import numpy as np
from mathutils import Matrix
from common import *
# ---------- focus: shot: list of (second, actor bone the eye should be on), f-stop. The focus glides between the moments. ----------
FOCUS = {1: ([(0, 'white.head')], 11), 2: (6.6, .8), 3: ([(0, 'white.uarm.R'), (1.95, 'lady.head')], 5.6), 4: ([(0, 'white.head')], 2.8), 5: ([(0, 'dark.head')], 3.2), 6: ([(0, 'white.head')], 4), 7: ([(0, 'dark.head')], 4), 9: ([(0, 'white.chest')], 11), 10: ([(0, 'white.chest')], 5),
         11: ([(0, 'white.chest')], 4), 12: ([(0, 'white.head'), (.7, 'dark.chest')], 8), 13: ([(0, 'white.chest')], 4.5), 14: ([(0, 'white.chest')], 11), 15: ([(0, 'lady.head')], 2.8), 16: ([(0, 'white.head')], 4), 17: ([(0, 'white.head')], 2.8), 18: ([(0, 'dark.head')], 2.8), 19: ([(0, 'white.chest'), (.75, 'dark.chest')], 11),
         20: ([(0, 'dark.chest')], 4), 21: ([(0, 'white.head')], 8), 22: ([(0, 'white.chest')], 8), 23: ([(0, 'white.chest')], 4.5), 24: ([(0, 'white.chest')], 4.5), 25: ([(0, 'lady.head')], 2.5), 26: ([(0, 'dark.chest')], 5), 27: ([(0, 'white.chest')], 3.2), 28: ([(0, 'lady.head')], 3.5), 29: ([(0, 'white.chest')], 4), 30: ([(0, 'white.chest')], 4)}
WARM, SOFT, COOL, KEY, RIM = (1., .80, .58), (1., .89, .76), (.80, .90, 1.), (1., .82, .62), (1., .90, .76)
# ---------- reflectors near a face: who, metres to the right / up / toward the camera (seen from the camera), size, light on the face in W/m2 (the sun gives 7), colour ----------
FACE = {13: [('dark', 1.4, 1.5, -1.7, 1.4, 5., RIM)], 23: [('dark', 1.4, 1.5, -1.7, 1.4, 5., RIM)], 26: [('dark', 1.7, .5, 2.2, 1.7, 5.5, KEY), ('dark', 1.5, 1.5, -1.6, 1.3, 9., RIM)], 4: [('white', -1.1, .35, 1.2, 1.1, 1.3, SOFT)], 5: [('dark', -1.0, .45, .75, .7, 5.5, KEY), ('dark', 1.0, .75, -.9, .8, 5., RIM)], 6: [('white', .9, .3, 1.6, 1.3, 1.0, SOFT)], 7: [('dark', -1.6, .7, 1.4, 1.2, 4., KEY), ('dark', 1.5, 1.1, -1.3, 1.2, 5., RIM)], 16: [('white', -1.0, .2, 1.3, 1.1, 1.3, SOFT)], 17: [('white', .9, .25, 1.2, 1.1, 1.2, SOFT)], 18: [('dark', -.95, .30, .85, .7, 5.5, KEY), ('dark', 1.1, .8, -.9, .8, 5., RIM)],
        20: [('dark', -2.0, .9, 2.2, 1.8, 1.1, KEY), ('dark', 1.4, 1.6, -1.6, 1.4, 6., RIM)], 24: [('white', -.6, .9, 3., 2.2, .9, SOFT)], 27: [('white', -.5, .7, 2.2, 2., 1.3, SOFT)], 30: [('white', -.5, .8, 3., 2.4, .9, SOFT), ('dark', -2.0, .3, 2.2, 1.6, 3.4, KEY), ('dark', 1.4, 1.3, -1.5, 1.2, 6., RIM)]}
BOX = {13: .70, 23: .68, 26: .66, 30: .60}         # how strong the bounce into the royal box is, where it differs from the rule in sees_box()
EXPOSE = {2: .50, 8: .30, 15: .10, 25: .10, 28: .10, 6: .12, 10: .22, 11: .24, 13: .20, 17: .10, 19: .05, 20: .25, 21: .12, 22: .10, 23: .20, 24: .06, 26: .16, 27: .18, 29: .12, 30: .16}      # side shots: the sun is behind the riders, so the lens opens a little
SHUTTER = {1: .22, 2: .18, 3: .22, 4: .22, 5: .22, 6: .22, 7: .22, 8: .18, 14: .25, 15: .22, 16: .22, 17: .22, 18: .22, 19: .25, 20: .30, 21: .25, 22: .28, 23: .36, 24: .32, 25: .20, 28: .10, 29: .20, 30: .13}      # shorter exposure where the shaking camera or the rush would smear everything
RAKE = {11: 10., 13: 12., 20: 11.5, 23: 12., 24: 10.5, 26: 12.5, 27: 11., 29: 10., 30: 12.5}      # side shots: the low sun comes over the royal box from behind right; stronger and warmer here, with less light of the sky, so that it draws edges on helmets, shoulders, blades and fence and lies in patches on the mud
def place(T, name):
    import skel
    a, _, b = name.partition('.')
    if 'a/' + a in T.d: return T.d['a/' + a][:, skel.ACTORS[a].names.index(b), :3, 3].astype(float)
    return staged_pos(T.n, name)
def smooth(d, k=3): return np.stack([np.convolve(np.pad(c, k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), 'valid') for c in np.atleast_2d(np.asarray(d, float).T)], -1)
def focus(ctx):
    T, fr, cam = ctx['T'], ctx['frames'], ctx['cam']; M, lens = camera(T.n)
    if T.n not in FOCUS: return
    pts, stop = FOCUS[T.n]
    if isinstance(pts, float): d = np.full(len(fr), pts)
    else:
        D = [(t, np.sum((place(T, k) - M[:, :3, 3]) * -M[:, :3, 2], -1)) for t, k in pts]; d = 1 / np.maximum(.3, D[0][1])            # glides in dioptres, as a lens does
        for (t0, a), (t1, b) in zip(D, D[1:]): k = ease((T.t - t1) / .4 + .5); d = d * (1 - k) + k / np.maximum(.3, b)
        d = 1 / d
    cam.data.dof.use_dof = True; cam.data.dof.aperture_fstop = stop; cam.data.dof.aperture_blades = 0; ctx['curves'](cam.data, 'dof.focus_distance', smooth(d)[:, 0], fr)
def lamp(ctx, name, at, aim, size, E, colour, gloss=.25, only=None, block=None, spread=180., height=None):
    """Soft invisible light at `at` (rows, 3) or one place, looking at `aim`; E: what arrives there in W/m2"""
    at, aim = np.asarray(at, float), np.asarray(aim, float); mv = at.ndim > 1; d = aim - at; r = np.linalg.norm(d, axis=-1).mean(); l = bpy.data.lights.new(name, 'AREA'); l.shape = 'ELLIPSE' if height is None else 'RECTANGLE'; l.size = size; l.size_y = height or size; l.color = colour; h = np.radians(spread) / 2; l.energy = E * np.pi * r * r * (1 - h / np.tan(h) if spread < 179 else 1.); l.specular_factor = gloss; l.spread = np.radians(spread); l.cycles.max_bounces = 1
    o = bpy.data.objects.new(name, l); ctx['scene'].collection.objects.link(o); o.visible_camera = False; z = -unit(d.mean(0) if mv else d); x = unit(np.cross([0, 0, 1.], z)); R = np.stack([x, np.cross(z, x), z], -1); o.matrix_world = Matrix(mat4(R, at[0] if mv else at))
    if mv: ctx['curves'](o, 'location', at, ctx['frames'])
    for coll, k in ((only, 'receiver_collection'), (block, 'blocker_collection')):
        if coll:
            c = bpy.data.collections.new(name + k[:4]); setattr(o.light_linking, k, c)
            for q in coll: c.objects.link(q)
    return o
def sees_box(M, lens):
    """0 when the royal box is never in the picture, 1 when we are close to it, .62 from far away (there it must stay a shaded place in a sunny field)"""
    P = np.array([(x, y, z) for x in (-3.8, -1.9, 0, 1.9, 3.8) for y in (10.5, 13.3) for z in (1.6, 3.2, 4.6)]); q = np.einsum('fji,fkj->fki', M[:, :3, :3], P[None] - M[:, None, :3, 3]); d = np.maximum(.2, -q[..., 2]); on = (q[..., 2] < -.2) & (abs(q[..., 0]) / d < 18 / lens) & (abs(q[..., 1]) / d < 18 / lens * .43)
    return 0. if not on.any() else 1. if np.linalg.norm(M[:, :3, 3] - (0, 12, 3), axis=1).min() < 9.5 else .90
def light(ctx):
    n, T = ctx['n'], ctx['T']; M, lens = camera(n); mid = len(M) // 2; R = M[mid, :3, :3]
    e = BOX.get(n, sees_box(M, lens))
    if e:
        court = [o for c in bpy.data.collections if c.name.split('.')[0].split('_')[0] in ('box', 'lady', 'guard', 'king', 'queen') for o in c.objects if o.type in ('MESH', 'CURVES')]; court = list(dict.fromkeys(court)); people = [o for o in court if not any(c.name.split('.')[0] == 'box' for c in o.users_collection)]; print(f'  royal box lit {e}, {len(court)} things shade it')            # nobody outside the box throws a shadow into it
        g = .04 if n == 28 else .4; lamp(ctx, 'box.key', (-3.1, 8.6, 4.3), (.3, 12.1, 2.7), 2.6, 1.7 * e, (1., .86, .68), g, height=1.4); lamp(ctx, 'box.bounce', (.8, 9.7, 1.9), (.3, 12.6, 2.6), 7., .42 * e, WARM, g * .25, height=1.1); lamp(ctx, 'box.rim', (1.6, 13.3, 4.75), (-.6, 11.6, 3.1), 3.2, 1.0 * e, (1., .93, .84), .5, people, height=.5)      # no shadow linking here (block=): it made every frame 4 times slower
    for i, (who, r, u, b, size, E, c) in enumerate(FACE.get(n, ())): p = smooth(place(T, who + '.head')) + (0, 0, .08); lamp(ctx, f'face{i}', p + R @ np.array([r, u, b]), p, size, E, c, .9 if who == 'dark' else .35, spread=85. if n in RAKE and who == 'dark' else 180.)
    if n == 2: lamp(ctx, 'stand.rim', (-7.5, 17.4, 6.8), (-13.8, 12.3, 2.6), 5., 7., RIM, .4, height=1.6)                       # the sun over the trees, on hats, shoulders and hands
    if n == 21:                                                      # a small light that goes through the slit of the helmet onto the eye nearest to us
        import skel
        head = [o for o in bpy.data.objects if o.type in ('MESH', 'CURVES') and any('white_head' in c.name for c in o.users_collection)]; eye = [o for o in head if o.type == 'MESH' and 'eye' in o.name.lower()]; k = skel.WHITE.names.index('head'); W = T.d['a/white'][:, k].astype(float); off = np.array([.09, .032, .08])
        if eye: v = np.empty(len(eye[0].data.vertices) * 3, np.float32); eye[0].data.vertices.foreach_get('co', v); v = v.reshape(-1, 3); off = np.r_[v[:, 0].mean(), abs(v[:, 1]).mean(), v[:, 2].mean()] - skel.WHITE.raw['head'] * (1, 0, 1); off = off * skel.WHITE.size['head'][0]
        E2 = [np.einsum('fij,j->fi', W[:, :3, :3], off * (1, s, 1)) + W[:, :3, 3] for s in (1, -1)]; e = min(E2, key=lambda p: np.linalg.norm(p[mid] - M[mid, :3, 3])); fwd = W[mid, :3, :3] @ np.array([1., 0, 0]); to = unit(M[mid, :3, 3] - e[mid]); d = unit(fwd + to * .22 + np.array([0, 0, .06])); print('  eyes:', [o.name for o in eye], off.round(3)); lamp(ctx, 'eyes', e + d * .55, e, .10, 1.25, (.82, .92, 1.), 1., head, head)
def haze(m, amount=720.):
    """Morning air: everything far away fades toward the light of the sky, warmer against the sun. Costs nothing: it is part of the material."""
    t = m.node_tree
    if not t or t.get('air'): return
    out = next((n for n in t.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if not out or not out.inputs[0].links: return
    s = out.inputs[0].links[0].from_socket; g = bpy.data.node_groups.get('air') or air(240.); a = t.nodes.new('ShaderNodeGroup'); a.node_tree = g; t.links.new(s, a.inputs[0]); t.links.new(a.outputs[0], out.inputs[0]); m.cycles.emission_sampling = 'NONE'; t['air'] = 1
def air(far):
    g = bpy.data.node_groups.new('air', 'ShaderNodeTree'); g.interface.new_socket('Shader', in_out='INPUT', socket_type='NodeSocketShader'); g.interface.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader'); N, L = g.nodes.new, g.links.new
    def math(op, a, b=0., c=0.):
        n = N('ShaderNodeMath'); n.operation = op
        for i, v in enumerate((a, b, c)): (L(v, n.inputs[i]) if hasattr(v, 'node') else setattr(n.inputs[i], 'default_value', v))
        return n.outputs[0]
    i, o, cd, geo, lp = N('NodeGroupInput'), N('NodeGroupOutput'), N('ShaderNodeCameraData'), N('ShaderNodeNewGeometry'), N('ShaderNodeLightPath'); dist = math('MAXIMUM', math('SUBTRACT', cd.outputs['View Distance'], 13.), 0.); f = math('SUBTRACT', 1., math('EXPONENT', math('DIVIDE', dist, -far))); f = math('MULTIPLY', math('MULTIPLY', f, .80), lp.outputs['Is Camera Ray'])
    dot = N('ShaderNodeVectorMath'); dot.operation = 'DOT_PRODUCT'; L(geo.outputs['Incoming'], dot.inputs[0]); dot.inputs[1].default_value = tuple(-unit(SUN * [1, 1, .4])); k = math('MULTIPLY_ADD', dot.outputs['Value'], .5, .5); mix = N('ShaderNodeMix'); mix.data_type = 'RGBA'; L(k, mix.inputs[0]); mix.inputs[6].default_value = (.50, .60, .74, 1); mix.inputs[7].default_value = (.95, .87, .73, 1)
    e = N('ShaderNodeEmission'); L(mix.outputs[2], e.inputs[0]); e.inputs[1].default_value = .70; ms = N('ShaderNodeMixShader'); L(f, ms.inputs[0]); L(i.outputs[0], ms.inputs[1]); L(e.outputs[0], ms.inputs[2]); L(ms.outputs[0], o.inputs[0]); return g
BUILT, SUN = np.array([-.45, -.55, .75]), unit(np.array([.60, .45, .50]))      # the arena was built with the sun behind the camera, which lights everything flat; now it stands low at the side and a little behind: edges shine, faces of things get shape, crowd and box lie in shade
def deeper(name, value=.50, sat=.82):
    """The royal purple was as loud as a poster: the same cloth, dyed darker"""
    m = bpy.data.materials.get(name); b = m and m.node_tree and next((x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED'), None)
    if not b or m.get('deeper'): return
    i = b.inputs['Base Color']; m['deeper'] = 1
    if not i.links: c = i.default_value; g = sum(c[:3]) / 3; i.default_value = (*[(g + (x - g) * sat) * value for x in c[:3]], 1); return
    q = i.links[0].from_socket; h = m.node_tree.nodes.new('ShaderNodeHueSaturation'); h.inputs['Saturation'].default_value = sat; h.inputs['Value'].default_value = value; m.node_tree.links.new(q, h.inputs['Color']); m.node_tree.links.new(h.outputs[0], i)
def less_shine(k):
    """Shot 24 looks low over the field, straight toward the sun: the whole wet ground turned pale. Less mirror, same mud"""
    for m in bpy.data.materials:
        if m.name.split('.0')[0] not in ('mud', 'mud.near', 'mud.wide', 'mud.clod') or not m.node_tree or m.get('less'): continue
        m['less'] = 1; N, L = m.node_tree.nodes.new, m.node_tree.links.new
        for b in [x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED']:
            i = b.inputs['Specular IOR Level']
            if i.links: q = i.links[0].from_socket; x = N('ShaderNodeMath'); x.operation = 'MULTIPLY'; L(q, x.inputs[0]); x.inputs[1].default_value = k; L(x.outputs[0], i)
            else: i.default_value *= k
            r = b.inputs['Roughness']
            if r.links: q = r.links[0].from_socket; x = N('ShaderNodeMath'); x.operation = 'MAXIMUM'; L(q, x.inputs[0]); x.inputs[1].default_value = .32; L(x.outputs[0], r)
def brown_mud(k=1.5):
    """The field drowned in black: the same mud, a lighter wet brown"""
    for m in bpy.data.materials:
        if m.name.split('.0')[0] not in ('mud', 'mud.near', 'mud.wide', 'mud.clod') or not m.node_tree or m.get('brown'): continue
        m['brown'] = 1
        for b in [x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED']:
            i = b.inputs['Base Color']
            if i.links: q = i.links[0].from_socket; h = m.node_tree.nodes.new('ShaderNodeHueSaturation'); h.inputs['Value'].default_value = k; m.node_tree.links.new(q, h.inputs['Color']); m.node_tree.links.new(h.outputs[0], i)
def wet_mud(warm=False, dark=.55):
    """Thrown mud was made for a sun behind the camera; against the light every flat piece shone like a scrap of paper. Duller, darker, only a small gleam"""
    for m in bpy.data.materials:
        if m.name.split('.0')[0] not in ('fx.mud', 'fx.foil', 'fx.pit', 'fx.crown', 'fx.water') or m.get('dull') or not m.node_tree: continue
        b = next((x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED'), None); m['dull'] = 1; N, L = m.node_tree.nodes.new, m.node_tree.links.new
        if not b: continue
        solid = 'water' not in m.name; b.inputs['Coat Weight'].default_value = min(.10, b.inputs['Coat Weight'].default_value); b.inputs['Coat Roughness'].default_value = .3; b.inputs['Specular IOR Level'].default_value = .22 if solid else .4
        if solid and warm: b.inputs['Specular Tint'].default_value = (1., .74, .50, 1)      # the bank of mud beside White lies in the shade and mirrored the blue sky: grey
        if solid: b.inputs['Transmission Weight'].default_value = 0.
        r = b.inputs['Roughness']
        if r.links: q = r.links[0].from_socket; x = N('ShaderNodeMath'); x.operation = 'MAXIMUM'; L(q, x.inputs[0]); x.inputs[1].default_value = .42; L(x.outputs[0], r)
        else: r.default_value = max(r.default_value, .40 if solid else .15)
        c = b.inputs['Base Color']
        if solid and c.links: q = c.links[0].from_socket; h = N('ShaderNodeHueSaturation'); h.inputs['Value'].default_value = dark; L(q, h.inputs['Color']); L(h.outputs[0], c)
        elif solid: v = c.default_value; k = min(1., .035 / max(1e-4, max(v[:3]))); c.default_value = (*[x * k for x in v[:3]], 1)
def wet_field(gloss):
    """Shot 27 looks away from the sun: the field lay there light and dry, with straw all over. The same soaked earth as in 24 and 26: smoother, so that it gleams (the darker brown comes from brown_mud)"""
    for m in bpy.data.materials:
        if m.name.split('.0')[0] not in ('mud', 'mud.near', 'mud.wide', 'mud.clod') or not m.node_tree or m.get('soaked'): continue
        m['soaked'] = 1; N, L = m.node_tree.nodes.new, m.node_tree.links.new
        for b in [x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED']:
            r = b.inputs['Roughness']
            if r.links: q = r.links[0].from_socket; x = N('ShaderNodeMath'); x.operation = 'MULTIPLY'; L(q, x.inputs[0]); x.inputs[1].default_value = gloss; L(x.outputs[0], r)
            else: r.default_value *= gloss
def less_straw(keep=.22, dull=.30):
    """From the fall on the field is churned up: most of the straw is trodden under, the rest is soaked and brown. The same in every shot from 24 on"""
    o = bpy.data.objects.get('straw')
    if not o or o.type != 'MESH' or o.get('trodden'): return
    m = o.data; n = len(m.vertices) // 6; P = np.empty(len(m.vertices) * 3, np.float32); m.vertices.foreach_get('co', P); P = P.reshape(-1, 6, 3) if len(P) == n * 18 else None
    if P is None: return
    P[np.random.default_rng(27).random(n) > keep, :, 2] -= .6; m.vertices.foreach_set('co', P.ravel()); o['trodden'] = 1; a = m.attributes.get('tone')
    if a: t = np.empty(len(a.data), np.float32); a.data.foreach_get('value', t); a.data.foreach_set('value', t * dull)
    m.update()
def dull_blade():
    """The thrown sword was a mirror for the lamp over the royal box: pure white. Now steel: one bevel of the blade dark, the other mid grey, a bright line along the edge on the side of the sky"""
    for m in {s.material for o in bpy.data.objects if any(c.name.split('.')[0] == 'sword_g' for c in o.users_collection) for s in o.material_slots if s.material}:
        N = m.node_tree.nodes; K = m.node_tree.links; side = None
        if 'blade' in m.name.lower():
            tc, sp = N.new('ShaderNodeTexCoord'), N.new('ShaderNodeSeparateXYZ'); K.new(tc.outputs['Object'], sp.inputs[0])
            def ramp(v, a, b, lo, hi): r = N.new('ShaderNodeMapRange'); r.interpolation_type = 'SMOOTHSTEP'; K.new(v, r.inputs[0]); [setattr(r.inputs[k], 'default_value', q) for k, q in zip((1, 2, 3, 4), (a, b, lo, hi))]; return r.outputs[0]
            su = N.new('ShaderNodeMath'); K.new(ramp(sp.outputs[1], .002, .012, *BEVEL), su.inputs[0]); K.new(ramp(sp.outputs[1], .0165, .0195, 0, .45), su.inputs[1]); side = su.outputs[0]
        for b in [x for x in N if x.type == 'BSDF_PRINCIPLED']:
            i = b.inputs['Base Color']; h = N.new('ShaderNodeHueSaturation'); h.inputs['Value'].default_value = .16
            v = N.new('ShaderNodeMapRange'); t = N.new('ShaderNodeValue'); K.new(t.outputs[0], v.inputs[0]); v.inputs[3].default_value = .30       # in the shade beside the guard the steel keeps its grey; it gets darker only as it is swung up under the lamp
            for f_, q in ((0, 0.), (27, 0.), (30, .6), (40, .6)): t.outputs[0].default_value = q; t.outputs[0].keyframe_insert('default_value', frame=f_)
            if side: K.new(side, v.inputs[4])
            else: v.inputs[4].default_value = .16
            K.new(v.outputs[0], h.inputs['Value'])
            if i.links: K.new(i.links[0].from_socket, h.inputs['Color'])
            else: h.inputs['Color'].default_value = i.default_value
            K.new(h.outputs[0], i)
            if side:                                                      # behind her head the blade mirrors only the dark roof: a real, used blade also scatters some of the light of the field
                me = b.inputs['Metallic']; ro = b.inputs['Roughness']; [K.remove(l) for l in list(me.links)]; me.default_value = .55; q_ = N.new('ShaderNodeHueSaturation'); q_.inputs['Color'].default_value = (.50, .52, .55, 1); e_ = N.new('ShaderNodeValue'); K.new(e_.outputs[0], q_.inputs['Value']); K.new(q_.outputs[0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = 1.
                for f_, q in ((15, 0.), (21, .13), (27, .13), (30, 0.)): e_.outputs[0].default_value = q; e_.outputs[0].keyframe_insert('default_value', frame=f_)
            print('  blade', m.name, 'two sides' if side else '')
BEVEL = (.009, .022)                                          # how much of its brightness the steel keeps on the dark and on the light bevel
FILL = {13: 1.75, 20: 1.85, 23: 1.6, 24: 2.1, 26: 1.7, 27: 1.85, 30: 1.7, 11: 1.9}      # light of the sky (and of everything around) in the shade; 1.55 is the normal amount. The sky one sees stays as it is
def fill(S, k):
    """The arena's rule for the sky: strength k for the light it gives, 1 where the camera or a mirror sees it"""
    w = S.world.node_tree; bg = next(x for x in w.nodes if x.type == 'BACKGROUND'); a = bg.inputs[1].links[0].from_node; b = next(l.from_node for i in a.inputs for l in i.links if l.from_node.type == 'MATH'); print('  fill', [round(i.default_value, 3) for x in (a, b) for i in x.inputs], a.operation, b.operation)
    for x, was, new in ((a, 1.55, k), (b, .55, k - 1.)):
        i = next(i for i in x.inputs if not i.links and abs(i.default_value - was) < 1e-3); i.default_value = new
def turn_sun(S):
    """Sun and sky together to their place over the arena"""
    o = bpy.data.objects.get('sun')
    if o: o.matrix_world = Matrix(mat4(frame_from(np.cross([0, 0, 1.], SUN), SUN), SUN * 60))
    w = S.world.node_tree; c = next((x for x in w.nodes if x.type == 'COMBXYZ'), None)
    if c and c.inputs[0].links and not w.get('turned'):
        q = c.inputs[0].links[0].from_socket; m = w.nodes.new('ShaderNodeMath'); m.operation = 'ADD'; m.inputs[1].default_value = -(np.arctan2(SUN[1], SUN[0]) - np.arctan2(BUILT[1], BUILT[0])) / 2 / np.pi; w.links.new(q, m.inputs[0]); w.links.new(m.outputs[0], c.inputs[0]); w['turned'] = 1
        for x in w.nodes:
            if x.type == 'TEX_IMAGE': x.extension = 'REPEAT'
def warm_shade(S, c=(1.13, 1.0, .82)):
    """In the shade only the blue sky gave light, so wood, steel and skin turned blue-grey. On a sunny field half of that light comes from the ground, the wood and the people: warmer. The sky one sees, or sees mirrored, stays blue"""
    w = S.world.node_tree
    if w.get('warm'): return
    bg = next(x for x in w.nodes if x.type == 'BACKGROUND'); q = bg.inputs[0].links[0].from_socket; lp = w.nodes.new('ShaderNodeLightPath'); m = w.nodes.new('ShaderNodeMath'); m.operation = 'MAXIMUM'; w.links.new(lp.outputs['Is Camera Ray'], m.inputs[0]); w.links.new(lp.outputs['Is Glossy Ray'], m.inputs[1]); x = w.nodes.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.inputs[6].default_value = (*c, 1); x.inputs[7].default_value = (1, 1, 1, 1); w.links.new(m.outputs[0], x.inputs[0]); y = w.nodes.new('ShaderNodeMix'); y.data_type = 'RGBA'; y.blend_type = 'MULTIPLY'; y.inputs[0].default_value = 1.; y.clamp_result = False; w.links.new(q, y.inputs[6]); w.links.new(x.outputs[2], y.inputs[7]); w.links.new(y.outputs[2], bg.inputs[0]); w['warm'] = 1
LOOK = 'AgX - Medium High Contrast'
def look(S, *_):
    try: S.view_settings.look = LOOK
    except TypeError: pass
def add(ctx):
    if ctx['look']: return
    S = ctx['scene']; focus(ctx); light(ctx); ctx['shutter'] = SHUTTER.get(ctx['n'], .5)
    wet_mud(ctx['n'] >= 24, .36 if ctx['n'] == 27 else .55); brown_mud({27: .95}.get(ctx['n'], 1.5))
    if ctx['n'] == 27: wet_field(.72)
    if ctx['n'] >= 24: less_straw()
    if ctx['n'] == 28: dull_blade()
    if ctx['n'] == 24: less_shine(.35)
    for q in ('velvet', 'velvet.in', 'inside', 'curtain', 'throne.velvet'): deeper(q, .64 if q == 'velvet.in' else .50)
    for m in bpy.data.materials: haze(m)
    sun = bpy.data.lights.get('sun')
    if sun: sun.color = (1., .865, .68); sun.energy = RAKE.get(ctx['n'], 8.6); sun.color = (1., .84, .62) if ctx['n'] in RAKE else sun.color; sun.angle = np.radians(.9)
    turn_sun(S); warm_shade(S)
    if ctx['n'] in FILL: fill(S, FILL[ctx['n']])
    V = S.view_settings; V.exposure = .60 + EXPOSE.get(ctx['n'], 0.); V.use_white_balance = True; V.white_balance_temperature = 6700; V.white_balance_tint = 10
    H = bpy.app.handlers.render_pre; [H.remove(h) for h in list(H) if h.__name__ == 'look']; H.append(look)
