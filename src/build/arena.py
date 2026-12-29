"""The arena: world, sun, ground, fence, stands, royal box, racks, tents, trees, castle -> assets/arena.blend, which is OPENED as the scene.
  python src/build/arena_data.py (once), then  blender -b --factory-startup --python src/build/arena.py [-- --out assets/arena.blend]"""
import bpy, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mathutils import Matrix, Vector
from common import *
import bl, ground
from arena_kit import *
A = ROOT + '/assets/arena/'; F_ = os.environ.get('ARENA_OUT', A[:-1]) + '/'; SUN = unit([-.45, -.55, .75]); T0 = time.time()
rnd = lambda n: (np.sin(n * 127.1 + 311.7) * 43758.5453) % 1
def say(*a): print(f'  {time.time() - T0:5.1f} s', *a, flush=True)
# ---------- materials ----------
def m_mud(g, clod=False):
    """Churned mud after rain. The field reads its state from pictures made by arena_data.field (finer than the mesh): depth of the water; wet; cav: 0 hollow or in shade .. .5 level .. 1 crest; dry: where sun and wind have been; grass: trampled into the mud toward the stands; fresh: new hoof prints. Clods carry it as attributes"""
    P = g.pos(); _, (h, c, b) = g.image(A + 'mud.png', g.scale(P, .5)); _, (h2, c2, b2) = g.image(A + 'mud.png', g.scale(P, (.17, .19, 1)))
    if clod: depth, wet, cav, dry = (g.attr(k) for k in ('depth', 'wet', 'cav', 'dry')); grass = fresh = 0.; hf = None
    else:
        uv = g.scale(P, (1 / 96.0125, 1 / 20.4125, 1), (.5, .5, 0)); _, (q, wet, cav) = g.image(F_ + 'field_a.png', uv, ext='EXTEND'); depth = q * .06 - .045; _, (dry, grass, fresh) = g.image(F_ + 'field_b.png', uv, ext='EXTEND'); _, (hf, _, _) = g.image(F_ + 'field_h.png', uv, ext='EXTEND')
    shore = depth + (h - .5) * .007 + (h2 - .5) * .004; w = g.ss(-.0030, .0042, shore); film = g.ss(-.017, .0, depth + (h2 - .5) * .010); low = g.ss(.50, .14, cav + (h - .5) * .30); crest = g.ss(.52, .95, cav + (h - .5) * .5)
    damp = g.math('ADD', wet * .80 + low * .35 + film * .55 + .26 - dry * .50, (c2 - .5) * .8, clamp=True); crust = g.math('MULTIPLY', crest, g.ss(.36, .75, dry + (h2 - .5) * .4)) * (1. - film)
    dirt = g.mix((.034, .0228, .0145), (.0140, .0092, .0057), damp); dirt = g.mix(dirt, (.078, .056, .038), crust * .28); gr = g.ss(.25, .75, grass + (c2 - .5) * .9 + (h - .5) * .5); dirt = g.mix(dirt, g.mix((.070, .062, .026), (.048, .060, .019), grass), gr * .62)
    tone = .42 + .75 * c + .42 * c2; dirt = g.mix(dirt, g.vec(tone, tone, tone * 1.02), .8, 'MULTIPLY'); dirt = g.mix(dirt, (.0085, .0056, .0034), low * .50)
    base = g.mix(dirt, g.mix((.050, .034, .0195), (.026, .0172, .0100), g.ss(.002, .016, depth)), w); rough = g.lin(.12, 1., damp, .88, .40) + (h - .5) * .50 + (h2 - .5) * .22 - film * .16 - fresh * .10; rough = g.math('ADD', rough, w * -.65, clamp=True); rough = g.math('MAXIMUM', rough, g.lin(0., 1., w, .28, .05))
    H = h * .024 + h2 * .020; H = H if clod else H + hf * .12; n = g.bump(H, 1., 1.); flat = g.node('ShaderNodeBump', {'Height': g.noise(g.scale(P, (1, 1.6, 1)), 5.), 'Distance': .0010, 'Normal': (0, 0, 1)}); m = g.node('ShaderNodeMix', {}, data_type='VECTOR'); sk = {s.identifier: s for s in m.inputs}
    for a, b in (('Factor_Float', w), ('A_Vector', n), ('B_Vector', S(g, flat.outputs[0]))): g.t.links.new(b.o, sk[a])
    n = S(g, g.node('ShaderNodeVectorMath', {0: S(g, next(s for s in m.outputs if s.identifier == 'Result_Vector'))}, operation='NORMALIZE').outputs[0])
    return g.bsdf(Base_Color=base, Roughness=rough, Specular_IOR_Level=g.math('ADD', g.lin(.20, 1., damp, .0, .045) + film * .10 + g.ss(.62, .80, c2 + (h - .5) * .3) * damp * .12, w * .10), IOR=g.lin(0., 1., w, 1.45, 1.33), Normal=n)
def wood(name, light=(.245, .170, .108), dark=(.050, .032, .021), splash=0., rough=.8, look=(.2, .14, .09), worn=()):
    """worn: heights (m) of the upper edges of the planks, rubbed pale by hands, reins and weather"""
    def make(g):
        _, (t, h, c) = g.image(A + 'wood.png', g.uv()); tone = g.attr('tone'); P = g.pos(); big = g.noise(P, .9); q = g.math('ADD', t * 1.05 - .10, (big - .5) * .7, clamp=True); base = g.mix(dark, light, q); k = .58 + .75 * tone; gr = S(g, g.node('ShaderNodeTexWhiteNoise', {'W': tone * 77.}, noise_dimensions='1D').outputs[0]); base = g.mix(base, g.vec(k * g.lin(0., 1., gr, 1.10, .92), k * g.lin(0., 1., gr, .98, 1.02), k * g.lin(0., 1., gr, .80, 1.12)), 1., 'MULTIPLY')      # some planks brown, some silver grey
        r = rough + (t - .5) * -.2; z = g.xyz(P)[2]
        if worn:
            n0 = g.noise(P, 5., 3., .6); n2 = g.noise(g.scale(P, (6., 30., 30.)), 3., 3., .6)
            e = None
            for w0 in worn: d = g.ss(.030, .004, g.math('ABSOLUTE', z - w0) + (n2 - .5) * .030); e = d if e is None else g.math('MAXIMUM', e, d)
            base = g.mix(base, (.46, .37, .27), e * g.ss(.36, .62, n0) * .72)
        wet = g.ss(.50, .66, g.noise(g.scale(P, (.8, 1., 2.2)), 1.7, 4., .6)); base = g.mix(base, (.62, .57, .53), wet * .75, 'MULTIPLY'); r = r - wet * .34                      # still damp from the rain in places: darker, and it shines
        if splash: n1 = g.noise(P, 7., 4., .65); d = g.ss(1.45, .15, z / splash + (n1 - .5) * 2.1); base = g.mix(base, g.vec(.66, .58, .50), g.ss(1.85, .75, z / splash + (big - .5) * 1.5) * .85, 'MULTIPLY'); spot = g.ss(.690, .730, g.noise(P, 34., 2.5, .6) + g.ss(1.9, .3, z / splash) * .10 + (big - .5) * .10); base = g.mix(base, (.085, .057, .036), g.math('MAXIMUM', d * .85, spot * .6)); r = g.lin(0., 1., d, .78, .42) - wet * .20
        return g.bsdf(Base_Color=base, Roughness=g.math('MAXIMUM', r, .30), Normal=g.bump(h, .0045))
    return mat(name, look, make)
def leaf(name, a=(.068, .130, .030), b=(.165, .250, .058), haze=0, light=.46):
    def make(g):
        t = g.attr('tone'); ao = g.attr('ao'); o = S(g, g.node('ShaderNodeObjectInfo').outputs['Random']); c = g.mix(a, b, t); k = g.lin(0., 1., o, .72, 1.40); c = g.mix(c, g.vec(k * (S(g, g.node('ShaderNodeTexWhiteNoise', {'W': o * 91.}, noise_dimensions='1D').outputs[0]) * .62 + .84), k, k * .85), 1., 'MULTIPLY'); d = g.lin(0., 1., ao, .16, 1.22); c = g.mix(c, g.vec(d, d, d * g.lin(0., 1., ao, 1.25, .92)), 1., 'MULTIPLY')          # deep in the crown it is dark and cool
        q = g.node('ShaderNodeNewGeometry'); N = S(g, g.node('ShaderNodeVectorMath', {0: S(g, q.outputs['Normal']), 'Scale': 1. - 2. * S(g, q.outputs['Backfacing'])}, operation='SCALE').outputs[0])            # seen from behind, Blender turns the soft normal inward and the crown goes black: turned back
        s = g.bsdf(Base_Color=c, Roughness=.65, Specular_IOR_Level=.14, Normal=N); tr = S(g, g.node('ShaderNodeBsdfTranslucent', {'Normal': N, 0: g.mix(c, (1.85, 1.9, .85), 1., 'MULTIPLY')}).outputs[0]); s = g.mixs(s, tr, light); return g.haze(s) if haze else s
    return mat(name, (.05, .09, .03), make)
def plain(name, c, rough=.7, metal=0., noise=(3., .35), bump=(40., .001), haze=0, **k):
    def make(g):
        P = g.pos(); n = g.noise(P, noise[0], 4., .6); f = 1. + (n - .5) * 2 * noise[1]; base = g.mix(c, g.vec(f, f, f), 1., 'MULTIPLY'); s = g.bsdf(Base_Color=base, Roughness=g.math('ADD', rough, (n - .5) * .3, clamp=True), Metallic=metal, Normal=g.bump(g.noise(P, bump[0], 3.), bump[1]), **k); return g.haze(s) if haze else s
    return mat(name, c, make)
def cloth(name, c, c2=None, sheen=0., rough=.85, trans=0., weave=900., haze=0):
    def make(g):
        t = g.attr('tone') if c2 else None; P = g.pos(); base = g.mix(c, c2, t) if c2 else g.col(c); n = g.noise(P, 1.7, 4., .6); f = .8 + .4 * n; base = g.mix(base, g.vec(f, f, f), 1., 'MULTIPLY'); s = g.bsdf(Base_Color=base, Roughness=rough, Sheen_Weight=sheen, Sheen_Roughness=.35, Sheen_Tint=(*[min(1, 3 * x + .15) for x in c], 1), Specular_IOR_Level=.2, Normal=g.bump(g.noise(P, weave / 6., 2.), .0008))
        if trans: s = g.mixs(s, S(g, g.node('ShaderNodeBsdfTranslucent', {0: base}).outputs[0]), trans)
        return g.haze(s) if haze else s
    return mat(name, c, make)
def m_grass(g):
    P = g.pos(); n = g.noise(P, .35, 5., .6); q = g.noise(P, 9., 4., .7); x, y, z = g.xyz(P); base = g.mix((.034, .062, .012), (.125, .140, .040), n * 1.5 + q * .6 - .55); r = g.math('SQRT', x * x + y * y); near = g.ss(75., 46., g.math('ABSOLUTE', x) + (n - .5) * 30.) * g.ss(16., 9., g.math('ABSOLUTE', y) + (n - .5) * 9.); near = g.math('MAXIMUM', near, g.ss(19., 14., g.math('ABSOLUTE', y)) * g.ss(40., 34., g.math('ABSOLUTE', x)))
    base = g.mix(base, (.070, .050, .032), near * g.ss(.25, .55, q + .15)); far = g.ss(130., 300., r); base = g.mix(base, g.mix((.028, .050, .014), (.13, .16, .05), g.ss(.42, .6, g.noise(P, .02, 3., .5))), far)
    return g.haze(g.bsdf(Base_Color=base, Roughness=.9, Specular_IOR_Level=.15, Normal=g.bump(q, .06)))
def m_blade(g): t = g.attr('tone'); c = g.mix((.040, .085, .014), (.20, .23, .055), t); return g.mixs(g.bsdf(Base_Color=c, Roughness=.5, Specular_IOR_Level=.3), S(g, g.node('ShaderNodeBsdfTranslucent', {0: c}).outputs[0]), .3)
def m_straw(g): t = g.attr('tone'); return g.bsdf(Base_Color=g.mix((.040, .027, .014), (.36, .255, .130), t), Roughness=.60, Specular_IOR_Level=.3)
def m_stone(g):
    P = g.obj(); b = g.node('ShaderNodeTexBrick', {'Vector': g.vec(g.xyz(P)[0] + g.xyz(P)[1], g.xyz(P)[2], 0.), 'Scale': 1., 'Color1': (.40, .345, .26, 1), 'Color2': (.29, .25, .19, 1), 'Mortar': (.17, .15, .12, 1), 'Mortar Size': .02, 'Brick Width': .9, 'Row Height': .42}); n = g.noise(P, .35, 5., .65); c = g.mix(S(g, b.outputs[0]), g.vec(n * 1.6 + .2, n * 1.6 + .2, n * 1.55 + .2), .85, 'MULTIPLY'); return g.haze(g.bsdf(Base_Color=c, Roughness=.95, Normal=g.bump(g.noise(P, 1.5, 4.), .08)))
# ---------- ground ----------
def mud():
    q = np.load(os.environ.get('ARENA_OUT', ROOT + '/assets') + '/ground_height.npz'); H = q['h'] * 1e-4; d = float(q['d']); x0, y0 = float(q['x0']), float(q['y0']); c = bl.coll('ground'); m = mat('mud', (.09, .06, .04), m_mud)
    ix = lambda v: int(round((v - x0) / d)); iy = lambda v: int(round((v - y0) / d)); step = lambda parts, f: np.unique(np.concatenate([np.arange(f(a), f(b) + 1, s) for a, b, s in parts]))
    def patch(name, xi, yi, hole=None, edge=False):
        Z = H[np.ix_(yi, xi)]; zz = np.maximum(Z, ground.level((x0 + xi * d)[None], (y0 + yi * d)[:, None]))
        if edge: zz[0], zz[-1], zz[:, 0], zz[:, -1] = edge(zz)
        V = np.stack([*np.broadcast_arrays((x0 + xi * d)[None], (y0 + yi * d)[:, None]), zz], -1).reshape(-1, 3); F = grid(len(xi), len(yi))
        if hole: a, b, e0, f = hole; mx, my = V[F[:, 0], 0] + 1e-4, V[F[:, 0], 1] + 1e-4; F = F[~((mx > a) & (mx < b) & (my > e0) & (my < f))]; used = np.unique(F); new = np.zeros(len(V), int); new[used] = np.arange(len(used)); F = new[F]; V = V[used]
        return npmesh(name, V, F, c, m), zz
    box = (-8, 9, -6.2, 1.2); xc = step([(-48, -36, 5), (-36, -26, 2), (-26, -14, 4), (-14, 14, 2), (14, 48, 5)], ix); yc = step([(-10.2, -7.4, 5), (-7.4, 2.4, 2), (2.4, 10.2, 4)], iy); patch('mud.wide', xc, yc, box)
    xi, yi = np.arange(ix(box[0]), ix(box[1]) + 1), np.arange(iy(box[2]), iy(box[3]) + 1); lerp = lambda z: (np.interp(xi, xi[::2], z[0, ::2]), np.interp(xi, xi[::2], z[-1, ::2]), np.interp(yi, yi[::2], z[::2, 0]), np.interp(yi, yi[::2], z[::2, -1])); patch('mud.near', xi, yi, None, lerp); say('mud')
def far(x, y):
    """Land outside the field: flat, with hills far away; the castle's hill at Dark's end"""
    x, y = np.asarray(x, float), np.asarray(y, float); r = np.hypot(x, y); a = np.arctan2(y, x); hills = ease((r - 170) / 420) * (13 + 7 * np.sin(3 * a + 1.) + 5 * np.sin(7 * a + 2.2) + 4 * np.sin(13 * a)) ; g = np.hypot((x - 185) / 52, (y + 23) / 62); return hills + 9.2 * ease((1.15 - g) / .8)
def land():
    s = lambda a, b, n: np.geomspace(a, b, n); q = np.concatenate([[50.5, 53, 56, 60, 65, 71, 78, 86], np.arange(95, 300, 8), s(310, 1400, 22)]); xs = np.concatenate([-q[::-1], [-47.9], np.linspace(-44, 44, 12), [47.9], q]); q = np.concatenate([[10.5, 13, 16, 20, 25, 31, 38, 46], np.arange(54, 200, 8), s(210, 1400, 26)]); ys = np.concatenate([-q[::-1], [-10.1], [-5, 0, 5], [10.1], q]); x, y = np.meshgrid(xs, ys); z = far(x, y); z[(abs(x) < 48) & (abs(y) < 10.3)] = -.35; npmesh('land', np.stack([x, y, z], -1).reshape(-1, 3), grid(len(xs), len(ys)), bl.coll('ground'), mat('grassland', (.10, .13, .05), m_grass))
def straw():
    """Heaps and wisps of trampled straw: thin bent strips that lie on the mud"""
    rng = np.random.default_rng(3); g = ground.surface; K = 210; c0 = np.stack([rng.uniform(-46, 46, K), rng.uniform(-9.4, 9.4, K)], -1); near = rng.integers(0, K, 34); c0[near] = np.stack([rng.uniform(-7, 8, 34), rng.uniform(-6., 5, 34)], -1); c0[34:] += .9 * np.sin(c0[34:, ::-1] * (1.7, .8)); r = .10 + .95 * rng.random(K) ** 2.2; w = r ** 1.7 * rng.uniform(.25, 1.6, K); w /= w.sum(); n = 80000; k = rng.choice(K, n, p=w); ang = rng.uniform(-.5, .5, K)[k]; q = rng.standard_normal((n, 2)) * r[k][:, None] * (.8, .36); q *= (1 + .5 * np.sin(q[:, :1] * 9 + k[:, None])); p = c0[k] + np.stack([q[:, 0] * np.cos(ang) - q[:, 1] * np.sin(ang), q[:, 0] * np.sin(ang) + q[:, 1] * np.cos(ang)], -1); heap = np.exp(-(q ** 2).sum(1) / (r[k] ** 2 * .3)) * rng.random(n) * np.minimum(.05, r[k] * .06)
    m1 = 26000; x = rng.uniform(-45.3, 45.3, m1); keep = rng.random(m1) < .25 + .75 * (np.sin(x * 1.9) + np.sin(x * .83 + 1) + np.sin(x * 4.3 + 2) > .2); x = x[keep]; y = rng.normal(0, .17, len(x)) + .09 * np.sign(rng.standard_normal(len(x))); e = 9000; p = np.concatenate([p, np.stack([x, y], -1), np.stack([rng.uniform(-47, 47, 7000), rng.choice([-1, 1], 7000) * (9.95 - abs(rng.normal(0, .35, 7000)))], -1), np.stack([rng.uniform(-46, 46, e), rng.uniform(-9, 9, e)], -1)]); heap = np.concatenate([heap, rng.random(len(p) - n) ** 2 * .03]); bare = np.sin(p[:, 0] * 2.3 + 1.7 * np.sin(p[:, 1] * 1.9)) + np.sin(p[:, 1] * 3.7 + 1.3 * np.sin(p[:, 0] * 1.3)) + np.sin(p[:, 0] * 7.9 + p[:, 1] * 5.3) * .8 + .7 * rng.standard_normal(len(p)); heap *= np.clip(.5 + bare * .4, .1, 1); ok = (abs(p[:, 1]) < 10) & (bare > -.45); p, heap = p[ok], heap[ok]; m = len(p)
    a = rng.uniform(0, 2 * np.pi, m); L = np.minimum(.24, rng.lognormal(-2.65, .5, m)); d = np.stack([np.cos(a), np.sin(a)], -1); s = np.stack([-d[:, 1], d[:, 0]], -1); bend = s * (rng.normal(0, .10, m) * L)[:, None]; e0, e1 = p - d * L[:, None] + bend, p + d * L[:, None] + bend; ha, hb, hc = g(*e0.T), g(*e1.T), g(*p.T); hm = np.maximum(hc, (ha + hb) / 2) + .0015 + heap; sunk = rng.random(m) ** 2 * .012 * (rng.random(m) < .6); hm = hm - sunk; ha = ha - sunk * rng.random(m); hb = hb - sunk; ha, hb = ha - .001 + heap * rng.random(m), hb - .001 + heap * 1.4 * rng.random(m); hw = rng.uniform(.0007, .0021, m); roll = rng.uniform(-.8, .8, m); side = np.column_stack([s * np.cos(roll)[:, None], np.sin(roll)]) * hw[:, None]; P = []
    for q, h in ((e0, ha), (p, hm), (e1, hb)): c = np.column_stack([q, h + .001]); P += [c - side, c + side]
    V = np.stack(P, 1).reshape(-1, 3); i = np.arange(m)[:, None] * 6; F = np.concatenate([i + np.array([0, 1, 3, 2]), i + np.array([2, 3, 5, 4])]); dirty = np.clip(rng.normal(.34, .30, m) + np.minimum(.30, heap * 9) - sunk * 14, 0, 1); npmesh('straw', V, F, bl.coll('ground'), mat('straw', (.5, .38, .17), m_straw), False, None, tone=np.repeat(dirty, 6)); say('straw', m)
def clods():
    rng = np.random.default_rng(4); e = np.load(F_ + 'ground_base.npz')['churn']; n = 40000; k0 = 24000; x = np.concatenate([rng.uniform(-8, 9, k0), rng.uniform(-46, 46, n - k0)]); y = np.concatenate([rng.uniform(-6.5, 2.5, k0), rng.uniform(-8.8, 8.8, n - k0)]); c0 = rng.integers(0, n, n); near = rng.random(n) < .6; x[near] = x[c0[near]] + rng.normal(0, .09, near.sum()); y[near] = np.clip(y[c0[near]] + rng.normal(0, .09, near.sum()), -9, 9); c = e[((y + 10.2) / .0125).astype(int), ((x + 48) / .0125).astype(int)] / 255.; ok = rng.random(n) < c ** 1.3 * .55; ok &= ground.water(x, y) < .004; x, y = x[ok], y[ok]; m = len(x); s = .0035 + .020 * rng.random(m) ** 6; nb = 8000; xb = rng.uniform(-46, 46, nb); yb = rng.uniform(-8.6, 8.6, nb); c1 = rng.integers(0, nb, nb); q = rng.random(nb) < .7; xb[q] = xb[c1[q]] + rng.normal(0, .22, q.sum()); yb[q] = np.clip(yb[c1[q]] + rng.normal(0, .14, q.sum()), -8.8, 8.8); free = (abs(yb) > .35) & ~((xb > -5) & (xb < 7) & (yb > -4.2) & (yb < -1.)) & ~((abs(xb) > 34) & (abs(yb) < 3.4)) & (ground.water(xb, yb) < .012); xb, yb = xb[free], yb[free]; sb = .014 + .040 * rng.random(len(xb)) ** 3; sb = np.where(abs(yb) < 2.2, np.minimum(sb, .024), sb); x, y, s = np.concatenate([x, xb]), np.concatenate([y, yb]), np.concatenate([s, sb]); m = len(x)
    clod_mesh('clods', x[s > .008], y[s > .008], s[s > .008], 2, rng); clod_mesh('clods.small', x[s <= .008], y[s <= .008], s[s <= .008], 1, rng)
def clod_mesh(name, x, y, s, sub, rng):
    m = len(x)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=1); o = bpy.context.object; v = np.array([q.co for q in o.data.vertices]); f = np.array([list(p.vertices) for p in o.data.polygons]); bpy.data.objects.remove(o); V = np.empty((m, len(v), 3)); vs = []
    for k in range(24): r = 1 + .30 * np.sin(v @ rng.normal(0, 2.4, 3) + rng.random() * 6) + .26 * np.sin(v @ rng.normal(0, 4.5, 3) + rng.random() * 6) + rng.normal(0, .13, len(v)); vs.append(v * r[:, None] * rng.uniform(.7, 1.25, 3) * (1, 1, .62))
    k = rng.integers(0, 24, m); a = rng.uniform(0, 6.283, m); q = np.array(vs)[k] * s[:, None, None]; V[..., 0] = q[..., 0] * np.cos(a)[:, None] - q[..., 1] * np.sin(a)[:, None] + x[:, None]; V[..., 1] = q[..., 0] * np.sin(a)[:, None] + q[..., 1] * np.cos(a)[:, None] + y[:, None]; V[..., 2] = q[..., 2] + (ground.height(x, y) + s * .02)[:, None]; F = (f[None] + (np.arange(m) * len(v))[:, None, None]).reshape(-1, 3); npmesh(name, V.reshape(-1, 3), F, bl.coll('ground'), mat('mud.clod', (.09, .06, .04), lambda g: m_mud(g, True)), True, None, depth=-.03, wet=np.repeat(rng.uniform(.1, .6, m), len(v)), cav=np.tile(.5 + .35 * v[:, 2], m), dry=np.repeat(rng.uniform(.2, .8, m), len(v))); say(name, m)
def grass():
    rng = np.random.default_rng(6); c = bl.coll('ground'); m = mat('blade', (.08, .14, .03), m_blade); pat = []
    for k in range(6):
        n = 1500; x, y = rng.uniform(-.55, .55, n), rng.uniform(-.32, .32, n); n1 = n; x, y = (x, y) if k < 4 else (rng.normal(0, .26, n), rng.normal(0, .26, n)); dens = np.exp(-(y / .26) ** 4) if k < 4 else 1 + 0 * y; ok = rng.random(n) < dens; x, y = x[ok], y[ok]; n = len(x); L = rng.uniform(.035, .11, n) * rng.uniform(.6, 1.5, n); a = rng.uniform(0, 6.283, n); d = np.stack([np.cos(a), np.sin(a), 0 * a], -1); lean = rng.uniform(.1, .9, n)[:, None]; w = np.stack([-np.sin(a), np.cos(a), 0 * a], -1) * rng.uniform(.0015, .0032, n)[:, None]; b = np.stack([x, y, 0 * x - .01], -1); mid = b + np.array([0, 0, 1.]) * L[:, None] * .6 + d * lean * L[:, None] * .25; tip = b + np.array([0, 0, 1.]) * (L[:, None] * (1 - .35 * lean)) + d * lean * L[:, None] * .8
        V = np.stack([b - w, b + w, mid + w * .8, mid - w * .8, tip], 1).reshape(-1, 3); i = np.arange(n)[:, None] * 5; o = npmesh(f'grass.{k}', V, [i + np.array([0, 1, 2, 3]), i + np.array([3, 2, 4])], c, m, True, None, tone=np.repeat(np.clip(rng.normal(.45, .22, n), 0, 1), 5)); pat.append(o)
    j = 0
    def put(x, y, s, sz=1., field=False): nonlocal j; a = rng.uniform(0, 6.283) if field else rng.normal(0, .15) + (np.pi if rng.random() < .5 else 0); q = pat[4 + j % 2] if field and j < 2 else pat[j - 2] if 2 <= j < 6 else None; M = mat4(rot('z', a) @ np.diag([s, s, s * sz]), [x, y, float(ground.height(x, y))]); j += 1; (setattr(q, 'matrix_world', Matrix(M)) if q else inst(pat[4 + rng.integers(2) if field else rng.integers(4)], 'grass', M, c))
    for i in range(900): a = -1 if rng.random() < .6 else 1; put(a * (50.4 + 32 * rng.random() ** 1.5), rng.uniform(-24, 24), rng.uniform(1., 2.4), 1., True)
    for side in (-1, 1):
        for x in np.arange(-47.5, 47.6, .55):
            if side > 0 and abs(x) < 4.4: continue
            put(x + rng.normal(0, .1), side * (9.92 + rng.normal(0, .05)), 1.05)
            if rng.random() < .5 + .3 * np.sin(x * .7 + side): put(x + rng.normal(0, .2), side * (9.55 + rng.normal(0, .1)), 1., .8)
    say('grass', j)
# ---------- wood ----------
def fence():
    c = bl.coll('fence'); p = Planks(1); w = wood('fence', splash=.50, light=(.390, .280, .183), dark=(.115, .078, .050), rough=.74, worn=(.8275, .8375, 1.0725, 1.0825, 1.2675, 1.31)); caps = []
    for x in np.arange(-45, 45.1, 3):
        a = p.rng.normal(0, .012, 2); p.add((x, 0, .63), (1.36, .15, .15), rot('x', a[0]) @ rot('y', np.pi / 2 + a[1])); r = .098; caps.append(lathe([(.062, 0), (r * .9, .006), (r, .03), (r * .97, .06), (r * .8, .093), (r * .45, .115), (.002, .122)], 20, (x + a[1] * .7, -a[0] * .7, 1.305)))
    for i in range(30):
        x = -45 + 3 * i
        for z, h, y in ((.71, .235, .0), (.955, .235, .0), (1.175, .185, 0.)): p.add((x + 1.5, y + p.rng.normal(0, .004), z), (2.85, .055, h), jit=.0035)
    p.build('fence', c, w, .009); V, F = merge(caps); q = V[F[0].ravel()]; k = np.repeat(np.arange(len(caps)), len(caps[0][0])); npmesh('fence.caps', V, F, c, w, True, np.column_stack([q[:, 0] * .5 + q[:, 2] * .8, q[:, 1] + q[:, 0] * .31]), tone=(k * .377 % 1) * .7)
    n = [lathe([(.0065, 0), (.006, .002), (.001, .003)], 7) for _ in range(1)][0]; nails = [(np.column_stack([n[0][:, 0], -n[0][:, 2] * s, n[0][:, 1]]) * (1, 1, s) + (x + e * .115 + p.rng.normal(0, .004), -s * .0275, z + d), n[1]) for x in np.arange(-45, 45.1, 3) for e in (-1, 1) if abs(x + e) < 45.5 for z, d0 in ((.71, .07), (.955, .07), (1.175, .05)) for d in (-d0, d0) for s in (-1, 1)]; V, F = merge(nails); npmesh('fence.nails', V, F, c, plain('nail', (.035, .026, .022), .6, .6))
def stands():
    c = bl.coll('stands'); w = wood('stand', light=(.270, .200, .137), dark=(.060, .042, .029)); wf = wood('board', splash=.55, light=(.350, .250, .164), dark=(.095, .066, .045), worn=(1.05, 1.11)); p, b, wall, poles, fl = Planks(2), Planks(3), Planks(4), [], []
    for s in (-1, 1):
        for x0, x1 in ((-36, 36),) if s < 0 else ((-36, -4.45), (4.45, 36)):
            for r in range(5):
                z = .45 + r * .45; y = s * (10.5 + r)
                for k in range(4): p.run((x0, y + s * (.115 + k * .25), z - .0225), (x1, y + s * (.115 + k * .25), z - .0225), .235, .045, piece=3.6)
                for k in range(2): p.run((x0, y + s * .01, z - .155 - k * .21), (x1, y + s * .01, z - .155 - k * .21), .20, .03, up=(0, -s, 0), piece=3.6)
            wall.add(((x0 + x1) / 2, s * 15.72, 1.62), (x1 - x0, .03, 3.2), tone=.1); [wall.add(((x0 + x1) / 2, s * (10.54 + r), (.40 + r * .45) / 2), (x1 - x0, .02, .40 + r * .45), tone=.1) for r in range(5)]
            for q in (x0, x1):
                for r in range(5):
                    for k in range(5): p.beam((q, s * (10.6 + r + k * .2), 0), (q, s * (10.6 + r + k * .2), .43 + r * .45), .19, .03, up=(1, 0, 0), jit=.004)
            p.run((x0, s * 15.62, 3.27), (x1, s * 15.62, 3.27), .13, .06, piece=4)
            for z in (2.34, 2.56, 2.78, 3.0): p.run((x0, s * 15.60, z), (x1, s * 15.60, z), .035, .21, piece=4)
            for x in np.arange(x0, x1 + .1, (x1 - x0) / round((x1 - x0) / 2.)): p.beam((x, s * 15.66, 0), (x, s * 15.66, 3.24), .09, .09, up=(1, 0, 0), jit=.004)
            for q in ((x0, x1) if s < 0 else (x0, x1)): p.beam((q, s * 10.45, 1.32), (q, s * 15.6, 3.42), .10, .06, jit=.002); p.beam((q, s * 10.45, .9), (q, s * 15.6, 3.0), .10, .035, jit=.002); [p.beam((q, s * y, .43 + max(0, np.floor(y - 10.5)) * .45), (q, s * y, 1.32 + (y - 10.45) * .408), .08, .08, up=(1, 0, 0)) for y in (10.5, 12.1, 13.8)]
        for x0, x1 in ((-50, 50),) if s < 0 else ((-50, -4.15), (4.15, 50)):
            n = round((x1 - x0) / .215)
            for x in np.linspace(x0, x1, n, endpoint=False) + .1: b.beam((x, s * (10.2 + b.rng.normal(0, .004)), -.05), (x, s * 10.2, 1.05 + b.rng.normal(0, .006)), .208, .035, up=(0, s, 0), jit=.004)
            b.run((x0, s * 10.2, 1.085), (x1, s * 10.2, 1.085), .13, .05, piece=3.4)
            for x in np.arange(x0 + .1, x1, 2.99): b.beam((x, s * 10.145, -.05), (x, s * 10.145, 1.10), .11, .09, up=(1, 0, 0))
        for i, x in enumerate(np.arange(-36, 36.1, 6)):
            y = s * 15.8; poles.append(lathe([(.052, 0), (.045, 3.3), (.034, 6.5), (.05, 6.52), (.055, 6.56), (.03, 6.62), (.002, 6.66)], 10, (x, y, 0))); fl.append((x + .04, y, 6.05, 1.55, .72, i % 2))
    for s in (-1, 1):
        for y in np.arange(-10.1, 10.2, .215): b.beam((s * (50 + b.rng.normal(0, .004)), y, -.05), (s * 50, y, .98 + b.rng.normal(0, .006)), .208, .035, up=(s, 0, 0), jit=.004)
        b.run((s * 50, -10.2, 1.01), (s * 50, 10.2, 1.01), .13, .05); [b.beam((s * 49.94, y, -.05), (s * 49.94, y, 1.02), .11, .1, up=(0, 1, 0)) for y in np.arange(-9, 9.1, 3)]
    p.build('stands', c, w); b.build('boards', c, wf); wall.build('stands.dark', c, plain('stand.dark', (.030, .021, .015), .95)); V, F = merge(poles); npmesh('poles', V, F, c, plain('pole', (.24, .18, .125), .75, 0, (6., .4), (50., .003))); return fl
def flags(fl):
    """All flags in one mesh with what live.py needs to wave them: along (0..1), across, phase, and the place of the mast"""
    V, F, a, k = [], [], {q: [] for q in ('along', 'across', 'phase', 'tone', 'ax', 'ay', 'az', 'length')}, 0; nx, ny = 26, 9
    for i, (x, y, z, L, H, t) in enumerate(fl):
        u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(-.5, .5, ny)); hh = H * (1 - u * .97); V.append(np.stack([x + u * L, y + 0 * u + .06 * np.sin(u * 7 + i), z + v * hh - .12 * u], -1).reshape(-1, 3)); F.append(grid(nx, ny) + k); k += nx * ny
        for q, b in (('along', u), ('across', v * hh), ('phase', 0 * u + rnd(i + 5) * 20), ('tone', 0 * u + t), ('ax', 0 * u + x), ('ay', 0 * u + y), ('az', 0 * u + z), ('length', 0 * u + L)): a[q].append(b.ravel())
    npmesh('flags', np.concatenate(V), np.concatenate(F), bl.coll('live'), cloth('flag', (.62, .55, .40), (.42, .018, .020), .15, .75, .35), True, None, **{q: np.concatenate(b) for q, b in a.items()})
# ---------- royal box ----------
def folds(w, h, n, depth, seed, nx=None, flare=0.):
    """Hanging cloth in the XZ plane, from z = 0 down to -h: V (grid) with folds along Y"""
    rng = np.random.default_rng(seed); nx = nx or int(n * 12); nz = 14; u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, nz)); ph = u * n * 2 * np.pi + .9 * np.sin(u * n * .83 + rng.random() * 6) + .5 * np.sin(u * n * 2.1 + rng.random() * 6); amp = depth * (.55 + .45 * v) * (.75 + .35 * np.sin(u * n * .47 + seed)); y = amp * (np.sin(ph) + .22 * np.sin(2 * ph + 1.3)) + .012 * np.sin(u * 40 + v * 5); return np.stack([(u - .5) * w + .012 * np.cos(ph) + flare * v * (u - .5), y, -v * h + .006 * np.sin(ph)], -1).reshape(-1, 3), grid(nx, nz)
def box():
    c = bl.coll('box'); w = wood('box.wood', light=(.17, .115, .075), dark=(.035, .023, .016), splash=.45, rough=.65); gold = plain('gold', (.88, .56, .21), .34, 1., (14., .28), (60., .0015)); gd = plain('gold.dark', (.55, .37, .15), .48, 1., (25., .6), (90., .002)); velvet = cloth('velvet', (.036, .007, .046), None, .22, .85); inside = cloth('velvet.in', (.105, .024, .125), None, .25, .9); red = cloth('carpet', (.170, .010, .012), None, .2, .95, 0., 300.); p = Planks(5)
    for x in np.arange(-3.9, 3.95, .2): p.beam((x, 10.31, .16), (x, 10.31, 1.30), .195, .035, up=(0, -1, 0), jit=.003)
    for s in (-1, 1): [p.beam((s * 3.99, y, 0), (s * 3.99, y, 1.3), .195, .035, up=(s, 0, 0), jit=.003) for y in np.arange(10.4, 13.7, .2)]; [p.beam((s * 3.99, y, 0), (s * 3.99, y, 5.0), .12, .12, up=(1, 0, 0)) for y in (13.62,)]
    p.run((-4.05, 10.29, 1.345), (4.05, 10.29, 1.345), .11, .09, piece=8); p.run((-4.35, 10.12, .155), (4.35, 10.12, .155), .42, .05, piece=8.7); p.run((-4.35, 9.93, .07), (4.35, 9.93, .07), .14, .04, up=(0, -1, 0), piece=8.7)
    for y in np.arange(10.40, 13.7, .2): p.run((-3.97, y, 1.372), (3.97, y, 1.372), .195, .04, piece=8)
    for y in (10.0, 11.9, 13.75): p.run((-4.25, y, 5.10), (4.25, y, 5.10), .1, .12, piece=8.6)
    p.build('box.wood', c, w)
    u, v = np.meshgrid(np.linspace(-3.93, 3.93, 120), np.linspace(10.42, 13.6, 50)); z = 1.402 + .004 * np.sin(u * 3 + v * 2) + .006 * np.exp(-((u + 2.9 - .2 * v) / .06) ** 2) + .005 * np.exp(-((u - 2.7 + .13 * v) / .05) ** 2); npmesh('carpet', np.stack([u, v, z], -1).reshape(-1, 3), grid(120, 50), c, red)
    col = [(.13, 0), (.13, .07), (.105, .09), (.115, .13), (.115, .16), (.075, .20), (.068, .26), (.068, 1.55), (.085, 1.60), (.085, 1.66), (.066, 1.70), (.058, 3.12), (.072, 3.16), (.072, 3.20), (.060, 3.24), (.085, 3.38), (.105, 3.46), (.105, 3.55), (.09, 3.6)]; twist = lambda r, q, z: r * (1 + .10 * np.cos(q * 5 + z * 9) * ((z > .28) & (z < 1.52)))
    fine = [x for a, b in zip(col[:-1], col[1:]) for x in np.linspace(a, b, max(1, int(abs(b[1] - a[1]) / .05)), endpoint=False)] + [col[-1]]; V, F = merge([lathe(fine, 40, (x, y, 1.4), twist) for x in (-3.95, 3.95) for y in (10.3, 13.42)]); npmesh('columns', V, F, c, gold)
    ball = [(.030, 0), (.030, .03), (.016, .05), (.014, .10), (.026, .19), (.034, .27), (.030, .34), (.015, .44), (.013, .52), (.024, .56), (.024, .59), (.014, .62), (.020, .68), (.030, .705), (.030, .73)]; bal = [lathe(ball, 14, (x, 10.3, 1.40)) for x in np.arange(-3.6, 3.8, .4)] + [lathe(ball, 14, (s * 3.95, y, 1.40)) for s in (-1, 1) for y in np.arange(10.7, 12.4, .4)]; V, F = merge(bal); npmesh('balusters', V, F, c, gold)
    r = Planks(6); r.beam((-4, 10.3, 2.18), (4, 10.3, 2.18), .13, .045); r.beam((-4, 10.3, 2.142), (4, 10.3, 2.142), .085, .035); r.beam((-4, 10.3, 1.42), (4, 10.3, 1.42), .10, .035)
    for s in (-1, 1): r.beam((s * 3.95, 10.3, 2.17), (s * 3.95, 12.5, 2.17), .13, .06); r.beam((s * 3.95, 10.3, 1.42), (s * 3.95, 12.5, 1.42), .09, .035)
    r.build('rail', c, gold, .012)
    parts = []; V, F = folds(7.9, 3.7, 34, .055, 1); parts.append((V + (0, 13.5, 5.08), F))
    for s in (-1, 1): V, F = folds(1.15, 3.7, 7, .05, 3 + s); parts.append((np.column_stack([s * 3.90 + V[:, 1], 12.98 + V[:, 0], 5.08 + V[:, 2]]), F))
    V, F = merge(parts); npmesh('curtains', V, F, c, inside); nx, ny = 60, 30; u, v = np.meshgrid(np.linspace(-4.3, 4.3, nx), np.linspace(9.9, 13.9, ny)); sag = 5.21 - .05 * np.sin((u + 4.3) / 8.6 * np.pi * 4) ** 2 * np.sin((v - 9.9) / 4 * np.pi); V = np.stack([u, v, sag], -1).reshape(-1, 3); F = grid(nx, ny); npmesh('canopy.top', V, F, c, velvet); npmesh('canopy.under', V - (0, 0, .16), F, c, inside)
    # valance and gold fringe round the canopy: hangs, moves a little in the wind (live.py)
    P, G, fr, k, a = [], [], [], 0, []; L = 2 * (8.6 + 4.); n = 2600; q = np.linspace(0, L, n); cor = np.array([[-4.3, 9.9], [4.3, 9.9], [4.3, 13.9], [-4.3, 13.9], [-4.3, 9.9]]); acc = np.array([0, 8.6, 12.6, 21.2, 25.2]); n1 = np.interp; base = np.stack([n1(q, acc, cor[:, 0]), n1(q, acc, cor[:, 1])], -1); nor = np.array([[0, -1.], [1, 0], [0, 1], [-1, 0]])[np.clip(np.searchsorted(acc, q, side='right') - 1, 0, 3)]
    v = np.linspace(0, 1, 9)[:, None]; wave = .020 * np.sin(q * 19 + 1.5 * np.sin(q * 1.7)) + .012 * np.sin(q * 41 + 2 * np.sin(q * .9)) + .010 * np.sin(q * 5 + 1.); off = (.020 + wave * (.15 + .85 * v))[..., None] * nor[None]; V = np.concatenate([base[None] + off, np.broadcast_to(5.27 - .50 * v[..., None], (9, n, 1))], -1); val = npmesh('valance', V.reshape(-1, 3), grid(n, 9), bl.coll('live'), velvet, True, None, hang=np.repeat(v[:, 0], n), along=np.tile(q, 9), nx=np.tile(nor[:, 0], 9), ny=np.tile(nor[:, 1], 9)); b0 = V[-1]
    m = 3000; qq = np.linspace(.004, L - .004, m); rng = np.random.default_rng(8); B = np.stack([np.interp(qq, q, b0[:, i]) for i in range(3)], -1); N = np.array([[0, -1.], [1, 0], [0, 1], [-1, 0]])[np.clip(np.searchsorted(acc, qq, side='right') - 1, 0, 3)]; N3 = np.column_stack([N, 0 * qq]); T3 = np.column_stack([-N[:, 1], N[:, 0], 0 * qq]) * .0042; Lh = (.115 + .008 * rng.standard_normal(m))[:, None] * np.array([0, 0, -1.]); sw = N3 * .004 * rng.standard_normal(m)[:, None] + T3 * rng.standard_normal(m)[:, None]; B = B + N3 * .006 + (0, 0, .015)
    V = np.stack([B - T3, B + T3, B + Lh * .5 + T3 + N3 * .004, B + Lh * .5 - T3 + N3 * .004, B + Lh + T3 * .8 + sw, B + Lh - T3 * .8 + sw], 1).reshape(-1, 3); i = np.arange(m)[:, None] * 6; npmesh('fringe', V, [i + np.array([0, 1, 2, 3]), i + np.array([3, 2, 4, 5])], bl.coll('live'), gd, False, None, hang=np.tile([1, 1, 1.12, 1.12, 1.25, 1.25], m), along=np.repeat(qq, 6), nx=np.repeat(N[:, 0], 6), ny=np.repeat(N[:, 1], 6))
    cord = []; [cord.append((V0, F0)) for V0, F0 in [pipes(np.column_stack([b0[::3, 0], b0[::3, 1], b0[::3, 2] + dz])[None] + np.column_stack([nor[::3] * .030, 0 * q[::3]])[None], np.full((1, len(b0[::3])), .011 if dz < .1 else .008)) for dz in (.012, .485)]]; V, F = merge(cord); npmesh('cord', V, F, c, gold)
    for x, h, ww, king in ((0, 2.1, .9, 1), (-1.7, 1.5, .7, 0), (1.7, 1.5, .7, 0)): throne(c, x, h, ww, king, gold, gd)
def pillow(w, h, t, at, R=np.eye(3), n=14):
    """Upholstery: a rounded cushion, w x h, thickness t along local Z"""
    u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n)); z = (np.maximum(0, 1 - abs(u) ** 5) * np.maximum(0, 1 - abs(v) ** 5)) ** .5; V = np.stack([u * w / 2, v * h / 2, z * t], -1).reshape(-1, 3) @ np.asarray(R).T + at; return V, grid(n, n)
def throne(c, x, h, w, king, gold, gd):
    """Gilded gothic throne, looking along -Y; seat top z = 1.845"""
    p = Planks(20 + int(x)); y = 12.75; f = 1.4; k = 1.5 if king else 1.1; pw = .055 * k; blue = cloth('throne.velvet', (.085, .012, .11) if 1 else 0, None, .5, .8); sh = 1.80; L = []
    for s in (-1, 1):
        p.beam((x + s * (w / 2 - pw / 2), y, f), (x + s * (w / 2 - pw / 2), y, f + h * .74), pw, pw * 1.3, up=(0, -1, 0)); L.append(lathe([(pw * .75, 0), (pw * .85, .02), (pw * .4, .05), (pw * .62, .09), (pw * .5, .13), (.004, .13 + .13 * k)], 12, (x + s * (w / 2 - pw / 2), y, f + h * .74)))
        p.beam((x + s * (w / 2 - pw / 2), 12.10, f), (x + s * (w / 2 - pw / 2), 12.10, f + .66), pw, pw, up=(0, -1, 0)); L.append(lathe([(pw * .7, 0), (pw * .9, .03), (pw * .6, .07), (.003, .085)], 12, (x + s * (w / 2 - pw / 2), 12.10, f + .66))); p.beam((x + s * (w / 2 - pw / 2), 12.05, f + .63), (x + s * (w / 2 - pw / 2), y, f + .66), pw * 1.3, .05); 
        for q in (12.26, 12.42, 12.58): L.append(lathe([(.014, 0), (.022, .08), (.012, .16)], 8, (x + s * (w / 2 - pw / 2), q, f + .45)))
        for j in range(9): t0, t1 = j / 9, (j + 1) / 9; g = lambda t: (x + s * (w / 2 - pw) * (1 - t) ** (.75), y, f + h * .74 + (h * .26) * t ** .85); p.beam(g(t0), g(t1), pw * .9, pw, up=(0, -1, 0))
        if king: [L.append(lathe([(.022, 0), (.034, .02), (.012, .05), (.028, .075), (.003, .11)], 8, (x + s * (w / 2 - pw) * (1 - t) ** .75, y, f + h * .74 + h * .26 * t ** .85 + .02))) for t in (.25, .5, .75)]
    L.append(lathe([(.03 * k, 0), (.045 * k, .03), (.015, .07), (.05 * k, .12), (.03, .17), (.004, .24)], 12, (x, y, f + h - .02))); p.add((x, y + .03, f + h * .80), (w * .55, .03, h * .16)); p.add((x, y + .035, f + h * .40), (w * .9, .03, h * .74)); p.beam((x - w / 2 + pw, y - .01, f + h * .73), (x + w / 2 - pw, y - .01, f + h * .73), pw * .8, pw * .8); p.beam((x - w / 2 + pw, y - .01, f + .62), (x + w / 2 - pw, y - .01, f + .62), pw * .7, pw * .7)
    p.add((x, 12.42, f + .30), (w * .98, .66, .09)); p.add((x, 12.42, f + .055), (w * 1.02, .72, .05)); [p.add((x + (j - 2.5) * w * .16, 12.115, f + .17), (w * .10, .02, .17)) for j in range(6)]; p.build('throne', c, gold, .010); V, F = merge(L); npmesh('throne.turned', V, F, c, gd if 0 else gold); ring = [lathe([(.05 * k, 0), (.075 * k, .02), (.085 * k, .0)], 16) for _ in range(1)]; V, F = ring[0]; npmesh('throne.rose', np.column_stack([V[:, 0] + x, y - .02 - V[:, 2], V[:, 1] + f + h * .86]), F, c, gd)
    a = pillow(w - 2 * pw, h * .74 - .70, .055, (x, y + .012, f + .66 + (h * .74 - .70) / 2), np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])); b = pillow(w * .92, .62, .10, (x, 12.40, f + .345)); e = pillow(w * .92, .62, -.02, (x, 12.40, f + .345)); V, F = merge([a, b, e]); npmesh('throne.velvet', V, F, c, blue)
# ---------- racks ----------
def lance(dark):
    """Butt -0.40, cone 0.12 to 0.30, blunt steel tip 2.90, along +X (stand-in until assets/props/lance_*.blend exists)"""
    t = bl.coll('tmp'); real = bl.load('props', 'lance_d' if dark else 'lance_w', t)
    if real:
        real_objs = [o for o in real.all_objects if o.type == 'MESH']; bpy.context.view_layer.update(); return [(o.data, o.matrix_world.copy()) for o in real_objs]
    turn = lambda V: np.column_stack([V[:, 2], V[:, 0], V[:, 1]]); paint = plain('lance.d' if dark else 'lance.w', (.018, .016, .016) if dark else (.72, .68, .58), .45, 0, (22., .25), (60., .0015)); steel = plain('rack.steel', (.42, .42, .43), .35, 1., (18., .35), (70., .001)); brass = plain('rack.brass', (.55, .36, .13), .4, 1., (18., .35)); out = []
    for prof, m in (([(.001, -.36), (.026, -.355), (.026, .12), (.030, .13), (.031, .30), (.020, 2.72), (.02, 2.73)], paint), ([(.029, .11), (.112, .118), (.108, .135), (.075, .20), (.040, .28), (.036, .33), (.033, .331)], steel), ([(.112, .110), (.117, .118), (.112, .126), (.106, .118), (.112, .110)], brass), ([(.001, -.40), (.028, -.395), (.031, -.37), (.030, -.34), (.026, -.335)], brass), ([(.022, 2.66), (.024, 2.67), (.021, 2.74), (.021, 2.77), (.036, 2.80), (.040, 2.835), (.034, 2.875), (.015, 2.897), (.001, 2.90)], steel)):
        V, F = lathe(prof, 24); o = npmesh('lance', turn(V), F, t, m); out.append((o.data, Matrix()))
    return out
def racks():
    c = bl.coll('racks'); w = wood('rack.wood', splash=.4, light=(.26, .18, .115), dark=(.05, .034, .023))
    for s, dark in ((-1, False), (1, True)):
        x0, y0 = s * 37.7, s * 2.15; f = -s; p = Planks(30 + s); q = 'rack_d' if dark else 'rack_w'                       # f: direction of Y toward the rider
        for k in (-1, 1): p.beam((x0 + k * .56, y0, -.05), (x0 + k * .56, y0, 1.42), .115, .115, up=(0, 1, 0), jit=.006); p.beam((x0 + k * .56, y0 - .42, .045), (x0 + k * .56, y0 + .42, .045), .12, .10, jit=.01); [p.beam((x0 + k * .56, y0 + e * .36, .08), (x0 + k * .56, y0 + e * .05, .62), .075, .07, up=(1, 0, 0)) for e in (-1, 1)]
        p.beam((x0 - .66, y0, 1.30), (x0 + .66, y0, 1.30), .085, .105, jit=.003); p.beam((x0 - .56, y0, .40), (x0 + .56, y0, .40), .06, .10, jit=.003); p.beam((x0 - .56, y0 + f * .03, .055), (x0 + .56, y0 + f * .03, .055), .36, .06)
        for k in (-.42, -.20, -.10, .10, .20, .42): p.beam((x0 + k, y0 + f * .0, 1.30), (x0 + k, y0 + f * .165, 1.325), .035, .05); p.beam((x0 + k, y0, 1.30), (x0 + k, y0 - f * .15, 1.32), .035, .05)
        p.build(q, c, w, .008); L = lance(dark)
        for i in (-.3, 0, .3):
            taken = abs(i - s * .3) < .01; d = np.array([0, .05 * f, .99875]) if taken else np.array([0, -.06 * f, .9982]); g = np.array([x0 + i, y0 + f * .13, .50]) if taken else np.array([x0 + i, y0 - f * (.1 - .06 * 1.25), .50]); R = frame_from(d, np.array([1., .3 * i, 0])); M = Matrix(mat4(R, g)); root = None
            for k, (data, m0) in enumerate(L):
                o = bpy.data.objects.new((q + '.taken') if taken and k == 0 else f'{q}.lance', data); c.objects.link(o); o.matrix_world = M @ m0
                if taken and k: o.parent = root; o.matrix_parent_inverse = Matrix(); o.matrix_basis = root.matrix_world.inverted() @ (M @ m0) if 0 else m0; follow_hide(o, root)
                root = root or o
    t = bpy.data.collections.get('tmp')
    if t: [bpy.data.objects.remove(o) for o in list(t.all_objects)]; [bpy.data.collections.remove(k) for k in list(t.children)]; bpy.data.collections.remove(t)
def follow_hide(o, root):
    for p in ('hide_render', 'hide_viewport'): d = o.driver_add(p).driver; d.type = 'AVERAGE'; v = d.variables.new(); v.targets[0].id = root; v.targets[0].data_path = p
# ---------- surroundings ----------
def calm_normals(me, nn, v, d):
    """Leaves catch the light as part of their bunch and of the crown, not each for itself: less glitter below the size of a pixel, and bunches one can tell apart"""
    w = unit(nn * .60 + v * .55 + d * .25 + (0, 0, .45)); f = (w * nn).sum(1, keepdims=True); w = unit(w + nn * np.maximum(0, .30 - f)); me.shade_smooth(); me.normals_split_custom_set_from_vertices(np.repeat(w, 4, axis=0).tolist())
KINDS = {'oak': (.45, .42, 26, .155, (-.72, .97)), 'elm': (.33, .45, 26, .130, (-.88, 1.)), 'lime': (.35, .44, 22, .155, (-.90, .95)), 'ash': (.39, .43, 26, .122, (-.60, 1.)), 'poplar': (.16, .48, 18, .085, (-.95, 1.)), 'bush': (.50, .40, 12, .20, (-.4, .95))}      # half width, half height of the crown, number of boughs, their size (all times H), how low and high they stand
def tree(name, seed, n, size, H=10., kind='oak', col=None, lm=None, wm=None, hue=.45, per=9):
    """A crown = boughs of different size at the ends of real limbs, each a heap of bunches, bunches of leaves; between the boughs one looks into the dark. `ao`: how much sky a leaf sees (measured through the leaves themselves)"""
    rng = np.random.default_rng(seed); wide, high, nb, big, (lo, hi) = KINDS[kind]; cz, ax, az = (.99 - high) * H, wide * H, high * H
    i = np.arange(nb) + .5; ph = i * 2.39996 + rng.uniform(0, 6.28); u = np.clip(lo + (hi - lo) * i / nb + rng.normal(0, .07, nb), -.8, 1.); w = np.sqrt(np.maximum(0, 1 - u * u)); d = np.stack([w * np.cos(ph), w * np.sin(ph), u], 1); rb = big * H * rng.uniform(.72, 1.35, nb); reach = rng.uniform(.74, 1.14, nb)[:, None]; B = d * reach * np.maximum(.1, np.array([ax, ax, az]) - rb[:, None] * (.85, .85, .8)) + (0, 0, cz)
    if kind != 'poplar': B = np.concatenate([B, [[rng.normal(0, .05) * H, rng.normal(0, .05) * H, cz + az * .25]]]); rb = np.append(rb, big * H * 1.9); nb += 1            # the middle, so that one does not look through
    m = nb * per; kb = np.repeat(np.arange(nb), per); q = unit(rng.standard_normal((m, 3))); q[:, 2] = np.where(q[:, 2] < -.65, -q[:, 2], q[:, 2]); C0 = B[kb] + q * rb[kb][:, None] * (rng.uniform(.45, 1.02, m)[:, None]) * (1., 1., 1.02); rc = rb[kb] * rng.uniform(.24, .52, m); k = rng.choice(m, n, p=rc ** 2 / (rc ** 2).sum())
    v = unit(rng.standard_normal((n, 3))); v[:, 2] = np.where(v[:, 2] < -.5, v[:, 2] * -.6, v[:, 2]); p = C0[k] + unit(v) * (rc[k] * rng.random(n) ** .38 * np.where(rng.random(n) < .06, 1.35, 1.))[:, None] * (1.05, 1.05, .98); nn = unit(v * .7 + (0, 0, .7) + rng.standard_normal((n, 3)) * .65); a = unit(np.cross(nn, rng.standard_normal((n, 3)))); a[:, 2] -= .25; a = unit(a); b = np.cross(nn, a); s = size * rng.uniform(.6, 1.35, n)[:, None]; V = np.stack([p - a * s * .5, p + b * s * .30 + nn * s * .06, p + a * s * .5 - nn * s * .08, p - b * s * .30 + nn * s * .06], 1).reshape(-1, 3); i = np.arange(n)[:, None] * 4; F = np.concatenate([i + np.array([0, 1, 2]), i + np.array([0, 2, 3])])
    g0, st = p.min(0) - .01, .030 * H; ix = ((p - g0) / st).astype(int); dim = ix.max(0) + 1; G = np.zeros(dim, np.float32); np.add.at(G, tuple(ix.T), float(size * size * .3) / st ** 3 * st)                       # leaf area per step of the way
    ao = np.zeros(n)
    for e, wt in (((0, 0, 1), 2.), ((.7, 0, .7), 1.), ((-.7, 0, .7), 1.), ((0, .7, .7), 1.), ((0, -.7, .7), 1.), ((.95, .1, .2), .7), ((-.95, -.1, .2), .7), ((.1, -.95, .2), .7), ((-.1, .95, .2), .7)):
        thick = np.zeros(n)
        for j in range(1, 13): x = ((p + unit(e) * st * j - g0) / st).astype(int); ok = ((x >= 0) & (x < dim)).all(1); thick[ok] += G[tuple(x[ok].T)]
        ao += wt * np.exp(-thick * .62)
    ao /= 8.8; q0, q1 = np.quantile(ao, (.06, .93)); ao = np.clip((ao - q0) / (q1 - q0), 0, 1); ao = ao * ao * (3 - 2 * ao); tone = np.clip(hue + .13 * rng.standard_normal(n) + .10 * rng.standard_normal(m)[k] + .10 * rng.standard_normal(nb)[kb[k]] + .20 * (ao - .5), 0, 1)
    o = npmesh(name, V, F, col, lm, False, None, tone=np.repeat(tone, 4), ao=np.repeat(ao, 4)); calm_normals(o.data, nn, v, unit((p - B[kb[k]]) * .8 + (p - (0, 0, cz)) * .35)); base = (B[:, 2] - rb * .5).min(); top = np.array([rng.normal(0, .02) * H, rng.normal(0, .02) * H, max(.25 * H, base + (.45 * az if kind != 'bush' else 0))]); tt = np.linspace(0, 1, 6)[:, None]; tr = tt * top + np.sin(tt * 5) * rng.normal(0, .008, 3) * H; paths, rad = [tr], [np.interp(tt[:, 0], [0, .08, 1], [.034, .024, .013]) * H]; limbs = []
    for e in B: f = np.clip((e[2] - .18 * H) / top[2] - .25, .35, 1.); st_ = tr[int(round(f * 5))]; q = st_ + (e - st_) * tt + np.sin(tt * np.pi) * rng.normal(0, .02, 3) * H - (0, 0, .03 * H) * np.sin(tt * np.pi); paths.append(q); rad.append(np.linspace(.012, .004, 6) * H); limbs.append(q)
    J = np.concatenate(limbs)
    for q in C0: s = J[np.argmin(np.linalg.norm(J - q, axis=1) + .5 * np.maximum(0, J[:, 2] - q[2]))]; paths.append(s + (q - s) * tt + np.sin(tt * np.pi) * rng.normal(0, .015, 3) * H); rad.append(np.linspace(.0040, .0011, 6) * H)
    V, F = pipes(paths, rad, 6); w = npmesh(name + '.wood', V, F, col, wm) if wm else None; return o, w
def trees():
    c = bl.coll('trees'); src = bl.coll('trees.src', c); lm = leaf('leaf', a=(.050, .100, .022), b=(.200, .270, .062), light=.42); lf = leaf('leaf.far', haze=1, light=.36, a=(.060, .108, .030), b=(.180, .245, .066)); wm = plain('bark', (.085, .062, .045), .9, 0, (4., .5), (12., .03)); rng = np.random.default_rng(12)
    near = [tree(f'tree.{k}', 40 + k, n, z, 10., kd, src, lm, wm, hue) for k, (kd, n, z, hue) in enumerate((('oak', 92000, .132, .36), ('elm', 78000, .126, .50), ('lime', 84000, .128, .62), ('ash', 72000, .120, .55), ('oak', 92000, .132, .26), ('poplar', 48000, .115, .70)))]; bush = [tree(f'shrub.{k}', 80 + k, 30000, .20, 10., 'bush', src, lm, wm, h) for k, h in enumerate((.34, .56))]; farv = [tree(f'treefar.{k}', 60 + k, 5200, .52, 10., kd, src, lf, None, .45, 4) for k, kd in enumerate(('oak', 'elm', 'lime'))]; used = set(); cnt = 0
    def put(kind, x, y, z, s, sz=1., pick=None):
        nonlocal cnt; k = rng.integers(len(kind)) if pick is None else pick; M = mat4(rot('z', rng.uniform(0, 6.283)) @ np.diag([s, s, s * sz]), [x, y, z - .05]); cnt += 1
        for o in kind[k][:2 if s > .3 and kind is not farv else 1]:
            if o.name in used: inst(o, 'tree', M, c)
            else: o.matrix_world = Matrix(M); used.add(o.name)
    kinds = np.array([0, 2, 1, 4, 3, 0, 5, 2, 4, 1, 0, 3, 2, 4, 5, 1]); last = -1
    for side in (-1, 1):
        for i in range(44):                                                              # a wood edge: groups of high and low trees; never so high that they take the sun from the people on the stand (it stands 33 degrees high behind the royal box)
            y = 21.5 + rnd(i + 70) * 8.5; x = -67 + i * 3.1 + rnd(i) * 1.9; group = .5 + .5 * np.sin(x * .21 + side * 1.3) * np.cos(x * .083 + 1.); s = .62 + .42 * group + .36 * rnd(i * side + 200) ** 1.5; s = min(s, (y - 12.6) / 9. + .14); j = int(kinds[int(rnd(i * 3 + side * 11 + 40) * 16)]); j = (j + 2) % 6 if j == last else j; last = j; put(near, x, side * y, 0, s * (1.10 if j == 5 else 1.), rng.uniform(.92, 1.12), j)
        for i in range(34): put(near, side * (88 + rnd(i + 300) * 10), 40 - i * 2.4 - rnd(i + 400), 0, (1.4 + rnd(i * side + 500) * 1.4) * .25)
    for side in (-1, 1):                                                                    # shrubs under the trees, so that no bare horizon shows below the crowns
        for i in range(56): put(bush, -68 + i * 2.45 + rnd(i + 900) * 1.5, side * (18.4 + rnd(i + 970) * 2.4), -.5, .36 + .16 * rnd(i * side + 940) ** 1.5, .9)
    n = 0
    while n < 900:                                                                        # woods in the distance, and on the castle's hill
        if n < 260: a, r = rng.uniform(0, 6.283), rng.uniform(0, 1.15) ** .6; x, y = 185 + 52 * r * np.cos(a), -23 + 62 * r * np.sin(a); s = rng.uniform(.30, .52); ok = not (174 < x < 200 and -38 < y < -2) and (x < 190 or r > .5) or 0; s = s * .7 if 160 < x < 178 and -36 < y < -4 else s
        else: a = rng.normal(0, .62) + (np.pi if rng.random() < .42 else 0); r = rng.uniform(135, 620); x, y = r * np.cos(a), r * np.sin(a); s = rng.uniform(.7, 1.25); ok = np.sin(x * .021 + 1) + np.sin(y * .027 + x * .008) + rng.normal(0, .35) > .25 and not (120 < x < 260 and -95 < y < 45); s = s * .6 if x > 0 and r < 260 else s
        if ok: put(farv, x, y, float(far(x, y)), s); n += 1
        elif rng.random() < .01: n += 1
    say('trees', cnt)
def tents():
    c = bl.coll('tents'); cv = cloth('canvas', (.60, .55, .45), None, .1, .85, .22); tr = cloth('canvas.trim', (.40, .30, .16), None, .1, .8); wd = plain('tent.pole', (.2, .15, .1), .8); par, trim, pole, fl = [], [], [], []
    for x, y, s in ((-58, 14, 5), (-62, -9, 4), (60, -12, 5), (63, 8, 4), (71, -2, 6)):
        R, h = s * .58, s * .56; n = 96; top = s * 1.30; rp = np.linspace(0, 1, 16); seg = 12; w = lambda r, q, z: r * (1 + .022 * np.cos(q * seg) * (r > .2) + .006 * np.sin(q * 31 + z * 3)); roof = [(R * 1.10 * (1 - t) ** 1.18 + .04, h + (top - h) * t) for t in rp]; par.append(lathe(roof, n, (x, y, 0), w)); val = [(R * 1.11, h + .01), (R * 1.115, h - .13), (R * 1.11, h - .30)]; V, F = lathe(val, n, (x, y, 0), w); q = np.tile(np.linspace(0, 2 * np.pi, n, endpoint=False), 3); V[2 * n:, 2] += .10 * abs(np.sin(q[2 * n:] * 12)); trim.append((V, F))
        wall = [(R * (1.10 - .10 * t), h * (1 - t)) for t in np.linspace(1, 0, 8)]; fold = lambda r, q, z: r * (1 + .018 * np.cos(q * seg * 2 + 1) + .010 * np.sin(q * 41)); par.append(lathe([(a, b) for a, b in wall], n, (x, y, 0), fold)); pole.append(lathe([(.05, 0), (.04, top + .55), (.06, top + .58), (.002, top + .68)], 8, (x, y, 0))); fl.append((x + .03, y, top + .38, 1.1, .34, 1))
        for k in range(12): a = (k + .5) / 12 * 2 * np.pi; e = np.array([np.cos(a), np.sin(a), 0]); P0 = np.array([x, y, 0]); pole.append(pipes((np.linspace(P0 + e * R * 1.1 + (0, 0, h), P0 + e * R * 1.75, 3))[None], np.full((1, 3), .012), 5))
        a = np.arctan2(-y, -x); d = np.array([np.cos(a), np.sin(a), 0]); u, v = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(0, 1, 8)); t3 = np.array([-d[1], d[0], 0]); V = np.array([x, y, 0]) + d * (R * 1.115) + u[..., None] * t3 * ((1 - v) ** .8 * .55 + .02)[..., None] + v[..., None] * np.array([0, 0, h * .93]); npmesh('tent.door', V.reshape(-1, 3), grid(5, 8), c, plain('tent.dark', (.012, .010, .008), 1.))
    for nm, l, m in (('tents', par, cv), ('tents.trim', trim, tr), ('tents.poles', pole, wd)): V, F = merge(l); npmesh(nm, V, F, c, m)
    return fl
def castle():
    c = bl.coll('castle'); st = mat('stone', (.45, .4, .32), m_stone); rf = plain('castle.roof', (.115, .095, .085), .8, 0, (1.5, .4), (4., .1), 1); dk = plain('castle.dark', (.012, .012, .013), 1., haze=1); B = np.array([181., -20, 8.0]); k = .53; par, roof, dark, fl = [], [], [], []
    def tower(x, y, r, h, cone=7., n=36): 
        prof = [(r * 1.12, -4), (r * 1.06, .5), (r, 3), (r * .97, h - 2.2), (r * 1.03, h - 1.9), (r * 1.16, h - 1.3), (r * 1.16, h), (r * .95, h), (r * .95, h - .7), (0.01, h - .7)]; par.append(lathe(np.array(prof) * k, n, B + (x * k, y * k, 0)))
        for j in range(12): a = j / 12 * 2 * np.pi; e = np.array([np.cos(a), np.sin(a), 0]); par.append(cube(B + np.array([x, y, h + .45]) * k + e * r * 1.06 * k, (.8 * k * r / 3.6, 1.05 * k * r / 3.6, .95 * k), a))
        if cone: roof.append(lathe(np.array([(r * .98, h - .5), (r * 1.0, h + .5), (r * .55, h + .5 + cone * .5), (.03, h + .5 + cone)]) * k, n, B + (x * k, y * k, 0)))
        for z in np.arange(4.5, h - 3, 4.2): 
            for a in (np.pi, np.pi * .72, np.pi * 1.28): e = np.array([np.cos(a), np.sin(a), 0]); dark.append(cube(B + np.array([x, y, z]) * k + e * r * .985 * k, (.12, .16, .85), a))
    def cube(at, size, a=0.): S = np.array([(a0, b0, c0) for a0 in (-1, 1) for b0 in (-1, 1) for c0 in (-1, 1)]) * np.array(size) / 2; return S @ rot('z', a).T + at, np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    def wall(a, b, h, t=2.4): a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); q = np.arctan2(*(b - a)[::-1]); m = (a + b) / 2; par.append(cube(B + np.array([*m, h / 2 - 2]) * k, (L * k, t * k, (h + 4) * k), q)); n = int(L / 1.9); [par.append(cube(B + np.array([*(a + (b - a) * (i + .5) / n), h + .5]) * k - np.array([np.sin(q), -np.cos(q), 0]) * 0 , (1.05 * k, t * k, 1.1 * k), q)) for i in range(n)]
    P = [(-1, 22), (-2, 7.5), (-2, -9), (0, -22), (16, -20), (17, 20)]; [tower(x, y, r, h, cn) for (x, y), r, h, cn in zip(P, (3.6, 3.9, 3.7, 3.5, 3.4, 3.6), (17.5, 21.5, 20.5, 17., 18., 19.), (6.5, 7.5, 7., 6.5, 6., 6.5))]; [wall(P[i], P[(i + 1) % 6], h) for i, h in enumerate((11, 12.5, 11, 10, 10, 10))]; par.append(cube(B + np.array([9, 3, 8]) * k, (9 * k, 13 * k, 17 * k))); [par.append(cube(B + np.array([9 + a * 3.9, 3 + b, 17]) * k, (1.2 * k, 1.2 * k, 1.2 * k))) for a in (-1, 1) for b in np.arange(-6, 6.1, 2.4)]
    dark.append(cube(B + np.array([-3.25, -.8, 2.2]) * k, (.1, 3.2 * k, 5.2 * k))); [dark.append(cube(B + np.array([-3.25, y, 7.3]) * k, (.1, .14, .7))) for y in (13, 16, 2.5, -4, -13, -17)]
    for nm, l, m in (('castle', par, st), ('castle.roofs', roof, rf), ('castle.holes', dark, dk)): V, F = merge(l); npmesh(nm, V - B, F, c, m, nm == 'castle.roofs').location = B
    return [(*(B + np.array([-2, 7.5, 30.5]) * k), 1.6, .6, 1)]
def light():
    sc = bpy.context.scene; w = bpy.data.worlds.new('sky'); sc.world = w; w.use_nodes = True; t = w.node_tree
    for n in list(t.nodes):
        if n.type != 'OUTPUT_WORLD': t.nodes.remove(n)
    g = Nodes(t); f = A + 'sky.exr'; bg = g.node('ShaderNodeBackground')
    if os.path.exists(f):                                             # own picture: u = compass direction, v = height above the horizon, 0 to 90 degrees
        x, y, z = g.xyz(S(g, g.node('ShaderNodeTexCoord').outputs['Generated'])); u = g.math('ARCTAN2', y, x) / (2 * np.pi) + .5; v = g.math('ARCSINE', z) / (np.pi / 2); v = g.math('MINIMUM', g.math('MAXIMUM', v, .0008), .999); c, _ = g.image(f, g.vec(u, v, 0.)); t.links.new(c.o, bg.inputs[0]); lp = g.node('ShaderNodeLightPath'); t.links.new((1.55 - g.math('MAXIMUM', S(g, lp.outputs['Is Camera Ray']), S(g, lp.outputs['Is Glossy Ray'])) * .55).o, bg.inputs[1])       # shadows a little lighter than the sky you see: light thrown back by everything around
    else: s = g.node('ShaderNodeTexSky'); s.sun_disc = False; s.sun_elevation = np.arcsin(SUN[2]); s.sun_rotation = np.arctan2(SUN[0], SUN[1]); t.links.new(s.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = .15
    t.links.new(bg.outputs[0], next(n for n in t.nodes if n.type == 'OUTPUT_WORLD').inputs[0]); w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 512
    l = bpy.data.lights.new('sun', 'SUN'); l.energy = 7.0; l.color = (1., .915, .79); l.angle = np.radians(.6); o = bpy.data.objects.new('sun', l); sc.collection.objects.link(o); o.matrix_world = Matrix(mat4(frame_from(np.cross([0, 0, 1.], SUN), SUN), SUN * 60))
def main():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []; out = a[a.index('--out') + 1] if '--out' in a else 'assets/arena.blend'; skip = a[a.index('--no') + 1].split(',') if '--no' in a else []
    bpy.ops.wm.read_factory_settings(use_empty=True); light(); land(); mud(); fl = []
    for f in (straw, clods, grass, fence, stands, box, racks, trees, tents, castle):
        if f.__name__ in skip: continue
        r = f(); fl += r if isinstance(r, list) else []; say(f.__name__)
    flags(fl); out = f'{ROOT}/{out}'; bpy.ops.outliner.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=out[:-6] + '.new.blend', compress=False, relative_remap=True); os.replace(out[:-6] + '.new.blend', out); print('SAVED', out, round(os.path.getsize(out) / 1e6), 'MB', flush=True)
if __name__ == '__main__':
    try: main()
    except Exception: import traceback; traceback.print_exc(); print('FAILED', flush=True); os._exit(1)
