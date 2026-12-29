"""Shape library for src/fx.py: mud clods, crumbs, drops, strands, torn films, ash splinters, painted shaft pieces, flakes, straw, sparks -> assets/fx/lib.blend (collection 'fxlib', children sorted by name; every shape has size 1). Then the pieces of the lances -> assets/fx/lances.blend.
  blender -b --factory-startup --python src/build/fx_lib.py"""
import bpy, bmesh, sys, os, json
sys.path.insert(0, os.environ.get("FX_SRC") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mathutils import noise as N, Vector
from common import *
bpy.ops.wm.read_factory_settings(use_empty=True)
col = bpy.data.collections.new('fxlib'); bpy.context.scene.collection.children.link(col); NAMES = {}; count = [0]
# ---------- materials ----------
def mat(name, build, **base):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    for k, v in base.items(): b.inputs[k.replace('_', ' ')].default_value = v
    build(nt, b, nt.nodes.new, nt.links.new); m.diffuse_color = (*base.get('_', (.2, .15, .1)), 1) if '_' in base else m.diffuse_color; return m
def tex(new, link, scale, detail=5, kind='Object', stretch=None, seed=True):
    c = new('ShaderNodeTexCoord'); n = new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = scale; n.inputs['Detail'].default_value = detail; v = c.outputs[kind]
    if stretch: mp = new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = stretch; link(v, mp.inputs[0]); v = mp.outputs[0]
    if seed: oi = new('ShaderNodeObjectInfo'); mu = new('ShaderNodeMath'); mu.operation = 'MULTIPLY'; mu.inputs[1].default_value = 37.; link(oi.outputs['Random'], mu.inputs[0]); ad = new('ShaderNodeVectorMath'); link(v, ad.inputs[0]); link(mu.outputs[0], ad.inputs[1]); v = ad.outputs[0]
    link(v, n.inputs['Vector']); return n
def ramp(new, link, src, stops):
    r = new('ShaderNodeValToRGB'); e = r.color_ramp.elements
    for i, (p, c) in enumerate(stops): q = e[i] if i < 2 else e.new(p); q.position = p; q.color = (*c, 1) if len(c) == 3 else c
    link(src, r.inputs[0]); return r
def bump(new, link, b, src, strength, dist): u = new('ShaderNodeBump'); u.inputs['Strength'].default_value = strength; u.inputs['Distance'].default_value = dist; link(src, u.inputs['Height']); link(u.outputs[0], b.inputs['Normal'])
def f_mud(nt, b, new, link):
    n = tex(new, link, 3.2, 8); r = ramp(new, link, n.outputs['Fac'], [(.3, (.026, .017, .011)), (.55, (.058, .038, .024)), (.75, (.098, .067, .043))]); link(r.outputs[0], b.inputs['Base Color']); q = ramp(new, link, n.outputs['Fac'], [(.35, (.24,) * 3), (.7, (.62,) * 3)]); link(q.outputs[0], b.inputs['Roughness']); k = tex(new, link, 14, 6); bump(new, link, b, k.outputs['Fac'], .55, .03)
def f_water(nt, b, new, link):
    n = tex(new, link, 1.3, 2); r = ramp(new, link, n.outputs['Fac'], [(.3, (.115, .080, .052)), (.7, (.25, .185, .126))]); link(r.outputs[0], b.inputs['Base Color'])
def f_pit(nt, b, new, link):
    n = tex(new, link, 2., 3); r = ramp(new, link, n.outputs['Fac'], [(.3, (.020, .013, .009)), (.7, (.050, .034, .023))]); link(r.outputs[0], b.inputs['Base Color'])
def f_dust(nt, b, new, link): b.inputs['Base Color'].default_value = (.86, .73, .54, 1)
def f_wood(nt, b, new, link):
    n = tex(new, link, 9, 6, stretch=(.35, 6, 6)); r = ramp(new, link, n.outputs['Fac'], [(.25, (.30, .165, .074)), (.5, (.55, .350, .180)), (.75, (.73, .52, .30))]); hs = new('ShaderNodeHueSaturation'); oi = new('ShaderNodeObjectInfo'); mr = new('ShaderNodeMapRange'); mr.inputs[3].default_value = .8; mr.inputs[4].default_value = 1.12; link(oi.outputs['Random'], mr.inputs[0]); link(mr.outputs[0], hs.inputs['Value']); link(r.outputs[0], hs.inputs['Color']); link(hs.outputs[0], b.inputs['Base Color']); bump(new, link, b, n.outputs['Fac'], .8, .02)
def f_ash(nt, b, new, link):
    n = tex(new, link, 1., 4, stretch=(3., 9., 9.)); r = ramp(new, link, n.outputs['Fac'], [(.30, (.28, .150, .066)), (.48, (.54, .335, .165)), (.70, (.72, .505, .285))]); link(r.outputs[0], b.inputs['Base Color'])
def f_paint(c1, c2):
    def f(nt, b, new, link): n = tex(new, link, 7, 6); r = ramp(new, link, n.outputs['Fac'], [(.35, c1), (.72, c2)]); link(r.outputs[0], b.inputs['Base Color']); bump(new, link, b, n.outputs['Fac'], .3, .02)
    return f
def f_spark(t):
    def f(nt, b, new, link): b.inputs['Emission Color'].default_value = (*t[0], 1); b.inputs['Emission Strength'].default_value = t[1]; b.inputs['Base Color'].default_value = (0, 0, 0, 1)
    return f
MUD = mat('fx.mud', f_mud, Coat_Weight=.12, Coat_Roughness=.22); WATER = mat('fx.water', f_water, Roughness=.05, IOR=1.33, Specular_IOR_Level=.75); FOIL = mat('fx.foil', f_water, Roughness=.04, IOR=1.33, Specular_IOR_Level=.75, Transmission_Weight=.45); PIT = mat('fx.pit', f_pit, Roughness=.04, IOR=1.33, Specular_IOR_Level=.8); DUST = mat('fx.dust', f_dust, Roughness=.8); WOOD = mat('fx.wood', f_wood, Roughness=.68)
ASH = mat('fx.ash_n', f_ash, Roughness=.72); PW = mat('fx.paint_w', f_paint((.80, .77, .69), (.62, .57, .48)), Roughness=.42); PD = mat('fx.paint_d', f_paint((.018, .017, .018), (.05, .045, .042)), Roughness=.35); STRAW = mat('fx.straw', f_paint((.50, .36, .15), (.26, .17, .07)), Roughness=.6)
SP = [mat(f'fx.spark{i}', f_spark(t), Roughness=1.) for i, t in enumerate([((1, .42, .10), 75.), ((1, .25, .035), 48.), ((1, .13, .012), 28.)])]
for m, c in ((MUD, (.06, .04, .025)), (WATER, (.10, .07, .05)), (FOIL, (.10, .07, .05)), (PIT, (.03, .02, .015)), (DUST, (.8, .66, .45)), (WOOD, (.7, .52, .3)), (ASH, (.86, .72, .52)), (PW, (.85, .82, .75)), (PD, (.03, .03, .03)), (STRAW, (.55, .42, .18)), *[(s, (1, .6, .1)) for s in SP]): m.diffuse_color = (*c, 1)
# ---------- shapes ----------
def add(kind, V, F, mats, fm=None, smooth=True):
    V = np.asarray(V, float); m = bpy.data.meshes.new(kind); m.from_pydata(V.tolist(), [], [tuple(int(i) for i in f) for f in F]); m.validate(); m.update()
    for q in mats: m.materials.append(q)
    if fm is not None: m.polygons.foreach_set('material_index', np.asarray(fm, int)[:len(m.polygons)])
    m.polygons.foreach_set('use_smooth', np.full(len(m.polygons), smooth)); bm = bmesh.new(); bm.from_mesh(m); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(m); bm.free()
    o = bpy.data.objects.new(f'{count[0]:03d}_{kind}', m); col.objects.link(o); NAMES.setdefault(kind, []).append(count[0]); count[0] += 1; return o
def ico(sub): bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1); V = np.array([v.co for v in bm.verts]); F = [[v.index for v in f.verts] for f in bm.faces]; bm.free(); return V, F
def fbm(P, s, o=4, seed=0.): return np.array([N.fractal(Vector(p * s + seed), 1., 2., o) for p in P])
def fit(V): V = V - (V.max(0) + V.min(0)) / 2; return V / np.ptp(V, axis=0).max()
def merge(parts):
    V, F, M, n = [], [], [], 0
    for v, f, m in parts: V.append(v); F += [[i + n for i in q] for q in f]; M += [m] * len(f); n += len(v)
    return np.concatenate(V), F, M
def tubeline(P, R, k=6, flat=1.):
    """tube through points P with radii R"""
    P = np.asarray(P, float); d = unit(np.gradient(P, axis=0)); u = unit(np.cross(d, [0.03, .1, 1.])); w = np.cross(d, u); q = np.linspace(0, 2 * np.pi, k, endpoint=False); V = (P[:, None] + (np.cos(q)[None, :, None] * u[:, None] + flat * np.sin(q)[None, :, None] * w[:, None]) * np.asarray(R)[:, None, None]).reshape(-1, 3); n = len(P)
    F = [(a * k + i, a * k + (i + 1) % k, (a + 1) * k + (i + 1) % k, (a + 1) * k + i) for a in range(n - 1) for i in range(k)] + [tuple(range(k))[::-1], tuple(range((n - 1) * k, n * k))]; return V, F
def clod(seed, sub, rough=1.):
    r = np.random.default_rng(seed); D, F = ico(sub); R = np.full(len(D), .55)
    for i in range(r.integers(4, 8)): d = unit(r.normal(size=3)); R += r.uniform(.2, .6) * np.exp((D @ d - 1) * r.uniform(3, 9))
    for i in range(r.integers(1, 4)): d = unit(r.normal(size=3)); R += r.uniform(.35, 1.15) * np.exp((D @ d - 1) * r.uniform(18, 60))      # wet tails
    for i in range(r.integers(0, 2)): d = unit(r.normal(size=3)); h = r.uniform(.5, .85); c = D @ d; R = np.where(c > 0, np.minimum(R, h / np.maximum(c, .05) + .03 * np.sin(D @ d * 20 + D[:, 0] * 9)), R)      # broken flat sides
    V = D * R[:, None] * r.uniform(.55, 1.4, 3); V[:, 1] += r.uniform(-.25, .25) * V[:, 0] ** 2; V += D * (fbm(V, 2.2, 5, seed * 3.1) * .16 * rough)[:, None]; cr = np.array([N.voronoi(Vector(v * 4.5 + seed))[0][0] for v in V]); V += D * ((.35 - np.minimum(cr, .35)) * .17 * rough)[:, None]; V += D * (fbm(V, 9., 3, seed) * .035 * rough)[:, None]; return fit(V), F
def straws(r, n, reach):
    out = []
    for i in range(n): d = unit(r.normal(size=3)); s = unit(np.cross(d, r.normal(size=3))); L = r.uniform(.5, 1.1); t = np.linspace(-.5, .5, 7)[:, None]; P = d * reach * r.uniform(.5, .95) + s * t * L + d * (t * t) * r.uniform(-.2, .7); v, f = tubeline(P, np.full(7, r.uniform(.013, .022)), 5, .6); out.append((v, f, 1))
    return out
for i in range(10):
    v, f = clod(10 + i, 5 if i < 6 else 4)
    if i in (1, 4, 7, 9): v, f, m = merge([(v, f, 0)] + straws(np.random.default_rng(i), 4, .42)); add('clod', v, f, [MUD, STRAW], m)
    else: add('clod', v, f, [MUD])
for i in range(5): add('crumb', *clod(50 + i, 3, .8), [MUD])
for i in range(6):                                                                      # drops: pulled out, bent, wobbling blobs; long axis X
    r = np.random.default_rng(100 + i); D, F = ico(3); x = D[:, 0]; w = (1 - .55 * r.random() * (x + 1) / 2) * (1 + .25 * np.sin(x * r.uniform(2, 5) + r.uniform(0, 6))); V = np.stack([x * r.uniform(1.2, 2.2), D[:, 1] * w, D[:, 2] * w * r.uniform(.7, 1)], -1); V[:, 1] += .22 * r.normal() * x * x; V[:, 2] += .22 * r.normal() * x * x; V *= (1 + .1 * fbm(D, 1.4, 2, i * 7.))[:, None]; add('drop', fit(V), F, [WATER])
def strand(seed):
    r = np.random.default_rng(seed); n = 46; t = np.linspace(0, 1, n); P = np.stack([t - .5, .10 * np.sin(t * r.uniform(2, 6) + r.uniform(0, 6)) * r.uniform(.4, 1), .10 * np.sin(t * r.uniform(2, 6) + r.uniform(0, 6)) * r.uniform(.4, 1)], -1); R = np.full(n, .011) * (1 + .5 * np.sin(t * 17 + r.uniform(0, 6)))
    for c in np.concatenate([[.03, .97], r.uniform(.1, .9, r.integers(2, 6))]): R += r.uniform(.018, .055) * np.exp(-((t - c) / r.uniform(.012, .035)) ** 2)
    R *= np.minimum(1, np.minimum(t, 1 - t) * 40 + .1); return tubeline(P, R, 8)
for i in range(6): add('strand', *strand(200 + i), [WATER])
def film(seed):
    """a torn, curled piece of wet film with a thick rim and a few holes and fingers"""
    r = np.random.default_rng(seed); nr, na = 9, 44; a = np.linspace(0, 2 * np.pi, na, endpoint=False); out = .34 + .10 * sum(np.sin(a * k + r.uniform(0, 6)) * r.uniform(.3, 1) for k in (2, 3, 5, 8)) / 1.4; out += .16 * np.maximum(0, np.sin(a * r.integers(4, 7) + r.uniform(0, 6))) ** 6; V, F = [], []
    rr = np.linspace(.06, 1, nr); X = rr[:, None] * out * np.cos(a); Y = rr[:, None] * out * np.sin(a) * r.uniform(.6, .95); Z = r.uniform(.5, 1.3) * X * X + r.uniform(-.8, .8) * Y * Y + .06 * np.sin(X * 11 + r.uniform(0, 6)) + .05 * np.sin(Y * 13); th = .006 + .018 * np.exp(-((rr - .93) / .06) ** 2)[:, None] * (1 + .6 * np.sin(a * 9 + r.uniform(0, 6))); top, bot = np.stack([X, Y, Z + th], -1), np.stack([X, Y, Z - th], -1); V = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3)]); n = nr * na
    for i in range(nr - 1):
        for j in range(na): k = (j + 1) % na; q = (i * na + j, i * na + k, (i + 1) * na + k, (i + 1) * na + j); F += [q, tuple(n + x for x in q[::-1])]
    F += [((nr - 1) * na + j, (nr - 1) * na + (j + 1) % na, n + (nr - 1) * na + (j + 1) % na, n + (nr - 1) * na + j) for j in range(na)] + [(j, n + j, n + (j + 1) % na, (j + 1) % na) for j in range(na)]; return fit(V), F
for i in range(6): add('film', *film(300 + i), [WATER])
def splinter(seed, fib):
    """a torn length of ash: a bundle of fibres of unequal length, X long, 1 long and about 1 thick across (scaled down later)"""
    r = np.random.default_rng(seed); parts = []
    for i in range(fib):
        a, b = -.5 + r.uniform(0, .34) * (i > 0), .5 - r.uniform(0, .38) * (i > 0); n = 9; t = np.linspace(0, 1, n); c = r.normal(size=2) * .30; P = np.stack([a + (b - a) * t, c[0] + .22 * r.normal() * (t - .4) ** 2 + .025 * r.normal(size=n), c[1] + .22 * r.normal() * (t - .4) ** 2 + .025 * r.normal(size=n)], -1); R = r.uniform(.16, .34) * np.clip(np.minimum(t * r.uniform(3, 9), (1 - t) * r.uniform(1.5, 5)) + .04, 0, 1) * (1 + .15 * r.normal(size=n))
        v, f = tubeline(P * [1, 1, 1], np.maximum(R, .012), 5, r.uniform(.5, 1)); parts.append((v, f, 0))
    return merge(parts)
for i in range(8): v, f, m = splinter(400 + i, 4 + i % 4); add('splinter', v, f, [WOOD], smooth=False)
for i in range(5):                                                                      # shreds: thin curled strips
    r = np.random.default_rng(450 + i); n = 16; t = np.linspace(0, 1, n); c = r.uniform(.5, 2.4); P = np.stack([np.sin(c * (t - .5)) / c, r.uniform(-.1, .1) * t, (1 - np.cos(c * (t - .5))) / c], -1); w = (.045 + .02 * np.sin(t * 9 + i)) * np.minimum(1, np.minimum(t * 6, (1 - t) * 3) + .05); tw = r.uniform(-1.6, 1.6) * t; s = np.stack([0 * t, np.cos(tw), np.sin(tw)], -1); u = np.stack([0 * t, -np.sin(tw), np.cos(tw)], -1) * .006; V = np.concatenate([P + s * w[:, None] + u, P - s * w[:, None] + u, P - s * w[:, None] - u, P + s * w[:, None] - u]); F = [(k * n + j, k * n + j + 1, ((k + 1) % 4) * n + j + 1, ((k + 1) % 4) * n + j) for k in range(4) for j in range(n - 1)] + [(0, n, 2 * n, 3 * n), (n - 1, 4 * n - 1, 3 * n - 1, 2 * n - 1)]; add('shred', fit(V), F, [WOOD], smooth=False)
for i in range(5):                                                                      # chips: split wedges
    r = np.random.default_rng(480 + i); k = 7; a = np.sort(r.uniform(0, 2 * np.pi, k)); X, Y = np.cos(a) * r.uniform(.3, .5, k), np.sin(a) * r.uniform(.12, .24, k); top = np.stack([X, Y, .05 + .05 * r.normal(size=k) + .08 * X], -1); bot = np.stack([X * .85, Y * .8, -.05 - .03 * r.random(k)], -1); add('chip', fit(np.concatenate([top, bot])), [tuple(range(k)), tuple(range(k, 2 * k))[::-1]] + [(j, k + j, k + (j + 1) % k, (j + 1) % k) for j in range(k)], [WOOD], smooth=False)
def staves(seed, paint, name):
    """a split length of the shaft: a sector with the painted round outside, torn inside, fibres sticking out of both ends. X long 1; across 1 = the shaft's diameter"""
    r = np.random.default_rng(seed); arc = r.uniform(1.1, 3.4); na, n = 12, 14; a = np.linspace(-arc / 2, arc / 2, na); e0 = -.5 + .16 * np.abs(np.sin(a * r.uniform(3, 6) + r.uniform(0, 6))) * r.random(na); e1 = .5 - .30 * np.abs(np.sin(a * r.uniform(3, 6) + r.uniform(0, 6))) * r.random(na); t = np.linspace(0, 1, n)[:, None]; X = e0 + (e1 - e0) * t; ro = .5; O = np.stack([X, ro * np.cos(a) * np.ones_like(X), ro * np.sin(a) * np.ones_like(X)], -1); d = r.uniform(.12, .4) * (1 + .35 * r.normal(size=(n, na))) * np.sin(np.linspace(.15, np.pi - .15, na)) + .02; I = np.stack([X, (ro - d) * np.cos(a), (ro - d) * np.sin(a)], -1); V = np.concatenate([O.reshape(-1, 3), I.reshape(-1, 3)]); k = n * na; F, M = [], []
    for i in range(n - 1):
        for j in range(na - 1): q = (i * na + j, i * na + j + 1, (i + 1) * na + j + 1, (i + 1) * na + j); F += [q, tuple(k + x for x in q[::-1])]; M += [0 if r.random() > .06 else 1, 1]
        for j in (0, na - 1): F.append((i * na + j, (i + 1) * na + j, k + (i + 1) * na + j, k + i * na + j)); M.append(1)
    for i in (0, n - 1): F += [(i * na + j, i * na + j + 1, k + i * na + j + 1, k + i * na + j) for j in range(na - 1)]; M += [1] * (na - 1)
    parts = [(V, F, 0)]; W, G, _ = merge(parts); fv = []
    for i in range(7):                                                                  # fibres at the ends
        s = 1 if i % 3 else -1; j = r.integers(1, na - 1); q = ro - d[0, j] * r.uniform(.2, .9); x = (e1 if s > 0 else e0)[j]; L = r.uniform(.05, .22); p0 = np.array([x - s * .06, q * np.cos(a[j]), q * np.sin(a[j])]); tt = np.linspace(0, 1, 5)[:, None]; P = p0 + np.array([s, 0, 0]) * tt * (L + .06) + tt ** 2 * r.normal(size=3) * [0, .12, .12]; v, f = tubeline(P, np.linspace(.07, .006, 5) * r.uniform(.6, 1.2), 4); fv.append((v, f, 0))
    W, G, _ = merge([(V, F, 0)] + fv); add(name, W, G, [paint, WOOD], M + [1] * (len(G) - len(M)), smooth=False)
for i in range(5): staves(500 + i, PW, 'stave_w')
for i in range(5): staves(520 + i, PD, 'stave_d')
for kind, m in (('flake_w', PW), ('flake_d', PD)):
    for i in range(4):
        r = np.random.default_rng(550 + i); k = 8; a = np.linspace(0, 2 * np.pi, k, endpoint=False) + r.uniform(0, .5, k); q = r.uniform(.25, .5, k); T = np.stack([np.cos(a) * q, np.sin(a) * q * .7, .3 * (np.cos(a) * q) ** 2], -1); T = np.concatenate([[[0, 0, 0]], T]); V = np.concatenate([T + [0, 0, .012], T - [0, 0, .012]]); n = k + 1; F = [(0, 1 + j, 1 + (j + 1) % k) for j in range(k)] + [(n, n + 1 + (j + 1) % k, n + 1 + j) for j in range(k)] + [(1 + j, n + 1 + j, n + 1 + (j + 1) % k, 1 + (j + 1) % k) for j in range(k)]; add(kind, V, F, [m, WOOD], [0] * k + [1] * (2 * k), smooth=False)
for i in range(4): r = np.random.default_rng(600 + i); t = np.linspace(-.5, .5, 9); add('straw', *tubeline(np.stack([t, .12 * r.normal() * t * t, .12 * r.normal() * t * t + (.12 * np.maximum(0, t - .1) if i % 2 else 0)], -1), np.full(9, .011), 5, .55), [STRAW])
for i in range(3): t = np.linspace(-.5, .5, 7); add('spark', *tubeline(np.stack([t, 0 * t, 0 * t], -1), np.array([.05, .3, .45, .5, .5, .4, .15]), 6), [SP[i]])
# ---------- second wave: sheets of water that tear, ropes of mud, hoof prints, dust of wood ----------
def solid(V, F, th):
    """gives a sheet a thickness (new vertices along the normals)"""
    m = bpy.data.meshes.new('q'); m.from_pydata(V.tolist(), [], F); m.update(); o = bpy.data.objects.new('q', m); bpy.context.scene.collection.objects.link(o); x = o.modifiers.new('s', 'SOLIDIFY'); x.thickness = th; x.offset = 0; x.use_rim = True; e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); W = np.array([v.co for v in e.vertices]); G = [list(p.vertices) for p in e.polygons]; bpy.data.objects.remove(o); return W, G
def crownsheet(seed, stage, arc=2 * np.pi):
    """a thin wall of water thrown up in a ring (or a part of it: arc): radius 1, about 1 high, with fingers that end in beads. stage 0..2: whole, torn, in shreds"""
    r = np.random.default_rng(seed); full = arc > 6.2; na, nr = (150 if full else 80), 16; a = np.linspace(-arc / 2, arc / 2, na, endpoint=not full); h = np.linspace(0, 1, nr); ph = r.uniform(0, 6.28, 9); k0 = max(1, round(arc / 6.28 * 3)); w = lambda k, i: np.sin(a * k * (1 if full else 6.28 / arc) + ph[i])
    top = .62 + .13 * w(2, 0) + .10 * w(3, 1) + .08 * w(5, 2); teeth = [np.maximum(0, w(k, i)) ** p for k, i, p in ((7, 3, 2.5), (12, 4, 3), (19, 5, 4))]; fing = .20 * teeth[0] + .17 * teeth[1] + .12 * teeth[2]; amp = top + fing * (.8 + .3 * stage)
    if not full: amp = amp * np.clip(np.sin(np.linspace(0, np.pi, na)), 0, 1) ** .45 + .02
    R = .52 + .30 * h ** .8 + .30 * h ** 3; rr = R[:, None] * (1 + .06 * w(4, 6) + .05 * w(9, 7)) + .05 * np.sin(h[:, None] * 5 + a * 6 + ph[8]); H = h[:, None] * amp; V = np.stack([rr * np.cos(a), rr * np.sin(a), H], -1).reshape(-1, 3); F = []; u = np.array([N.noise(Vector((np.cos(x) * 3.2 + seed, np.sin(x) * 3.2, y * 2.4))) + .55 * N.noise(Vector((np.cos(x) * 9 + seed, np.sin(x) * 9, y * 6))) for y in h for x in a]).reshape(nr, na); web = np.where(h[:, None] * amp > top * .97, .35 - 1.2 * (fing / fing.max()), -.2)
    lim = (.24, -.02, -.12)[stage]
    for i in range(nr - 1):
        for j in range(na if full else na - 1):
            if u[i, j] + web[i, j] * .55 + .25 * stage * (h[i] - .45) < lim: k = (j + 1) % na; F.append([i * na + j, i * na + k, (i + 1) * na + k, (i + 1) * na + j])
    W, G = solid(V, F, .030); parts = [(W, G, 0)]; D, FD = ico(2)
    peaks = [j for j in range(na) if fing[j] > .06 and fing[j] >= fing[j - 1] and fing[j] >= fing[(j + 1) % na]]
    for j in peaks:
        p = V[(nr - 1) * na + j]; q = unit(p * [1, 1, 1.2]); parts.append((D * r.uniform(.025, .06) * [1, 1, 1.2] + p, FD, 0))
        for i in range(2 + stage * 3): parts.append((D * r.uniform(.012, .034) + p + q * r.uniform(.08, .5) + r.normal(size=3) * .03, FD, 0))
    v, f, m = merge(parts); return v, f
for st in range(3):
    for i in range(3): add(f'crown{st}', *crownsheet(700 + i, st), [FOIL])
for st in range(3):
    for i in range(3): add(f'fan{st}', *crownsheet(720 + i, st, 2.3), [FOIL])
def rope(seed):
    """stretched string of wet mud: lumps joined by necks"""
    r = np.random.default_rng(seed); n = 60; t = np.linspace(0, 1, n); P = np.stack([t - .5, .13 * np.sin(t * r.uniform(2, 7) + r.uniform(0, 6)), .13 * np.sin(t * r.uniform(2, 7) + r.uniform(0, 6))], -1); R = np.full(n, .012)
    for c in np.concatenate([[.04, .95], r.uniform(.08, .9, r.integers(3, 8))]): R += r.uniform(.025, .10) * np.exp(-((t - c) / r.uniform(.015, .055)) ** 2)
    R *= np.minimum(1, np.minimum(t, 1 - t) * 30 + .15); V, F = tubeline(P, R, 10); V = V + fbm(V, 9, 3, seed)[:, None] * .02 * [0, 1, 1]; return V, F
for i in range(6): add('rope', *rope(740 + i), [MUD])
def pit(seed):
    """the print of a hoof: raised, lumpy rim, open to the back (-X), wet floor. radius of the print 1"""
    r = np.random.default_rng(seed); na, nr = 64, 18; a = np.linspace(0, 2 * np.pi, na, endpoint=False); q = np.linspace(0, 1.9, nr); V = [[0, 0, .02]]; F = []; ph = r.uniform(0, 6.28, 6); lump = 1 + .30 * np.sin(a * 3 + ph[0]) + .22 * np.sin(a * 7 + ph[1]) + .16 * np.sin(a * 13 + ph[2]); lump = np.maximum(.15, lump) * (1 - .55 * np.exp(-((np.abs(a - np.pi)) / .5) ** 2)); rad = 1 + .07 * np.sin(a * 2 + ph[3]) + .05 * np.sin(a * 5 + ph[4])
    for i in range(1, nr):
        for j in range(na): x, y = np.cos(a[j]) * q[i] * rad[j], np.sin(a[j]) * q[i] * rad[j]; z = .02 + .34 * lump[j] * np.exp(-((q[i] - 1.14) / (.15 if q[i] < 1.14 else .30)) ** 2) - .16 * max(0, q[i] - 1.25) ** 1; z += .05 * N.noise(Vector((x * 5 + seed, y * 5, 0))) * (q[i] > .8); V.append([x, y, z])
    V = np.array(V); F = [(0, 1 + j, 1 + (j + 1) % na) for j in range(na)] + [(1 + (i - 1) * na + j, 1 + i * na + j, 1 + i * na + (j + 1) % na, 1 + (i - 1) * na + (j + 1) % na) for i in range(1, nr - 1) for j in range(na)]; M = [1 if np.linalg.norm(V[list(f)].mean(0)[:2]) < .93 else 0 for f in F]; return V, F, M
for i in range(4): v, f, m = pit(760 + i); add('pit', v, f, [MUD, PIT], m)
for i in range(3): D, F = ico(1); add('mist', fit(D * (1 + .2 * np.random.default_rng(780 + i).normal(size=(len(D), 1)))), F, [WATER])
for i in range(3): r = np.random.default_rng(790 + i); add('dust', fit(np.stack([r.uniform(-.5, .5, 5), r.uniform(-.25, .25, 5), r.uniform(-.06, .06, 5)], -1) * [1, 1, 1] + np.array([[.5, 0, 0], [-.5, 0, 0], [0, .3, 0], [0, -.3, 0], [0, 0, .08]])), [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (0, 3, 1, 2)], [DUST], smooth=False)
def needle(seed, forks=1):
    """a splinter as ash really gives it: dead straight, three- or four-sided, drawn out to a point at both ends, sometimes with one or two shorter prongs. X long 1, about 1 across (scaled down later)"""
    r = np.random.default_rng(seed); parts = []; side = []
    for i in range(forks):
        a, b = (-.5, .5) if i == 0 else sorted(r.uniform(-.5, .5, 2)); b = max(b, a + .3); t = np.array([0, r.uniform(.12, .3), r.uniform(.4, .62), 1.]); w = np.array([.05, .9, 1., .02]) * (.5 if i == 0 else .26); c = np.zeros(2) if i == 0 else r.uniform(-.4, .4, 2); k = 4; q = np.arange(k) * 2 * np.pi / k + r.uniform(0, .6) + r.uniform(-.25, .25, k); V = np.stack([np.repeat(a + (b - a) * t, k), (c[0] + w[:, None] * np.cos(q)).ravel(), (c[1] + w[:, None] * np.sin(q)).ravel()], -1); F = [(j * k + z, j * k + (z + 1) % k, (j + 1) * k + (z + 1) % k, (j + 1) * k + z) for j in range(3) for z in range(k)] + [tuple(range(k))[::-1], tuple(range(3 * k, 4 * k))]; parts.append((V, F, 0)); side += [1 if z in (0, 1) and i == 0 else 0 for j in range(3) for z in range(k)] + [0, 0]
    v, f, _ = merge(parts); return v, f, side
for i in range(8): v, f, m = needle(830 + i, 1 + i % 3); add('needle', v, f, [ASH], smooth=False)
for nm, p in (('needle_w', PW), ('needle_d', PD)):
    for i in range(4): v, f, m = needle(840 + i, 1 + i % 2); add(nm, v, f, [ASH, p], m, smooth=False)
for i in range(4): v, f, m = needle(850 + i, 1); add('sliver', v, f, [ASH], smooth=False)
OUT = os.environ.get('FX_LIB', ROOT + '/assets/fx')
with open(OUT + '/lib.json', 'w') as f: json.dump(NAMES, f)
f = OUT + '/lib.blend'; bpy.ops.wm.save_as_mainfile(filepath=f[:-6] + '.new.blend', compress=True); os.replace(f[:-6] + '.new.blend', f); print('SAVED', count[0], sum(len(o.data.vertices) for o in col.objects), NAMES)
# ---------- the lances that break ----------
# The lances for the moment they break -> assets/fx/lances.blend (collection 'fxlance') + lances.json: per lance (w, d) the stub with a torn end, the head, three long torn staves and the core in short lengths: painted outside, raw wood inside.
# All meshes are cut from the same shaft, so paint and pattern are those of assets/props/lance_*.blend.
OUT = os.environ.get('FX_LIB', ROOT + '/assets/fx'); TAU = 2 * np.pi
bpy.ops.wm.read_factory_settings(use_empty=True); col = bpy.data.collections.new('fxlance'); bpy.context.scene.collection.children.link(col); INFO = {}
SHAFT = dict(w=([.33, 1.2, 2.0, 2.60], [.0290, .0265, .0235, .0205], 2.585, 'w.paint'), d=([.29, .8, 2.66], [.0325, .0315, .0225], 2.64, 'dark.wood'))      # radius along the shaft, start of the iron head, paint: as in white_props.py and dark.py
def ash():
    """raw ash wood, freshly torn: pale, long fibres along X"""
    m = bpy.data.materials.new('fx.ash'); m.use_nodes = True; nt = m.node_tree; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); new, link = nt.nodes.new, nt.links.new
    a = new('ShaderNodeAttribute'); a.attribute_name = 'rest'; mp = new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (4., 210., 210.); link(a.outputs['Vector'], mp.inputs[0]); n = new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = 1.; n.inputs['Detail'].default_value = 5; link(mp.outputs[0], n.inputs['Vector'])
    r = new('ShaderNodeValToRGB'); e = r.color_ramp.elements
    for i, (p, c) in enumerate([(.30, (.27, .145, .064)), (.46, (.53, .330, .160)), (.68, (.72, .505, .285))]): q = e[i] if i < 2 else e.new(p); q.position = p; q.color = (*c, 1)
    link(n.outputs['Fac'], r.inputs[0]); link(r.outputs[0], b.inputs['Base Color']); b.inputs['Roughness'].default_value = .72; u = new('ShaderNodeBump'); u.inputs['Strength'].default_value = .7; u.inputs['Distance'].default_value = .0012; link(n.outputs['Fac'], u.inputs['Height']); link(u.outputs[0], b.inputs['Normal']); m.diffuse_color = (.86, .72, .52, 1); return m
ASH = ash()
def prop(n):
    if n in PROPS: o = PROPS[n].copy(); o.data = PROPS[n].data.copy(); return o
    with bpy.data.libraries.load(ROOT + f'/assets/props/{n}.blend') as (a, b): b.collections = [n]
    o = next(o for o in b.collections[0].all_objects if o.type == 'MESH'); m = o.data
    for i, x in enumerate(list(m.materials)):                                # one copy of every material and picture
        if x.name[-4:-3] == '.' and x.name[:-4] in bpy.data.materials: m.materials[i] = bpy.data.materials[x.name[:-4]]
    PROPS[n] = o; return prop(n)
PROPS = {}
def grab(o, keep):
    """faces of a prop for which keep(centre, material name) holds, as (V, F, material names, uv per corner)"""
    m = o.data; V = np.array([v.co for v in m.vertices]); uv = m.uv_layers.active; out = []
    for p in m.polygons:
        c = V[list(p.vertices)].mean(0); k = m.materials[p.material_index].name
        if keep(c, k): out.append((list(p.vertices), k, [tuple(uv.data[i].uv) for i in p.loop_indices] if uv else [(0, 0)] * len(p.vertices), p.use_smooth))
    use = sorted({i for f in out for i in f[0]}); at = {j: i for i, j in enumerate(use)}; ex = {}
    for a in ('mudw', 'ao', 'edge', 'tone'):
        if a in m.attributes: ex[a] = np.array([m.attributes[a].data[i].value for i in use])
    return V[use], [[at[i] for i in f[0]] for f in out], [f[1] for f in out], [f[2] for f in out], [f[3] for f in out], ex
class Build:
    def __init__(s, c): s.c = c; s.V, s.F, s.M, s.U, s.S, s.n = [], [], [], [], [], 0; s.ex = {k: [] for k in (('mudw', 'ao') if c == 'w' else ('edge', 'tone'))}; s.std = dict(mudw=.12, ao=.47, edge=.02, tone=.727)
    def add(s, V, F, M, U=None, S=None, ex=None):
        V = np.asarray(V, float); s.V.append(V); s.F += [[int(i) + s.n for i in f] for f in F]; s.M += list(M); s.S += list(S) if S is not None else [m != 'fx.ash' for m in M]; s.n += len(V)
        s.U += U if U is not None else [[(np.arctan2(V[i, 2], V[i, 1]) * .028 + .2, V[i, 0] + 1.76) for i in f] for f in F]
        for k in s.ex: s.ex[k].append(ex[k] if ex and k in ex else np.full(len(V), s.std[k]))
    def done(s, name, centre=0., **info):
        V = np.concatenate(s.V); m = bpy.data.meshes.new(name); m.from_pydata((V - [centre, 0, 0]).tolist(), [], s.F); names = sorted(set(s.M)); [m.materials.append(bpy.data.materials[k]) for k in names]; m.polygons.foreach_set('material_index', [names.index(k) for k in s.M]); m.polygons.foreach_set('use_smooth', s.S)
        m.attributes.new('rest', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', V.astype(np.float32).ravel())
        for k, v in s.ex.items(): m.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', np.concatenate(v).astype(np.float32))
        if s.c == 'd': m.uv_layers.new(name='UVMap').data.foreach_set('uv', np.array([q for f in s.U for q in f], np.float32).ravel())
        m.update(); m.validate(); o = bpy.data.objects.new(name, m); col.objects.link(o); INFO[name] = dict(c=s.c, x=centre, L=float(np.ptp(V[:, 0])), lo=float(V[:, 0].min()), hi=float(V[:, 0].max()), **info); print(name, len(V), INFO[name]); return o
def length(B, x0, x1, seed, t0=None, t1=None, arc=None, r=None):
    """a length of the shaft between x0 and x1. t0, t1: how the ends are torn: (depth of the teeth, slant, angle of the slant), None = cut straight. arc: (from, to) angle when it is split lengthwise"""
    xs, rs, _, paint = SHAFT[B.c]; g = np.random.default_rng(seed); full = arc is None; R = lambda x: np.interp(x, xs, rs)
    if full: a = np.arange(32) * TAU / 32; P = np.stack([np.cos(a), np.sin(a)], 1); outer = np.ones(32, bool); mid = np.zeros(2)
    else:
        k = max(9, int(32 * (arc[1] - arc[0]) / TAU) + 1); a = np.linspace(*arc, k); O = np.stack([np.cos(a), np.sin(a)], 1); s = np.linspace(0, 1, 11)[1:-1, None]; nn = unit(np.array([np.cos(sum(arc) / 2), np.sin(sum(arc) / 2)])); I = O[-1] + (O[0] - O[-1]) * s + nn * g.normal(0, .06, (9, 1)) - nn * g.uniform(.05, .55) * (4 * s * (1 - s)) ** .7 * min(1., 1.6 / (arc[1] - arc[0])); P = np.concatenate([O, I]); outer = np.arange(len(P)) < k - 1; mid = P.mean(0)
    m = len(P); n = max(6, int((x1 - x0) / .035)); rho = np.array([1, .74, .48, .2, 0.])
    def torn(x, t, sg):
        """height of the torn face for the rings of the cross-section (5, m), sg = +1: the far end"""
        q = mid + (P - mid) * rho[:, None, None]
        if t is None: return np.full((5, m), x), q
        d, sl, an = t; J = d * g.random((5, m)) ** .42; lat = None if full else np.abs(q @ np.array([-nn[1], nn[0]])); lat = None if full else lat / lat[0].max();  J[0] = d * g.random(m) ** .5; J *= np.where(g.random((5, m)) < .35, 1., .55 + .45 * g.random((5, m)));
        J[1::2] += d * .12; J[4] = J[4].mean(); J = J if full else d * lat ** .8 * (.72 + .28 * g.random((5, m))); return x + sl * (q @ [np.cos(an), np.sin(an)]) - sg * J, q
    h0, q = torn(x0, t0, -1); h1, _ = torn(x1, t1, 1); s = np.linspace(0, 1, n)[:, None]; X = h0[0] + (h1[0] - h0[0]) * s; ridge = np.where(outer | np.roll(outer, 1), 0, g.normal(0, .05, (n, m))) if not full else 0; r_ = R(X) * (1 + ridge); V = np.stack([X, P[:, 0] * r_, P[:, 1] * r_], -1).reshape(-1, 3); i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing='ij'); k = (j + 1) % m
    F = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + k, i * m + k], -1).reshape(-1, 4); B.add(V, F, [paint if outer[x] else 'fx.ash' for x in j.ravel()], U=[[(((np.arctan2(P[c % m, 1], P[c % m, 0]) % TAU) if not (c % m == 0 and jj == m - 1 and full) else TAU) * .028 + .2, V[c, 0] + 1.76) for c in f] for f, jj in zip(F, j.ravel())])
    for h, t, sg in ((h0, t0, -1), (h1, t1, 1)):
        rr = R(np.clip(h, x0 - .1, x1 + .1)); W = np.stack([h, q[..., 0] * rr, q[..., 1] * rr], -1).reshape(-1, 3); i, j = np.meshgrid(np.arange(4), np.arange(m), indexing='ij'); k = (j + 1) % m; F = np.stack([i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j], -1).reshape(-1, 4); F = F if sg < 0 else F[:, ::-1]; B.add(W, F, ['fx.ash'] * len(F))
        if t is None: continue
        for c in range(int(g.integers(5, 9)) if full else int(g.integers(4, 7))):                              # free long spikes, dead straight, spreading a little
            jj = g.integers(0, m); q_ = q[g.integers(0, 3), jj] * .93; al = g.uniform(.005, .075); L = g.uniform(.12, .34) * (.6 + 2 * t[0]) * min(1., (x1 - x0) / .55); xb = (x1 if sg > 0 else x0) + t[1] * (q_ @ [np.cos(t[2]), np.sin(t[2])]) - sg * (t[0] * .75 + .05); d = unit(np.array([sg, al * q_[0] + g.normal() * .012, al * q_[1] + g.normal() * .012])); u = unit(np.array([0, -q_[1], q_[0]]) + 1e-6); w = np.cross(d, u); wd = g.uniform(.0035, .0075); th = wd * g.uniform(.45, .7); s = np.array([0, .35, .7, 1.])[:, None]; f = np.array([1, 1., .62, .02])[:, None]; o_ = np.array([xb, *(q_ * R(xb) * .93)]); c_ = o_ + d * L * s; W = np.stack([c_ + u * wd * f, c_ + w * th * f, c_ - u * wd * f, c_ - w * th * f], 1).reshape(-1, 3); F = [(e * 4 + z, e * 4 + (z + 1) % 4, e * 4 + 4 + (z + 1) % 4, e * 4 + 4 + z) for e in range(3) for z in range(4)] + [(3, 2, 1, 0)]; B.add(W, F, ['fx.ash'] * len(F))
def stub(c, x1, t, seed):
    B = Build(c); o = prop('stub_' + c); paint = SHAFT[c][3]; B.add(*grab(o, lambda p, k: k not in (paint, 'w.wood', 'dark.splint') or p[0] < .30)); length(B, SHAFT[c][0][0], x1, seed, None, t); B.done(c + '_stub')
def piece(name, c, x0, x1, seed, t0, t1, arc=None):
    B = Build(c)
    if t1 is None: o = prop('lance_' + c); head = SHAFT[c][2]; B.add(*grab(o, lambda p, k: p[0] > head - .002 and k != SHAFT[c][3])); x1 = head + .02
    length(B, x0, x1, seed, t0, t1, arc); xm = (x0 + (2.9 if t1 is None else x1)) / 2; B.done(name, xm, tip=t1 is None, arc=arc or 0)
# The stub, the head with its iron (e), two whole lengths of the shaft with torn ends (m, n), and the core: the painted shaft in five lengths, shown until the break has run past them; then m and n take their place
def core(c, x0, x1, n, seed):
    e = np.linspace(x0, x1, n + 1)
    for i in range(n): piece(f'{c}_k{i + 1}', c, e[i] - .01, e[i + 1] + .01, seed + i, (.03, .02, i), (.03, .02, i + 1.))
stub('w', .74, (.15, .055, .6), 1); piece('w_e', 'w', 2.40, 2.9, 5, (.16, .07, -1.2), None); core('w', .72, 2.42, 5, 61)
piece('w_m', 'w', 1.40, 2.42, 2, (.17, .06, .6), (.16, .07, 2.0)); piece('w_n', 'w', .74, 1.40, 3, (.15, .055, 2.2), (.17, .06, 3.7))
stub('d', .78, (.16, .05, 1.9), 11); piece('d_e', 'd', 2.36, 2.9, 14, (.18, .06, -.4), None); core('d', .76, 2.38, 5, 71)
piece('d_m', 'd', 1.40, 2.38, 12, (.18, .06, .9), (.18, .06, 2.7)); piece('d_n', 'd', .78, 1.40, 13, (.16, .05, 3.0), (.18, .06, 4.0))
for c in list(bpy.data.collections):
    if c is not col: bpy.data.collections.remove(c)
for o in list(bpy.data.objects):
    if o.name not in col.objects: bpy.data.objects.remove(o)
bpy.data.orphans_purge(do_recursive=True); os.makedirs(OUT, exist_ok=True)
with open(OUT + '/lances.json', 'w') as f: json.dump(INFO, f)
f = OUT + '/lances.blend'; bpy.ops.wm.save_as_mainfile(filepath=f[:-6] + '.new.blend', compress=True); os.replace(f[:-6] + '.new.blend', f); print('SAVED', f, os.path.getsize(f) // 1024, 'kB', [m.name for m in bpy.data.materials], len(bpy.data.images))
