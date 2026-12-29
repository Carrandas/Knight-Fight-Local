"""The Dark knight: armour, mail, helmet (assets/actors/dark.blend) and his things (assets/props/shield_d, lance_d, stub_d, sword_d, helmet_d).
blender -b --factory-startup --python src/build/dark.py -- [actor] [props]      Textures first, once: python src/build/dark_tex.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dark_shapes import *
def under(K, mat='cloth', keep=lambda c: True):
    """Padded trousers and the lining of the body: the human mesh without head, hands and arms"""
    with bpy.data.libraries.load(ROOT + '/assets/base/human_base.blend') as (f, t): t.objects = ['GEO-body_male_realistic']
    m = t.objects[0].data; V = np.array([v.co for v in m.vertices]); V = np.stack([-V[:, 1], V[:, 0], V[:, 2]], 1) * (2 / 1.684) * [1, 1.2, 1]; N = np.array([v.normal for v in m.vertices]); N = np.stack([-N[:, 1], N[:, 0], N[:, 2]], 1); d = unit(D['farm.L'] - D['uarm.L']); S = V * [1, 0, 1] + np.abs(V) * [0, 1, 0]; ok = ~(((S - D['uarm.L']) @ d > .02) & (S[:, 1] > .262)) & ~((S[:, 1] > .205) & (V[:, 2] > 1.39)) & (V[:, 2] < 1.70) & (V[:, 2] > .115); up = sm(V[:, 2], 1.0, 1.2); V = V + N * (.001 - .016 * up)[:, None]
    def soft(Q): n, W = leg_soft(Q); s = sm(Q[:, 2], 1.10, 1.26); c = sm(Q[:, 2], 1.27, 1.45); up = sm(Q[:, 2], 1.06, 1.12)[:, None]; T = np.zeros((len(Q), 9)); T[:, :7] = W * (1 - up); T[:, 0] += up[:, 0] * (1 - s); T[:, 7] = up[:, 0] * s * (1 - c); T[:, 8] = up[:, 0] * s * c; return n + ['spine', 'chest'], T
    F = np.array([list(p.vertices) + [-1] * (4 - len(p.vertices)) for p in m.polygons if len(p.vertices) <= 4]); F = F[np.array([all(ok[i] for i in f if i >= 0) for f in F])]; use = np.unique(F[F >= 0]); re = np.full(len(V) + 1, -1); re[use] = np.arange(len(use)); F = re[F]; V = V[use]; q = np.where(F < 0, F[:, :1], F); UV = np.stack([V[q][..., 0] + V[q][..., 1], V[q][..., 2]], -1); K.raw(V, F, UV, mat, .02, soft(V))
def actor():
    bpy.ops.wm.read_factory_settings(use_empty=True); col = bl.coll('dark'); rig = bl.armature(skel.DARK, col); A, M, U, H, V, C = [Kit(i + 1) for i in range(6)]; G = Kit(7); finger_bones(rig); gauntlet(G)
    cuirass(A); pauldron(A); vambrace(A); couter(A); belt(A); tassets(A); cuisse(A); poleyn(A); greave(A); sabaton(A); ankle(A)
    mail_collar(M); sleeve(M); voider(M); skirt(M); under(U); mid = helmet(H, V); crest_brush(C, *mid)
    thumbs_('dark', col, rig, 'steel', make=gauntlet_thumb); A.build('dark.armour', col, rig); G.build('dark.gauntlets', col, rig); M.build('dark.mail', col, rig); U.build('dark.under', col, rig); H.build('dark.helmet', col, rig, 'helmet'); V.build('dark.visor', col, rig, 'helmet'); C.build('dark.crest', col, rig, 'helmet'); bl.save(*(('../work/hand', 'dark_new') if '--test' in sys.argv else ('actors', 'dark')))
def prop(name, parts, origin=(0, 0, 0)):
    """parts: [(kit, object name)]; the first is the root, the rest its children"""
    bpy.ops.wm.read_factory_settings(use_empty=True); dark_kit._made.clear(); col = bl.coll(name); root = None
    for f, n in parts:
        K = Kit(11); f(K); o = K.build(n, col, origin=origin)
        if root is None: root = o
        else: o.parent = root
    bl.save('../work/armour' if '--test' in sys.argv else 'props', name)
def helmet_prop():
    H, V, C = Kit(4), Kit(5), Kit(6); mid = helmet(H, V); crest_brush(C, *mid); bpy.ops.wm.read_factory_settings(use_empty=True); dark_kit._made.clear(); col = bl.coll('helmet_d'); o = [k.build(n, col, origin=D['head']) for k, n in ((H, 'helmet_d'), (V, 'helmet_d.visor'), (C, 'helmet_d.crest'))]; o[1].parent = o[2].parent = o[0]; bl.save('props', 'helmet_d')
SHW, SHT, SHB = .235, .37, -.55
def shield_edge(z): u = np.clip((SHT - z) / (SHT - SHB), 0, 1); return SHW * np.where(u < .30, 1, np.sqrt(np.clip(1 - ((u - .30) / .70) ** 2.1, 0, 1)) ** 1.05)
def shield(K):
    """Curved kite shield, face toward +X, grip at the origin; board, steel rim with rivets, straps behind"""
    v = np.concatenate([lin(0, .9, 46), lin(.915, .998, 14)]); z = SHT + (SHB - SHT) * v; w = np.maximum(shield_edge(z), .002); s = lin(-1, 1, 37); Y = -s[None] * w[:, None]; bulge = lambda y, z: .122 - .72 * y ** 2 - .05 * (z - 0) ** 2; X = bulge(Y, z[:, None]); Z = z[:, None] + .012 * (1 - np.abs(s)[None]) * (v[:, None] < .02) * 0 + .022 * (1 - (Y / SHW) ** 2) * (1 - v[:, None]) ** 6; P = np.stack([X, Y, Z], -1); N = unit(np.stack([np.ones_like(X), 1.44 * Y, .1 * Z], -1)); n, m = X.shape; idx = np.arange(n * m).reshape(n, m); Q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4); uv = np.stack([(SHW + Y) / (2 * SHW), 1 - (SHT - Z) / (SHT - SHB)], -1); U = uv.reshape(-1, 2)[Q]; wb = .0016 * wob(P, .10)[..., None]; P = P + N * wb
    K.raw(P.reshape(-1, 3), Q, U, 'snake', .02, 'x'); K.raw((P - N * .013).reshape(-1, 3), Q[:, ::-1], np.stack([P[..., 1], P[..., 2]], -1).reshape(-1, 2)[Q][:, ::-1], 'blackwood', .02, 'x')
    def strip(E, Nn, inn, wd=.026, seed=0):                    # rim: a folded steel strip along an edge
        a = E + Nn * .0032; b = E + inn * wd + Nn * .0032; c = E - inn * .0035 - Nn * .005; d = E - Nn * .017; e = E + inn * .018 - Nn * .0165; G = np.stack([b, E + inn * .5 * wd + Nn * .0042, a, c, d, e]); K.grid(G, 'x', 'steel', E.mean(0) - np.array([.1, 0, 0]) if 0 else (-.4, 0, -.05), th=0, wobble=.0005, wear=.9)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1))]); k = max(3, int(L[-1] / .068))
        for q in (np.arange(k) + .5) / k: j = int(np.argmin(abs(L - q * L[-1]))); K.add(dome(E[j] + inn[j] * wd * .52 + Nn[j] * .0040, Nn[j], .0058), 'x', 'bright', .004)
    for side in (0, -1): E = P[:, side]; t = unit(np.gradient(E, axis=0)); inn = np.cross(N[:, side], t); inn *= np.sign(np.sum(inn * (np.array([.05, 0, -.05]) - E), -1, keepdims=True)); strip(E, N[:, side], unit(inn))
    E = P[0]; t = unit(np.gradient(E, axis=0)); inn = np.cross(N[0], t); inn *= np.sign(-inn[:, 2:]); strip(E, N[0], unit(inn))
    m = slice(-15, None); tip = P[m] + N[m] * .0062; K.grid(tip[:, ::4], 'x', 'steel', (-.4, 0, 0), th=.004, wobble=.0003, rivets=[(.45, .5)], rr=.0058)      # shoe over the point
    for zc in (.0, .20):                                       # hand grip and arm strap
        y = lin(-.085, .085, 15); K.add(tube_path(np.stack([.092 - .72 * y ** 2 - .092 * np.cos(y / .085 * np.pi / 2) ** .7 * (1 if zc == 0 else .5), y, np.full(15, zc)], -1), .0135 if zc == 0 else .019, False, 10, up=(0, 0, 1.), flat=.9 if zc == 0 else .25), 'x', 'leather', .02)
CONE = [(.115, .030), (.118, .100), (.121, .1085), (.127, .1085), (.150, .092), (.190, .066), (.230, .048), (.262, .0385), (.264, .041), (.300, .0395), (.303, .034)]
def lance_grip(K):
    K.add(lathe([(-.400, .0001), (-.400, .012), (-.392, .024), (-.386, .0265), (-.345, .0265), (-.340, .023)], n=28), 'x', 'brass', .010); K.add(lathe([(-.408, .0001), (-.407, .006), (-.399, .0065)], n=12), 'x', 'steel', .003)
    x = lin(-.345, .125, 95); r = .0195 + .0016 * np.abs(((x * 26) % 1) - .5) * 2 + .0008 * np.sin(x * 400) + .003 * sm(np.abs(x - .02), .10, .16); K.add(lathe(np.stack([x, r], 1), n=24), 'x', 'glove', .02)
    K.add(lathe(CONE[3:], n=48), 'x', 'steel', .006); K.add(lathe([(p, max(.02, q - .0025)) for p, q in CONE[1:]][::-1], n=48), 'x', 'inside', .02); q = lin(0, 2 * np.pi, 49)[:-1]; K.add(tube_path(np.stack([np.full(48, .121), .1065 * np.cos(q), .1065 * np.sin(q)], -1), .0062, True, 10), 'x', 'red', .006)
    for a in np.arange(12) * np.pi / 6: n = np.array([.72, np.cos(a) * .69, np.sin(a) * .69]); K.add(dome(np.array([.158, .0868 * np.cos(a), .0868 * np.sin(a)]), n, .0042), 'x', 'bright', .004)
    for a in np.arange(6) * np.pi / 3: K.add(dome(np.array([.282, .0405 * np.cos(a), .0405 * np.sin(a)]), np.array([0, np.cos(a), np.sin(a)]), .005), 'x', 'bright', .004)
def shaft(K, x1, x0=.29):
    n = max(12, int((x1 - x0) / .035)); x = lin(x0, x1, n); r = np.interp(x, [.29, .8, 2.66], [.0325, .0315, .0225]); q = np.arange(28) * 2 * np.pi / 28; P = np.stack([np.broadcast_to(x[:, None], (n, 28)), r[:, None] * np.cos(q), r[:, None] * np.sin(q)], -1); K.grid(P, 'x', 'blackwood', (x0 * .5 + x1 * .5, 0, 0), th=0, wrap=True, wobble=.0007, edge=.02)
def lance(K):
    lance_grip(K); shaft(K, 2.68); K.add(lathe([(2.640, .0235), (2.642, .0265), (2.70, .0270), (2.735, .0285), (2.765, .036), (2.80, .0455), (2.835, .0500), (2.862, .0485), (2.885, .040), (2.897, .024), (2.900, .0001)], n=40), 'x', 'bright', .02)
def stub(K):
    lance_grip(K); shaft(K, .66); r = np.random.default_rng(8)
    for i in range(34):                                        # long splinters of light wood, some still black outside
        a = r.random() * 2 * np.pi; rr = .029 * np.sqrt(r.random()); L = .05 + .19 * r.random() ** 1.6; x0 = .60 + .03 * r.random(); c = np.array([0, np.cos(a), np.sin(a)]); u = lin(0, 1, 6)[:, None]; bend = c * (.012 + .055 * r.random()) * (rr / .029) + np.cross([1., 0, 0], c) * r.normal() * .012; p = np.array([x0, 0, 0]) + c * rr * .9 + np.array([1., 0, 0]) * (L + .06) * u + bend * u ** 1.6; w = .0065 * (.5 + r.random()); V, F, U = tube_path(p, w * np.array([1, 1, .85, .6, .32, .03]), False, 4, up=c, flat=1.9); K.add((V, F, U), 'x', 'splint', .02)
    K.add(lathe([(.655, .030), (.668, .024), (.672, .010), (.664, .0001)], n=28), 'x', 'splint', .02)
def sword(K):
    """Dark, notched blade with a hollow down its middle; red pommel and red knobs on the guard (guard along Y)"""
    r = np.random.default_rng(31); x = np.unique(np.concatenate([lin(.10, 1.05, 240)])); w = np.interp(x, [.10, .85, .95, 1.0, 1.03, 1.05], [.0265, .0200, .0165, .0115, .0060, .0004]); n = len(x); notch = np.zeros((2, n))
    for i in range(20): c = .22 + .72 * r.random(); notch[r.integers(2)] += (.0012 + .0030 * r.random() ** 3) * np.exp(-((x - c) / (.0025 + .003 * r.random())) ** 2)
    f = np.interp(x, [.10, .60, .70], [1, 1, 0]); s = np.array([-1, -.93, -.45, -.28, -.16, 0, .16, .28, .45, .93, 1.]); T = np.array([.0003, .0010, .0030, .0036, .0024, .0020, .0024, .0036, .0030, .0010, .0003]); T2 = np.array([.0003, .0010, .0030, .0034, .0037, .0040, .0037, .0034, .0030, .0010, .0003]); t = T[None] * f[:, None] + T2[None] * (1 - f[:, None]); t = t * np.interp(x, [.1, .9, 1.05], [1.15, .8, .25])[:, None]; wy = np.where(s > 0, w[:, None] - notch[0][:, None] * (np.abs(s) > .9), w[:, None] - notch[1][:, None] * (np.abs(s) > .9)); y = s * np.maximum(wy, .0002); e = np.broadcast_to(np.maximum(0, (1 - np.abs(s)) * .024), y.shape); ridge = np.where(np.abs(np.abs(s) - .28) < .01, .005, .02) * np.where(f[:, None] > .5, 1, 4); e = np.minimum(e, ridge)
    for g in (1, -1): K.grid(np.stack([np.broadcast_to(x[:, None], y.shape), y, g * t], -1), 'x', 'blade', (.5, 0, -g), th=0, wobble=.0002, edge=0) if 0 else K.raw(np.stack([np.broadcast_to(x[:, None], y.shape), y, g * t], -1).reshape(-1, 3), (lambda i: np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)[:, ::g])(np.arange(n * 11).reshape(n, 11)), (lambda uv, i: uv[np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)[:, ::g]])(np.stack([y, np.broadcast_to(x[:, None], y.shape)], -1).reshape(-1, 2) + [0, g], np.arange(n * 11).reshape(n, 11)), 'blade', e.ravel(), 'x', .5)
    yy = lin(-.118, .118, 41); k = np.abs(yy) / .118; P = np.stack([.0885 + .016 * k ** 2 + .0, yy, 0 * yy], -1); wx = .0105 - .0035 * k + .0085 * np.exp(-(yy / .013) ** 2); q = np.arange(12) * np.pi / 6; G = P[:, None] + np.array([1., 0, 0]) * (np.cos(q) * wx[:, None])[..., None] + np.array([0, 0, 1.]) * (pw(np.sin(q), .7) * (.0072 + .003 * np.exp(-(yy / .013) ** 2))[:, None])[..., None]; K.grid(G, 'x', 'steel', (.09, 0, 0), th=0, wrap=True, wobble=.0003, wear=.8, ridge=[0, .5])
    for g in (1, -1): c = np.array([.105, g * .121, 0]); K.add(lathe([(-.0135, .0001), (-.013, .007), (-.0095, .0125), (0, .0148), (.0095, .0125), (.013, .007), (.0135, .0001)], 'z', 20, c), 'x', 'steel', .004); [K.add(lathe([(.0085 * h, .0105), (.0140 * h, .0085), (.0150 * h, .0001)], 'z', 20, c), 'x', 'red', .02) for h in (1, -1)]
    X = lin(-.098, .080, 70); rg = .0148 - .0018 * np.abs((X + .01) / .09) ** 2 + .0007 * np.abs(((X * 95) % 1) - .5) * 2 + .0022 * sum(np.exp(-((X - c) / .003) ** 2) for c in (-.030, -.012)); K.add([(V * [1, 1.12, .86], F, U) for V, F, U in [lathe(np.stack([X, rg], 1), n=20)]][0], 'x', 'glove', .02); K.add(lathe([(.074, .0165), (.082, .0195), (.088, .017)], n=20), 'x', 'red', .004); K.add(lathe([(-.104, .010), (-.102, .016), (-.096, .016), (-.092, .012)], n=20), 'x', 'red', .004)
    c = np.array([-.122, 0, 0]); K.add(lathe([(-.0165, .0001), (-.016, .010), (-.0125, .019), (-.006, .0255), (0, .0275), (.006, .0255), (.0125, .019), (.016, .010), (.0165, .0001)], 'z', 32, c), 'x', 'red', .008); [K.add(lathe([(.0135 * h, .0135), (.0165 * h, .0125), (.0175 * h, .0001)], 'z', 24, c), 'x', 'red', .004) for h in (1, -1)]; K.add(lathe([(-.160, .0001), (-.159, .0045), (-.150, .006), (-.146, .005)], n=12), 'x', 'steel', .003)
import dark_kit
if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if not a or 'actor' in a: actor()
    if not a or 'props' in a: prop('shield_d', [(shield, 'shield_d')]); prop('lance_d', [(lance, 'lance_d')]); prop('stub_d', [(stub, 'stub_d')]); prop('sword_d', [(sword, 'sword_d')]); helmet_prop()
