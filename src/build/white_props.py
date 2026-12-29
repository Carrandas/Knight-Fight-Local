"""White's things and the guard's sword: shield_w, lance_w, stub_w, sword_g -> assets/props/*.blend. Blender: --python src/build/white_props.py [-- names]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from white_kit import *
import white_kit as kit, white_mat as wm, bl
def lathe(obj, prof, mat, n=36, wob=None, x0=0.):
    """prof: (x, r) turned round the X axis"""
    q = np.arange(n) * 2 * np.pi / n; P = np.array(prof, float); V = np.stack([np.stack([np.full(n, x), r * np.cos(q), r * np.sin(q)], -1) for x, r in P], 1)
    if wob is not None: X, Q = V[..., 0], q[:, None]; k = 1 + wob(X, Q); V[..., 1] *= k; V[..., 2] *= k
    O.add(obj, V, grid_faces(n, len(P), True, True), mat, 'x')
def dense(pts, step=.02):
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]): m = max(1, int(abs(b[0] - a[0]) / step)); out += [tuple(lerp(np.array(a), np.array(b), (i + 1) / m)) for i in range(m)]
    return out
def grip_wrap(X, Q): k = (X * 27 + Q / (2 * np.pi)) % 1.; return .10 * k ** 2 - .10 * np.exp(-(k / .05) ** 2) + .018 * np.sin(X * 90 + Q * 3)
def lance(obj, broken):
    lathe(obj, [(-.400, .0001), (-.400, .006), (-.396, .008), (-.390, .010), (-.388, .024), (-.384, .0275), (-.352, .0275), (-.348, .0245)], 'gold'); lathe(obj, dense([(-.350, .0225), (-.05, .0225), (.06, .0215), (.128, .0235)], .0028), 'wrap', wob=grip_wrap)
    cone = [(.126, .100), (.123, .108), (.120, .113)]; lathe(obj, [(.302, .030), (.262, .034), (.21, .054), (.165, .080), (.128, .108)], 'steel', 56); lathe(obj, [(.128, .1055), (.165, .078), (.21, .052), (.255, .030)], 'inside', 56); q = np.linspace(0, 2 * np.pi, 72, endpoint=False); P = np.stack([0 * q + .127, .1085 * np.cos(q), .1085 * np.sin(q)], -1); V, F = sweep(P, np.tile([-1., 0, 0], (72, 1)), .0048, .0048, 8, True); O.add(obj, V, F, 'gold', 'x')
    lathe(obj, [(.292, .031), (.293, .0345), (.297, .0355), (.330, .0350), (.333, .0340), (.334, .029)], 'steel', 40)
    for a in np.arange(6) * np.pi / 3: dome(obj, np.array([.313, .0350 * np.cos(a), .0350 * np.sin(a)]), np.array([0, np.cos(a), np.sin(a)]), .0045, .003, 'rivet', 'x')
    for a in np.arange(10) * np.pi / 5: dome(obj, np.array([.152, .0905 * np.cos(a), .0905 * np.sin(a)]), unit([.5, np.cos(a), np.sin(a)]), .0038, .0024, 'rivet', 'x')
    if not broken:
        lathe(obj, dense([(.33, .0290), (1.2, .0265), (2.0, .0235), (2.60, .0205)], .03), 'paint', 32); lathe(obj, [(2.585, .0205), (2.586, .0232), (2.655, .0222), (2.660, .0205), (2.662, .0222), (2.70, .0215), (2.74, .0225), (2.78, .0300), (2.815, .0385), (2.845, .0425), (2.849, .0432), (2.853, .0425), (2.872, .0390), (2.888, .0290), (2.897, .0150), (2.900, .0001)], 'steel', 36); return
    n = 40; q = np.arange(n) * 2 * np.pi / n; r = np.random.default_rng(6); end = .600 + .05 * r.random(n) - .06 * (r.random(n) > .8); xs = np.linspace(.33, 1, 20); V = np.stack([np.stack([np.where(k == 1, end, .33 + (end - .33) * (k - .33) / .67), .0288 * np.cos(q), .0288 * np.sin(q)], -1) for k in xs], 1); O.add(obj, V, grid_faces(n, 20, True, True), 'paint', 'x'); lathe(obj, [(.54, .0275), (.60, .0225), (.612, .0001)], 'wood', 24)
    for i in range(46):                      # long splinters, thin flat wedges that spread a little
        a = r.random() * 6.283; rr = .026 * np.sqrt(r.random()); L = r.uniform(.05, .13) if i > 13 else r.uniform(.14, .27); d = unit([1, np.cos(a) * r.uniform(.02, .24) * (rr / .02), np.sin(a) * r.uniform(.02, .24) * (rr / .02)]); p = np.array([r.uniform(.555, .595), np.cos(a) * rr, np.sin(a) * rr]); w = r.uniform(.0035, .0085) * (1.2 if i < 14 else .8); u = unit(np.cross(d, r.normal(size=3))); v = np.cross(d, u); k = np.linspace(0, 1, 6); wid = w * (1 - k) ** .8 * (1 + .25 * r.random(6)); c = p + d * (L * k)[:, None] + u * (.012 * r.normal() * k ** 2)[:, None]; T = w * .32 * (1 - k); V = np.stack([c + u * wid[:, None], c + v * T[:, None], c - u * wid[:, None] * .8, c - v * T[:, None]], 1).reshape(-1, 3); O.add(obj, V, [(j * 4 + m, j * 4 + (m + 1) % 4, j * 4 + 4 + (m + 1) % 4, j * 4 + 4 + m) for j in range(5) for m in range(4)], 'wood', 'x')
def sword(obj):
    G = .100; tip = 1.05; L = tip - G
    # blade: hexagon-like section with a fuller; flat side looks along Z
    n = 26; xs = np.concatenate([np.linspace(G, tip - .14, 40), tip - .14 * (1 - np.linspace(0, 1, 22)[1:] ** 1.0)]); k = (xs - G) / L; hw = lerp(.0262, .0195, k) * np.sqrt(np.clip(1 - np.clip((xs - (tip - .14)) / .14, 0, 1) ** 2.2, 0, 1)); hw[-1] = .0004; th = lerp(.0034, .0020, k) * np.where(xs > tip - .05, (tip - xs) / .05 * .8 + .2, 1); ful = smooth(G + L * .66, G + L * .55, xs); y = np.concatenate([np.linspace(-1, 1, 13), np.linspace(1, -1, 13)[1:-1]]); m = len(y)
    a = np.abs(y); z = np.clip((1 - a) / .42, 0, 1) ** .8; s = np.where(np.arange(m) < 13, 1, -1); V = np.stack([np.stack([np.full(m, x), y * w, s * (t * z * (1 - .55 * f * np.exp(-(a / .24) ** 2)))], -1) for x, w, t, f in zip(xs, hw, th, ful)], 1); O.add(obj, V, grid_faces(m, len(xs), True), 'blade', 'x')
    # guard, grip, pommel
    t = np.linspace(-1, 1, 41); b = np.abs(t); P = np.stack([G - .004 + .010 * b ** 2.2, t * .098, 0 * t], -1); w = .0072 + .0060 * np.exp(-(b / .13) ** 2) + .0030 * smooth(.75, 1, b); V, F = sweep(P, np.tile([0, 0, 1.], (41, 1)), w, .0068 + .002 * np.exp(-(b / .16) ** 2), 14, False, True, False); O.add(obj, V, F, 'steel', 'x')
    for g in (1, -1): dome(obj, np.array([G + .006, g * .098, 0]), np.array([0, g, 0.]), .0100, .003, 'steel', 'x')
    g = dense([(-.090, .0125), (-.05, .0145), (.02, .0165), (.06, .0155), (.096, .0140)], .004); wr = lambda X, Q: .10 * np.exp(-(((X + .02) % .055 - .0275) / .0035) ** 2) + .02 * np.sin((X * 260 + Q / 6.283) * 6.283) + .10 * np.sin(Q) ** 2 - .05
    lathe(obj, g, 'grip', 28, wr); lathe(obj, [(-.100, .010), (-.0985, .0135), (-.0915, .0135), (-.089, .0125)], 'steel', 24)
    c = np.array([-.1145, 0, 0]); q = np.arange(36) * 2 * np.pi / 36; prof = [(.0001, .0150), (.0105, .0150), (.0115, .0138), (.0150, .0138), (.0185, .0115), (.0215, .0065), (.0222, 0), (.0215, -.0065), (.0185, -.0115), (.0150, -.0138), (.0115, -.0138), (.0105, -.0150), (.0001, -.0150)]; V = np.stack([np.stack([c[0] + np.cos(q) * r, np.sin(q) * r, 0 * q + z], -1) for r, z in prof], 1); O.add(obj, V, grid_faces(36, len(prof), True, True), 'steel', 'x'); dome(obj, np.array([-.1355, 0, 0]), np.array([-1., 0, 0]), .005, .005, 'steel', 'x')
def shield(obj):
    """Heater shield, folded a little along the middle; grip at the origin, face toward +X"""
    top, bot, W = .300, -.420, .228; hw = lambda v: W * np.where(v < .30, 1 - .02 * (1 - v / .30), 1 - clamp((v - .30) / .70) ** 1.95)
    def f(u, v): k = 2 * u - 1; w = np.maximum(hw(v), .0008); y = -k * w; z = lerp(top, bot, v) + .016 * (np.abs(y) / W) ** 2 * (1 - v) ** 2; return np.stack([.088 - .27 * np.sqrt(y ** 2 + .008 ** 2) ** 1.18 - .02 * np.exp(-(y / .008) ** 2) * 0 - .040 * (v - .4) ** 2, y, z], -1)
    vs = 1 - (1 - np.linspace(0, 1, 78)) ** 1.25; n = 91; us = np.linspace(0, 1, n); p = Plate(obj, f, 'x', 0, 0, 'face', c=(-1, 0, 0), us=us, vs=vs, roll=0, inner=False)
    back = lambda u, v: f(u, v) - np.array([.012, 0, 0]); Plate(obj, back, 'x', 31, 30, 'backwood', c=(3, 0, 0), roll=0, inner=False)
    # metal rim: flat band folded round the edge, with rivets
    a = np.linspace(0, 1, 60); e = [(a, 0 * a), (0 * a + 1, a), (1 - a[1:], 0 * a[1:] + 1), (0 * a, 1 - a)]; loop = np.concatenate([f(a, 0 * a)[:-1], f(1 + 0 * a, vs[np.linspace(0, 77, 60).astype(int)])[:-1], f(0 * a, vs[np.linspace(77, 0, 60).astype(int)])[:-1]]); keep = np.linalg.norm(loop - np.roll(loop, 1, 0), axis=1) > 1e-4; loop = loop[keep]; m = len(loop); T = unit(np.roll(loop, -1, 0) - np.roll(loop, 1, 0)); nx = np.array([1., 0, 0]); inn = unit(np.cross(nx, T)); inn *= np.sign(np.sum(inn * (np.array([0, 0, .03]) - loop), 1, keepdims=True)); prof = [(.0165, .0002), (.0160, .0030), (.0145, .0036), (.002, .0040), (-.0025, .0015), (-.0030, -.006), (-.0025, -.0145), (.001, -.0165), (.014, -.0160), (.0150, -.0120)]
    V = np.stack([loop + inn * i + nx * x for i, x in prof], 1); V[..., 0] -= .30 * 0; F = grid_faces(m, len(prof), True); O.add(obj, V, F[:, ::-1], 'rim', 'x'); L = np.cumsum(np.linalg.norm(loop - np.roll(loop, 1, 0), axis=1)); 
    for d in np.arange(.03, L[-1], .078): i = int(np.searchsorted(L, d)) % m; dome(obj, loop[i] + inn[i] * .0075 + nx * .0038, nx, .0045, .003, 'gold', 'x')
    # flower: five petals painted (thin raised paint), gold boss
    c0 = np.array([0., -.035]); 
    def on(y, z, h): v = np.interp(z, [bot, top], [1, 0]); u = (1 - y / np.maximum(hw(v), 1e-3)) / 2; q = f(u, v); q[..., 0] += h; return q
    for i in range(5):
        an = np.pi / 2 + .10 + i * 2 * np.pi / 5
        for sc, h, mat in ((1., .0006, 'petaledge'), (.955, .0009, 'petal')):
            t = np.linspace(.001, 1, 10); b = np.linspace(-np.pi, np.pi, 49); t2, b2 = np.meshgrid(t, b, indexing='ij'); al = np.cos(b2) * .0475 * (1 - .13 * np.exp(-(b2 / .24) ** 2)); ac = np.sin(b2) * .0405 * (1 - .42 * np.maximum(0, -np.cos(b2)) ** 1.2); rr = .060 + t2 * al * sc; ww = t2 * ac * sc; y = c0[0] + rr * np.cos(an) - ww * np.sin(an); z = c0[1] + rr * np.sin(an) + ww * np.cos(an); P = on(-y, z, h); O.add(obj, P, grid_faces(10, 49), mat, 'x')
    a = np.linspace(0, 1, 14); P = on(0 * a + .002 * np.sin(a * 3), lerp(-.10, -.165, a), .0008); V, F = sweep(P, np.tile(nx, (14, 1)), .0016, .0004, 5, False, False); O.add(obj, V, F, 'petaledge', 'x'); p0 = on(np.array(0.), np.array(c0[1]), 0.); dome(obj, p0, nx, .0175, .0085, 'gold', 'x', nu=28, prof=((1.05, -.2), (1.03, .12), (.95, .30), (.8, .62), (.55, .88), (.28, .98), (.0001, 1.)))
    # grip and arm strap behind: the hand holds a vertical bar at the origin, the forearm lies along Y
    z = np.linspace(-.075, .075, 24); P = np.stack([.010 * np.abs(z / .075) ** 3 + .058 * smooth(.055, .075, np.abs(z)), 0 * z, z], -1); V, F = sweep(P, np.tile([0, 1., 0], (24, 1)), .0125, .0125, 12); O.add(obj, V, F, 'grip', 'x')
    for y0 in (.12,):
        q = np.linspace(-1, 1, 30); 
        for dy in (0,): c = np.stack([.066 - .115 * np.sqrt(np.clip(1 - q ** 2, 0, 1)) ** .8, 0 * q + y0, q * .068], -1); d = np.gradient(c, axis=0); w = np.array([0, .019, 0]); nn = unit(np.cross(d, [0, 1., 0])) * .002; V = np.stack([c - w - nn, c + w - nn, c + w + nn, c - w + nn], 1).reshape(-1, 3); O.add(obj, V, [(i * 4 + j, i * 4 + (j + 1) % 4, i * 4 + 4 + (j + 1) % 4, i * 4 + 4 + j) for i in range(29) for j in range(4)], 'grip', 'x')
        for g in (1, -1): dome(obj, np.array([.063, y0, g * .072]), np.array([-1., 0, 0]), .008, .004, 'rivet', 'x')
def paint(name, color, amount=0.): return wm.enamel(name, color, amount, (.30, .16, .065))
def wood(name, a, b, sc=(3.5, 120, 120)):
    g = wm.G(name).start(); w = g.noise(1., 4., .6, g.at(sc)); c = g.mix(g.step(w, .3, .7), a, b); return g.done(g.muddy(g.principled(c, .7, 0., g.bump(w, .0012, .8)), amount=-.1), a)
def blade():
    g = wm.G('w.blade').start(); a = g.noise(1., 4., .6, g.at((5, 600, 600))); sm = g.noise(12., 5., .65); c = g.mix(g.step(sm, .4, .75), (.52, .52, .53), (.36, .355, .345)); return g.done(g.principled(c, g.add(.17, g.mul(a, .10), g.mul(g.step(sm, .45, .75), .15)), 1., g.bump(a, .0003, .5)), (.6, .6, .62))
def shieldpaint():
    """Off-white paint on boards: scratches, dirt toward the bottom, long cracks"""
    g = wm.G('w.shieldface').start(); a = g.noise(5., 6., .65); st = g.noise(20., 6., .7, dist=.6); scr = g.noise(1., 3., .6, g.at((9, 260, 14), (.6, 0, 0))); z = g.n('SeparateXYZ', {0: g.pos}, 2); low = g.step(z, .05, -.45); chip = g.step(g.add(g.noise(42., 6., .72), g.mul(low, .05), g.mul(g.step(g.ao, .97, .7), .06)), .70, .712); c = g.mix(g.step(a, .3, .72), (.70, .645, .545), (.60, .54, .44)); c = g.mix(g.mul(g.step(st, .52, .78), g.add(.30, g.mul(low, .35))), c, (.27, .195, .115)); c = g.mix(g.mul(g.step(scr, .66, .72), .55), c, (.38, .32, .24)); c = g.mix(chip, c, (.20, .135, .08))
    return g.done(g.muddy(g.principled(c, g.add(.38, g.mul(st, .25)), 0., g.bump(g.add(g.mul(chip, -1.), a, g.mul(scr, -.2)), .0010, .8), Coat_Weight=.2, Coat_Roughness=.25), amount=0.), (.68, .63, .54))
def petal():
    g = wm.G('w.petal').start(); a = g.noise(24., 5., .65); chip = g.step(g.noise(46., 6., .72), .70, .715); c = g.mix(g.step(a, .3, .75), (.44, .032, .115), (.32, .022, .075)); c = g.mix(chip, c, (.58, .50, .40)); return g.done(g.muddy(g.principled(c, .45, 0., g.bump(a, .0006, .6), Coat_Weight=.2)), (.45, .04, .12))
def mats(): return {'steel': wm.steel('w.steel'), 'rim': wm.steel('w.rim', .62, .12, 1.), 'gold': wm.gold('w.gold'), 'rivet': wm.rivet(), 'inside': wm.inside(), 'wrap': wm.leather('w.wrap', (.62, .56, .46), .7), 'grip': wm.leather('w.grip', (.13, .045, .018), .5), 'paint': paint('w.paint', (.66, .635, .55)), 'wood': wood('w.wood', (.50, .30, .13), (.66, .44, .22)), 'backwood': wood('w.backwood', (.075, .045, .026), (.15, .095, .055), (90, 70, 2.6)), 'blade': blade(), 'face': shieldpaint(), 'petal': petal(), 'petaledge': wm.leather('w.petaledge', (.06, .018, .02), .5)}
def mud_shield(V, N): return .34 + .34 * smooth(.02, -.40, V[:, 2]) + .20 * smooth(.10, .23, np.abs(V[:, 1]))
if __name__ == '__main__':
    todo = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['shield_w', 'lance_w', 'stub_w', 'sword_g']
    try:
        for n in todo:
            bpy.ops.wm.read_factory_settings(use_empty=True); c = bl.coll(n); {'shield_w': shield, 'lance_w': lambda o: lance(o, False), 'stub_w': lambda o: lance(o, True), 'sword_g': sword}[n](n); m = mats(); made = build(c, None, m, None, True, mud_shield if n == 'shield_w' else (lambda V, N: np.full(len(V), .12)))
            o = made[n]; o.vertex_groups.clear()
            if n == 'shield_w': import white_mud; white_mud.lay_shield(o, c, wm.coat())
            [bpy.data.materials.remove(x) for x in list(bpy.data.materials) if not x.users]; bl.save('props', n)
    except Exception:
        import traceback; traceback.print_exc(); os._exit(1)
