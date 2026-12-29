"""The White knight: full plate armour, helmet with plume and hair, pink bow. Writes assets/actors/white.blend.
  blender -b --factory-startup --python src/build/white.py [-- --quick]
Plates: every plate moves with one bone, or stiffly shares two of them (same weights in the whole plate, dual quaternions)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from white_kit import *
import white_kit as kit, white_mat, bl, skel, thumbs
R = skel.WHITE.raw; A = 'white.armour'; H = 'white.helmet'; VI = 'white.visor'
def cosd(x): return np.cos(np.asarray(x) * D2R)
# ---------------------------------------------------------------- shapes
TORSO = table([(1.10, .150, .096, .158), (1.135, .149, .092, .152), (1.17, .150, .089, .149), (1.20, .159, .092, .153), (1.27, .186, .108, .166), (1.34, .206, .126, .182), (1.40, .209, .137, .190), (1.45, .197, .143, .192), (1.49, .175, .145, .190), (1.52, .143, .140, .185), (1.545, .123, .131, .176), (1.562, .105, .119, .158), (1.575, .091, .105, .130), (1.584, .080, .094, .104)])
SKIRT = table([(1.17, .158, .095, .152), (1.12, .164, .108, .163), (1.06, .172, .130, .185), (1.00, .179, .150, .205), (.94, .184, .166, .220), (.87, .188, .178, .232)])
def ring(T, z, th, off=0., n=2.3):
    z, th = np.broadcast_arrays(np.asarray(z, float), np.asarray(th, float)); q = T(z); x, y = sell(th, q[..., 0] + off, q[..., 1] + off, q[..., 2] + off, q[..., 2] + off, n); return np.stack([x, y, z], -1)
GROW = .003                                                # the upper arm is this much thicker than the one the bow was tied on: the bow itself stays where it was
_U = [(-.02, .066, .064, .072, .05), (.05, .064, .063, .068, .05), (.10, .062, .062, .062, .051), (.18, .058, .059, .057, .051), (.25, .053, .057, .053, .050), (.317, .050, .056, .052, .048)]
BARM = Limb(R['uarm.L'], R['farm.L'], _U); UARM = Limb(R['uarm.L'], R['farm.L'], [(q[0], *(x + GROW for x in q[1:])) for q in _U])
FARM = Limb(R['farm.L'], R['hand.L'], [(-.01, .054, .060, .056, .052), (.03, .059, .061, .059, .055), (.08, .059, .060, .058, .054), (.14, .052, .051, .050, .046), (.19, .043, .043, .042, .038), (.235, .037, .037, .036, .033), (.262, .038, .036, .031, .029)])
THIGH = Limb(R['thigh.L'], R['shin.L'], [(-.02, .108, .105, .108, .081), (.05, .112, .103, .109, .084), (.10, .113, .101, .108, .087), (.20, .108, .094, .098, .085), (.30, .093, .082, .083, .074), (.37, .078, .073, .072, .067), (.443, .069, .066, .066, .063)], crease=.004, cw=45)
SHIN = Limb(R['shin.L'], R['foot.L'], [(-.01, .066, .066, .067, .062), (.05, .063, .081, .070, .061), (.09, .053, .094, .076, .060), (.17, .046, .104, .083, .061), (.26, .042, .088, .070, .052), (.33, .039, .069, .056, .046), (.39, .043, .057, .048, .043), (.436, .052, .054, .047, .043)], crease=.007, cw=40)
KNEE = Limb(R['shin.L'] - .1 * unit(R['foot.L'] - R['thigh.L']), R['shin.L'] + .1 * unit(R['foot.L'] - R['thigh.L']), [(0, .085, .075, .077, .071), (.05, .084, .070, .075, .071), (.10, .081, .066, .074, .069), (.15, .077, .069, .072, .067), (.20, .071, .078, .071, .065)], crease=.007, cw=60)
_el = unit(unit(R['farm.L'] - R['uarm.L']) + unit(R['hand.L'] - R['farm.L'])); ELBOW = Limb(R['farm.L'] - .1 * _el, R['farm.L'] + .1 * _el, [(0, .055, .063, .059, .054), (.05, .056, .066, .060, .055), (.10, .057, .067, .061, .056), (.15, .057, .065, .061, .056), (.20, .058, .062, .060, .055)])
MUD = {'cuirass': 0., 'leg': 0.}
def lines_of(rows, n=2.3):
    """Gold fan lines of breast and back: y (from the middle) for every height"""
    out = []
    for yw, yt, zt, p in rows: out.append((lambda z, yw=yw, yt=yt, zt=zt, p=p: yw + (yt - yw) * clamp((z - 1.165) / (zt - 1.165), 0, 1.2) ** p, zt))
    return out
FAN = lines_of([(0., 0., 1.60, 1), (.013, .060, 1.56, 1.35), (.024, .122, 1.548, 1.5), (.034, .124, 1.478, 1.6), (.045, .136, 1.415, 1.6), (.057, .152, 1.37, 1.6), (.070, .164, 1.315, 1.5)])
ARM_Z = [(1.10, 90), (1.325, 90), (1.337, 80), (1.355, 66), (1.385, 55), (1.42, 49), (1.46, 47), (1.50, 48.5), (1.53, 55), (1.547, 66), (1.557, 82), (1.561, 90), (1.60, 90)]
def arm_edge(z): return np.clip(spline(z, ARM_Z), 20, 90)
# ---------------------------------------------------------------- body
def cuirass():
    Z0, Z1 = 1.152, 1.584; vs = np.unique(np.concatenate([np.linspace(0, .40, 26), np.linspace(.40, .52, 16), np.linspace(.52, .88, 34), np.linspace(.88, .955, 18), np.linspace(.955, 1, 5)]))
    for back in (0, 1):
        def f(u, v, back=back):
            u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float)); z = Z0 + (Z1 - Z0) * v; th = (2 * u - 1) * arm_edge(z) * D2R + np.pi * back; y = np.abs(ring(TORSO, z, th)[..., 1]); rel = 0.
            for fy, zt in FAN: d = (y - fy(z)); rel = rel + .0026 * np.exp(-(d / .0048) ** 2) * smooth(zt + .02, zt - .02, z)
            keel = .006 * np.exp(-(y / .035) ** 2) * smooth(1.13, 1.25, z) * smooth(1.55, 1.42, z) * (1 - back); sh = -.007 * back * np.exp(-(y / .022) ** 2) * smooth(1.18, 1.3, z)
            c = np.cos(th); ze = 1.586 - np.where(c > 0, .059, .031) * np.abs(c) ** 1.5; sink = -.015 * smooth(ze, ze + .020, z)          # under the collar the plate steps back, so that it never comes through
            return ring(TORSO, z, th, rel + keel + sh + sink - .0015 * back * (np.abs(u - .5) > .485))
        p = Plate(A, f, 'chest', 141, 0, c=(0, 0, 1.35), vs=vs, roll=.0030, t=.002, sides='uU' if back else 'uU')
        zz = Z0 + (Z1 - Z0) * np.linspace(0, 1, 90)
        for fy, zt in FAN:
            z = np.linspace(1.158, min(zt, 1.575), 60); y = fy(z); hw = TORSO(z)[:, 2]; th = np.arcsin(np.clip(y / hw, 0, 1) ** (2.3 / 2)) / D2R; u = th / arm_edge(z) / 2; ok = (u < .478) & (z < 1.589 - (.031 if back else .059) * np.cos(th * D2R) ** 1.5)
            if ok.sum() < 4: continue
            for g in ((1,) if zt > 1.59 else (1, -1)): p.line((.5 + g * u)[ok], ((z - Z0) / (Z1 - Z0))[ok], w=.0046 if zt > 1.59 else .0036, h=.0014)
        # armhole: thick rolled border with a gold line inside
        z = np.concatenate([np.linspace(1.329, 1.36, 10), np.linspace(1.37, 1.54, 26), np.linspace(1.545, 1.561, 12)]); v = (z - Z0) / (Z1 - Z0)
        for g in (0, 1):
            u = np.full(len(z), g * 1.); P = f(u, v); N = normals(f, u, v) * p.g; V, F = kit.sweep(P, N, .0056, .0056, 9); O.add(A, V, F, 'steel', 'chest'); w = 2 * arm_edge(z) * D2R * .15; p.line(np.abs(g - np.clip(.0135 / w, 0, .2)), v, w=.0042, h=.0016)
        for g in (-1, 1): p.rivet([.5 + g * .487] * 3, [(q - Z0) / (Z1 - Z0) for q in (1.20, 1.26, 1.31)], .003)
def gorget():
    def g(rows):
        T = table(rows)
        def f(u, v):
            th = u * 2 * np.pi; q = T(v); x, y = sell(th, q[..., 0], q[..., 1], q[..., 2], q[..., 2], 2.15); c = np.cos(th); return np.stack([x, y, q[..., 4] + np.where(c > 0, q[..., 3] - q[..., 4], q[..., 5] - q[..., 4]) * np.abs(c) ** 1.5], -1)
        return f
    p = Plate(A, g([(0, .1480, .136, .152, 1.525, 1.584, 1.553), (.3, .126, .115, .129, 1.543, 1.594, 1.573), (.65, .110, .102, .107, 1.556, 1.600, 1.588), (1, .103, .096, .101, 1.572, 1.607, 1.600)]), {'chest': .75, 'gorget': .25}, 96, 16, c=(0, 0, 1.5), closed=True, roll=.0026); a = np.linspace(0, 1, 96, endpoint=False); p.line(a, .10 + 0 * a, closed=True, w=.004); p.line(a, .62 + 0 * a, closed=True, w=.003)
    p = Plate(A, g([(0, .108, .100, .105, 1.553, 1.594, 1.584), (.45, .102, .095, .099, 1.568, 1.602, 1.598), (.85, .104, .097, .100, 1.583, 1.609, 1.608), (1, .108, .100, .103, 1.588, 1.612, 1.612)]), {'gorget': 1.}, 96, 14, c=(0, 0, 1.4), closed=True, roll=.0034); p.line(a, .80 + 0 * a, closed=True, w=.0035); p.line(a, .06 + 0 * a, closed=True, w=.004); p.rivet([.25, .75], [.4, .4], .004)
    Plate(A, g([(0, .096, .088, .092, 1.55, 1.59, 1.58), (.7, .097, .090, .093, 1.587, 1.611, 1.612), (1, .092, .086, .089, 1.594, 1.617, 1.618)]), 'gorget', 80, 9, 'mail', c=(0, 0, 1.4), closed=True, roll=.0030, rollmat='mail', inner=False)
def lame(T, z0, z1, a0, a1, w, side=0, flare=.0085, nu=48, nv=9, lift=0., dip=.006, gold='V', c=(0, 0, 1.0), slant0=0., slant1=0., closed=False, rivets=True):
    """Lame of the skirt from height z0 (top) to z1; angles in degrees (0 front, 90 left); slant: the front end moves by this many degrees down the lame"""
    def f(u, v): th = lerp(a0 + slant0 * v, a1 + slant1 * v, u); z = lerp(z0, z1, v) - dip * np.maximum(0, cosd(th)) ** 2 * v; return ring(T, z, th * D2R, lift + flare * v ** 1.5)
    p = Plate(A, f, w, nu, nv, c=c, side=side, closed=closed, roll=.0022); u = np.linspace(0, 1, nu * 2, endpoint=not closed); p.line(u if closed else np.clip(u, .012, .988), 0 * u + .86, w=.0042, h=.0015, closed=closed)
    if not closed and 'u' in gold: p.line(0 * u[::4] + .020, np.linspace(.02, .86, len(u[::4])), w=.0042, h=.0015)
    if not closed and 'U' in gold: p.line(0 * u[::4] + .980, np.linspace(.02, .86, len(u[::4])), w=.0042, h=.0015)
    if rivets and not closed: p.rivet([.055, .945], [.66, .66], .0042)
    return p
def skirt():
    S = SKIRT; lame(S, 1.166, 1.098, 0, 360, 'fauld', closed=True, nu=96, nv=8); lame(S, 1.108, 1.040, 1.2, 178.8, 'pelvis', side=1, slant0=1.2, slant1=-.2, gold='uU', nu=64)
    z = [1.050, .985, .930, .873]; a0 = [3.5, 7.5, 11.5]; b0 = [178.2, 176, 171.5]; sf = [.24, .45, .66]; sb = [.05, .09, .14]
    for i in range(3):
        t = sf[i]; w = {'pelvis': 1 - t / .6, 'tasset*': t / .6} if t <= .6 else {'tasset*': (1 - t) / .4, 'thigh*': (t - .6) / .4}
        lame(S, z[i], z[i + 1] - .008, a0[i], 104, w, 1, slant0=4., gold='u', lift=.0030, nu=44); lame(S, z[i], z[i + 1] - .008, 96, b0[i], {'pelvis': 1 - sb[i], 'thigh*': sb[i]}, 1, slant1=-3.5 if i else -1.8, gold='U', nu=40)
def belt():
    BB = {'spine': .5, 'chest': .5}
    T = TORSO; z0, z1 = 1.182, 1.139
    def out(P, o): d = unit(P * [1, 1, 0]); return P * [1.065, 1.03, 1] + d * np.asarray(o)[..., None]
    def f(u, v): return out(ring(TORSO, lerp(z0, z1, v), u * 2 * np.pi), .0095 + .0012 * np.sin(v * np.pi) + 0 * u)
    p = Plate(A, f, BB, 120, 7, 'belt', c=(0, 0, 1.16), closed=True, roll=.0016, rollmat='belt', t=.003)
    def g(u, v): return out(ring(TORSO, lerp(z0 - .001, z1 + .001, v), lerp(2, 40, u) * D2R), .0128 + .001 * np.sin(v * np.pi) + 0 * u)
    tip = Plate(A, g, BB, 26, 7, 'belt', c=(0, 0, 1.16), roll=.0016, rollmat='belt', t=.003); tip.rivet([.30, .45, .60, .75], [.5] * 4, .0022, 'inside')
    x = TORSO(1.16)[0] * 1.065 + .0170; q = np.linspace(0, 2 * np.pi, 40, endpoint=False); a, b = .024, .0285; k = (np.abs(np.cos(q)) ** 5 + np.abs(np.sin(q)) ** 5) ** -.2; P = np.stack([x - (a * k * np.cos(q)) ** 2 * 3.5, a * k * np.cos(q), 1.1605 + b * k * np.sin(q)], -1); V, F = sweep(P, np.tile([1., 0, 0], (40, 1)), .0040, .0030, 8, True); O.add(A, V, F, 'rivet', BB); V, F = sweep(np.array([[x - .001, -.022, 1.1605], [x + .003, -.01, 1.1605], [x + .003, .012, 1.1605], [x, .024, 1.1605]]), np.tile([1., 0, 0], (4, 1)), .0022, .0022, 6); O.add(A, V, F, 'rivet', BB)
# ---------------------------------------------------------------- arms
def shoulder():
    c = np.array([-.002, .197, 1.490]); n = np.array([0, -np.sin(10 * D2R), np.cos(10 * D2R)]); o = np.array([0, np.cos(10 * D2R), np.sin(10 * D2R)]); x = np.array([1., 0, 0]); prof = [(.089, .0005, .0005, .0005), (.0855, .030, .026, .029), (.075, .058, .051, .053), (.057, .084, .075, .073), (.034, .103, .092, .088), (.009, .1135, .1030, .096), (-.018, .1180, .1075, .100), (-.045, .1180, .1080, .101), (-.058, .1185, .1085, .102), (-.069, .1215, .1115, .104)]
    s = np.cumsum([0] + [np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(prof, prof[1:])]); s /= s[-1]; T = table([(k, *q) for k, q in zip(s, prof)]); v_of = lambda h: float(np.interp(-h, [-q[0] for q in prof], s)); hb, he, hl = v_of(.010), v_of(-.047), v_of(-.057); h1, h2 = v_of(.060), v_of(.036)
    def f(u, v): th = lerp(-74, 254, u) * D2R; q = T(v); a, b = sell(th, q[..., 1], q[..., 1], q[..., 2], q[..., 3], 2.2); h = q[..., 0] + .0022 * smooth(hb - .004, hb + .006, v) * 0; r = 1 + .016 * (smooth(hb - .006, hb + .004, v) - smooth(he - .004, he + .006, v)) + .020 * np.where(v < h1, clamp(v / h1) ** 2, 0) + .020 * np.where((v >= h1) & (v < h2), clamp((v - h1) / (h2 - h1)) ** 1.5, 0); return c + x * (a * r)[..., None] + o * (b * r)[..., None] + n * h[..., None]
    vs = np.unique(np.concatenate([np.linspace(0, 1, 44), [hb, he, h1 - 1e-4, h1 + 1e-4, h2 - 1e-4, h2 + 1e-4]])); p = Plate(A, f, 'pauld*', 90, 0, c=c - n * .1, side=1, vs=vs, roll=.0034, sides='uUV', matf=lambda u, v: np.where((v > hb) & (v < he), 'enamel', 'steel')); u = np.linspace(.006, .994, 120); p.line(u, 0 * u + hb, w=.005, h=.0022); p.line(u, 0 * u + he, w=.005, h=.0022); p.line(u, 0 * u + h1 - .006, w=.0036, h=.0014); p.line(u, 0 * u + h2 - .006, w=.0036, h=.0014); p.line(u, 0 * u + .985, w=.0040, h=.002); p.rivet([.05, .95, .3, .7], [he + .035] * 4, .0036); dome(A, c + n * .0880, n, .0075, .0045, 'rivet', 'pauld*', 1, nu=16)
def arm_lames():
    sh = [{'pauld*': .55, 'rerebrace*': .45}, {'rerebrace*': 1.}, {'rerebrace*': .5, 'uarm*': .5}, {'uarm*': 1.}, {'uarm*': 1.}]; z = [.060, .112, .152, .192, .232, .262]; a = [(-30, 212), (-38, 218), (-54, 232), (-74, 252), (-86, 264)]; lift = [.0190, .0080, .0030, .0010, 0.]
    for i in range(5):
        def f(u, v, i=i): th = lerp(*a[i], u); s = lerp(z[i] - (.012 if i else 0), z[i + 1], v) + .004 * np.sin(np.pi * u) * v; return UARM.at(s, th * D2R, lift[i] + .0050 * v ** 1.4 - .001)
        p = Plate(A, f, sh[i], 52, 9, c=UARM.A + UARM.d * z[i], side=1); u = np.linspace(.015, .985, 60); p.line(u, 0 * u + .86, w=.0038, h=.0014); p.rivet([.05, .95], [.62, .62], .0036)
def elbow():
    def f1(u, v): th = lerp(68, 288, u); s = lerp(.012 + .012 * np.abs(2 * u - 1), .068 + .012 * np.abs(2 * u - 1), v); return ELBOW.at(s, th * D2R, .0045 + .003 * v)
    p = Plate(A, f1, {'uarm*': .5, 'couter*': .5}, 50, 9, c=ELBOW.A + ELBOW.d * .05, side=1); u = np.linspace(.015, .985, 60); p.line(u, 0 * u + .12, w=.0038); p.line(u, 0 * u + .55, w=.0034)
    def f2(u, v): th = lerp(62, 292, u); q = np.abs(2 * u - 1); s = lerp(.058 + .020 * q, .142 - .022 * q, v); d = np.exp(-((s - .103) / .026) ** 2 - ((th - 172) / 48) ** 2); r = np.exp(-((s - .103) / .008) ** 2) * np.exp(-((th - 172) / 70) ** 2); return ELBOW.at(s, th * D2R, .0055 + .020 * d + .0022 * r + .003 * v ** 3)
    p = Plate(A, f2, 'couter*', 72, 26, c=ELBOW.A + ELBOW.d * .1, side=1); p.line(u, 0 * u + .07, w=.0036); p.line(u, 0 * u + .93, w=.0036); p.rivet([.12, .88], [.5, .5], .004)
    for th in (84,): q = ELBOW.at(.100, th * D2R, .010); m = unit(q - (ELBOW.A + ELBOW.d * .1)); dome(A, q, m, .025, .008, 'steel', 'couter*', 1, nu=28, prof=((1., -.9), (1.02, 0), (.97, .3), (.84, .42), (.80, .30), (.42, .55), (.36, 1.), (.2, 1.35), (.0001, 1.5))); 
    def f3(u, v): return ELBOW.at(lerp(.094, .110, v), lerp(-86, 70, u) * D2R, .0035)
    Plate(A, f3, 'couter*', 30, 4, 'strap', c=ELBOW.A + ELBOW.d * .1, side=1, roll=.0012, rollmat='strap')
    def f4(u, v): th = u * 360; s = lerp(.050 + .016 * np.maximum(0, cosd(th)) - .008 * np.maximum(0, -cosd(th)), .226, v); return FARM.at(s, th * D2R, .0045 * smooth(.12, 0, v) + .0008 * np.exp(-((v - .16) / .012) ** 2))
    p = Plate(A, f4, 'farm*', 64, 34, c=FARM.A + FARM.d * .12, side=1, closed=True); u = np.linspace(0, 1, 80, endpoint=False); p.line(u, 0 * u + .035, closed=True, w=.0036); p.line(u, 0 * u + .16, closed=True, w=.0036); v = np.linspace(.17, .97, 40); p.line(0 * v + .125, v, w=.0034); p.line(0 * v + .47, v, w=.0022, h=.0008); p.rivet([.44, .44, .44], [.25, .55, .85], .0028)
_d = unit(R['fing3.L'] - R['fing1.L']); _w = np.array([.928, -.257, .271]); _w = unit(_w - _d * (_w @ _d)); _p = np.cross(_d, _w)           # hand frame: along the fingers, toward the thumb side, toward the palm
def HP(s, w, p): s, w, p = np.broadcast_arrays(np.asarray(s, float), np.asarray(w, float), np.asarray(p, float)); return R['fing1.L'] + _d * s[..., None] + _w * w[..., None] + _p * p[..., None]
FINGERS = [([-.031, -.036, -.041, -.043], .078, .0092, -.012, .0080), ([-.003, -.003, -.002, -.001], .104, .0100, -.002, -.001), ([.025, .026, .027, .028], .110, .0103, .002, -.006), ([.053, .056, .061, .063], .098, .0100, -.004, -.009)]
def hand():
    def cuff(u, v): th = u * 360; s = lerp(.166 - .010 * cosd(th), .264, v); return FARM.at(s, th * D2R, .0125 * (1 - v) ** 1.25 + .0045 + .0025 * smooth(.85, 1., v))
    p = Plate(A, cuff, 'hand*', 56, 20, c=FARM.A + FARM.d * .22, side=1, closed=True, roll=.0028); u = np.linspace(0, 1, 70, endpoint=False); p.line(u, 0 * u + .09, closed=True, w=.0040); p.line(u, 0 * u + .88, closed=True, w=.0036); p.rivet([.1, .4, .62, .9], [.55] * 4, .0036)
    M = table([(-.115, .031, .0205, .0135, .0195), (-.09, .034, .021, .0130, .0175), (-.06, .040, .022, .0125, .013), (-.03, .0455, .0225, .0125, .006), (0., .0485, .0205, .0125, .000), (.018, .0485, .0170, .0125, -.003)])
    def sec(s, ph, off=0., g=1.): q = M(s); w = q[..., 0] + off; h = q[..., 1] + off; a, b = np.cos(ph), np.sin(ph); W = q[..., 2] + w * np.sign(a) * np.abs(a) ** .8; return HP(s, W, q[..., 3] - .17 * (W - .0125) * smooth(-.09, -.02, s) - h * np.sign(b) * np.abs(b) ** .85)
    s, ph = np.meshgrid(np.linspace(-.112, .012, 12), np.linspace(0, 2 * np.pi, 28, endpoint=False), indexing='ij'); V = sec(s, ph, -.0035).reshape(-1, 3); n0 = 28; F = [(i * n0 + j, (i + 1) * n0 + j, (i + 1) * n0 + (j + 1) % n0, i * n0 + (j + 1) % n0) for i in range(11) for j in range(n0)]; e = 11 * n0; cp = HP(.014, .0125, -.001); V = np.concatenate([V, [cp]]); F += [(e + j, len(V) - 1, len(V) - 1, e + (j + 1) % n0) for j in range(n0)]; F = [f for f in F]; O.add(A, V, np.array(F)[:, ::-1], 'glove', 'hand*', side=1)
    for i, (a, b, off) in enumerate([(-.108, -.062, .0045), (-.071, -.028, .0036), (-.038, .010, .0028)]):
        def f(u, v, a=a, b=b, off=off): ph = lerp(-14, 194, u) * D2R; s = lerp(a, b, v); r = 0 if b < 0 else .0035 * np.exp(-((v - .86) / .13) ** 2) * (.55 + .45 * np.cos(u * 6 * np.pi - 3 * np.pi)); return sec(s, ph, off + .0018 * v + r)
        p = Plate(A, f, 'hand*', 44, 14, c=HP((a + b) / 2, .0125, .02), side=1, roll=.0018); u = np.linspace(.02, .98, 50); p.line(u, 0 * u + (.9 if b < 0 else .55), w=.0030, h=.0011)
    def finger(path, rad, bones, cuts, back, tipround=True, A=A):
        """path: points; cuts: list of (from, to, bone) in shares of its length; back: direction of the outside"""
        P = np.array(path); L = np.cumsum([0] + [np.linalg.norm(b - a) for a, b in zip(P, P[1:])]); T = table([(l, *p) for l, p in zip(L, P)]); LL = L[-1]
        def tube(l, ph, r): l, ph = np.broadcast_arrays(np.asarray(l, float), np.asarray(ph, float)); d = unit(T(np.clip(l + .002, 0, LL)) - T(np.clip(l - .002, 0, LL))); b = unit(back - d * np.sum(back * d, -1, keepdims=True)); w = np.cross(d, b); return T(np.clip(l, 0, LL)) + (b * np.cos(ph)[..., None] + w * np.sin(ph)[..., None]) * np.asarray(r)[..., None]
        ls = np.linspace(0, LL, 22); q, ph = np.meshgrid(ls, np.linspace(0, 2 * np.pi, 10, endpoint=False), indexing='ij'); r = rad * .86 * np.sqrt(np.clip(1 - ((q - (LL - rad)) / rad).clip(0) ** 2, .002, 1)); V = tube(q, ph, r); W = np.zeros((22, len(bones))); jl = [c[0] * LL for c in cuts]
        for k in range(len(bones)): lo = smooth(jl[k] - .006, jl[k] + .006, ls) if k else np.ones(22); hi = smooth(jl[k + 1] - .006, jl[k + 1] + .006, ls) if k + 1 < len(bones) else np.zeros(22); W[:, k] = lo * (1 - hi)
        W = (W / W.sum(1, keepdims=True)).round(2); F = grid_faces(22, 10); F = np.concatenate([F, [(i * 10 + 9, (i + 1) * 10 + 9, (i + 1) * 10, i * 10) for i in range(21)]]); O.add(A, V, F, 'glove', (bones, np.repeat(W, 10, 0)), side=1)
        for k, (a, b, bone) in enumerate(cuts):
            last = k == len(cuts) - 1 and tipround
            def f(u, v, a=a, b=b, last=last): ph = lerp(-108, 108, u) * D2R; l = lerp(a, b, v) * LL; r = rad + .0014 + .0016 * np.exp(-(v / .16) ** 2); r = r * (np.sqrt(np.clip(1 - ((v - .55) / .47).clip(0) ** 2, .001, 1)) if last else 1); return tube(l, ph, r)
            p = Plate(A, f, bone, 15, 9 if last else 7, c=T((a + b) / 2 * LL), side=1, roll=.0010, t=.001, inner=False)
            if k < len(cuts) - 1 or not tipround: p.rivet([.12, .88], [.12, .12], .0018)
    for ws, tip, rad, base, pp in FINGERS:
        s = np.array([base, .046, .074, tip]); pts = HP(s, ws, np.array([pp * .8, pp, pp + .001, pp + .004])); L = np.diff(s, prepend=s[0]).cumsum() / (s[-1] - s[0]); finger(pts, rad, ['fing1*', 'fing2*', 'fing3*'], [(0.0, L[1] + .03, 'fing1*'), (L[1] - .02, L[2] + .03, 'fing2*'), (L[2] - .02, 1, 'fing3*')], -_p)
    pts = HP([-.078, -.045, -.014, .012, .034], [.030, .052, .074, .090, .101], [.019, .024, .024, .024, .025]); finger(pts, .0118, ['hand*', 'thumb1*', 'thumb2*'], [(0., .22, 'hand*'), (.13, .56, 'thumb1*'), (.52, 1, 'thumb2*')], unit(_w * .55 - _p * .75 - _d * .1), A='white.thumb')
    pts = HP([-.078, -.054, -.030, -.007, .012, .020], [.029, .046, .050, .044, .029, .019], [.018, .034, .058, .0775, .0815, .0795]); finger(pts, .0116, ['hand*'], [(0., .24, 'hand*'), (.17, .60, 'hand*'), (.56, 1, 'hand*')], unit(_w * .55 + _p * .85 + _d * .1), A='white.thumbshut')
# ---------------------------------------------------------------- legs
def leg():
    def top(th): return .096 + .052 * np.maximum(0, -np.sin(th * D2R)) - .048 * np.maximum(0, np.sin(th * D2R)) + .030 * np.maximum(0, -cosd(th))
    def f(u, v): th = u * 360; s = lerp(top(th), .394 - .016 * np.maximum(0, cosd(th)) ** 2 + .004, v); return THIGH.at(s, th * D2R, .0030 * np.exp(-(v / .05) ** 2) + .002 * smooth(.92, 1, v))
    m = MUD['leg']; p = Plate(A, f, 'thigh*', 84, 40, c=THIGH.A + THIGH.d * .22, side=1, closed=True, roll=.0028, mud=m); u = np.linspace(0, 1, 100, endpoint=False); p.line(u, 0 * u + .032, closed=True, w=.0040); v = np.linspace(.04, .98, 50); p.line(0 * v + .035, v, w=.0040, h=.0016); p.line(0 * v + .27, v, w=.0022, h=.0007, mat='steel'); p.rivet([.255] * 4, [.1, .35, .62, .9], .0034)
    U = np.linspace(.012, .988, 70); ch = lambda u: 1 - np.abs(2 * u - 1)
    def k0(u, v): th = lerp(-112, 112, u); s = lerp(.004, .066, v) - .034 * ch(u) * (1 - .5 * v) + .014; return KNEE.at(s, th * D2R, .0030 + .0010 * v)
    p = Plate(A, k0, {'thigh*': .7, 'poleyn*': .3}, 56, 7, c=KNEE.A, side=1, mud=m); p.line(U, 0 * U + .10, w=.0040)
    def k1(u, v): th = lerp(-108, 108, u); s = lerp(.034, .098, v) - .032 * ch(u) * (1 - .6 * v) + .012; return KNEE.at(s, th * D2R, .0055 + .0010 * v)
    p = Plate(A, k1, {'thigh*': .4, 'poleyn*': .6}, 56, 14, 'enamel', c=KNEE.A + KNEE.d * .03, side=1, mud=m); p.line(U, 0 * U + .06, w=.0044, h=.0018); p.line(U, 0 * U + .53, w=.0044, h=.0018)
    def k2(u, v): th = lerp(-116, 116, u); q = np.abs(2 * u - 1); s = lerp(.066 - .020 * (1 - q) + .012 * q ** 2, .122 + .024 * (1 - q) - .008 * q, v); d = np.exp(-((s - .097) / .030) ** 2 - (th / 62) ** 2); r = np.exp(-((s - .099) / .006) ** 2) * np.exp(-(th / 85) ** 2); return KNEE.at(s, th * D2R, .0092 + .0170 * d + .0022 * r + .002 * np.abs(2 * v - 1) ** 6)
    p = Plate(A, k2, 'poleyn*', 78, 28, c=KNEE.A + KNEE.d * .1, side=1, mud=m); p.line(U, 0 * U + .955, w=.0042, h=.0016); p.line(U, 0 * U + .045, w=.0042, h=.0016)
    def k3(u, v): th = lerp(-108, 108, u); s = lerp(.098, .160, v) + .034 * ch(u) * v - .018 * v; return KNEE.at(s, th * D2R, .0050 + .0022 * v)
    p = Plate(A, k3, {'shin*': .5, 'poleyn*': .5}, 56, 14, 'enamel', c=KNEE.A + KNEE.d * .14, side=1, mud=m); p.line(U, 0 * U + .90, w=.0044, h=.0018); p.line(U, 0 * U + .42, w=.0036)
    for th, r in ((97, .027), (-97, .019)): q = KNEE.at(.100, th * D2R, .0112); n = unit(q - (KNEE.A + KNEE.d * .1)); dome(A, q, n, r, .008, 'steel', 'poleyn*', 1, m, 28, ((1., -.9), (1.02, 0), (.97, .3), (.84, .42), (.80, .30), (.42, .5), (.36, .95), (.2, 1.3), (.0001, 1.45)))
    for s, w in ((.062, 'poleyn*'), (.142, 'poleyn*')):
        def st(u, v, s=s): return KNEE.at(s + .014 * v, lerp(100, 260, u) * D2R, .0015)
        Plate(A, st, w, 30, 4, 'strap', c=KNEE.A + KNEE.d * s, side=1, roll=.0012, rollmat='strap', mud=m)
    def g(u, v): th = u * 360; c = np.maximum(0, cosd(th)); s = lerp(.050 - .012 * c ** 2 + .022 * np.maximum(0, -cosd(th)), .392 - .016 * c ** 2, v); return SHIN.at(s, th * D2R, .0025 * np.exp(-(v / .04) ** 2) + .0018 * np.exp(-((v - .10) / .010) ** 2))
    p = Plate(A, g, 'shin*', 84, 46, c=SHIN.A + SHIN.d * .2, side=1, closed=True, mud=m, roll=.0026); u = np.linspace(0, 1, 100, endpoint=False); p.line(u, 0 * u + .03, closed=True, w=.0036); p.line(np.concatenate([np.linspace(.76, .999, 26), np.linspace(0, .24, 26)]) % 1, np.concatenate([.10 + .10 * np.linspace(0, 1, 26), .20 - .10 * np.linspace(0, 1, 26)]) + .02, w=.0040, h=.0015); v = np.linspace(.22, .97, 60); p.line(0 * v, v, w=.0042, h=.0016); p.line(0 * v[8:] + .27, v[8:], w=.0022, h=.0007, mat='steel'); p.rivet([.255] * 3, [.3, .6, .9], .0032)
    def a(u, v): th = u * 360; c = cosd(th); s = lerp(.362 - .014 * np.maximum(0, c) ** 2, .425 + .012 * np.maximum(0, -c) - .010 * np.maximum(0, c), v); return SHIN.at(s, th * D2R, .0042 + .0085 * v ** 2)
    p = Plate(A, a, {'shin*': .55, 'foot*': .45}, 64, 14, c=SHIN.A + SHIN.d * .39, side=1, closed=True, mud=m, roll=.0026); u = np.linspace(0, 1, 70, endpoint=False); p.line(u, 0 * u + .08, closed=True, w=.0036); p.line(u, 0 * u + .88, closed=True, w=.0040); p.rivet([.24, .76], [.5, .5], .0045)
def foot():
    fd = unit((R['toe.L'] - R['foot.L']) * [1, 1, 0]); sd = np.array([-fd[1], fd[0], 0]); o = np.array([R['foot.L'][0], R['foot.L'][1], 0]) + sd * .004
    T = table([(-.0735, .002, .056, 0), (-.071, .012, .062, 0), (-.066, .021, .072, 0), (-.050, .034, .098, 0), (-.02, .042, .118, 0), (.01, .0445, .122, 0), (.04, .0440, .104, 0), (.08, .0475, .080, .002), (.114, .0505, .065, .003), (.15, .0475, .054, .002), (.19, .036, .042, -.001), (.225, .021, .029, -.006), (.250, .008, .017, -.010), (.262, .0012, .009, -.012)])
    def sec(a, ph, off=0.): q = T(a); b = np.cos(ph); c = np.maximum(np.sin(ph), -.2); w = q[..., 0] + off; h = q[..., 1] + off - .008; y = w * np.sign(b) * np.abs(b) ** .82; z = .008 + h * np.sign(c) * np.abs(c) ** .92 + .004 * np.maximum(0, 1 - np.abs(b) / .35) * smooth(.0, .1, a); return o + fd * np.asarray(a)[..., None] + sd * (y + q[..., 2])[..., None] + np.array([0, 0, 1.]) * np.maximum(z, .006)[..., None]
    U = np.linspace(.01, .99, 50); m = 0.
    for a0, a1, w, off, bow in ((-.0735, .012, 'foot*', .0008, 0.), (.000, .058, 'foot*', .0038, .014), (.046, .092, 'foot*', .0026, .014), (.080, .122, 'sabaton*', .0014, .014), (.110, .262, 'toe*', .0002, 0.)):
        def f(u, v, a0=a0, a1=a1, off=off, bow=bow): a = lerp(a0, a1, v) + bow * np.sin(np.pi * u) ** 2 * v - (bow * .5 * np.cos(np.pi * u) ** 2 * v); a, u2 = np.broadcast_arrays(a, u); return sec(a, lerp(0, np.pi, u2), off + .0015 * v * (bow > 0))
        p = Plate(A, f, w, 40, 26 if a0 > .1 else 12, c=o + fd * (a0 + a1) / 2 + [0, 0, .01], side=1, roll=.0020, sides='uUV' if a0 > -.05 and a0 < .1 else 'uUv', mud=m)
        if bow: p.line(U, 0 * U + .88, w=.0038, h=.0014); p.rivet([.06, .94], [.6, .6], .0032)
        if a0 > .1: v = np.linspace(.14, .97, 40); p.line(0 * v + .5, v, w=.0030, h=.0010)
        if a0 < -.05: p.line(0 * U + .5, U * .8, w=.0022, h=.0007, mat='steel')
    for a0, a1, z0, w in ((-.071, .112, .0075, 'foot*'), (.106, .255, .0075, 'toe*'), (-.071, -.006, -.002, 'foot*')):           # sole and heel
        a = np.linspace(a0, a1, 16); q = T(a); W = q[:, 0] * .97 - .001; P = [np.stack([o + fd * x + sd * (g * y + c) + np.array([0, 0, z]) for x, y, c in zip(a, W, q[:, 2])]) for g, z in ((1, z0 + .004), (1, z0 - .004), (-1, z0 - .004), (-1, z0 + .004))]; V = np.stack(P, 1).reshape(-1, 3); F = [(i * 4 + j, i * 4 + (j + 1) % 4, i * 4 + 4 + (j + 1) % 4, i * 4 + 4 + j) for i in range(15) for j in range(4)] + [(0, 3, 2, 1), (60, 61, 62, 63)]; O.add(A, V, F, 'strap', w, mud=m, side=1)
# ---------------------------------------------------------------- helmet
CX = .050; PV = R['visor']; LATER = []
SK = [(1.604, .152, .172, .127), (1.609, .149, .166, .1245), (1.622, .144, .148, .1185), (1.640, .140, .132, .1125), (1.668, .139, .1265, .1115), (1.705, .139, .131, .1155), (1.75, .1490, .1355, .1190), (1.79, .1470, .1350, .1175), (1.83, .1345, .1270, .1085), (1.864, .1130, .1100, .0925), (1.893, .0860, .0870, .0715), (1.915, .0570, .0600, .0480), (1.930, .0300, .0330, .0270), (1.9365, .0130, .0150, .0120), (1.9380, .0004, .0004, .0004)]
VS = table([(1.555, .125, .10, .1070), (1.60, .134, .10, .1120), (1.65, .1405, .11, .1165), (1.70, .1455, .12, .1205), (1.75, .1475, .13, .1232), (1.80, .1465, .13, .1225)])
def helmet():
    s = np.cumsum([0] + [np.hypot(a[0] - b[0], (a[2] - b[2])) for a, b in zip(SK, SK[1:])]); s /= s[-1]; T = table([(k, *q) for k, q in zip(s, SK)]); v_of = lambda z: float(np.interp(z, [q[0] for q in SK], s)); vb = v_of(1.768); vn = v_of(1.638)
    def surf(v, th, off=0.):
        q = T(v); a = np.abs((th + np.pi) % (2 * np.pi) - np.pi); x, y = sell(th, q[..., 1] + off, q[..., 2] + off, q[..., 3] + off, q[..., 3] + off, 2.08); k = smooth(1.76, 1.80, q[..., 0]) * smooth(1.940, 1.924, q[..., 0]); r = np.hypot(x, y); mid = np.exp(-(y / .010) ** 2); lift = .0045 * mid * k; front = np.where(a < np.pi / 2, .010 * smooth(.95, 0, a) * smooth(1.925, 1.80, q[..., 0]), 0); return np.stack([CX - .016 * smooth(1.80, 1.938, q[..., 0]) + x + np.sign(np.cos(th)) * lift * np.abs(np.cos(th)) + front, y, q[..., 0] + lift * smooth(1.80, 1.88, q[..., 0]) * .9 - .012 * smooth(vn, 0, v) * np.maximum(0, -np.cos(th))], -1)
    cap = Plate(H, lambda u, v: surf(lerp(vb, 1, v), u * 2 * np.pi), 'head', 128, 46, c=(CX, 0, 1.7), closed=True, roll=0, t=.002)
    a0 = lambda v: lerp(84, 78, smooth(0, vb, v)); low = lambda u, v: surf(lerp(0, vb, v), lerp(a0(lerp(0, vb, v)), 360 - a0(lerp(0, vb, v)), u) * D2R)
    p = Plate(H, low, 'head', 96, 34, c=(CX, 0, 1.7), sides='uUv', roll=.0032, t=.002); U = np.linspace(.01, .99, 120); p.line(U, 0 * U + .045, w=.0040, h=.0018); p.line(U, 0 * U + (vn / vb), w=.0050, h=.0018, mat='steel'); p.rivet(np.linspace(.12, .88, 9), [vn / vb * .55] * 9, .0032)
    q = np.linspace(-84, 84, 60) * D2R; P = surf(np.full(60, vb), q); V, F = sweep(P, unit(P - [CX, 0, 1.768]), .0020, .0020, 8); O.add(H, V, F, 'steel', 'head', mud=0.)
    v = np.linspace(.03, .955, 80); cap.line(0 * v, v, w=.0070, h=.0026); cap.line(0 * v + .5, v, w=.0062, h=.0024); p.line(0 * v + .5, np.linspace(vn / vb + .02, .999, 80), w=.0062, h=.0024)
    for g in (1, -1):
        for a in (102, ): cap.line((g * a / 360 + .0 * v) % 1, v, w=.0040, h=.0018)
        cap.line((g * lerp(140, 128, v) / 360) % 1, v, w=.0032, h=.0014)
    # plume socket
    top = np.array([.034, 0, 1.9325]); q = np.arange(28) * 2 * np.pi / 28; prof = [(.028, -.006), (.0275, -.001), (.0225, .004), (.0165, .009), (.0135, .015), (.0135, .024), (.0158, .0265), (.0158, .0295), (.0125, .0300), (.0115, .020), (.0001, .019)]; V = np.stack([np.stack([top[0] + np.cos(q) * r, np.sin(q) * r * .92, top[2] + z - (np.cos(q) * r) ** 2 * 5 - (np.sin(q) * r) ** 2 * 7], -1) for r, z in prof], 1); O.add(H, V, grid_faces(28, len(prof), True), 'gold', 'head')
    # visor: one plate with one slit
    sl, zt, zs = 62., 1.7530, 1.7335; zm = (zt + zs) / 2
    def vis(z, th, off=0.): q = VS(z); x, y = sell(th, q[..., 0] + off, q[..., 0] + off, q[..., 2] + off, q[..., 2] + off, 2.05); a = np.abs(th) / D2R; x = x + .0275 * np.maximum(0, 1 - a / 76) ** 1.18; return np.stack([CX + x - np.maximum(0, a - 90) * 0, y, z], -1)
    ze = lambda a: 1.7690 + .0045 * np.maximum(0, 1 - a / 60) - .003 * smooth(70, 97, a); zb = lambda a: 1.622 - .062 * np.maximum(0, 1 - a / 88) ** .95; ts = lambda z: lerp(90, 99, smooth(1.63, 1.75, z))
    def band(z0, z1, a0, a1): return lambda u, v: vis(lerp(z0(np.abs(lerp(a0, a1, u))), z1(np.abs(lerp(a0, a1, u))), v), lerp(a0, a1, u) * D2R)
    K = lambda z: (lambda a: z + 0 * a); c = (CX - .02, 0, 1.72); w = 'visor'
    up = Plate(VI, band(K(zt), ze, -99, 99), w, 110, 7, c=c, sides='uUV', roll=.0017, t=.0022)
    for g in (1, -1): Plate(VI, band(K(zs), K(zt), g * sl, g * 99), w, 22, 4, c=c, sides='', roll=.0024, t=.0022)
    def lo(u, v): k = 2 * u - 1; z = lerp(zs, zb(90 * np.abs(k)), v); return vis(z, k * ts(z) * D2R)
    p = Plate(VI, lo, w, 131, 48, c=c, sides='uUV', roll=.0030, t=.0022); u = np.linspace(.012, .988, 130)
    p.line(u, 0 * u + .985, w=.0040, h=.0016); p.line(u, .955 - .20 * np.abs(2 * u - 1) ** .9, w=.0050, h=.0022); v = np.linspace(.015, .985, 60)
    for g in (.014, .986): p.line(0 * v + g, v * .78, w=.0050, h=.0022)
    p.line(0 * v + .5, v, w=.0085, h=.0032); p.rivet([.035, .965, .035, .965, .478, .522], [.05, .05, .80, .80, .045, .045], .0032); 0
    a = np.concatenate([np.linspace(-sl, sl, 70), np.full(4, sl + 1.6), np.linspace(sl, -sl, 70), np.full(4, -sl - 1.6)]); z = np.concatenate([np.full(70, zs), np.linspace(zs + .002, zt - .002, 4), np.full(70, zt), np.linspace(zt - .002, zs + .002, 4)]); P = vis(z, a * D2R); N = unit(vis(z, a * D2R, .01) - P); d = np.where(z < zm, -.0026, .0026); P[:, 2] += d; V, F = sweep(P, N, .0033, .0030, 9, True); O.add(VI, V, F, 'gold', w)
    for g in (1, -1): a = np.linspace(sl + 1, 93, 14) * g; P = vis(0 * a + zm, a * D2R); N = unit(vis(0 * a + zm, a * D2R, .01) - P); V, F = sweep(P + N * .0004, N, .0056, .0022, 7, False, False); O.add(VI, V, F, 'gold', w); q = np.array([PV[0], g * .1255, PV[2]]); n = np.array([0, g, 0.]); dome(VI, q, n, .0225, .010, 'gold', w, nu=36, prof=((1., -.9), (1.02, .1), (.97, .45), (.86, .55), (.80, .40))); dome(VI, q, n, .0182, .010, 'steel', w, nu=32, prof=((1., .30), (.80, .55), (.60, .62), (.56, .95), (.42, 1.15), (.38, 1.15), (.30, 1.55), (.0001, 1.75)))
    for g in (1, -1):                                               # breathing holes: three rows on each cheek
        for row, z0 in enumerate((1.690, 1.673, 1.656)):
            for j in range(5 - row % 2): a = np.array([g * (19. + 7.2 * j + 3.6 * (row % 2)) * D2R]); P = vis(np.array([z0 - .0011 * j]), a); n = unit(vis(np.array([z0 - .0011 * j]), a, .01) - P)[0]; dome(VI, P[0], n, .0043, .0010, 'steel', w, nu=14, prof=((1.12, -.6), (1.05, .5), (.88, .85), (.80, .55))); dome(VI, P[0], n, .0036, .0009, 'hole', w, nu=14, prof=((1.02, .55), (.0001, .55)))
    # leather lining, mail below the helmet
    def neck(u, v): th = u * 2 * np.pi; r = lerp(.086, .094, v); return np.stack([lerp(.006, .040, v) + r * 1.02 * np.cos(th), r * .97 * np.sin(th), lerp(1.560, 1.668, v)], -1)
    vs = np.linspace(0, 1, 10); U, W = np.meshgrid(np.linspace(0, 1, 60, endpoint=False), vs, indexing='ij'); k = smooth(.15, .8, vs).round(2); O.add('white.helmetmail', neck(U, W), grid_faces(60, 10, True), 'mail', (['gorget', 'head'], np.tile(np.stack([1 - k, k], -1), (60, 1))), mud=0.)
def plume():
    r = np.random.default_rng(11); pts = [(.034, 0, 1.943), (.050, 0, 1.985), (.053, 0, 2.040), (.027, 0, 2.094), (-.030, 0, 2.124), (-.095, 0, 2.116), (-.155, 0, 2.074), (-.195, 0, 2.009), (-.210, 0, 1.939), (-.200, 0, 1.886)]; P = np.array(pts); L = np.cumsum([0] + [np.linalg.norm(b - a) for a, b in zip(P, P[1:])]); L /= L[-1]; T = table([(l, *p) for l, p in zip(L, P)]); q = np.linspace(0, 1, 60); c = T(q); t = unit(np.gradient(c, axis=0)); up = np.stack([-t[:, 2], 0 * q, t[:, 0]], -1) * -1
    n = 40000; S = 10; s = np.sort(r.random(n) ** 1.05); g = np.where(np.arange(n) % 2, 1, -1); c = T(s); t = unit(T(np.minimum(s + .01, 1)) - T(np.maximum(s - .01, 0))); up = unit(np.cross(t, [0, 1., 0])); up = up * np.sign((up @ [0, 0, 1.]) + .001 + (c[:, 0] < -.12) * 0)[:, None]; mid = np.array([-.070, 0, 1.979]); up = unit(c - mid - t * np.sum((c - mid) * t, 1, keepdims=True)); side = np.array([0, 1., 0]) * g[:, None]
    ph = r.normal(.12, .50, n); d0 = unit(side * np.cos(ph)[:, None] + up * np.sin(ph)[:, None] + t * r.normal(.62, .14, n)[:, None]); ln = (.026 + .056 * np.sin(np.pi * clamp(s * .86 + .10)) ** .7) * r.uniform(.78, 1.08, n) * lerp(1, .85, s) * lerp(.50, 1, smooth(.02, .30, s)); clump = np.floor(s * 95 + g * .25); cr = np.random.default_rng(5).normal(size=(400, 3)); cl = cr[(clump.astype(int) * 3 + (g > 0)) % 400]; k = np.linspace(0, 1, S); curl = r.uniform(.6, 1.35, n) * lerp(.75, 1.15, s)
    Q = c[:, None] + (d0[:, None] * k[None, :, None] + t[:, None] * (k ** 2)[None, :, None] * .30 + np.array([0, 0, -1.]) * (k ** 1.9)[None, :, None] * (.95 * curl)[:, None, None] - side[:, None] * (k ** 2.6)[None, :, None] * (.52 * curl)[:, None, None] + (cl * .26)[:, None] * (k ** 1.5)[None, :, None] + r.normal(size=(n, 1, 3)) * .06 * (k ** 2)[None, :, None]) * ln[:, None, None]
    Q = Q + np.cumsum(r.normal(size=Q.shape), 1) * np.array([1, 1, 1.]) * .0009 * k[None, :, None]; q = np.linspace(0, 1, S); Q = np.concatenate([Q, T(q)[None]]); al = np.concatenate([np.repeat(s[:, None], S, 1), q[None]]); th = np.concatenate([np.repeat(lerp(.00017, .00008, k)[None], n, 0), lerp(.0030, .0007, q)[None]])          # the last one is the quill
    LATER.append(lambda col, rig, mats: strands(col, rig, bl.follow, 'white.plume', Q, {'head': 1.}, mats['feather'], th, al, None, 'helmet', None, al ** 1.6, (n * S, n * S + S - 1)))
def helmet_hair():
    """Long wavy dark-blond hair from under the back of the helmet to the shoulder blades: distinct locks of many real hairs, lying on gorget and backplate. along: root 0 .. tip 1"""
    r = np.random.default_rng(3); S = 22; k = np.linspace(0, 1, S); allQ, tone = [], []; Z0 = 1.624
    G = table([(1.66, .072, .086), (1.624, .080, .090), (1.612, .092, .098), (1.602, .105, .107), (1.588, .113, .116), (1.573, .124, .131), (1.555, .142, .150), (1.535, .1445, .170), (1.50, .1475, .186), (1.45, .1470, .190), (1.40, .1405, .188), (1.34, .1295, .181), (1.27, .1110, .167), (1.20, .0950, .155)])
    def back(y, z): q = G(np.clip(z, 1.2, 1.66)); return q[..., 0] * np.clip(1 - np.clip(np.abs(y) / q[..., 1], 0, .995) ** 2.3, 0, 1) ** (1 / 2.3)       # how far back gorget and backplate reach here
    for layer, (locks, per, lo, hi) in enumerate(((24, 200, .31, .38), (30, 180, .25, .36), (18, 100, .17, .31))):
        a = np.linspace(-1, 1, locks) * (74 if layer == 0 else 78) + r.normal(0, 2.5, locks)
        for i in range(locks):
            c = abs(a[i]) / 80; L = r.uniform(lo, hi) * lerp(1., .80, c ** 2); y0 = .088 * np.sin(a[i] * D2R); f0 = r.random() * 6.28; lam = r.uniform(.105, .160); amp = r.uniform(.0085, .0150); tw = r.choice([-1, 1]); dr = r.normal(0, .013); s = L * k; z = Z0 - s * (.985 - .10 * c * smooth(.06, .14, s)); grow = smooth(.005, .06, s); wy = amp * grow * np.sin(s / lam * 6.283 + f0); wx = amp * .8 * grow * np.cos(s / lam * 6.283 + f0) * tw
            yc = y0 * lerp(1., .48, smooth(.03, .15, s)) + dr * (s / L) ** 1.5 * L / .3 + wy; lay = (.003, .011, .019)[layer] + r.uniform(0, .007); base = r.uniform(.12, .88); wide = r.uniform(.0070, .0110) * (1. if layer < 2 else .65); m3 = 3; cx = r.normal(0, .60, (m3, 2)) * wide; pw = r.uniform(0, 6.28, m3); w2 = r.uniform(.055, .085, m3)
            e = r.normal(0, 1, (per, 3)); g = r.integers(0, m3, per); tight = lerp(1.2, .28, smooth(.02, .55, k)); fly = np.where(r.random(per) < .045, r.uniform(2.5, 6., per), 1.); cut = r.uniform(.80, 1.0, per); kk = k[None] * cut[:, None]; I = lambda v: np.interp(kk.ravel(), k, v).reshape(per, S); open_ = smooth(.02, .09, s)[None]
            sub = lambda j, ph0: cx[g, j][:, None] * np.cos(s[None] / w2[g][:, None] * 1.5 + pw[g][:, None] + ph0) * open_
            jit = np.cumsum(r.normal(0, 1, (per, S, 2)), 1) / np.sqrt(S) * .0011 * fly[:, None, None] * np.sqrt(k)[None, :, None]; y = I(yc) + e[:, :1] * wide * .46 * I(tight) + sub(0, 0.) + jit[..., 0]; zz = I(z) + e[:, 2:] * .003 * k[None]; h = I(lay * smooth(.0, .05, s)) + np.maximum(I(wx), -.004) + np.abs(e[:, 1:2]) * wide * .40 * I(tight) * open_ + sub(1, 1.57) * .5 + jit[..., 1]
            x = -(back(y, zz) + np.maximum(.0030 * open_, h)); allQ.append(np.stack([x, y, zz], -1)); tone.append(np.clip(base + e[:, 0] * .08 + (r.normal(0, .14, m3))[g], 0, 1))
    Q = np.concatenate(allQ); tn = np.concatenate(tone); w = smooth(1.612, 1.520, Q[..., 2]); yy, zz = [q.ravel() for q in np.meshgrid(np.linspace(-.165, .165, 42), np.linspace(1.24, 1.60, 44), indexing='ij')]; sh = lambda o: np.stack([-(back(yy, zz) + o), yy, zz], -1); e1, e2 = sh(0.), sh(.0); du = np.stack([-(back(yy + .002, zz) - back(yy - .002, zz)), 0 * yy + .004, 0 * yy], -1); dv = np.stack([-(back(yy, zz + .002) - back(yy, zz - .002)), 0 * yy, 0 * yy + .004], -1); nn = unit(np.cross(dv, du)); nn = nn * np.where(nn[:, :1] < 0, 1, -1); free = np.maximum(.0035, np.minimum(.028, -Q[..., 0] - back(Q[..., 1], Q[..., 2]))) * smooth(1.600, 1.580, Q[..., 2]); LATER.append(lambda col, rig, mats: strands(col, rig, bl.follow, 'white.helmethair', Q, {'head': 1 - w, 'chest': w}, mats['hair'], lerp(.00021, .00009, k ** 2)[None], k[None], tn[:, None], 'helmet', (e1, e1 + nn * .01), free))
# ---------------------------------------------------------------- bow
def bow():
    B, Tn = 'white.bow', 'white.bowtails'; s0 = .152
    def band(u, v): th = u * 2 * np.pi; f = .0016 * np.sin(v * 3 * np.pi + 2.5 * np.sin(th * 2)) + .0010 * np.sin(v * 7 * np.pi + th * 3); return BARM.at(s0 + (v - .5) * .034 * (1 + .12 * np.sin(th * 3)) - .010 * np.maximum(0, -np.sin(th)), th, .0172 + f * .7 + .002 * np.sin(np.pi * v))
    Plate(B, band, 'uarm*', 90, 14, 'silk', c=BARM.A + BARM.d * s0, side=-1, closed=True, roll=0)
    a = 38 * D2R; K = BARM.at(np.array(s0), np.array(a), .0165); K0 = BARM.A + BARM.d * s0; nb = unit(K - K0); dn = np.array([0, 0, -1.]); rt = unit(np.cross(dn, nb)); nb = np.cross(rt, dn)       # frame of the bow: rt sideways, nb toward us, dn down
    def fr(r, d, h): r, d, h = np.broadcast_arrays(*(np.asarray(x, float) for x in (r, d, h))); return K + rt * r[..., None] + nb * d[..., None] + dn * h[..., None]
    for g in (1, -1):
        def loop(u, v, g=g):
            q = np.sin(np.pi * u); r = .092 * q ** .72 * (1 + .05 * g); d = .031 * np.sin(2 * np.pi * u) * q ** .3 + .005; b = 2 * v - 1; w = (.0085 + .0305 * q ** .65); pin = 1 - smooth(.0, .55, q); fold = .0052 * np.cos(b * 2.5 * np.pi) * pin + .0030 * np.sin(b * 4 * np.pi + g) * (1 - q ** 2) + .0042 * np.sin(b * 1.5 * np.pi + u * 5) * q + .0016 * np.sin(b * 6.5 + u * 11 + g * 2) * q ** .5; return fr(g * r, d + fold - .012 * b * b * q, b * w + .012 * q ** 2 - .004 + .006 * np.sin(u * 2 * np.pi) * b)
        Plate(B, loop, 'uarm*', 76, 30, 'silk', c=K0, side=-1, roll=0, inner=False)
    def knot(u, v): th = u * 2 * np.pi; b = 2 * v - 1; r = .0145 * (1 - .28 * b * b) + .0010 * np.sin(th * 5 + b * 4) + .0007 * np.sin(b * 9); return fr(b * .0145 + .002 * np.sin(th), .007 + r * .95 * np.cos(th), r * 1.12 * np.sin(th))
    Plate(B, knot, 'uarm*', 40, 14, 'silk', c=K + nb * .007, side=-1, closed=True, roll=0, inner=False)
    for i, (ln, dx, w1, cut) in enumerate([(.285, -.044, .0255, .026), (.215, .034, .0240, -.024)]):
        v = np.linspace(0, 1, 60); u = np.linspace(-1, 1, 17); U, W = np.meshgrid(u, v, indexing='ij'); w = .0065 + (w1 - .0065) * smooth(0, .42, W); pin = 1 - smooth(0, .40, W); x = dx * W ** .9 + .006 * np.sin(W * 7 + i) * W; d = .010 + .012 * np.sin(np.pi * np.minimum(1, W * 1.6)) * (1 - W) + .0040 * np.sin(U * 6 + i) * pin + .0085 * np.sin(U * 2.4 + W * 6 + i * 2) * W + .0030 * np.sin(U * 5 - W * 9 + i) * W + .004 * i; h = .006 + W * (ln + cut * U); V = fr(x + U * w, d, h); O.add(Tn, V, grid_faces(17, 60, flip=True), 'silk', 'uarm*', along=np.tile(v, 17), side=-1)
# ---------------------------------------------------------------- mail under the plates
def mail():
    q = np.load(ROOT + '/assets/base/white_body.npz') if os.path.exists(ROOT + '/assets/base/white_body.npz') else None
    if q is None:
        with bpy.data.libraries.load(ROOT + '/assets/base/human_base.blend') as (f, t): t.objects = ['GEO-body_male_realistic']
        o = t.objects[0]; v = np.array([x.co for x in o.data.vertices]); v = v @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]]).T * (1.86 / 1.684); v[:, 1] -= (v[:, 1].min() + v[:, 1].max()) / 2; F = [tuple(p.vertices) for p in o.data.polygons]; bpy.data.objects.remove(o)
    keep = (v[:, 2] < 1.555) & (v[:, 2] > .075); L = v * np.where(v[:, 1:2] < 0, [1, -1, 1], 1.); g = np.where(v[:, 1] < 0, -1., 1.); sa = (L - FARM.A) @ FARM.d; keep &= ~((sa > .235) & (L[:, 1] > .3)); arm = (L[:, 1] > np.where(L[:, 2] > 1.33, .175, .2)) & (sa < .27)
    def tuck(limb, sel, lim=.93, low=.84):
        rh, z = limb.rho(L[sel]); a = limb.A + limb.d * z[:, None]; L[sel] = a + (L[sel] - a) * np.clip(1, low / rh, lim / rh)[:, None]
    lower = arm & (sa > 0) & (L[:, 2] < 1.23); tuck(FARM, lower, .92); tuck(UARM, arm & ~lower, .93); th = ~arm & (L[:, 2] < .95); st = (L - THIGH.A) @ THIGH.d; tuck(THIGH, th & (st < THIGH.L) & (L[:, 2] < .90), .93); ss = (L - SHIN.A) @ SHIN.d; tuck(SHIN, th & (st >= THIGH.L), .93)
    b = ~arm & (L[:, 2] >= .90); z = L[b, 2]; q = np.where((z > 1.15)[:, None], TORSO(z), SKIRT(z)); rh = ((np.abs(L[b, 0]) / np.where(L[b, 0] > 0, q[:, 0], q[:, 1])) ** 2.3 + (np.abs(L[b, 1]) / q[:, 2]) ** 2.3) ** (1 / 2.3); L[b, :2] *= np.minimum(1, .925 / rh)[:, None]
    v = L * np.stack([0 * g + 1, g, 0 * g + 1], -1); idx = np.cumsum(keep) - 1; F = [tuple(int(idx[i]) for i in f) for f in F if all(keep[i] for i in f)]; F = [f if len(f) == 4 else (f + (f[-1],))[:4] for f in F]; return v[keep], F
def mail_weights(o, rig, V):
    """The mail sits between the plates: at shoulder and knee it turns in steps with the helper bones, so it does not balloon when the arm goes up"""
    L = V * np.where(V[:, 1:2] < 0, [1, -1, 1], 1.); n = len(V); W = {}
    def put(b, w): W[b] = W.get(b, 0) + w
    sa = (L - UARM.A) @ UARM.d; sf = (L - FARM.A) @ FARM.d; near = np.linalg.norm(L - UARM.A - UARM.d * np.clip(sa, 0, UARM.L)[:, None], axis=1); arm = (L[:, 1] > .17) & (((L[:, 2] > 1.36) & (L[:, 1] > .18)) | ((near < .085) & (sa > .13)) | ((sf > 0) & (sf < .27) & (L[:, 1] > .25))); k = np.where(arm, 1., 0.)
    def chain(x, stops, scale):
        out = []; 
        for i in range(len(stops) + 1): lo = smooth(stops[i - 1][0], stops[i - 1][1], x) if i else 1.; hi = smooth(*stops[i], x) if i < len(stops) else 0.; out.append(scale * lo * (1 - hi))
        return out
    q = chain(sa, [(-.05, .02), (.0, .06), (.05, .12), (.27, .335)], k)
    for b, w in zip(('chest', 'pauld*', 'rerebrace*', 'uarm*'), q[:4]): put(b, w)
    e = chain(sf, [(-.02, .02), (.02, .05), (.20, .27)], q[4]); [put(b, w) for b, w in zip(('uarm*', 'couter*', 'farm*', 'hand*'), e)]
    z = L[:, 2]; t = 1 - k; leg = smooth(1.0, .86, z - .10 * smooth(.02, -.10, L[:, 0]) - .12 * smooth(.05, .0, L[:, 1])); put('chest', t * smooth(1.16, 1.27, z)); put('spine', t * smooth(1.06, 1.16, z) * (1 - smooth(1.16, 1.27, z))); body = t * (1 - smooth(1.06, 1.16, z)); put('pelvis', body * (1 - leg)); body = body * leg
    put('tasset*', body * (1 - smooth(.93, .82, z))); body = body * smooth(.93, .82, z); st = (L - THIGH.A) @ THIGH.d; g = chain(st, [(.38, .44), (.445, .50), (.80, .90)], body); [put(b, w) for b, w in zip(('thigh*', 'poleyn*', 'shin*', 'foot*'), g)]; o.vertex_groups.clear(); G = {}
    for b, w in W.items():
        for s, m in (('.L', V[:, 1] >= 0), ('.R', V[:, 1] < 0)) if b.endswith('*') else (('', np.ones(n, bool)),):
            h = o.vertex_groups.new(name=b.replace('*', s)); [h.add([int(i)], float(w[i]), 'REPLACE') for i in np.nonzero(m & (w > .004))[0]]
    bl.follow(o, rig)
def voider(col, rig, mat):
    """Mail in the armholes"""
    z = np.concatenate([np.linspace(1.327, 1.555, 37)]); th = arm_edge(z) * D2R; fr = ring(TORSO, z, th, -.004); bk = ring(TORSO, z[::-1], np.pi - th[::-1], -.004); L = np.concatenate([fr, bk[1:-1]]); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([L, L[:1]]), axis=0), axis=1))]); q = np.linspace(0, s[-1], 81)[:-1]; C = np.concatenate([L, L[:1]]); L = np.stack([np.interp(q, s, C[:, k]) for k in range(3)], 1)      # from the armpit up the front, over the shoulder, down the back
    k = q / s[-1]; B = UARM.at(.175, -np.pi / 2 + k * 2 * np.pi, -.0055 + .002 * np.cos(k * 2 * np.pi)); o = kit.voider('white.voider', L, B, col, rig, mat, bl.follow, sag=(.018 - .030 * np.cos(k * 2 * np.pi)) * 1. - .006, attrs=(('mudw', .30), ('ao', .75))); o['mud'] = 0.; return o
def attributes(o, name, x): a = o.data.attributes.new(name, 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(x, np.float32))
SPLASH = [(-.070, 1.335, .046, .075, .46, 1), (-.045, 1.255, .030, .060, .28, 1), (.115, 1.30, .030, .035, .30, 1), (-.10, .985, .06, .045, .34, 1), (.10, .915, .05, .035, .30, 1), (-.125, .68, .05, .085, .42, 1), (.11, .64, .045, .06, .30, 1), (-.095, 1.665, .042, .050, .50, 1), (.05, 1.625, .030, .030, .30, 1), (-.07, 1.80, .025, .020, .26, 1), (-.205, 1.47, .035, .035, .32, 1), (-.155, 1.24, .05, .055, .24, 1), (-.17, .93, .05, .05, .26, 1), (-.10, 1.83, .035, .025, .30, 1)]      # on the front: y, z, half sizes, how much
def mudfn(V, N):
    """Where the mud sits after falling on the back (rest place and direction): .15 clean .. .5 half .. .9 caked. Back, seat, elbows, backs of the legs and of the helmet are caked, the front stays bright with splashes, legs muddy from the knees down"""
    x, y, z = V.T; b = smooth(-.08, .75, -N[:, 0]); body = np.abs(y) < np.where(z > 1.3, .19, .27); rear = np.interp(z, [.0, .20, .45, .55, .80, .88, 1.06, 1.15, 1.25, 1.45, 1.58, 1.62, 1.72, 1.84, 1.95], [.95, .80, .70, .52, .68, .86, .84, .48, .58, .68, .46, .60, .68, .58, .30]); front = np.interp(z, [.0, .06, .12, .30, .48, .60, .75, .95, 1.2, 1.6], [.97, .92, .84, .66, .60, .39, .29, .26, .21, .18])
    w = lerp(front, rear, b); w = w + .22 * smooth(.45, .75, np.abs(N[:, 1])) * (y < 0) * smooth(.84, .95, z) * smooth(1.42, 1.28, z) * body * (1 - b)
    for sy, sz, ry, rz, k, _ in SPLASH: d = ((y - sy) / ry) ** 2 + ((z - sz) / rz) ** 2; w = w + k * np.exp(-d) * (N[:, 0] > -.1)
    arm = ~body & (z > .80); w = np.where(arm, lerp(.22, .56, b) + .32 * smooth(1.02, .92, z) + .16 * np.exp(-((z - 1.20) / .06) ** 2), w); return w
def main():
    bpy.ops.wm.read_factory_settings(use_empty=True); col = bl.coll('white'); rig = bl.armature(skel.WHITE, col)
    LATER.clear()
    for part in (cuirass, gorget, skirt, belt, shoulder, arm_lames, elbow, hand, leg, foot, helmet, plume, helmet_hair, bow): part()
    mats = white_mat.all_(); parts = {'white.helmet': 'helmet', 'white.visor': 'helmet', 'white.helmetmail': 'helmet', 'white.bow': 'bow', 'white.bowtails': 'bow'}
    made = build(col, rig, mats, bl.follow, '--quick' not in sys.argv, mudfn, parts)
    thumbs.switch(made['white.thumb'], rig, False); thumbs.switch(made['white.thumbshut'], rig, True)
    for f in LATER: f(col, rig, mats)
    V, F = mail(); o = bl.mesh('white.mail', V, F, col, mats['mail']); mail_weights(o, rig, V); o.modifiers[0].use_deform_preserve_volume = True; n = np.empty(len(V) * 3); o.data.vertex_normals.foreach_get('vector', n); a = o.data.attributes.new('rest', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', V.astype(np.float32).ravel()); attributes(o, 'mudw', np.clip(mudfn(V, n.reshape(-1, 3)), 0, 1.3)); attributes(o, 'ao', np.full(len(V), .8)); o['mud'] = 0.
    voider(col, rig, mats['mail'])
    import white_mud; white_mud.lay(col, rig, mats)                                   # where the mud sits, its coat and lumps
    print('faces', sum(len(o.data.polygons) for o in col.all_objects if o.type == 'MESH')); bl.save(*(('../work/mud', 'white_new') if '--test' in sys.argv else ('actors', 'white')))
if __name__ == '__main__':
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); os._exit(1)
