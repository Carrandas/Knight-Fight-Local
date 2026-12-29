"""The knights on horseback in the quiet shots (owner: calm): 1 3 4 5 6 7 14 16 17 18 19.
Rider: a man who sits. The pelvis goes with the saddle, the spine absorbs, the head stays quiet; feet in the stirrups; the left hand has reins and shield. Every shot adds its own action on top.
All small vectors named "seat" are metres from the pelvis joint: forward, left, up (the rider's own directions)."""
from common import *
from skel import *
import horse_motion as hm

X, Y, Z = np.eye(3)
def E(yaw=0., pitch=0., roll=0.): return rot('z', yaw) @ rot('y', pitch) @ rot('x', roll)      # pitch + = nose down / lean forward, roll + = leans to his right, yaw + = to his left
def mv(R, v): return (R @ np.asarray(v, float)[..., None])[..., 0]
def smooth(x, s):
    """Gaussian smoothing along the rows (s in frames); ends go on in a straight line"""
    x = np.asarray(x, float); n = int(3 * s) + 1; k = np.exp(-.5 * (np.arange(-n, n + 1) / s) ** 2); k /= k.sum(); one = x.ndim == 1; x = x[:, None] if one else x; i = np.arange(1, n + 1); m = min(4, len(x) - 1)
    a = x[0] - i[::-1, None] * (x[m] - x[0]) / m; b = x[-1] + i[:, None] * (x[-1] - x[-1 - m]) / m; y = np.concatenate([a, x, b]); y = np.stack([np.convolve(y[:, j], k, 'valid') for j in range(y.shape[1])], 1); return y[:, 0] if one else y
def flow(t, pts):
    """Curve through (time, value[, speed]); without a given speed it takes the mean slope. For hands and weapons that must arrive with a certain speed."""
    ts = np.array([p[0] for p in pts], float); v = np.array([p[1] for p in pts], float); v = v.reshape(len(v), -1); n = len(v); m = np.zeros_like(v)
    for i in range(n):
        if len(pts[i]) > 2 and pts[i][2] is not None: m[i] = pts[i][2]
        elif 0 < i < n - 1: m[i] = (v[i + 1] - v[i - 1]) / (ts[i + 1] - ts[i - 1])
    t = np.clip(t, ts[0], ts[-1]); i = np.clip(np.searchsorted(ts, t, side='right') - 1, 0, n - 2); h = (ts[i + 1] - ts[i])[:, None]; k = (t - ts[i])[:, None] / h
    r = (1 + 2 * k) * (1 - k) ** 2 * v[i] + k * (1 - k) ** 2 * h * m[i] + k * k * (3 - 2 * k) * v[i + 1] + k * k * (k - 1) * h * m[i + 1]; return r[:, 0] if np.ndim(pts[0][1]) == 0 else r
def blinks(t, *at):
    b = 0 * t
    for a in at: b = np.maximum(b, np.interp(t - a, [-.05, 0, .045, .09, .17, .23], [0, .85, 1, .7, .15, 0]))
    return b

# ---------- hands ----------
def handgeo(sk, s):
    """In the hand's own axes: where a held grip lies, its direction (toward the thumb), the finger direction, the thumb's turning axis"""
    g = 1 if s == '.L' else -1; d = sk.rest['fing1' + s] - sk.rest['hand' + s]; u = unit(d); palm = np.array([0, -g, 0.]); palm = unit(palm - palm @ u * u); ax = unit(X - .6 * (X @ u) * u); return d * .9 + palm * .022, ax, u, unit(sk.rest['thumb2' + s] - sk.rest['thumb1' + s])
def fist(p, s, close=1.):
    """Fingers round a grip: 0 open and slightly bent, 1 closed"""
    q = -1 if s == '.L' else 1; _, ax, u, th = handgeo(p.sk, s); c = np.broadcast_to(np.asarray(close, float), (p.F,))
    for b, a0, a1 in (('fing1', .25, 1.25), ('fing2', .3, 1.45), ('fing3', .2, .9)): p.L[b + s] = rot(ax, q * (a0 + (a1 - a0) * c))
    axis = unit(np.cross(th, [0, q, 0.])); p.L['thumb1' + s] = rot(axis, (.15 + .55 * c)); p.L['thumb2' + s] = rot(axis, (.1 + .75 * c))
def ease_wrist(R, u, f, free=.70, most=1.25):
    """A wrist bends about 80 degrees at most: turns the hand toward the forearm f where it would be bent too far (the grip then lies slanting in the fist)"""
    d = mv(R, u); a = np.arccos(np.clip(np.sum(d * f, -1), -1, 1)); want = np.where(a > free, free + (most - free) * np.tanh((a - free) / (most - free) * .8), a); ax = np.cross(d, f); n = np.linalg.norm(ax, axis=-1, keepdims=True); ax = np.where(n > 1e-4, ax / np.maximum(n, 1e-9), Z)
    K = np.zeros(ax.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -ax[..., 2], ax[..., 1], ax[..., 2], -ax[..., 0], -ax[..., 1], ax[..., 0]; q = (a - want)[..., None, None]; return (np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)) @ R
def cup(p, s, point, inward, up, pole, close=.85):
    """Holds an edge or bowl at `point`: palm toward `inward`, fingers on from the forearm and a little along `up`"""
    G, ax, u, _ = handgeo(p.sk, s); g = 1 if s == '.L' else -1; B = frame_from(u, np.array([0, -g, 0.])).T; f = unit(point - p.P['uarm' + s])
    for _ in range(6): q = unit(f + .5 * up); n = unit(inward); x = unit(q - .75 * np.sum(q * n, -1, keepdims=True) * n); R = ease_wrist(frame_from(x, n) @ B, u, f); miss = p.ik('uarm' + s, 'farm' + s, 'hand' + s, point - mv(R, G), pole); f = unit(p.P['hand' + s] - p.P['farm' + s])
    p.world('hand' + s, R); fist(p, s, close); p.fk(); return miss
def hold(p, s, point, axis, pole, along=None, w=1., close=1., firm=3.):
    """The closed hand has `point` in its fist, the grip running along `axis` toward the thumb. The wrist takes the most natural turn (or fingers toward `along`). w blends from the arm's present pose."""
    G, ax, u, _ = handgeo(p.sk, s); B = frame_from(ax, -u).T; old = (p.L['uarm' + s].copy(), p.L['farm' + s].copy(), p.L['hand' + s].copy()); f = unit(point - p.P['uarm' + s]); axis = np.broadcast_to(unit(axis), (p.F, 3))
    for _ in range(9):
        q = f if along is None else unit(f + firm * unit(along)); R = ease_wrist(frame_from(axis, -q) @ B, u, f); miss = p.ik('uarm' + s, 'farm' + s, 'hand' + s, point - mv(R, G), pole); f = unit(f + unit(p.P['hand' + s] - p.P['farm' + s]))
    p.world('hand' + s, R)
    if np.ndim(w) or w < 1:
        for b, o in zip(('uarm', 'farm', 'hand'), old): p.L[b + s] = slerp(o, p.L[b + s], np.broadcast_to(w, (p.F,)))
    fist(p, s, close); p.fk(); return miss
def grip(p, s): return p.point('hand' + s, handgeo(p.sk, s)[0])

def darts(t, seed, size=1.):
    """Small jumps of resting eyes (radians, left and down): every .2 to .55 s to another spot, there within two frames"""
    q = np.random.default_rng(900 + seed); y = np.zeros((len(t), 2)); a, old = -.4 + .2 * q.random(), np.zeros(2)
    while a < t[-1]: new = q.normal(0, 1, 2) * [.040, .018]; y += (new - old) * ease((t - a) / .06)[:, None]; old = new; a += .20 + .35 * q.random()
    return y * size
class Rider:
    """r = Rider(T, 'white'); set r.chest, r.pelvis (yaw, pitch, roll arrays), r.look(...), then r.sit(); then arms; then r.done()"""
    def __init__(r, T, name, breath=.28, deep=1., seed=0):
        r.T, r.name = T, name; r.t = t = T.t; r.F = T.F; r.sk = ACTORS[name]; r.horse = T.poses[name + 'Horse']; r.big = name == 'dark'; r.S = S = hm.saddle(r.horse); r.at = S[:, :3, 3]
        f = smooth(S[:, :3, 0], 3); f[:, 2] = 0; r.H = frame_from(unit(f), Z); r.f, r.l = r.H[:, :, 0], r.H[:, :, 1]; r.v = np.gradient(smooth(r.at, 3.5), t, axis=0); r.acc = np.sum(np.gradient(r.v, t, axis=0) * r.f, -1); bump = r.at[:, 2] - smooth(r.at[:, 2], 7); r.bump = smooth(bump, 1)
        z = 0 * t; r.pelvis, r.chest, r.head = [z, z, z], [z, z, z], [z, z, z]; r.shift = np.zeros((r.F, 3)); r.eyes = (z, z); r.clav = {'.L': (z, z), '.R': (z, z)}; r.seed = seed + (50 if r.big else 0); ph = 2 * np.pi * (t * breath + .13 * r.seed); r.air = deep * (np.sin(ph) + .25 * np.sin(2 * ph + .6)); r.visor = None; r.miss = {}; r.gait = 0.; r.sway = z; r.lid = z
        T.par(name, 'mud', 0) if name == 'white' else None
    def seat(r, v): return r.at + mv(r.H, v)
    def out(r, v): return mv(r.H, v)
    def look(r, keys, chest=.18, head=.82, quick=.42, most=1.25, lead=.13, late=.17, dart=1.):
        """keys: (time, target): a world point (3,) or (F,3), or ('to', yaw, pitch). The eyes jump first (with small jumps of their own while they rest), the head follows after `lead`, the chest gives a little after another `late`, more slowly."""
        o = r.seat([.02, 0, .70 if r.big else .66]); A = []
        for a, q in keys:
            if isinstance(q, tuple): y, e = np.full(r.F, float(q[1])), np.full(r.F, float(q[2]))
            else: d = np.einsum('fji,fj->fi', r.H, q - o); y = np.arctan2(d[:, 1], d[:, 0]); e = -np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))
            A.append((a, y, e))
        def mix(dt, after):
            y, e = A[0][1], A[0][2]
            for a, y1, e1 in A[1:]: k = ease((r.t - a - after) / dt); y = y + (y1 - y) * k; e = e + (e1 - e) * k
            return y, e
        ey, ee = mix(.085, 0); hy, he = mix(quick, lead); hy, he = spring(np.stack([hy, he], 1), 2.6, .62).T; cy, _ = mix(quick * 1.35, lead + late); cy = spring(cy, 1.7, .6); j = darts(r.t, r.seed + 31) * dart
        r.chest = [r.chest[0] + cy * chest, r.chest[1], r.chest[2]]; r.head = [r.head[0] + np.clip(hy * head, -most, most), r.head[1] + he * .85, r.head[2] - .10 * hy]; r.eyes = (ey + j[:, 0], ee + j[:, 1]); return r
    def weight(r, w):
        """Shifts his weight in the saddle: w = 1 to his right, -1 to his left. The pelvis tips and slides, the trunk bends back over it a little later, the shoulders level out last"""
        a, b, c = spring(w, 1.5, .55), spring(w, 1.05, .5), spring(w, .85, .5); r.pelvis[2] = r.pelvis[2] + .060 * a; r.pelvis[0] = r.pelvis[0] - .03 * a; r.shift[:, 1] -= .022 * a; r.chest[2] = r.chest[2] - .050 * b + .015 * a; r.head[2] = r.head[2] + .02 * c; r.clav['.R'] = (r.clav['.R'][0] - .035 * b, r.clav['.R'][1]); r.clav['.L'] = (r.clav['.L'][0] + .03 * b, r.clav['.L'][1])
    def sit(r, slump=.0):
        t = r.t; p = r.p = Pose(r.sk, r.F); D = np.swapaxes(r.H, -1, -2) @ r.S[:, :3, :3]; I = np.broadcast_to(np.eye(3), D.shape); n = lambda k, f: noise(t, 11 * r.seed + k, f)
        lean = spring(np.clip(-r.acc, -9, 9) * .045, 1.25, .38); give = spring(r.bump, 2.2, .3); tip = D[:, 2, 1] - smooth(D[:, 2, 1], 8); al = np.sum(np.gradient(np.gradient(smooth(r.at, 1.6), t, axis=0), t, axis=0) * r.l, -1); side = spring(np.clip(al, -6, 6) * .020, 1.35, .38); over = spring(D[:, 2, 1], 1.5, .42); twist = spring(D[:, 1, 0], 1.3, .45); g1, g2, g3 = r.gait * spring(r.bump, 1.7, .32) * 3.2, r.gait * spring(tip, 1.5, .4), r.gait * spring(np.roll(r.bump, 3), 1.4, .35) * 3.         # braking throws him forward, he settles; the spine gives with the horse's back
        py, pp, pr = r.pelvis; p.root(r.at + mv(r.H, r.shift), r.H @ slerp(I, D, np.full(r.F, .85)) @ E(py, pp - .06 + lean * .25 - 1.2 * give, pr + .012 * n(1, .23)))
        cy, cp, cr = r.chest; C = r.H @ slerp(I, D, np.full(r.F, .22)) @ E(cy + .35 * twist + .8 * g2 + .014 * n(2, .3), cp + slump + .03 + lean + 1.6 * give + g1 - .017 * r.air + .006 * n(3, .27), cr - .9 * g2 + side - .45 * over + .015 * n(4, .21)); r.C = C; p.world('chest', C); p.world('spine', slerp(p.R['pelvis'], C, np.full(r.F, .5))); p.world('chest', C)
        for s, g in (('.L', 1), ('.R', -1)): up, fw = r.clav[s]; p.turn('clav' + s, rot('x', g * (up + .030 * r.air + .02)) @ rot('z', -g * fw * 1.))
        hy, hp, hr = r.head; Q = r.H @ E(hy + .010 * n(5, .35), hp + .25 * lean + .02 + g3 - .009 * r.air + .009 * n(6, .3), hr + .30 * np.roll(side, 2) - .12 * over + .007 * n(7, .26)); p.world('neck', slerp(C, Q, np.full(r.F, .45))); p.world('head', Q)
        # eyes: what the head has not turned yet
        d = lambda a, b: (a - b) / .5; ey, ee = d(r.eyes[0], hy), d(r.eyes[1], hp); r.face(**{'look_' + k: .85 * np.tanh(clamp(v, 0, 3) / .85) for k, v in (('l', ey), ('r', -ey), ('d', ee), ('u', -ee))})
        for s, g in (('.L', 1), ('.R', -1)):
            st = hm.stirrup(r.horse, s); R = r.H @ E(g * .13, -.20, 0) ; toe = r.sk.rest['toe' + s] - r.sk.rest['foot' + s]; r.miss['leg' + s] = p.ik('thigh' + s, 'shin' + s, 'foot' + s, st + [0, 0, .035] - mv(R, toe), r.out([1, g * .85, .12])); p.world('foot' + s, R)
        if r.visor is not None: p.turn('visor', rot('y', -1.4 * r.visor))
        return p
    def reins(r, base=None, yaw=.56, pull=.35, tug=None, turn=0.):
        """Left hand with the reins, forearm behind the shield. The horse's head pulls at it."""
        base = np.array([.37, .49, .14] if r.big else [.35, .40, .20]) if base is None else np.asarray(base, float); h = np.einsum('fji,fj->fi', r.H, r.horse.P['head'] - r.at); h = np.clip(h - np.median(h, axis=0), -.4, .4) * pull * [1, .3, .3]; h = spring(h, 3, .55); M = slerp(r.H, r.C, np.full(r.F, .55))
        base = base if tug is None else base + tug
        g = r.at + mv(M, base + h * .4 + np.stack([.0 * r.t, .0 * r.t, .004 * r.air], 1)); a = spring(np.stack([r.acc * .012, r.bump * 2], 1), 2.4, .3); R = M @ E(yaw + turn + .012 * noise(r.t, r.seed + 9, .3), -.17 + np.clip(a[:, 0], -.2, .2), .05 + .5 * a[:, 1]); r.shieldR = R
        r.miss['L'] = hold(r.p, '.L', g, R[:, :, 2], r.out([-.6, .5, -.65])); g = grip(r.p, '.L'); r.T.prop('shield_' + r.name[0], mat4(R, g)); return g
    def thigh(r, u=.55, up=.125, w=1., close=.35):
        """Right hand resting on the thigh"""
        p = r.p; a, b = p.P['thigh.R'], p.P['shin.R']; q = a + (b - a) * u + [0, 0, up] + r.out([0, .0, 0]); r.miss['R'] = hold(p, '.R', q, r.out([.35, .9, -.1]), r.out([-.5, -.8, -.3]), along=r.out([.85, .25, -.45]), w=w, close=close); return q
    def lance(r, prop=None, tilt=.24, base=None, w=1., show=True):
        """Lance upright, butt on the right thigh; a long pole that answers late to every movement"""
        o, d = r.upright(tilt, base); r.pole(o, d, 0., w); g = grip(r.p, '.R'); r.T.prop(prop or 'lance_' + r.name[0], mat4(frame_from(d, -r.f), g if np.ndim(w) == 0 and w == 1 else o), show); return o, d
    def upright(r, tilt=.24, base=None):
        base = np.array([.13, -.35, -.05] if r.big else [.12, -.30, -.07]) if base is None else np.asarray(base, float); a = spring(np.stack([np.clip(r.acc, -8, 8) * -.022, r.bump * -1.1], 1), .9, .28); d = r.out(np.stack([np.sin(tilt + a[:, 0] + a[:, 1] + .010 * noise(r.t, r.seed + 21, .33)), -.05 + .012 * noise(r.t, r.seed + 22, .29), 0 * r.t + .97], 1)); d = unit(d)
        o = r.at + mv(slerp(r.H, r.S[:, :3, :3], np.full(r.F, .6)), base) + d * .40; return o, d
    def pole(r, o, d, along=0., w=1., elbow=(-.5, -.38, -.85), close=1., fingers=None): r.miss['R'] = hold(r.p, '.R', o + d * np.asarray(along, float).reshape(-1, 1), d, r.out(elbow), w=w, close=close, along=None if fingers is None else r.out(fingers), firm=.8)
    def face(r, **k):
        """Shape keys; nothing in a face stands quite still, and the upper lid follows the eyes down"""
        if 'blink' in k: k['blink'] = np.maximum(k['blink'], .28 * np.asarray(r.T.d.get(f'n/{r.name}/sk_look_d', 0 * r.t)))
        for i, (n, v) in enumerate(k.items()): v = np.broadcast_to(np.asarray(v, float), (r.F,)); r.T.par(r.name, 'sk_' + n, clamp(v if n[:4] == 'look' or n == 'blink' else v * (1 + .16 * noise(r.t, r.seed * 7 + i, .9))))
    def done(r): r.T.actor(r.name, r.p); r.T.par(r.name, 'show_helmet', getattr(r, 'helmet', 1.)); return r.p
    def say(r, t, kind, bone='head', strength=1., **k): i = int(np.clip(round(t * FPS) + 1, 0, r.F - 1)); r.T.event(t, kind, r.p.P[bone][i], strength, actor=r.name, **k)

def clear(T):
    for k in [k for k in T.d if k[2:].split('#')[0] in ('lance_w', 'lance_d', 'stub_w', 'stub_d', 'shield_w', 'shield_d', 'helmet_d') and k[0] in 'pv']: del T.d[k]
def lady(T): return staged_pos(T.n, 'lady.head') + [0, 0, .08]
def breaths(r, first, every, n, s=.5): [r.say(first + i * every, 'breath', 'head', s) for i in range(n) if first + i * every < r.t[-1]]

# ---------- Dark without helmet, helmet on his thigh (1, 3, 4 far away; 5 near) ----------
RIM = np.array([.07, -.15, -.066])            # where his hand has the rim, from the head joint (helmet's own axes)
RIMIN = unit([-.45, .85, .2])                 # from there to the middle of the helmet
def on_thigh(r): return r.seat([.27, -.27, .10]), r.H @ E(-.25, .12, .10)
FOE = {'white': np.array([38, 1.05, 2.55]), 'dark': np.array([-38, -1.05, 2.4])}          # where the other man's face is
def lung(t, *p): return spline(t, list(p))                # breath: -1 out, 1 full
def bare(T, seed=0):
    r = Rider(T, 'dark', .24, 1.2, seed); r.helmet = 0.; r.look([(0, np.array([-38, -1.05, 2.4]) if T.n > 5 else np.array([-1.4, 9.3, 2.4]))]); r.sit(.03); r.reins(); P, R = on_thigh(r); cup(r.p, '.R', P + mv(R, RIM), mv(R, RIMIN), R[:, :, 2], r.out([-.6, -.8, -.4])); T.prop('helmet_d', mat4(R, P)); r.face(brow_down=.6, press=.3); r.done(); return r

# ---------- shots ----------
def s1(T):
    """Sits and waits: looks down at the horse's neck, takes up the rein; the horse shifts a leg and he gives with it; the eyes go up to her, then the head, he draws breath and grows, smiles, and the arm begins to rise toward her (3 goes on from there)"""
    clear(T); bare(T); t = T.t; r = Rider(T, 'white', .27); r.helmet = 0.; rein = bump_(t, .44, .72, .84, 1.25); arm = .42 * ease((t - 2.35) / .95); tall = ease((t - 1.95) / .55)
    r.air = 1.9 * lung(t, (-.1, .3), (.40, -.8), (.95, .7), (1.55, -.9), (2.25, 1.1), (2.6, .9), (3.4, -.6)); r.weight(1.5 * key(t, [(.10, .7), (.85, -.2), (1.0, -.3), (1.7, .9), (2.3, .3), (3.2, -.3)]))
    r.look([(-1, ('to', .22, .42)), (.62, ('to', .02, .10)), (1.42, lady(T))], chest=.24, quick=.62, lead=.14); r.chest[1] = r.chest[1] + .07 * (1 - tall) - .02 * tall + .10 * bump_(t, .04, .40, .50, .84) - .05 * bump_(t, .60, .86, .96, 1.4); r.shift[:, 2] = .014 * tall; r.clav['.L'] = (r.clav['.L'][0] + .05 * rein, -.10 * rein); r.clav['.R'] = (r.clav['.R'][0] + .10 * arm, .05 * arm); r.sit(); r.reins(tug=np.stack([-.06 * rein, 0 * t, .05 * rein], 1), turn=.08 * rein); r.thigh()
    rest = r.p.copy(); r.miss['R'] = hold(r.p, '.R', r.seat([.30, -.60, .42]), r.out([.25, .75, .62]), r.out([-.25, -1, .10]), along=r.out([.95, .25, .1]), close=.45); r.p = rest.blend(r.p, arm)
    r.face(smile=.06 + .48 * ease((t - 1.75) / .7), brow_up=.26 * bump_(t, 1.42, 1.7, 2.0, 2.9), blink=blinks(t, .60, 1.44, 2.6)); T.par('white', 'show_bow', 0); r.done(); r.say(.72, 'armour', 'hand.L', .25)
def s3(T):
    clear(T); bare(T, 1); t = T.t; r = Rider(T, 'white', .26, .55, 2); r.helmet = 0.; arm = smooth(key(t, [(-.1, .78), (.5, 1), (2.82, 1), (3.5, 0)]), 1.8); nod = flow(t, [(2.55, 0), (2.68, -.05), (2.93, .24, 0), (3.12, .20), (3.42, .0, 0)]); her = key(t, [(-.1, [-1.42, 10.05, 2.80]), (.75, [-1.41, 9.99, 2.71]), (2.65, [-1.41, 10.01, 2.72]), (3.45, [-1.46, 10.32, 2.98])]); r.look([(-1, her)], chest=.30, head=.88, most=1.5); peek = bump_(t, 1.16, 1.24, 1.78, 1.86); r.eyes = (r.eyes[0] + .16 * peek, r.eyes[1] + .40 * peek); r.head[1] = r.head[1] + .13 * bump_(t, 1.22, 1.55, 1.86, 2.2); r.air = 1.2 * lung(t, (-.1, -.5), (.55, .7), (1.5, -.7), (2.35, .9), (3.0, -.6), (3.6, .2))
    r.head[1] = r.head[1] + nod; r.chest = [r.chest[0] - .10 * arm, r.chest[1] + .15 * nod, r.chest[2] + .24 * arm - .02 * nod]; r.pelvis[2] = .07 * arm; r.shift[:, 1] = -.035 * arm; r.shift[:, 2] = .015; r.clav['.R'] = (.12 * arm, .05 * arm); r.sit(); r.reins(); r.thigh()
    rest = r.p.copy(); drop = ease((t - 2.82) / .70); up = np.stack([.30 - .02 * drop, -.66 + .0 * t, .50 - .05 * np.sin(np.pi * drop)], 1); r.miss['R'] = hold(r.p, '.R', r.seat(up), r.out([.25, .75, .62]), r.out([-.25, -1, .10]), along=r.out([.95, .25, .1]), close=.45); r.p = rest.blend(r.p, spring(arm, 2.6, .75) if 0 else arm)
    r.face(smile=.16 + .10 * ease((t - .9) / .7) + .20 * ease((t - 2.45) / .5), brow_up=.10 + .12 * ease((t - 2.35) / .4), blink=np.maximum(blinks(t, .85, 1.18, 2.5), .10 * ease((t - 2.45) / .5))); T.par('white', 'show_bow', (t >= 1.4) * 1.); r.done(); T.own = {k: np.copy(T.d['n/white/sk_look_' + k]) for k in 'lrud'}; r.say(3.05, 'armour', 'farm.R', .35)
def s4(T):
    """Looks up at her, a breath, a smile that reaches the eyes, a small bow of the head; the eyes go to the enemy, then the head, then the shoulders; the smile dies last. A deep breath, jaw and brows close, the shield comes up a little."""
    clear(T); bare(T, 2); t = T.t; r = Rider(T, 'white', .30, 1., 3); r.helmet = 0.
    r.air = 1.25 * lung(t, (-.1, -.7), (.10, -.6), (.52, .8), (.75, .65), (1.30, -.7), (1.62, -.75), (2.10, 1.25), (2.3, 1.2), (2.7, .3)); r.weight(key(t, [(.30, -.2), (.95, .75), (1.45, .6), (2.05, -.8)]))
    r.look([(-1, lady(T)), (1.30, ('to', .05, .03))], chest=.24, quick=.58, lead=.15, late=.16); bow = flow(t, [(.80, 0, 0), (.92, -.035, 0), (1.14, .085, 0), (1.42, 0, 0)]); chin = ease((t - 1.88) / .42)
    r.head[0] = r.head[0] + .03 * key(t, [(.2, 1), (.7, 0)]); r.head[1] = r.head[1] + bow + .075 * chin + .05 * (1 - ease((t + .05) / .40)); r.head[1] = r.head[1] - .022 * bump_(t, 2.12, 2.24, 2.27, 2.44); r.head[2] = r.head[2] + .055 * ease((t - .28) / .5) * (1 - ease((t - 1.42) / .5)); r.chest[1] = r.chest[1] + .25 * bow - .045 * ease((t - 1.72) / .45) + .02 * ease((t - 2.2) / .3); r.shift[:, 2] = .012 + .014 * ease((t - 1.7) / .4)
    up = bump_(t, 1.66, 2.02, 2.08, 2.42); r.clav['.L'] = (r.clav['.L'][0] + .05 * up, .06 * up); r.clav['.R'] = (r.clav['.R'][0], -.05 * up); r.sit(-.02); r.reins(tug=np.stack([-.035 * up, 0 * t, .045 * up + .012 * ease((t - 2.1) / .3)], 1), turn=-.07 * up); r.thigh(close=.30 + .45 * bump_(t, 1.80, 2.02, 2.10, 2.5))
    sm = flow(t, [(-.1, .12, 0), (.24, .14), (.82, .60, 0), (1.32, .52), (1.86, .06), (2.05, 0, 0)]); r.face(smile=sm, brow_up=flow(t, [(-.1, .10, 0), (.12, .12), (.42, .32, 0), (1.05, .18), (1.45, 0, 0)]), brow_down=.46 * flow(t, [(1.52, 0, 0), (2.02, .85), (2.30, 1, 0)]), press=flow(t, [(1.70, 0, 0), (1.95, .34), (2.10, .16), (2.24, .52, 0), (2.38, .26), (2.50, .44, 0), (2.7, .36)]), jaw_open=.10 * bump_(t, .06, .30, .40, .72), sneer=.15 * bump_(t, 1.78, 2.05, 2.15, 2.5), worry=.10 * bump_(t, .1, .4, .7, 1.2), blink=np.maximum(blinks(t, .60, 1.36, 2.52), .30 * clamp(sm - .15) / .35 * .5 + .17 * ease((t - 1.95) / .35)))
    T.par('white', 'show_bow', 1); r.done(); r.say(.55, 'breath', 'head', .3); r.say(2.0, 'breath', 'head', .6); r.say(1.95, 'armour', 'chest', .3)
def clasp(p, s, point, n, lean, pole, tilt=.25, at=(.085, .017), fingers=(.17, .10, .07), thumb=(.094, .030, -.041), tip=.10, w=1., give=.45):
    """A hand laid on a plate. point: where the plate's edge lies in the fork of the hand (or what the palm presses on); n: outward normal of the plate there; lean: direction of the fingers along it; tilt: how far the back of the hand stands off; at: that point in the hand, metres toward the fingers and into the palm; fingers: extra bend of the three rows (arrays allowed); thumb: where its middle joint goes (along, sideways, back of the hand +), tip: how far its last joint turns in; give: how much the fingers follow the forearm, so that the wrist bends less. Returns the bend of the wrist."""
    g = 1 if s == '.L' else -1; sk = p.sk; r = sk.rest; h = r['hand' + s]; u = unit(r['fing1' + s] - h); a = unit(X - (X @ u) * u); b = np.cross(u, a); b = b if b[1] * g > 0 else -b; n = unit(n); col = lambda v: np.broadcast_to(np.asarray(v, float), (p.F,)); ti = col(tilt)[:, None]; at = np.broadcast_to(np.asarray(at, float), (p.F, 2)); old = (p.L['uarm' + s].copy(), p.L['farm' + s].copy(), p.L['hand' + s].copy()); f = 0 * lean
    for _ in range(6): d = unit(lean) + give * f; d = unit(d - np.sum(d * n, -1, keepdims=True) * n); d, k = d * np.cos(ti) + n * np.sin(ti), n * np.cos(ti) - d * np.sin(ti); R = frame_from(d, k) @ frame_from(u, b).T; p.miss = p.ik('uarm' + s, 'farm' + s, 'hand' + s, point - mv(R, u * at[:, :1] - b * at[:, 1:]), pole); f = unit(f + unit(p.P['hand' + s] - p.P['farm' + s]))
    p.world('hand' + s, R); f = unit(p.P['hand' + s] - p.P['farm' + s])
    if np.ndim(w) or w < 1:
        for q, o in zip(('uarm', 'farm', 'hand'), old): p.L[q + s] = slerp(o, p.L[q + s], col(w))
    ax = unit(np.cross(u, -b)); [p.L.__setitem__(q + s, rot(ax, col(v))) for q, v in zip(('fing1', 'fing2', 'fing3'), fingers)]; t1, t2 = r['thumb1' + s] - h, r['thumb2' + s] - h; go = u * thumb[0] + a * thumb[1] + b * thumb[2]; e0, e1 = unit(t2 - t1), unit(go - t1); q = np.cross(e0, e1); L = rot(unit(q), np.arctan2(np.linalg.norm(q), e0 @ e1)); p.L['thumb1' + s] = np.broadcast_to(L, (p.F, 3, 3)).copy(); p.L['thumb2' + s] = np.broadcast_to(rot(unit(np.cross(L.T @ u, L.T @ -b)), -tip), (p.F, 3, 3)).copy(); p.fk(); return np.arccos(np.clip(np.sum(f * d, -1), -1, 1))
GRIP5 = np.array([.084, -.107, -.053]), unit([.26, -.96, -.07]), unit([.45, .20, .85])          # on the helmet, from the head joint: rim of the right cheek plate, its outward normal, where the fingers point
PUSH5 = np.array([.045, -.090, .212]), unit([.18, -.50, .85]), unit([.90, .22, .25])            # flat hand on the right of the skull, beside the crest
def s5(T):
    """Stares; takes the weight of the helmet, swings it up from the thigh and over, tilts it on; it sticks on the brow; the flat hand goes up and drives it home, the head gives; the hand slides down to the rim, a last small tug; the closed slit looks at us"""
    clear(T); t = T.t; r = Rider(T, 'dark', .30, 1.3, 4); cam = np.array([35.75, -.27, 2.35]); up0, set_, on = .32, 1.62, 2.10; HIGH = .062
    r.air = 1.7 * lung(t, (-.1, -.2), (.30, 1), (.52, -.5), (.72, -.6), (1.0, .7), (1.75, .5), (2.05, -.2), (2.32, -1), (2.75, .5), (3.1, .1)); r.weight(key(t, [(.0, 0), (.32, .6), (.55, .8), (1.05, -.9), (1.9, -.3), (2.35, .3)])); tug = flow(t, [(on - .20, 0, 0), (on - .09, -.06, 0), (on + .035, .20, 0), (on + .17, .02), (on + .29, .045, 0), (2.44, -.01), (2.53, .055, 0), (2.68, -.012, 0), (2.85, 0, 0)]); duck = flow(t, [(1.12, 0, 0), (1.55, .13), (1.72, .16, 0), (1.88, .10), (2.25, 0, 0)]); load = flow(t, [(up0 - .24, 0, 0), (up0 + .04, .72), (up0 + .24, 1.15, 0), (1.12, .62), (1.55, .15), (2.3, 0, 0)]); lift = flow(t, [(up0 - .1, 0, 0), (.95, .5), (1.45, 1, 0), (2.08, .80), (2.70, 0, 0)])
    yank = flow(t, [(.32, 0, 0), (.44, -.18, 0), (.64, 1, 0), (.78, .45), (1.05, 0, 0)]) + .8 * flow(t, [(2.28, 0, 0), (2.38, -.25, 0), (2.54, 1, 0), (2.70, .4), (2.95, 0, 0)]); give = spring(yank, 2.2, .4)          # the horse snatches at the rein and is hauled back
    r.look([(-1, ('to', .30, .15)), (.42, FOE['dark']), (1.16, ('to', .44, .06)), (2.22, cam)], chest=.2, quick=.55, lead=.06); r.chest[1] = r.chest[1] - .07 * give; r.chest[0] = r.chest[0] + .06 * give; r.pelvis[1] = r.pelvis[1] - .05 * give; r.head[1] = r.head[1] - .03 * give; r.clav['.L'] = (r.clav['.L'][0] + .05 * clamp(yank), -.14 * yank)
    r.head[1] = r.head[1] + .04 + .08 * ease((t - .25) / .55) + duck + tug; r.head[2] = r.head[2] + .05 * load + .05 * bump_(t, .10, .42, .55, .95) - .035 * tug / .2 - .09 * bump_(t, 1.18, 1.38, 1.50, 1.74); r.chest[1] = r.chest[1] + .05 * load + .10 * duck + .30 * tug; r.chest[2] = r.chest[2] + .15 * load - .05 * bump_(t, 1.2, 1.5, 1.8, 2.4); r.pelvis[2] = r.pelvis[2] + .04 * load; r.chest[0] = r.chest[0] - .08 * load + .05 * bump_(t, 1.55, 1.92, 2.1, 2.5); r.shift[:, 1] -= .02 * load; r.clav['.R'] = (-.10 * load + .24 * lift - .5 * clamp(tug), .10 * load + .12 * lift); r.sit(.02); r.reins(pull=.6, tug=np.stack([-.075 * yank, -.01 * yank, .05 * yank], 1), turn=.09 * yank); p = r.p
    HR, HP = p.R['head'], p.P['head']; A, B = on_thigh(r); U = HR[:, :, 2]; k = lambda pts: flow(t, pts)[:, None]                       # the helmet's way: thigh, out and up, a short rest above the head, down on the brow, stuck; pushed home
    via = r.seat([.40, -.36, .50]); high = HP + U * k([(0, .325), (1.22, .325, .10), (1.31, .322, -.12), (set_ - .04, .085, -.75), (set_ + .03, HIGH, 0), (on - .10, HIGH, 0), (on - .06, HIGH - .004, -.5), (on, 0, -1.2), (3.1, 0, 0)]) + r.out([.030, -.012, 0]) * k([(0, 1), (1.36, 1, 0), (set_, .25), (on - .08, .15, 0), (on, 0, 0), (3.1, 0)])
    a = flow(t, [(up0, 0, 0), (up0 + .22, .10), (.86, .70), (1.08, 1, 0)])[:, None]; b = ease((t - .72) / .56)[:, None]; P = A + (via - A) * a; P = P + (high - P) * b + r.out([.050, -.030, .0]) * bump_(t, .90, 1.10, 1.12, 1.34)[:, None]
    R = slerp(B, r.H @ E(.10, .10, .26), a[:, 0]); R = slerp(R, HR @ E(.16, -.30, .05), b[:, 0]); R = slerp(R, HR @ E(.05, -.13, .035), ease((t - 1.28) / (set_ - 1.26))); R = slerp(R, HR, ease((t - on + .09) / .09)); done = t >= on; P = np.where(done[:, None], HP, P); R = np.where(done[:, None, None], HR, R); r.helmet = done * 1.; T.prop('helmet_d', mat4(R, P), ~done)
    # the hand: rim of the cheek plate - flat on the skull - rim again - thigh
    go, come = ease((t - set_ - .02) / .30), ease((t - 2.17) / .28); m = go * (1 - come); off = (.055 * np.sin(np.pi * go) + .030 * np.sin(np.pi * come)) + .004 * m; q = [x + (y - x) * m[:, None] for x, y in zip((*GRIP5[:2], key(t, [(.3, GRIP5[2]), (.95, [.15, .22, .95]), (1.25, [-.25, .25, .95]), (1.6, [-.05, .10, 1])])), PUSH5)]; n = unit(q[1]); shut_ = np.maximum(1 - ease((t - set_ + .02) / .10), ease((t - 2.40) / .08) * (1 - ease((t - 2.55) / .09))); flat = bump_(t, 1.86, 1.96, 2.16, 2.26); lerp = lambda x, y: x + (y - x) * m
    pole = r.out(key(t, [(up0, [-.6, -.7, -.4]), (1.05, [-.10, -.85, -.60]), (1.30, [.0, -.80, -.75]), (1.6, [.05, -.65, -.90]), (2.02, [-.35, -1, -.28]), (2.42, [.08, -.88, -.66]), (2.9, [-.35, -1, -.25])])); away = ease((t - 2.55) / .52)[:, None]; clear_ = r.seat([.47, -.40, .20]); point = P + mv(R, q[0] + n * off[:, None]); point = point + (clear_ - point) * away + r.out([.05, -.06, 0]) * (4 * away * (1 - away)); way = lambda pole: clasp(p, '.R', point, unit(mv(R, n) + (r.out([.25, -.3, .9]) - mv(R, n)) * away), unit(mv(R, unit(q[2])) + (r.out([.85, .3, -.3]) - mv(R, unit(q[2]))) * away), pole, tilt=lerp(.25, .02) - .20 * (1 - shut_) * (1 - m), at=np.stack([lerp(.085, .080), lerp(.017, .020)], 1), fingers=(lerp(.13, .16) * np.maximum(shut_, flat) + .04 + .14 * (1 - ease((t - .90) / .32)), lerp(.02, .24) * np.maximum(shut_, flat) + .02, lerp(-.03, .22) * np.maximum(shut_, flat) + .02)); way(pole); el = np.einsum('fji,fj->fi', r.H, p.P['farm.R'] - r.at); bend = way(r.seat(smooth(el, 3.2)) - p.P['uarm.R'])          # second time with a calm elbow
    r.bend5 = bend; r.miss['R'] = p.miss
    keep = p.copy(); back = ease((t - 2.78) / .55); r.thigh(close=.30); w = r.p; keep.blend(w, back); r.p = keep; r.p.fk()
    chew = clamp(np.sin(2 * np.pi * 2.6 * (t - .02))) * bump_(t, -.05, .05, .50, .72); r.face(brow_down=.62 + .24 * ease((t - .40) / .35) - .10 * bump_(t, .72, .85, 1.0, 1.3), wide=.06, blink=.12 + .10 * ease((t - .35) / .3), press=.18 + .42 * chew + .18 * bump_(t, .66, .84, 1.2, 1.5), jaw_open=.10 * clamp(-np.sin(2 * np.pi * 2.6 * (t - .02))) * bump_(t, -.05, .05, .50, .72), sneer=.14 + .40 * flow(t, [(.30, 0, 0), (.46, 1, 0), (.75, .35), (1.2, .1, 0)]), look_u=.25 * ease((t - .3) / .5)); r.done(); r.say(2.0, 'armour', 'hand.R', .3); r.say(2.48, 'armour', 'hand.R', .3); r.say(up0 + .02, 'grab', 'hand.R', .5); r.say(.95, 'armour', 'uarm.R', .4); r.say(set_ + .06, 'armour', 'head', .5); r.say(on, 'clang', 'head', 1., what='helmet'); r.say(.45, 'snort', 'head', .8)
def bump_(t, a, b, c, d): return ease((t - a) / (b - a)) * (1 - ease((t - c) / (d - c)))
def shut(t, at, k=.15):
    """Visor falls shut at `at`: 1 up, 0 closed, with one small bounce"""
    return np.where(t < at - k, 1., np.where(t < at, 1 - clamp((t - at + k) / k) ** 2.0, .075 * np.exp(-(t - at) / .06) * np.abs(np.sin((t - at) * 30))))
def dropnod(t, at): return flow(t, [(at - .46, 0, 0), (at - .19, -.17, 0), (at - .02, .22), (at + .06, .33, 0), (at + .20, .10), (at + .33, -.03, 0), (at + .52, 0, 0)])
def s6(T):
    """The horse does not want to stop: two pulls at the rein, he sits deep. He rolls the right shoulder under the lance, breathes out, narrows his eyes, throws the visor shut with a nod and settles"""
    clear(T); bare_or_wait(T, 'dark', 5); t = T.t; r = Rider(T, 'white', .42, 1.2, 6); r.gait = .8; n = dropnod(t, 1.50) * 1.12; rein = flow(t, [(.18, 0, 0), (.42, 1, 0), (.62, .35, 0), (.84, .85, 0), (1.12, .10), (1.3, 0, 0)]); roll = flow(t, [(.80, 0, 0), (1.00, 1, 0), (1.24, -.30, 0), (1.42, 0, 0)]); back = flow(t, [(.86, 0, 0), (1.10, 1, 0), (1.36, 0, 0)]); done = ease((t - 1.62) / .24)
    r.air = 1.3 * lung(t, (-.1, 0), (.4, .9), (.8, .7), (1.12, -.9), (1.35, .5), (1.62, .7), (1.95, -.6)); r.look([(-1, ('to', .06, .16)), (.52, FOE['white'])], quick=.4); r.weight(key(t, [(.4, 0), (.95, -.9), (1.45, .5)]))
    r.head[1] = r.head[1] - .04 + n + .05 * rein; r.head[2] = r.head[2] + .05 * roll; r.pelvis[1] = r.pelvis[1] - .10 * rein; r.shift[:, 2] = -.008 * rein; r.chest[1] = r.chest[1] - .11 * spring(rein, 2.4, .5) + .26 * n - .02 * done; r.chest[2] = r.chest[2] - .07 * roll; r.chest[0] = r.chest[0] - .08 * back + .05 * rein; r.clav['.R'] = (r.clav['.R'][0] + .20 * roll - .04 * done, -.20 * back); r.clav['.L'] = (r.clav['.L'][0] + .05 * rein, -.16 * rein); r.visor = shut(t, 1.50); r.sit()
    r.reins(tug=np.stack([-.085 * rein, -.01 * rein, .055 * rein - .02 * done], 1), turn=.10 * rein); r.lance(tilt=.24 + .035 * roll - .06 * rein + .05 * n, base=np.stack([.12 - .02 * back, -.30 - .012 * roll, -.07 + .022 * roll], 1))
    r.face(brow_down=.18 + .10 * rein + .38 * ease((t - 1.0) / .35), press=.30 * clamp(rein), jaw_open=.30 * bump_(t, .84, 1.06, 1.12, 1.34), sneer=.10 * ease((t - 1.1) / .25), blink=np.maximum(blinks(t, .50), .30 * ease((t - 1.02) / .3))); r.done()
    r.say(1.50, 'visor', 'head', 1.); r.say(1.06, 'breath', 'head', .8); r.say(.42, 'armour', 'chest', .4); r.say(1.24, 'armour', 'uarm.R', .5)
def bare_or_wait(T, name, seed, lance=True, visor=None):
    r = Rider(T, name, .26, 1.1, seed); r.look([(-1, np.array([-38, -1.05, 2.5] if name == 'dark' else [38, 1.05, 2.6]))]); r.visor = visor; r.sit(); r.reins(); r.lance() if lance else r.thigh(); r.done(); return r
def s7(T):
    """The horse tosses its head and pulls him forward by the rein; he looks down at it, jerks it back, sits deep; at the second toss he does not give way, jerks harder; then the slit rises to the enemy again"""
    clear(T); bare_or_wait(T, 'white', 7); t = T.t; r = Rider(T, 'dark', .34, 1.4, 8); q = r.horse.R['head'][:, 2, 0] * .22 + r.horse.P['head'][:, 2]; q = q - q[0]; toss = np.clip(spring(q, 3, .5), -.12, .26) * (1 - .45 * ease((t - .72) / .2)); late = spring(toss, 1.7, .4)
    one, two = flow(t, [(.42, 0, 0), (.50, -.15, 0), (.64, 1, 0), (.78, .55), (.98, 0, 0)]), flow(t, [(.86, 0, 0), (.98, -.18, 0), (1.19, 1.35, 0), (1.32, .62), (1.62, .12, 0)]); jerk = one + two; body = spring(jerk, 2.3, .42)
    r.air = 1.6 * lung(t, (-.1, .1), (.45, 1), (.72, -.4), (1.0, .8), (1.3, -.9), (1.75, .4)); r.look([(-1, FOE['dark']), (.34, ('to', .10, .42)), (1.18, FOE['dark'])], chest=.1, quick=.30, lead=.06, dart=0); r.weight(key(t, [(.3, 0), (.75, -.9), (1.1, -.4), (1.55, .7)]))
    r.head[1] = r.head[1] + .05 - .25 * late - .10 * body; r.head[2] = r.head[2] + .20 * late; r.chest[1] = r.chest[1] + .75 * late - .17 * body; r.chest[2] = r.chest[2] + .30 * toss - .05 * body; r.chest[0] = r.chest[0] + .13 * body; r.pelvis[1] = r.pelvis[1] - .20 * toss - .09 * spring(jerk, 3, .6); r.shift[:, 0] = .09 * late - .02 * body; r.clav['.L'] = (r.clav['.L'][0] + .10 * np.abs(toss) + .06 * clamp(jerk), .30 * toss - .20 * jerk); r.clav['.R'] = (r.clav['.R'][0] + .05 * body, .06 * body); r.sit()
    r.reins(pull=.9, tug=np.stack([-.125 * jerk, -.015 * jerk, .075 * jerk], 1), turn=.15 * jerk); r.lance(tilt=.24 + .30 * spring(toss, 1.1, .3) - .05 * spring(jerk, 1.0, .3)); r.done(); r.say(.45, 'armour', 'chest', .5); r.say(.64, 'armour', 'hand.L', .6); r.say(1.17, 'armour', 'hand.L', .8)
THROW = 1.2
def s14(T):
    clear(T); t = T.t; land = np.array([19.6, -3.4, .05]); air = .66
    d = Rider(T, 'dark', .5, 1.6, 9); back = key(t, [(-.1, -.26), (.95, 0)]); d.chest[1] = back; d.look([(-1, ('to', 0, 0.))]); d.sit(); d.reins(); o = d.seat([.26, -.42, .16]); q = unit(d.out([.72, -.22, .66])); d.pole(o, q); T.prop('stub_d', mat4(frame_from(q, Z), grip(d.p, '.R'))); d.done()
    r = Rider(T, 'white', .62, 2.2, 10); a = spring(flow(t, [(-.1, -.24, 1.), (.24, .30, 0), (.52, .27), (.86, .10), (1.2, .06, 0), (1.42, .10, 0), (1.80, -.06, 0)]), 1.8, .65); sh = ease((t - .30) / .12) * (1 - ease((t - .68) / .22)) * np.sin(2 * np.pi * 2.75 * (t - .32)); u = flow(t, [(.70, 0, 0), (1.00, -1, 0), (THROW, .75), (1.36, 1.1, 0), (1.50, .9), (1.84, 0, 0)]); uh = flow(t + .06, [(.68, 0, 0), (.98, -1, 0), (THROW, .9), (1.33, 1, 0), (1.8, 0, 0)])     # u: wound up (-1), thrown out (1)
    r.look([(-1, ('to', 0, .05)), (.74, ('to', -.12, .40)), (1.12, ('to', -.50, .18)), (1.46, ('to', .05, .0))], quick=.24, lead=.04, late=.1); r.gait = .35; r.head = [r.head[0] + .30 * sh, r.head[1] + .30 * bump_(t, -.02, .22, .30, .72), r.head[2] + .12 * np.roll(sh, 1)]; tall = spring(ease((t - 1.46) / .30), 1.8, .5); r.air = 2.3 * lung(t, (-.1, -.8), (.30, -.6), (.62, .9), (.9, -.2), (1.05, .6), (1.32, -.8), (1.74, 1), (2., .5)); r.head[1] = r.head[1] - .05 * tall; r.weight(key(t, [(0, .9), (.45, -.8), (.98, -.9), (1.3, 1.1), (1.8, 0)])); r.chest = [r.chest[0] - .40 * u + .07 * sh, a + .05 * np.abs(u), r.chest[2] + .13 * u]; r.pelvis[0] = r.pelvis[0] - .13 * uh; r.pelvis[1] = a * .35 - .05 * tall; r.shift[:, 0] = -.03 * clamp(-a * 3); r.clav['.R'] = (r.clav['.R'][0] + .11 * np.abs(u), -.16 * u); r.clav['.L'] = (r.clav['.L'][0] + .05 * bump_(t, 1.46, 1.62, 1.66, 1.88), -.05 * tall); r.visor = 0 * t; r.sit(); r.reins(); p = r.p
    i = int(np.argmin(abs(t - THROW))); vr = r.v[i]; rel = np.array([.13, -.80, .47]); P0 = r.seat(rel)[i]; g = np.array([0, 0, -9.81]); 
    dr = unit(r.H[i] @ np.array([.20, -.38, .90])); c0 = P0 + dr * .12; v0 = (land + [0, 0, .1] - c0 - .5 * g * air * air) / air; w = np.array([5.6, -1.2, -1.5])                # flight of the stub's middle; tumbles over and round
    wx = unit(w); wn = np.linalg.norm(w); spin = lambda s: rot(wx, wn * s); vh = r.H[i].T @ (v0 - vr) - np.cross(r.H[i].T @ w, r.H[i].T @ dr * .12); vh = vh * min(1, 4.2 / np.linalg.norm(vh))
    h = flow(t, [(-.1, [.27, -.36, .20], [0, 0, 0]), (.5, [.28, -.33, .17]), (.80, [.31, -.17, .33]), (1.0, [.40, -.05, .38], [0, 0, 0]), (THROW, rel, vh), (1.33, [-.04, -.78, .22]), (1.55, [.08, -.52, .02]), (1.95, [.22, -.30, .02], [0, 0, 0])]); G = r.seat(h)
    e = unit(flow(t, [(-.1, [1, -.05, .38]), (.5, [.90, -.05, .55]), (.8, [.40, -.02, .92]), (1.03, [.34, .06, .93]), (THROW, r.H[i].T @ dr), (2, r.H[i].T @ dr)])); R0 = frame_from(dr, Z); D = frame_from(r.out(e), Z); s = t - t[i]; D = slerp(D, spin(s) @ R0, ease((s + .26) / .22)); held = np.arange(T.F) <= i; Dh = np.where(held[:, None, None], D, D[i])
    r.miss['R'] = hold(p, '.R', G, Dh[:, :, 0], r.out(key(t, [(.4, [-.4, -.6, -.7]), (.88, [-.1, -.8, -.6]), (1.06, [.05, -1, -.40]), (1.24, [-.3, -.3, -.8]), (1.6, [-.45, -.6, -.7])])), close=1 - .9 * ease((t - THROW + .02) / .07) * (1 - .4 * ease((t - 1.4) / .3))); r.G = grip(p, '.R'); T.prop('stub_w', mat4(D, r.G), held)
    c0 = r.G[i] + dr * .12; v0 = (land + [0, 0, .1] - c0 - .5 * g * air * air) / air; f = np.maximum(0, s)[:, None]; C = c0 + v0 * f + .5 * g * f * f; W = spin(np.maximum(0, s)) @ R0; ends = np.minimum((C + W[:, :, 0] * .65)[:, 2], (C - W[:, :, 0] * .52)[:, 2]); hit = np.argmax((ends < .03) & (s > .1)) if ((ends < .03) & (s > .1)).any() else None
    if hit:
        q = (t - t[hit])[:, None]; k = clamp(q / .13); flat = W[hit][:, 0] * [1, 1, .05]; Wf = between(W[hit][:, 0], flat) @ W[hit]; aft = q[:, 0] >= 0; slide = C[hit] * [1, 1, 0] + [0, 0, .045] + v0 * [1, 1, 0] * .07 * (1 - np.exp(-np.maximum(0, q) / .07)); C = np.where(aft[:, None], C[hit] * (1 - k ** 1.6) + slide * k ** 1.6, C); W = np.where(aft[:, None, None], slerp(W[hit], Wf, k[:, 0] ** 1.4), W); T.event(t[hit], 'land', C[hit], .5, what='stub'); T.event(t[hit], 'step', C[hit], .5)
    T.prop('stub_w#2', mat4(W, C - W[:, :, 0] * .12), ~held); r.done(); r.say(THROW, 'throw', 'hand.R', .8); r.say(.5, 'armour', 'head', .5); r.say(1.55, 'armour', 'uarm.R', .5); breaths(r, .3, .8, 2, 1.)
def s16(T):
    """Tired, the walk goes through him: saddle, chest, head. His head hangs, his eyes come up and search the box, find her; the head follows; a breath; one slow bow with neck and trunk, and only then the smile"""
    clear(T); t = T.t; r = Rider(T, 'white', .55, 1.8, 11); r.gait = 1.5; nod = flow(t, [(.94, 0, 0), (1.10, -.075, 0), (1.42, .37, 0), (1.52, .365, 0), (1.98, -.02, 0), (2.2, 0, 0)]); her = lady(T) + [.05, -.20, .02]; king = her + [1.9, .9, -.25]
    r.air = 1.7 * lung(t, (-.1, .3), (.22, -.9), (.62, .9), (.85, .8), (1.45, -.9), (1.75, -.6), (2.2, .7), (2.5, .3)); r.look([(-1, ('to', -.28, .22)), (.08, king), (.42, her)], chest=.28, head=.88, quick=.55, most=1.45, lead=.12, late=.14)
    r.weight(key(t, [(0, .6), (.6, -.3), (1.4, .8), (2.1, .1)])); r.head[1] = r.head[1] + nod + .06 * (1 - ease((t - .2) / .5)); r.head[2] = r.head[2] + .05 * ease((t - .55) / .5); bend = spring(nod, 2., .6); r.chest[1] = r.chest[1] + .34 * bend + .05 - .05 * ease((t - .35) / .5) - .03 * ease((t - 1.7) / .4); r.pelvis[1] = r.pelvis[1] + .06 * bend; r.visor = 1 + 0 * t; r.sit(.04); r.reins(tug=np.stack([0 * t, 0 * t, -.03 + .03 * ease((t - .4) / .5)], 1)); r.thigh()
    sm = flow(t, [(.44, 0, 0), (.80, .14), (1.42, .20), (1.92, .46, 0)]); r.face(smile=sm, jaw_open=.24 * bump_(t, -.3, -.1, .16, .50) + .10 * bump_(t, .55, .7, .8, 1.0), brow_up=.34 * bump_(t, .42, .62, .82, 1.35) + .12 * ease((t - 1.7) / .3), worry=.16 * bump_(t, .06, .2, .4, .8), brow_down=.12 * (1 - ease((t - .3) / .3)), blink=np.maximum(blinks(t, .10, .46, 1.50), .55 * flow(t, [(1.18, 0, 0), (1.42, 1, 0), (1.56, .9), (1.80, 0, 0)]) + .14 * ease((t - 1.8) / .3)))
    T.par('white', 'show_bow', 1); r.done(); T.own = {k: np.copy(T.d['n/white/sk_look_' + k]) for k in 'lrud'}; breaths(r, .2, .95, 2, .8); r.say(1.35, 'armour', 'head', .3)
# grip (origin) and long axis of the lance that is taken, as it stands in the rack
RACK = {'white': (np.array([-38.0, -2.02, .50]), unit([0, .05, .99875])), 'dark': (np.array([38.0, 2.02, .50]), unit([0, -.05, .99875]))}
def take(r, s0, q, over):
    """Lifts the lance out of the rack and sets it on his thigh, in two pulls: up, the hand slides down the rising shaft, up again; then it takes the grip behind the cone.
    q: times of grab, first pull done, caught again, second pull half-way, top, down on the thigh, hand at the grip. s0: where the hand first has the shaft (metres from the grip). -> grip points, long axis, hand on the shaft, hand beside the shaft, fist"""
    t = r.t; O, D = RACK[r.name]; end, fin = r.upright(); h = end[0, 2] - O[2]; a, b, c, e, f, g, k = q; s1 = .43
    rise = flow(t, [(a, 0, 0), (b, .27 * h, 1.62 * h), (c, .50 * h, 1.05 * h), (e, .80 * h, 1.7 * h), (f, h + .035, 0), (g, h, 0)]); go = flow(t, [(a + .08, 0, 0), (b, .26), (c, .60), (e, .84), (g, 1., 0)]); P = O + (end - O) * go[:, None]; P[:, 2] = O[2] + (end[:, 2] - O[2]) * rise / h; P = P - r.l * (.17 * flow(t, [(c, 0, 0), (e + .04, 1, 0), (f, .95), (g + .14, 0, 0)]))[:, None]
    tip = ease((t - a - .1) / (g - a - .1)); d = D + (fin - D) * tip[:, None]; lag = spring(np.gradient(np.gradient(smooth(go, 1.5), t), t), 1.5, .28) * over; d = unit(d - r.l * lag[:, None] + r.f * (.07 * np.exp(-((t - e) / .14) ** 2))[:, None])
    d = slerp(np.broadcast_to(np.eye(3), (r.F, 3, 3)), between(d, fin), ease((t - g + .05) / .3)); d = mv(d, unit(D + (fin - D) * tip[:, None] - r.l * lag[:, None] + r.f * (.07 * np.exp(-((t - e) / .14) ** 2))[:, None]))
    m = g + .05; slip = s0 + (s1 - s0) * ease((t - b + .02) / (c - b)) - s1 * ease((t - m) / (k - m)); u = clamp((t - m) / (k - m)); beside = (.17 * np.sin(np.pi * u) ** .8)[:, None] * unit(r.out([-.35, -1, 0])); fst = 1 - .45 * np.exp(-((t - (b + c) / 2) / .06) ** 2) - .75 * np.sin(np.pi * u) ** .5
    return P, d, slip, beside, fst
def near(r, P, d, slip, w):
    """Brings the lance along when the leaning man would lose it: moves it toward his shoulder by what the arm lacks"""
    a = r.p.P['uarm.R']; q = P + d * np.reshape(slip, (-1, 1)); n = np.linalg.norm(q - a, axis=1); arm = r.sk.length('uarm.R', 'farm.R') + r.sk.length('farm.R', 'hand.R') + .055; return P + unit(a - q) * (smooth(np.maximum(0, n - arm), 1.2) * w)[:, None]
def lift(r, z0, a, f, g, over):
    """White's way: the hand has the grip below the guard from the first moment (low, behind the horse's neck) and brings the lance out of the rack in one pull: a moment of weight, up, over the top, down on the thigh. a: hand closed; f: highest; g: on the thigh -> grip points, long axis"""
    t = r.t; O, D = RACK[r.name]; O = O * [1, 1, 0] + [0, 0, z0]; end, fin = r.upright(); h = end[:, 2] - z0; m = a + .52 * (f - a); k = flow(t, [(a + .04, 0, 0), (a + .20, .07), (m, .52, 1.75 / (f - a) * .9), (f, 1.05, 0), (g, 1., 0)]); go = flow(t, [(a + .12, 0, 0), (m, .42), (g, 1., 0)])
    P = O + (end - O) * go[:, None]; P[:, 2] = z0 + h * k; P = P - r.l * (.12 * flow(t, [(a + .1, 0, 0), (m, 1, 0), (g + .10, 0, 0)]))[:, None]; tip = ease((t - a - .1) / (g - a)); lag = spring(np.gradient(np.gradient(smooth(go, 1.5), t), t), 1.5, .28) * over; d = unit(D + (fin - D) * tip[:, None] - r.l * lag[:, None] + r.f * (.05 * np.exp(-((t - m) / .16) ** 2))[:, None]); return P, d
def s17(T):
    clear(T); t = T.t; r = Rider(T, 'white', .5, 1.5, 12); tm = (.16, .40, .68, .87, 1.03, 1.12, 1.38); r.air = 1.6 * lung(t, (-.1, .6), (.14, .9), (.34, 1), (.80, .7), (1.10, -.9), (1.45, .4), (1.8, .1)); P, d = lift(r, 1.58, .20, .94, 1.10, .010); slip, off, fst = 0 * t, np.zeros((T.F, 3)), 1 + 0 * t; lean = flow(t, [(-.1, .92), (.15, 1.10, 0), (.24, 1.02), (.37, 1.18, 0), (.60, .62), (.86, -.42, 0), (1.06, -.26), (1.16, -.02), (1.34, .04, 0), (1.6, 0, 0)]); pull = bump_(t, .17, .32, .50, .86); down = np.where(t < 1.08, 0, np.exp(-(t - 1.08) / .11) * np.sin(np.clip((t - 1.08) * 14, 0, 9))); hand = RACK['white'][0] + [0, 0, 1.0]
    r.look([(-1, hand), (.60, FOE['white'])], chest=.18, quick=.60, lead=.06, late=.08); r.head[1] = r.head[1] - .26 * bump_(t, .20, .50, .66, 1.18); r.chest = [r.chest[0] - .10 * clamp(lean), r.chest[1] + .06 * clamp(lean) + .07 * bump_(t, .24, .38, .44, .80), r.chest[2] + .54 * lean]; r.chest[0] = r.chest[0] - .10 * pull; r.chest[1] = r.chest[1] + .16 * down - .05 * ease((t - 1.12) / .3); r.pelvis[2] = .15 * lean; r.shift[:, 1] = -.08 * lean; r.shift[:, 2] = -.012 * down; r.head[2] = r.head[2] + .16 * lean; r.head[1] = r.head[1] + .06 * ease((t - 1.15) / .3) + .13 * down; r.clav['.R'] = (.12 * clamp(lean) - .10 * pull + .20 * np.exp(-((t - .86) / .18) ** 2) - .06 * down, .15 * clamp(lean) - .05 * pull); r.clav['.L'] = (.05 * pull - .05 * down, -.12 * pull); r.visor = 1 + 0 * t; r.sit(); r.reins(tug=np.stack([-.03 * pull, 0 * t, .03 * pull - .02 * down], 1), turn=.06 * pull)
    P = near(r, P, d, slip, ease((t - .11) / .10)); r.pole(P + off, d, slip, elbow=key(t, [(.3, [-.25, .0, -1]), (1.1, [-.35, -.15, -1]), (1.4, [-.5, -.38, -.85])]), fingers=key(t, [(.3, [.2, -1, 0]), (.8, [.75, -.6, 0]), (1.4, [1, -.05, 0])]), close=fst * (.35 + .65 * ease((t - .02) / .14))); T.prop('lance_w', mat4(frame_from(d, -r.f), P)); T.par('white', 'show_bow', 1); r.p_miss = r.miss
    r.face(brow_down=.12 + .20 * pull + .46 * flow(t, [(1.0, 0, 0), (1.32, 1, 0)]), press=.10 + .42 * pull + flow(t, [(1.12, 0, 0), (1.30, .42), (1.42, .28), (1.56, .44, 0)]), sneer=.16 * pull + .13 * bump_(t, 1.18, 1.38, 1.5, 1.7), jaw_open=.16 * (1 - ease((t - .02) / .2)) + .20 * bump_(t, .84, 1.0, 1.06, 1.24), blink=np.maximum(blinks(t, .66, 1.42), .16 * ease((t - 1.2) / .3) + .15 * pull)); r.done(); r.say(.20, 'grab', 'hand.R', .6); T.event(.34, 'armour', P[8], .6, what="wood"); T.event(1.10, 'hit', P[27] - d[27] * .4, .25, what='butt');  breaths(r, .1, .8, 2, .8)
def s18(T):
    clear(T); t = T.t; q = T.poses['darkHorse']; j = spring(flow(t, [(.20, 0, 0), (.34, 1, 0), (.62, -.2, 0), (.80, .5, 0), (1.05, 0, 0)]), 2.8, .35)          # the jerk goes on into the horse: neck and head swing late
    for b, k in (('neck.001', .4), ('neck.002', .7), ('neck.003', .7), ('head', -.6)): q.add(b, rot('x', .03 * k * j) @ rot('z', .02 * k * j))
    T.actor('darkHorse', q); r = Rider(T, 'dark', .4, 1.6, 13); tm = (.12, .34, .58, .75, .90, .98, 1.22); P, d, slip, off, fst = take(r, 1.40, tm, .009); n = .85 * dropnod(t, 1.51); lean = flow(t, [(-.1, .85), (.16, 1.12, 0), (.32, .42), (.44, .34, 0), (.60, .30), (.80, -.36, 0), (1.02, -.10), (1.3, 0, 0)]); jerk = flow(t, [(.10, 0, 0), (.17, -.25, 0), (.30, 1, 0), (.44, .25), (.60, .10, 0), (.74, .75, 0), (.96, 0, 0)]); lag = spring(jerk, 2.6, .30); r.air = 1.8 * lung(t, (-.1, .2), (.14, 1), (.32, -.5), (.52, .6), (.76, -.4), (.95, .8), (1.3, -.8), (1.6, .3), (1.9, 0))
    r.look([(-1, FOE['dark'])], chest=0, dart=.6); side = ease((t + .05) / .25) * (1 - .55 * ease((t - 1.02) / .40)); laugh = np.exp(-((t - 1.12) / .16) ** 2) * np.sin(2 * np.pi * 6 * t); r.chest = [r.chest[0] - .12 * lean, r.chest[1] + .10 * n + .010 * laugh, r.chest[2] + .38 * lean - .05 * lag]; r.chest[0] = r.chest[0] - .15 * jerk; r.chest[1] = r.chest[1] - .07 * lag; r.pelvis[2] = .09 * lean; r.pelvis[0] = r.pelvis[0] - .05 * jerk; r.shift[:, 1] = -.075 * lean + .02 * lag; r.head = [r.head[0] + .34 * side, r.head[1] + .07 + n + .012 * laugh, r.head[2] + .05 * lean + .10 * (lag - jerk) + .06 * ease((t - .7) / .4) * (1 - ease((t - 1.3) / .2))]; r.clav['.R'] = (.10 * clamp(lean) + .18 * np.exp(-((t - .62) / .2) ** 2) + .10 * clamp(jerk), .1 * lean - .16 * jerk); r.clav['.L'] = (.05 * lag, .10 * lag); r.visor = shut(t, 1.51); r.sit(.02); r.reins(tug=np.stack([-.045 * lag, 0 * t, .035 * lag], 1), turn=.08 * lag)
    P = near(r, P, d, slip, ease((t - .12) / .12)); r.pole(P + off, d, slip, elbow=key(t, [(.25, [-.25, .0, -1]), (.95, [-.35, -.15, -1]), (1.24, [-.5, -.38, -.85])]), fingers=key(t, [(.25, [.2, -1, 0]), (.7, [.75, -.6, 0]), (1.24, [1, -.05, 0])]), close=fst * (.35 + .65 * ease((t - .0) / .11))); T.prop('lance_d', mat4(frame_from(d, -r.f), P)); grin = flow(t, [(.36, 0, 0), (.62, .30), (.90, .82), (1.08, 1, 0), (1.6, .97)]); grit = clamp(jerk)
    r.face(brow_down=.55 + .30 * grin + .15 * grit, press=.45 * grit * (1 - clamp(grin)), blink=.10 + .12 * grin + .20 * grit, sneer=.10 + .26 * grit * (1 - clamp(grin)) + .72 * grin, smile=.22 * ease((t - .80) / .40), jaw_open=.14 * grin + .05 * np.maximum(0, laugh), wide=.05 * (1 - clamp(grin))); r.done(); r.say(.12, 'grab', 'hand.R', 1.); T.event(.18, 'hit', P[7] + d[7], .5, what='wood torn'); r.say(tm[2], 'grab', 'hand.R', .6); r.say(tm[5], 'armour', 'hand.R', .5); r.say(tm[6], 'grab', 'hand.R', .5); r.say(1.51, "visor", "head", 1.2); r.say(1.1, 'breath', 'head', .9, what='laugh')
def s19(T):
    """Nobody moves; but White gives with the horse under him, breathes with his shoulders, glances once at the box and back, and takes the lance firmer"""
    clear(T); t = T.t; d = Rider(T, 'dark', .26, 1.8, 15); d.look([(-1, FOE['dark'])]); d.weight(key(t, [(.3, .8), (1.0, -.9)])); d.sit(); d.reins(); d.lance(); d.done()
    r = Rider(T, 'white', .26, 1.2, 14); r.air = 1.7 * lung(t, (-.1, -.6), (.42, .9), (.58, .8), (1.02, -1), (1.4, -.2)); r.look([(-1, FOE['white']), (.18, ('to', .75, -.06)), (.66, FOE['white'])], quick=.32, chest=.12, head=.72, lead=.05); r.weight(key(t, [(.10, .9), (.62, -1.1)])); firm = flow(t, [(.82, 0, 0), (1.0, 1, 0), (1.24, .3, 0)])
    r.clav['.R'] = (r.clav['.R'][0] + .10 * firm, -.08 * firm); r.head[1] = r.head[1] + .05 * ease((t - .95) / .25); r.sit(); r.reins(tug=np.stack([-.03 * firm, 0 * t, .025 * firm], 1)); r.lance(tilt=.24 - .035 * spring(firm, 1.6, .4), base=np.stack([.12 + 0 * t, -.30 + 0 * t, -.07 + .012 * firm], 1)); r.done(); r.say(.75, 'armour', 'pelvis', .3); r.say(1.0, 'armour', 'uarm.R', .25)
SHOTS = {1: s1, 3: s3, 4: s4, 5: s5, 6: s6, 7: s7, 14: s14, 16: s16, 17: s17, 18: s18, 19: s19}
