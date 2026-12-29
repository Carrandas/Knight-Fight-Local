"""The royal box: lady, king, queen, guard, his sword and the loose ribbon. SHOTS for every shot in which the box is visible.
Everybody: planted feet, weight that shifts, breath, eyes that move before the head, blinks. Hands are solved from what they hold, so they always meet it.
The ribbon's points go into the track as T.d['r/ribbon'] (rows, N, 4 across, 3) and T.d['r/shown']; src/ribbon.py draws them."""
from common import *
from skel import *
PI = np.pi; FLOOR = 1.4; RAIL_Y, RAIL_Z = 10.3, 2.203; LX = -1.7
GRIP = np.array([-1.09, 10.68, 2.58])                                     # where the guard holds his sword
SIDE = {'.L': 1., '.R': -1.}
# ---------- small tools ----------
def V(x, F): return np.broadcast_to(np.asarray(x, float), (F, 3)).copy()
def T_(R): return np.swapaxes(R, -1, -2)
def ap(R, v): return (R @ np.asarray(v, float)[..., None])[..., 0]
def lerp(a, b, w): return a + (b - a) * np.asarray(w, float)[..., None]
def up(t, a, b): return ease((t - a) / (b - a))
def bump(t, a, b, c, d): return up(t, a, b) * (1 - up(t, c, d))
def blinks(t, at, long=.0):
    """Quick shut (0.07 s), slower open (0.14 s)"""
    y = np.zeros_like(t)
    for q in at: k = t - q; y = np.maximum(y, clamp(np.where(k < 0, 1 + k / .07, 1 - np.maximum(0, k - .03 - long) / .14)))
    return y
def autoblink(t, seed):
    r = np.random.default_rng(seed); q, out = -r.random() * 2.5, []
    while q < t[-1] + 1: out.append(q); q += 1.6 + 2.6 * r.random()
    return out
def dart(t, seed, size=.022):
    """The eyes' own little jumps: hold, jump, hold"""
    r = np.random.default_rng(seed); q, out = -1., np.zeros((len(t), 2))
    while q < t[-1] + .1: n = r.normal(size=2) * size * [1, .6]; k = clamp((t - q) / .045)[:, None]; out = out * (1 - k) + n * k; q += .28 + .6 * r.random()
    return out
def late(x, d, t):
    """x as it was d seconds earlier"""
    x = np.asarray(x, float); y = x.reshape(len(x), -1); return np.stack([np.interp(t - d, t, y[:, i]) for i in range(y.shape[1])], 1).reshape(x.shape)
def steps(t, seed, every=2.4, dur=.8):
    """Changes of support: value -1..1 that rests, moves over to the other side, rests; and 0..1 while it moves"""
    r = np.random.default_rng(seed); q = -every * (.2 + .9 * r.random()); v = (r.random() * .6 + .4) * (1 if r.random() < .5 else -1); y = np.zeros_like(t) + v; m = np.zeros_like(t)
    while q < t[-1] + .2: n = -np.sign(v) * (.35 + .65 * r.random()); k = clamp((t - q) / dur); y = y + (n - v) * ease(k); m = np.maximum(m, np.sin(PI * k) ** 2); v = n; q += every * (.65 + .8 * r.random())
    return y, m
def pulse(t, at, up_=.05, down=.16):
    """A short pull: quickly there, slowly back. at: moments"""
    y = np.zeros_like(t)
    for q in at: y = np.maximum(y, up(t, q - up_, q) * (1 - up(t, q + .02, q + .02 + down)))
    return y
# ---------- body ----------
class Person:
    """Standing: feet planted at `at` (x, y; may move), looking along yaw (0 = toward the field). All angles in radians, all may be arrays."""
    def __init__(s, sk, t, at, yaw=0., pel=(0, 0, 0), hip=0., back=0., chest=0., twist=0., side=0., seed=0, breath=1., rate=.30, sway=1., deep=None):
        s.sk, s.t, s.F, s.seed = sk, t, len(t), seed; F = s.F; p = s.p = Pose(sk, F); one = np.ones(F); s.yaw = yaw = yaw * one; at = np.broadcast_to(np.asarray(at, float), (F, 2)); s.par = {}; s.res = {}
        b = s.breath = breath * np.sin(2 * PI * (rate * t + .1 * seed)) if deep is None else deep          # -1 out .. 1 in
        W = s.W = rot('z', yaw - PI / 2); sx, sy = .012 * sway * noise(t, seed + 11, .22), .016 * sway * noise(t, seed + 12, .17)
        s.root = np.concatenate([at, np.full((F, 1), FLOOR)], 1); pel = np.broadcast_to(np.asarray(pel, float), (F, 3))
        p.root(s.root + ap(W, pel + np.stack([sx, sy, 0 * sx + sk.rest['pelvis'][2] - .012], 1)), W @ rot('y', hip * one) @ rot('x', side * .3 - sy * 1.2) @ rot('z', twist * .25 * one))
        p.turn('spine', rot('z', twist * .3 * one) @ rot('y', back * one - .01 * b) @ rot('x', side * .35 + sy * 2.)); p.turn('chest', rot('z', twist * .45 * one) @ rot('y', chest * one - .022 * b + .012 * noise(t, seed + 3, .3)) @ rot('x', side * .35 + sy * 1.6))
        s.shrug = {'.L': .02 * b, '.R': .02 * b}
    def feet(s, L=None, R=None, out=.0):
        """Feet on the floor; L, R: own places (F,3) of the ankles when stepping"""
        for q, own in (('.L', L), ('.R', R)):
            f = s.root + ap(s.W, s.sk.rest['foot' + q] + [0, SIDE[q] * out, 0]) if own is None else own; s.p.ik('thigh' + q, 'shin' + q, 'foot' + q, f, ap(s.W, [1, SIDE[q] * .25, 0])); s.p.world('foot' + q, s.W @ rot('z', SIDE[q] * .18))
        return s
    def step(s, L=(0, 0, 0, 0), R=(0, 0, 0, 0)):
        """Feet of somebody who shifts: per foot metres forward, to the left, lifted, and how far the heel comes up over the toes (radians); numbers or arrays"""
        p = {}; tip = {}
        for q, v in (('.L', L), ('.R', R)):
            f, l, h, a = [np.asarray(x, float) * np.ones(s.F) for x in v]; tip[q] = a; r = s.sk.rest['toe' + q] - s.sk.rest['foot' + q]; p[q] = s.root + ap(s.W, s.sk.rest['foot' + q] + np.stack([f + r[0] * (1 - np.cos(a)) - r[2] * np.sin(a), l, h + r[0] * np.sin(a) + r[2] * (1 - np.cos(a))], 1))
        s.feet(p['.L'], p['.R']); [s.p.world('foot' + q, s.p.R['foot' + q] @ rot('y', tip[q])) for q in SIDE]; return s
    def shoulder(s, q, lift=0., fwd=0.): g = SIDE[q]; s.p.turn('clav' + q, rot('x', g * (lift + s.shrug[q])) @ rot('z', -g * fwd * np.ones(s.F))); return s
    def curl(s, q, a=.35, th=.2):
        """Fingers bend toward the palm; a: number/array or three of them"""
        u, n = HAND[s.sk.name + q]; ax = np.cross(u, n); a = a if isinstance(a, (tuple, list)) else (a, a, a * .8)
        for i, k in enumerate(a): s.p.turn(f'fing{i + 1}{q}', rot(ax, np.asarray(k) * np.ones(s.F)))
        s.p.turn('thumb1' + q, rot(np.cross(s.sk.rest['thumb2' + q] - s.sk.rest['thumb1' + q], n), np.asarray(th) * np.ones(s.F))); return s
    def thumb(s, q, w):
        """The thumb laid round what the fist holds, over the fingers (w 0..1): without it the thumb points away like a hitch-hiker's"""
        u, n = HAND[s.sk.name + q]; r = s.sk.rest; lat = unit(np.cross(u, [0, 1., 0])); d = unit(r['thumb2' + q] - r['thumb1' + q]); D1, D2 = unit(u * .70 + n * .72 + lat * .16), unit(u * .92 - n * .18 - lat * .34); w = np.asarray(w) * np.ones(s.F)
        def to(a, b): x = np.cross(a, b); return rot(unit(x), np.arctan2(np.linalg.norm(x), a @ b) * w)
        R1 = to(d, D1); full = rot(unit(np.cross(d, D1)), np.arccos(np.clip(d @ D1, -1, 1)) * np.ones(1))[0]; s.p.turn('thumb1' + q, R1); s.p.turn('thumb2' + q, to(d, full.T @ D2)); return s
    def offset(s, q, at):
        u, n = HAND[s.sk.name + q]; h = s.sk.length('hand' + q, 'fing1' + q); return {'grip': u * h * .9 + n * .026, 'palm': u * h * .85 + n * .018, 'tips': u * h * 1.55 + n * .045, 'wrist': u * 0}[at] if isinstance(at, str) else np.asarray(at, float)
    def wrist(s, q, target, R, off, pole, lim=62., rod=None):
        """The hand rotation R, turned round the contact place until the wrist bends no more than lim degrees. rod: turn only about this axis (a grip in the fist)"""
        k = 'hand' + q; ax = unit(s.sk.rest[k] - s.sk.rest['farm' + q]); lim = np.radians(lim); L0 = {b: s.p.L[b].copy() for b in ('uarm' + q, 'farm' + q, k)}
        for i in range(7):
            s.p.ik('uarm' + q, 'farm' + q, k, target - ap(R, off), pole); f = ap(s.p.R['farm' + q], ax); h = ap(R, ax); c = np.cross(h, f); over = np.maximum(0, np.arccos(np.clip(np.sum(h * f, 1), -1, 1)) - lim)
            if over.max() < .01: break
            e = unit(c) if rod is None else rod * np.sign(np.sum(c * rod, 1, keepdims=True)); K = np.zeros((s.F, 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -e[:, 2], e[:, 1], e[:, 2], -e[:, 0], -e[:, 1], e[:, 0]; g = over * .8; R = (np.eye(3) + np.sin(g)[:, None, None] * K + (1 - np.cos(g))[:, None, None] * (K @ K)) @ R
        s.p.L.update(L0); s.p.fk(); return R
    def hand(s, q, target, fingers, palm, pole, at='grip', w=1., curl=.35, th=.2, rod=None):
        """The place `at` of the hand (grip, palm, tips or a vector in hand axes) comes to target; fingers and palm: world directions; w blends from the present pose"""
        F = s.F; k = 'hand' + q; u, n = HAND[s.sk.name + q]; R = basis(np.broadcast_to(fingers, (F, 3)), np.broadcast_to(palm, (F, 3))) @ basis(u, n).T; o = s.offset(q, at); target = np.broadcast_to(np.asarray(target, float), (F, 3)); w = np.asarray(w, float) * np.ones(F); o = np.broadcast_to(o, (F, 3)); R = s.wrist(q, target, R, o, pole) if rod is None else s.wrist(q, target, R, o, pole, rod=rod); r0 = s.p.R[k].copy(); p0 = s.p.P[k].copy(); wrist = target - ap(R, o)
        s.p.ik('uarm' + q, 'farm' + q, k, wrist if (w >= 1).all() else lerp(p0, wrist, w), pole); s.p.world(k, slerp(r0, R, w)); s.curl(q, curl, th); s.res[q] = np.linalg.norm(s.p.P[k] + ap(s.p.R[k], o) - target, axis=1) * (w > .999); return s
    def gaze(s, target, tilt=0., nod=0., share=.78, lag=.10, freq=2.1, ymax=1.15, eyes=None, dart_=1.):
        """Eyes go first, the head follows. target (F,3) world; nod: extra bow (positive = down); tilt: head to its left (+)"""
        p, t = s.p, s.t; F = s.F; C = p.R['chest']; eye = p.P['head'] + ap(C, [.09, 0, .095]); target = np.broadcast_to(np.asarray(target, float), (F, 3)); d = ap(T_(C), unit(target - eye)); y, a = np.arctan2(d[:, 1], d[:, 0]), -np.arcsin(np.clip(d[:, 2], -1, 1))
        soft = lambda v, m: m * np.tanh(v / m); hy = spring(late(soft(y * share, ymax), lag, t), freq, .85) + .012 * noise(t, s.seed + 31, .5); ha = spring(late(soft(a * share * .85, .7), lag, t), freq, .85) + nod + .010 * noise(t, s.seed + 32, .6)
        p.turn('neck', rot('z', hy * .42) @ rot('y', ha * .45)); p.turn('head', rot('z', hy * .58) @ rot('y', ha * .55) @ rot('x', -np.asarray(tilt) * np.ones(F) + .015 * noise(t, s.seed + 33, .4)))
        et = target if eyes is None else eyes; e = ap(T_(p.R['head']), unit(et - p.point('head', [.09, 0, .095]))); j = dart(t, s.seed + 5) * dart_; ey = np.arctan2(e[:, 1], e[:, 0]) + j[:, 0]; ea = np.arcsin(np.clip(e[:, 2], -1, 1)) + j[:, 1]
        for n, v, m in (('look_l', ey, .6), ('look_r', -ey, .6), ('look_u', ea, .45), ('look_d', -ea, .45)): s.par['sk_' + n] = .85 * np.tanh(clamp(v / m, 0, 3) / .85)
        return s
    def face(s, blink=(), **k):
        s.par['sk_blink'] = np.maximum(blinks(s.t, blink), clamp(.14 * s.par.get('sk_look_d', np.zeros(s.F)) - .4 * np.asarray(k.get('wide', 0.))))        # lids follow the eyes down
        for n, v in k.items(): s.par['sk_' + n] = v
        return s
    def hand_in(s, T, name, visible=True):
        T.actor(name, s.p, visible)
        for k, v in s.par.items(): T.par(name, k, v)
def basis(f, n): f = unit(f); n = np.asarray(n, float); n = unit(n - np.sum(n * f, -1, keepdims=True) * f); return np.stack([f, n, np.cross(f, n)], -1)
HAND = {}                                                                  # per hand: direction of the fingers, direction out of the palm, in rest axes
for _k in (LADY, KING, QUEEN, GUARD):
    for _q in SIDE: _u = unit(_k.rest['fing1' + _q] - _k.rest['hand' + _q]); _n = np.array([0, -SIDE[_q], 0.]); HAND[_k.name + _q] = (_u, unit(_n - _n @ _u * _u))
def head_of(T, who, F, fallback=(0, -1, 2.5)):
    if who in T.poses: return T.poses[who].P['head'].copy()
    if 'a/' + who in T.d: return T.d['a/' + who][:, ACTORS[who].names.index('head'), :3, 3].astype(float)
    return V(fallback, F)
# ---------- king, queen, guard ----------
SEAT_Y, SEAT_Z = 12.46, 1.99                                               # hip centre on the throne
def seated(T, name, look, lean=0., alert=0., seed=0, blink=None, clutch=0., rise=0., side=None, twist=0., beard=0., stroke=0., slap=0., talk=0., offer=0., nod=0., tilt=0., life=1., lag=None, **face):
    """On the throne. lean: forward (radians); alert 0..1: hands grip the armrests, shoulders up; clutch: the queen's left hand to her breast; rise: metres off the seat. side: trunk over to the right armrest (+) or the left (-), None = changes by itself now and then;
    twist: turned to the left; beard: the king's right hand in his beard (the queen's: to her chin), stroke 0..1 how far down it has slid; slap: right hand lifted off the armrest (metres); talk: speaks; offer: left hand opens beside the armrest while talking"""
    sk = ACTORS[name]; t, F = T.t, T.F; big = name == 'king'; x = 0. if big else 1.7; s = Person.__new__(Person); s.sk, s.t, s.F, s.seed, s.par, s.res = sk, t, F, seed, {}, {}; p = s.p = Pose(sk, F); one = np.ones(F); lean, alert, clutch, beard, slap, talk, offer, twist, stroke = [v * one for v in (lean, alert, clutch, beard, slap, talk, offer, twist, stroke)]
    own, move = steps(t, seed * 13 + (3 if big else 8), (2.0 if big else 1.75) / np.sqrt(life), .9); calm = life * (1 - .45 * alert); sd = .075 * own * calm if side is None else side * one + .040 * own * calm; lean = lean + (.035 * move + .045 * late(own, .3, t)) * calm; twist = twist + .05 * late(own, .15, t) * calm
    W = s.W = np.broadcast_to(rot('z', -PI / 2), (F, 3, 3)); b = s.breath = np.sin(2 * PI * (.24 + .01 * (seed % 5)) * t + seed); n = lambda i, f: noise(t, seed * 7 + i, f); s.shrug = {q: .018 * b + .05 * alert + .5 * np.maximum(0, SIDE[q] * -sd) for q in SIDE}
    words = talk * (.5 + .5 * n(21, 1.3)); p.root(np.stack([x + .008 * n(1, .15) - .16 * sd, SEAT_Y - .10 * lean - .02 * alert - .015 * move * calm, SEAT_Z + .012 * lean + rise * one + .010 * move * calm], 1), W @ rot('z', .25 * twist) @ rot('y', -.10 + .45 * lean) @ rot('x', .02 * n(2, .13) + .30 * sd))
    p.turn('spine', rot('z', .3 * twist) @ rot('y', -.02 + .30 * lean - .008 * b) @ rot('x', .45 * sd)); p.turn('chest', rot('z', .45 * twist + .03 * n(4, .12)) @ rot('y', .05 + .25 * lean - .018 * b + .012 * n(3, .2) + .05 * words) @ rot('x', .45 * sd))
    drum = np.maximum(0, np.sin(2 * PI * 2.3 * t + seed)) * clamp(n(9, .35) * 2) * calm; chin = p.P['head'] + ap(p.R['chest'], [.10, -.015, .005]) if big else p.P['head'] + ap(p.R['chest'], [.075, -.03, .015])
    for q in SIDE:
        g = SIDE[q]; foot = np.array([x + g * (.17 if big else .10), SEAT_Y - .50 + (.10 if big and q == '.L' else .0), FLOOR + sk.rest['foot.L'][2]]); p.ik('thigh' + q, 'shin' + q, 'foot' + q, foot, ap(W, [1, g * (.35 if big else .1), .6])); p.world('foot' + q, W @ rot('z', g * (.3 if big else .1))); s.shoulder(q, .10 * beard * (q == '.R'), .05 * lean + .10 * beard * (q == '.R') + .10 * offer * (q == '.L'))
        grip = .030 * late(own, .10 if q == '.L' else .32, t) * g * calm; up_ = .018 * late(move, .10 if q == '.L' else .32, t) * calm + (slap if q == '.R' else 0)
        if big or q == '.R':
            at = np.stack([x + g * (.405 if big else .32) * one, 12.19 * one + grip - .25 * slap * (q == '.R'), 2.093 * one + up_], 1); fd, pd, po = V([g * -.04, -1, -.12], F), V([g * -.10, 0, -1], F), V([g * .9, .55, -.35], F); fd = fd + V([0, 0, .9], F) * (up_ * 2.2)[:, None]; cu = [.25 + .35 * alert + .10 * drum, .45 + .25 * alert + .16 * drum, .35 + .2 * alert + .1 * drum]; o = s.offset(q, 'palm')
            if q == '.R' and beard.any():
                H = p.R['chest']; to = chin + ap(H, np.stack([.012 * np.sin(PI * stroke), 0 * t, -.12 * stroke], 1)); w = beard; at = lerp(at, to, w) + np.sin(PI * w)[:, None] * np.array([-.03, -.10, .02]); fd = lerp(fd, ap(H, unit([-.25, .62, .72])), w); pd = lerp(pd, ap(H, unit([-1, .15, -.25])), w); po = lerp(po, V([-.75, -.15, -1.], F), w); o = lerp(V(o, F), V(s.offset(q, 'tips'), F), w); cu = [c + (k - c) * w for c, k in zip(cu, (.35 + .25 * stroke, .45 + .25 * stroke, .35))]
            if q == '.L' and offer.any(): w = offer; at = at + w[:, None] * np.stack([.05 + .04 * n(23, .9), -.10 + .03 * n(24, .8), .17 + .05 * n(25, 1.1)], 1); fd = lerp(fd, unit(V([.55, -1, .25], F) + .25 * np.stack([n(26, .8), 0 * t, n(27, .9)], 1)), w); pd = lerp(pd, V([-.55, -.1, .8], F), w); po = lerp(po, V([.6, .5, -1.], F), w); cu = [c + (.28 - c) * w for c in cu]
            s.hand(q, at, fd, pd, po, o, curl=tuple(cu), th=.15)
        else: k = lerp(V([x + .07, SEAT_Y - .27, 2.10], F) + np.stack([.02 * own * calm, grip, up_ * .6], 1), p.point('chest', [.135, .02, .10]), clutch) + np.sin(PI * clutch)[:, None] * np.array([.02, -.07, 0]); s.hand(q, k, lerp(V([-.75, -.75, -.1], F), V([-.85, .2, .35], F), clutch), lerp(V([0, .1, -1], F), V([0, 1, 0], F), clutch), [.9, .4, -.3], 'palm', curl=(.25 + .10 * drum, .3 + .14 * drum, .25), th=.15)
    s.gaze(look, lag=.16 + .05 * (seed % 3) if lag is None else lag, freq=1.5, nod=nod + .06 * words * np.sin(2 * PI * 1.7 * t + seed) - .35 * lean * .3, tilt=tilt + .5 * sd + .05 * n(28, .3) * calm); face['jaw_open'] = face.get('jaw_open', 0) + .26 * talk * np.maximum(0, noise(t, seed + 60, 2.6) * .8 + .25); s.face(autoblink(t, 50 + seed) if blink is None else blink, **face); s.hand_in(T, name); return s
def sword_rest(t):
    """The guard's sword: blade up, very small sway of a man standing still. Mean place the same in every shot, so that it continues over the cuts."""
    a = .012 * noise(t, 91, .25); b = .010 * noise(t, 92, .21); x = unit(np.stack([.05 + a, -.07 + b, 1 + 0 * a], 1)); return mat4(frame_from(x, V([.85, -.5, 0], len(t))), GRIP + np.stack([.004 * noise(t, 93, .2), .004 * noise(t, 94, .23), .003 * noise(t, 95, .3)], 1))
def guard(T, look, sword=True, empty=None, seed=9, store=True, follow=0., turn=0., life=1., **gz):
    """Beside her, sword upright in his right fist. sword False: hand empty for the whole shot. empty: 0..1 how far his hand has been robbed (shot 28). turn: trunk to his left, on top of his own small shifts"""
    t, F = T.t, T.F; one = np.ones(F); gone = sword is False; e = (one if gone else np.zeros(F)) if empty is None else empty * one; own, move = steps(t, 31 + T.n, 1.9 / life, 1.0); own, move = own * np.sqrt(life), move * life; s = Person(GUARD, t, (-.78, 11.0), .04, pel=np.stack([-.008 * move, .032 * own, -.006 * move], 1), back=-.015, chest=.05 * e + .012 * move, twist=-.03 - .10 * e + turn + .075 * late(own, .25, t), side=-.050 * own, seed=seed, breath=.7, rate=.23, sway=.8); s.feet(out=.03)
    M = s.M = sword_rest(t); s.shoulder('.R', .02, .1); s.shoulder('.L'); mix = lambda a, b: a + (b - a) * e
    s.hand('.R', lerp(M[:, :3, 3] if empty is None else sword_rest(t)[:, :3, 3] + follow, V(GRIP + [.03, -.02, -.10], F) + follow, e), lerp(V([.12, -1, -.12], F), V([.2, -1, -.05], F), e), lerp(V([1, .1, 0], F), V([.45, .1, .95], F), e), [-.55, .45, -1], 'grip', curl=(mix(1.25, .35), mix(1.45, .45), mix(1.0, .3)), th=.75 * (1 - e), rod=M[:, :3, 0])
    k = late(own, .2, t); s.hand('.L', s.p.P['uarm.L'] + ap(s.W, np.stack([.055 + .02 * k, .085 + 0 * k, -.535 + 0 * k], 1)), ap(s.W, [.18, .05, -1]), ap(s.W, [-.15, -1, 0]), ap(s.W, [-1, .5, 0]), 'wrist', curl=.42 + .12 * noise(t, 97, .4), th=.25); s.gaze(look, **({'share': .8, 'lag': .22, 'freq': 1.4} | gz)); T.actor('guard', s.p)
    if gone: [T.d.pop(k, None) for k in ('p/sword_g#2', 'v/sword_g#2')]
    else: T.prop('sword_g#2', M, sword)
    return s
# ---------- lady ----------
def on_rail(s, q, w=1., x=.21, hard=0.):
    """Hand laid over the rail, fingers round its front"""
    g = SIDE[q]; hard = hard * np.ones(s.F); s.hand(q, V([0, RAIL_Y - .005, RAIL_Z + .008], s.F) + (LX + g * x * np.ones(s.F))[:, None] * np.array([1., 0, 0]), [g * -.12, -1, -.18], [0, -.1, -1], [g * .8, .75, -.25], 'palm', w, curl=(.55 + .2 * hard, .75 + .2 * hard, .45 + .1 * hard), th=.35 + .2 * hard); return s
def to_chest(s, q, w=1., local=(.15, 0, .13)):
    """Hand on her breastbone; fingers lie toward the other shoulder"""
    g = SIDE[q]; C = s.p.R['chest']; w = w * np.ones(s.F); m = lambda a, b: a + (b - a) * w; s.hand(q, s.p.point('chest', [local[0] + (.03 if q == '.L' else 0), local[1] - g * .015, local[2]]), ap(C, unit([.12, -g * .75, .55])), ap(C, [-1, -g * .2, .1]), lerp(V([g * .8, .75, -.25], s.F), ap(C, [-.25, g * .75, -.8]), w), 'palm', w, curl=(m(.6, .18), m(.8, .25), m(.5, .2)), th=.1); return s
def lady_rail(T, look, tense=.3, lean=.17, chest=None, seed=1, blink=None, jerk=0., nod=0., tilt=0., share=.78, deep=None, rock=1., slide=None, toes=0., **face):
    """Her usual place: both hands on the rail, watching. chest 0..1: hands rise to her chest (the right one first). rock: how much she shifts from foot to foot; slide: metres her hands stand further apart, (left, right); toes 0..1: up on her toes"""
    t, F = T.t, T.F; one = np.ones(F); c = np.zeros(F) if chest is None else chest * one; jerk = jerk * one; own, move = steps(t, seed * 17 + 5, 1.7 / rock if rock > 0 else 9., .75); own, move = own * rock, move * rock; lean = lean * one + .10 * jerk - .11 * c + .035 * move + .02 * own; W_ = [late(c, .0, t), late(c, .13, t)]
    s = Person(LADY, t, (LX, 10.68), .03, pel=np.stack([.115 + .03 * jerk - .02 * c + .012 * move, .030 * own, -.006 * abs(own) + .010 * jerk + .068 * toes], 1), hip=lean * .5, back=lean * .3, chest=lean * .35, twist=.05 * noise(t, seed + 40, .1) + .06 * late(own, .2, t), side=-.05 * own, seed=seed, rate=.36, deep=deep); s.step((0, 0, 0, .35 * clamp(-own) ** 2 * (1 - toes) + .55 * toes), (0, 0, 0, .35 * clamp(own) ** 2 * (1 - toes) + .60 * toes))
    for q, w, d in (('.R', W_[0], .0), ('.L', W_[1], .22)):
        g = SIDE[q]; k = late(own, d, t); s.shoulder(q, .03 + .10 * tense + .04 * clamp(g * k), .10); on_rail(s, q, x=.21 + .014 * k * g + (0 if slide is None else slide[0 if q == '.L' else 1]), hard=clamp(tense * one + .35 * noise(t, seed + (50 if q == '.L' else 60), .45)))
        if np.any(w > 0): to_chest(s, q, w)
    s.gaze(look, nod=nod, tilt=tilt + .03 * own, share=share); s.face(autoblink(t, 20 + seed) if blink is None else blink, **face); s.hand_in(T, 'lady'); return s
def beat(t, at, d, rise=.30, hold=.35, back=.75):
    """Reactions to what happens at the moments `at`, d seconds later: in turn forward (+) and back (-)"""
    y = np.zeros_like(t)
    for i, q in enumerate(at): y = y + (1 - 2 * (i % 2)) * bump(t, q + d, q + d + rise, q + d + rise + hold, q + d + rise + hold + back)
    return y
def box(T, look, tense=.4, alert=.2, lean=.12, sword=True, at=(), **lady):
    """The whole box, all four alive, watching `look`. at: moments when something happens out there: the king is quick and heavy (slaps the arm of his throne, half rises, throws himself back), the queen later and smaller (hand to her breast, a look at him), the guard last"""
    n = T.n; t = T.t; one = np.ones(T.F); a, l = alert * one, lean * one; bl, bk, bq, bg = beat(t, at, .05, .24), beat(t, at, .10), beat(t, at, .30, .36, .5), beat(t, at, .42, .40, .4); lk = late(look, .06, t)
    lady_rail(T, look, tense, seed=n * 3 + 1, **({'worry': .35, 'wide': .15, 'rock': 1.75, 'jerk': 0.} | lady | {'jerk': clamp(lady.get('jerk', 0.) * one + .40 * bl, -.45, 1.)}))
    seated(T, 'king', look, late(l, .07, t) + .04 + .17 * bk, late(a, .05, t), n * 3 + 2, life=2.1, rise=.045 * clamp(bk), slap=.11 * pulse(t, [q + .22 for q in at[::2]], .12, .10), twist=.12 * clamp(-bk), brow_down=.25 * (1 - clamp(bk)), brow_up=.4 * clamp(bk), jaw_open=.18 * abs(bk))
    seated(T, 'queen', lerp(lk, V(KH, T.F), .8 * up(t, 0, .01) * ease(clamp(-bq) * 1.6)), late(l, .20, t) * .6 + .11 * bq, late(a, .16, t), n * 3 + 3, life=2.1, twist=-.12 * clamp(-bq), clutch=np.maximum(ease(abs(bq) * 1.1), .9 * ease((late(a, .22, t) - .65) / .3) if np.ptp(a) > .2 else 0.), worry=.2 + .3 * abs(bq), brow_up=.3 * abs(bq)); return guard(T, look, sword, life=2.2, turn=.20 * bg, nod=.07 * abs(bg))
def quiet(tense=.4, alert=.2, lean=.12, who='white', **more):
    def go(T): box(T, head_of(T, who, T.F), tense, alert, lean, **more)
    return go
def two(T, a, b, k): return lerp(head_of(T, a, T.F), head_of(T, b, T.F), k)
def hit_at(T, default): e = [e['t'] for e in T.events if e['kind'] in ('hit', 'splinter')]; return min(e) if e else default
KH, QH = np.array([0, 12.33, 2.86]), np.array([1.7, 12.33, 2.78])                 # the faces of king and queen
def glance(t, look, face, a, b, d=.10):
    """Looks away from `look` to a face, from a to b"""
    return lerp(look, np.broadcast_to(face, look.shape), bump(t, a, a + d, b, b + d))
def face_of(s): return s.p.point('head', [.09, 0, .08])
def meet(T, who, target, w=1., seed=70):
    """The eyes of a knight (made before her) rest on the place where she really is; w: 0 keeps his own look"""
    p = T.poses[who]; e = ap(T_(p.R['head']), unit(target - p.point('head', [.09, 0, .10]))); j = dart(T.t, seed, .016); y = np.arctan2(e[:, 1], e[:, 0]) + j[:, 0]; a = np.arcsin(np.clip(e[:, 2], -1, 1)) + j[:, 1]
    for n, v, m in (('l', y, .6), ('r', -y, .6), ('u', a, .45), ('d', -a, .45)): k = f'n/{who}/sk_look_{n}'; o = T.d.get(k, np.zeros(T.F)); T.par(who, 'sk_look_' + n, o + (clamp(v / m, 0, .8) - o) * w)
FIELD = (2, -14, 2.2)                                                      # straight ahead over the arena: where a guard looks
# ---------- quiet shots ----------
def s4(T): w = head_of(T, 'white', T.F); t = T.t; s = lady_rail(T, w, .1, .15, seed=9, smile=.40, worry=.3); meet(T, 'white', face_of(s), 1 - up(t, 1.28, 1.36)); seated(T, 'king', glance(t, w, QH, 1.2, 2.2), .05, 0, 2, smile=.1, nod=.12 * bump(t, .5, .7, .75, 1.0)); seated(T, 'queen', glance(t, w, KH, .8, 1.9), .05, 0, 3, smile=.3, talk=bump(t, .9, 1.1, 1.6, 1.9)); guard(T, FIELD)
def s13(T):
    t = T.t; h = hit_at(T, .75); j = up(t, h + .10, h + .30); c = up(t, h + .45, h + 1.0); at = (h + .02, h + 1.0); box(T, two(T, 'white', 'dark', .5 * (1 - j)), .5 + .4 * j, .3 + .6 * j, .12 + .24 * j, jerk=j * (1 - .6 * c), at=at, chest=c, wide=.2 + .7 * j, worry=.4 + .4 * j, jaw_open=.35 * j, brow_up=.6 * j)
def s14(T): t = T.t; box(T, head_of(T, 'white', T.F), .4, .5 - .15 * up(t, .3, 1.3), .30 + .10 * up(t, .2, .9), at=(.5,), chest=1., worry=.6, wide=.3)
def s23(T): t = T.t; h = hit_at(T, .75); j = up(t, h + .12, h + .34); box(T, two(T, 'white', 'dark', .5 * (1 - j)), .5 + .5 * j, .4 + .6 * j, .15 + .26 * j, jerk=j, at=(.0, h + .02, h + .95, h + 1.5), wide=.3 + .7 * j, worry=.4 + .5 * j, jaw_open=.4 * j, brow_up=.6 * j)
def s24(T): t = T.t; box(T, head_of(T, 'white', T.F), 1., .9, .5 - .08 * up(t, 1.2, 2.0), at=(.12, .85, 1.45), jerk=1. - .35 * bump(t, .9, 1.1, 1.3, 1.8), wide=.9, worry=.9, jaw_open=.35, brow_up=.6)
def s26(T): t = T.t; box(T, two(T, 'white', 'dark', key(t, [(.3, 0), (.42, 1), (1.5, 1), (1.62, 0), (2.1, 0), (2.25, 1)])), .8, .6, .35, jerk=.7 * bump(t, .4, .6, .8, 1.4) + 0 * t, at=(.15, 1.05, 2.15, 2.85), wide=.5, worry=.8)
def s27(T): t = T.t; box(T, head_of(T, 'white', T.F), .8, .5, .35, at=(-.1, .75, 1.45), jerk=.6 * up(t, .9, 1.4), wide=.4, worry=.7 - .3 * up(t, 1.4, 1.9), blink=(.5, 1.7))
def s29(T):
    t, F = T.t, T.F; f = [k for k in ('p/sword_g#3', 'p/sword_g') if k in T.d]; fly = T.d[f[0]][:, :3, 3].astype(float) if f else V([-1, 4, 5], F); k = up(t, .60, .72); j = 1 - up(t, .7, 1.3)
    box(T, lerp(fly, head_of(T, 'white', F), k), .7, .8, .3, sword=False, at=(.05, .72), jerk=.8 * j + .2, wide=.6 * j, worry=.6 * j, smile=.6 * (1 - j), jaw_open=.35 * bump(t, .7, .85, 1.2, 1.6))
def s30(T): t = T.t; box(T, two(T, 'white', 'dark', .5 + 0 * t), .8, .6, .35, sword=False, at=(.0, .95, 1.9), jerk=.5 + .3 * up(t, 1.9, 2.05), wide=.4 + .4 * up(t, 1.92, 2.05), worry=.6)
# ---------- silk ----------
def silk(t, pins, rest, start, capsule=None, wind=.35, N=41, W=4, wide=.06, sub=40):
    """A strip of silk N x W points, simulated. pins: (index along the strip (rows, may slide), world place (rows,3), direction across (rows,3)). capsule: (a (rows,3), b, radius). Returns (rows, N, W, 3)."""
    F = len(t); ds = rest / (N - 1); dw = wide / (W - 1); dg = np.hypot(ds, dw); X = start.copy(); Y = X.copy(); out = np.zeros((F, N, W, 3)); h = 1 / FPS / sub; G = np.array([0, 0, -9.8]); num = np.arange(N); side = (np.linspace(-.5, .5, W) * wide * .6)[None, :, None]
    def con(A, B, L, k): d = B - A; l = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9; return d * (k * .5 * (l - L) / l)
    def solve(X, fr):
        i0 = int(fr); i1 = min(F - 1, i0 + 1); at = lambda q: q[i0] + (q[i1] - q[i0]) * (fr - i0)
        c = con(X[:-2], X[2:], 2 * ds, .10); X[:-2] += c; X[2:] -= c; c = con(X[:, :-3], X[:, 3:], wide, .25); X[:, :-3] += c; X[:, 3:] -= c
        c = con(X[:-1, :-1], X[1:, 1:], dg, .35); X[:-1, :-1] += c; X[1:, 1:] -= c; c = con(X[:-1, 1:], X[1:, :-1], dg, .35); X[:-1, 1:] += c; X[1:, :-1] -= c
        for a in (0, 1):
            A, B = X[:, a:W - 1:2], X[:, a + 1:W:2]; c = con(A, B, dw, .9); A += c; B -= c
        for a in (0, 1):
            A, B = X[a:N - 1:2], X[a + 1:N:2]; c = con(A, B, ds, 1.); A += c; B -= c
        if capsule is not None:
            A, B = at(capsule[0]), at(capsule[1]); u = B - A; q = A + np.clip(((X - A) @ u) / (u @ u), 0, 1)[..., None] * u; d = X - q; l = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9; X = np.where(l < capsule[2], q + d / l * capsule[2], X)
        for idx, pos, ac in pins: g = clamp(1.6 - abs(num - at(idx)))[:, None, None]; X += (at(pos) + side * unit(at(ac)) - X) * g
        return X
    def step(X, Y, fr, damp, blow, it):
        tt = t[0] + fr / FPS; f = G
        if blow: gust = blow * 6 * np.array([.6 + .5 * np.sin(5.1 * tt + 1), .8 * np.sin(3.7 * tt), .25 * np.sin(6.3 * tt)]); nn = unit(np.cross(np.gradient(X, axis=0), np.gradient(X, axis=1))); f = G + nn * np.sum(nn * (gust * (1 + .7 * np.sin(9 * tt - num[:, None] * .35))[..., None]), -1, keepdims=True)
        Z = X + (X - Y) * damp + f * h * h; Y = X
        for _ in range(it): Z = solve(Z, fr)
        return Z, Y
    for i in range(14 * sub): X, Y = step(X, Y, 0., .985, 0, 3)              # settles before the first row
    out[0] = X
    for f in range(1, F):
        for i in range(sub): X, Y = step(X, Y, f - 1 + (i + 1) / sub, .988, wind, 4)
        out[f] = X
    return out
def strip_start(pts, across, N=41, W=4, wide=.06):
    """Strip along a polyline"""
    pts = np.array(pts, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; q = np.linspace(0, d[-1], N); c = np.stack([np.interp(q, d, pts[:, i]) for i in range(3)], 1); return c[:, None] + np.linspace(-.5, .5, W)[None, :, None] * wide * unit(np.asarray(across, float))
# ---------- acted shots ----------
def s1(T):
    """She waits for him with the ribbon: rocks from foot to foot, draws the silk through her left hand, looks down at it, dares to look up. King and queen talk about it."""
    t, F = T.t, T.F; one = np.ones(F); w = head_of(T, 'white', F, (-1.38, 9.3, 2.5)); down = np.maximum(bump(t, .55, .65, 1.25, 1.37), bump(t, 2.02, 2.12, 2.58, 2.70)); foot = key(t, [(-.1, .9), (.35, .8), (1.15, -.9), (1.75, -.8), (2.55, .85), (3.4, .7)]); go = key(t, [(-.1, 0), (.35, 0), (1.15, 1), (1.75, 1), (2.55, 0), (3.4, .1)]); shy = bump(t, 1.95, 2.35, 2.6, 3.1)
    s = Person(LADY, t, (LX, 10.70), .10, pel=np.stack([.012 * go, .040 * foot, -.007 * abs(foot) - .006 * shy], 1), hip=.03 + .03 * go, back=.02 + .03 * shy, chest=.05 + .02 * shy - .03 * up(t, 2.7, 3.2), twist=.05 + .12 * late(foot, .15, t), side=-.065 * foot + .02 * shy, seed=3, rate=.32); s.step((0, 0, 0, .55 * clamp(-foot) ** 2), (0, 0, 0, .55 * clamp(foot) ** 2)); W = s.W; wd = {}
    # silk between two hands: the right one draws it out to the side and up, the left lets it run and follows; then they come together and the thumb rubs the edge
    pull = key(t, [(-.1, .25), (.30, 0), (.85, 1), (1.05, .95), (1.55, .1), (1.95, .55), (2.35, .15), (2.9, .45), (3.4, .3)]); fold = key(t, [(-.1, 0), (.45, .6), (1.0, 0), (1.5, 1), (2.1, .1), (2.6, .8), (3.3, .3)]); rub = .008 * np.sin(2 * PI * 1.7 * t) * up(t, 1.9, 2.2)
    for q in SIDE:
        g = SIDE[q]; R_ = q == '.R'; s.shoulder(q, .02 + .07 * shy + (.05 * pull if R_ else .03 * fold), .05 + .04 * pull * R_); wd[q] = s.p.P['pelvis'] + ap(W, np.stack([.27 + (.035 * pull if R_ else .03 * fold), g * (.095 + (.10 * pull if R_ else .035 * fold)) + rub * (1 if R_ else -.4), .165 + (.085 * pull if R_ else -.02 + .055 * fold) + .035 * shy], 1)); cu = .50 + .14 * np.sin(2 * PI * .9 * t + g) * (.4 + fold)
        s.hand(q, wd[q], ap(W, [.55, -g * .75, -.12]), ap(W, [.05, -g * .3, -1]), ap(W, [-.35, g * .7, -.75]), 'tips', curl=(cu, cu, cu * .65), th=.55 - .2 * rub * 60)
    look = lerp(w, (wd['.R'] + wd['.L']) / 2, down); s.gaze(look, tilt=.04 + .10 * up(t, 2.35, 2.9) - .07 * bump(t, .5, .8, 1.2, 1.6), nod=.07 * down + .05 * shy, share=.72); s.face((.58, 1.31, 2.06, 2.66, 3.12), smile=key(t, [(.3, .15), (.9, .28), (1.6, .18), (2.2, .42), (2.6, .40), (3.2, .58)]), jaw_open=.10 * up(t, 2.7, 3.1), brow_up=.28 * bump(t, 1.25, 1.45, 1.7, 2.0) + .28 * up(t, 2.62, 2.9), worry=.15 * (1 - up(t, 2.4, 3.)), press=.35 * bump(t, 1.9, 2.1, 2.4, 2.7)); s.hand_in(T, 'lady')
    L, R = wd['.L'], wd['.R']; ac = ap(W, V([.85, 0, .5], F)); a, b = R[0], L[0]; iL = 27. + 3.5 * pull - 1.5 * fold; X = silk(t, [(12. * one, R, ac), (iL, L, ac)], .95, strip_start([a + [-.01, -.03, -.28], a, (a + b) / 2 + [0, -.03, -.13], b, b + [.01, -.03, -.28]], ac[0]), wind=.45); T.d['r/ribbon'] = X.astype(np.float32); T.d['r/shown'] = np.ones(F, bool)
    # the king tells the queen something, she nods and answers, one after the other they look at their daughter
    her = s.p.P['head']; tk = bump(t, -.3, -.1, 1.15, 1.45); tq = bump(t, 1.35, 1.6, 2.35, 2.6); kl = lerp(lerp(V(QH, F), lerp(w, her, .5), up(t, 1.75, 1.87)), V(QH, F), bump(t, 2.75, 2.87, 4, 5)); ql = lerp(V(KH, F), lerp(w, her, .6), up(t, 2.32, 2.45))
    seated(T, 'king', kl, .06 + .14 * bump(t, -.2, .1, 1.3, 2.0) + .06 * up(t, 2.4, 3.1), 0., 1, side=-.15 * bump(t, -.4, -.1, 1.45, 2.2) + .09 * up(t, 1.9, 2.8), twist=.24 * bump(t, -.4, -.1, 1.5, 2.2), talk=tk, offer=bump(t, .05, .40, 1.0, 1.5), beard=up(t, 2.35, 3.0), nod=.10 * bump(t, 2.0, 2.15, 2.2, 2.45), smile=.12 + .25 * up(t, 1.9, 2.3))
    seated(T, 'queen', ql, .08 + .06 * bump(t, .3, .8, 2.2, 2.9) + .09 * bump(t, .55, 1.0, 1.15, 1.75), 0., 2, side=.12 * bump(t, .15, .75, 2.2, 3.0), twist=-.16 * bump(t, .0, .5, 2.4, 3.1), talk=tq, nod=.13 * (bump(t, .75, .9, .92, 1.08) + .7 * bump(t, 1.08, 1.2, 1.22, 1.4)), smile=.25 + .2 * up(t, 1.2, 1.6)); guard(T, lerp(V(FIELD, F), w, bump(t, 1.0, 1.15, 2.2, 2.4)), turn=-.14 * bump(t, .25, .95, 1.2, 1.9) + .12 * up(t, 2.35, 3.2), life=1.9); meet(T, 'white', face_of(s)); T.court = s
BOW_AT = .487; SWAP = 1.86; ARM = .076                                      # place of the bow along the upper arm, moment of the change, radius of the arm with its plates
def knot_dir(wp, a): o = ap(wp.R['uarm.R'], [.83, -.52, .22]); return unit(o - np.sum(o * a, 1, keepdims=True) * a)      # as in assets/actors/white.blend
def s3(T):
    """She ties the ribbon round his arm. a: along his arm (toward the elbow), O: outward (where the knot comes), c: across, to her left"""
    t, F = T.t, T.F; one = np.ones(F); wp = T.poses['white']; S, E = wp.P['uarm.R'], wp.P['farm.R']; a = unit(E - S); w = head_of(T, 'white', F); O = knot_dir(wp, a); K0 = S + (E - S) * BOW_AT; K = K0 + O * (ARM + .012)
    # the body works with the hands: in over the rail (the right foot leaves the floor), a tug rocks her back, in again for the loops, two short pulls, a look at it from the side, then the left hand finds the rail and pushes her up
    tug = pulse(t, (1.17,), .13, .22); jerk = pulse(t, (2.05, 2.31), .15, .15); pat = pulse(t, (2.56, 2.70), .06, .07)
    near = spline(t, [(-.1, .72), (.25, .86), (.62, 1.04), (.90, 1.06), (1.17, .92), (1.34, .83), (1.48, .87), (1.74, 1.09), (1.93, 1.06), (2.05, .93), (2.17, 1.0), (2.30, .87), (2.52, 1.0), (2.68, .93), (2.95, .70), (3.25, .34), (3.50, .13), (3.75, .05)]); stand = up(t, 2.78, 3.45); fly = bump(t, .35, .72, 1.02, 1.42); weight = key(t, [(-.1, .1), (.65, 1), (1.05, .9), (1.45, -.1), (1.95, -.35), (2.45, .55), (2.75, .5), (3.15, -.5), (3.6, -.25)])          # + = on the left foot
    lead = key(t, [(-.1, .05), (.6, -.08), (1.17, .08), (1.65, -.07), (2.05, .05), (2.5, -.10), (2.75, -.08), (3.2, .05), (3.6, .02)])
    W = V([0, 0, 0], F)[:, :, None] + rot('z', .20 - PI / 2); f0 = ap(W, [1, 0, 0]); c = np.cross(a, O); c = c * np.sign(np.sum(c * ap(W, [0, 1, 0]), 1).mean())
    # her two hands from the arm's centre:    c (to her left), O (outward), a (toward his elbow)
    pr = spline(t, [(-.1, [-.15, .12, .09]), (.35, [-.14, .10, .03]), (.75, [-.12, .14, .01]), (1.0, [.015, .115, .012]), (1.12, [.099, .104, .012]), (1.21, [.112, .10, .012]), (1.32, [.05, .112, .02]), (1.45, [-.035, .112, .012]), (1.60, [-.02, .112, .02]), (1.75, [-.035, .104, .005]), (1.92, [-.040, .100, .004]), (2.05, [-.074, .100, .006]), (2.16, [-.066, .100, .006]), (2.29, [-.084, .100, .006]), (2.36, [-.081, .101, .007]), (2.50, [-.10, .128, .02])])
    pl = spline(t, [(-.1, [.17, .05, .09]), (.35, [.15, .06, .03]), (.75, [.13, .14, -.01]), (1.0, [-.015, .145, -.012]), (1.12, [-.070, .126, -.012]), (1.21, [-.082, .118, -.010]), (1.32, [-.05, .125, -.02]), (1.45, [.035, .118, -.012]), (1.60, [.045, .112, .0]), (1.75, [.028, .108, .008]), (1.92, [.040, .100, .004]), (2.05, [.074, .100, .006]), (2.16, [.066, .100, .006]), (2.29, [.084, .100, .006]), (2.34, [.081, .101, .007]), (2.44, [.045, .13, .01]), (2.56, [.012, .100, .01]), (2.63, [.012, .109, .01]), (2.70, [.010, .099, .01]), (2.90, [.010, .100, .01])])
    Oh = unit(O * .45 + np.array([0, 0, 1.])); Oh = unit(Oh - np.sum(Oh * a, 1, keepdims=True) * a); ch = np.cross(a, Oh); ch = ch * np.sign(np.sum(ch * c, 1, keepdims=True)); turn = up(t, 1.42, 1.80); Oh, ch = unit(lerp(Oh, O, .75 * turn)), unit(lerp(ch, c, .75 * turn))      # her hands work from above, over his forearm; for the bow they turn to where it sits
    pt = lambda q: K0 + ch * q[:, :1] + Oh * q[:, 1:2] + a * q[:, 2:3]; PR, PL = pt(pr), pt(pl); busy = bump(t, -.1, .2, 1.85, 2.0)
    for again in range(6):                                                  # leans in as far as her hands need
        s = Person(LADY, t, (LX + .18, 10.53), .20, pel=np.stack([.05 * near - .020 * tug - .012 * jerk, .030 * weight, -.01 * near - .012 * up(t, 2.6, 3.) + .022 * fly - .010 * clamp(-weight)], 1), hip=.05 + .50 * near, back=.02 + .22 * near - .035 * tug - .02 * jerk, chest=.03 + .24 * near - .04 * tug - .03 * jerk, twist=.08 * near + lead, side=-.05 * weight + .6 * lead, seed=5, rate=.33, sway=.7, deep=.6 * np.sin(2 * PI * .33 * t + 3) * (1 - up(t, 1.6, 1.9)) + .9 * bump(t, 1.6, 1.9, 2.32, 2.62) - .5 * bump(t, 2.35, 2.7, 2.9, 3.3))
        s.step((0, 0, 0, .25 * clamp(-weight)), (-.13 * up(t, .40, .85) + .10 * up(t, 2.95, 3.25), .02 * up(t, .4, .85), .085 * fly + .015 * bump(t, 2.92, 3.05, 3.12, 3.26), .85 * fly + .30 * bump(t, 1.3, 1.5, 2.6, 3.0) + .15 * bump(t, 2.92, 3.05, 3.12, 3.3)))
        for q, P_ in (('.R', PR), ('.L', PL)):
            g = SIDE[q]; s.shoulder(q, .05 + .10 * tug + .12 * jerk + (.13 * bump(t, 2.80, 2.98, 3.12, 3.4) if q == '.L' else .05 * bump(t, 2.5, 2.8, 3.0, 3.3)), .22 * near - .10 * tug - .10 * jerk); away = up(t, 2.52, 3.16) if q == '.R' else up(t, 2.70, 3.20); touch = up(t, 2.38, 2.54) if q == '.L' else 0 * one; C = s.p.R['chest']; rest = V([LX + .18 + .15, RAIL_Y - .005, RAIL_Z + .008], F) if q == '.L' else s.p.point('chest', [.150, .015, .125]); tgt = lerp(P_, rest, away) + np.sin(PI * away)[:, None] * (np.array([.02, .06, .07]) if q == '.L' else ap(s.W, [.07, 0, -.02]))
            fd = lerp(lerp(unit(f0 * .65 - O * .55 - c * g * .55), unit(f0 * .85 - c * .45 - O * .25), touch), V([g * -.12, -1, -.18], F) if q == '.L' else ap(C, unit([.12, .72, .60])), away); pd = lerp(lerp(unit(-O * .5 - c * g * .9 - f0 * .1), -O, touch), V([0, -.1, -1], F) if q == '.L' else ap(C, [-1, .2, .1]), away); u, n = HAND['lady' + q]; h = s.sk.length('hand' + q, 'fing1' + q); at = lerp(V(u * h * 1.55 + n * .045, F), V(u * h * 1.05 + n * .015, F), np.maximum(touch, away))
            work = busy * .15 * np.sin(2 * PI * 2.1 * t + (0 if q == '.L' else 2.2)); cu = .55 + work + .18 * (tug + jerk) - .37 * touch * (1 - away) - (.25 * away if q == '.R' else -.10 * away); out = .4 * tug + jerk
            s.hand(q, tgt, fd, pd, ap(W, np.stack([-.45 * one - .25 * out, g * (.85 + .35 * out), (-.25 + .5 * touch * (1 - away) + .30 * out) if q == '.L' else .75 * bump(t, 1.5, 1.9, 2.4, 2.75) - .55 * up(t, 2.55, 2.95) + .20 * out], 1)), at, curl=(cu, cu + .5 * work, cu * .7), th=.5 - .3 * touch - .6 * work)
        full = LADY.length('uarm.L', 'farm.L') + LADY.length('farm.L', 'hand.L'); miss = np.max([s.res[q] + np.maximum(0, np.linalg.norm(s.p.P['hand' + q] - s.p.P['uarm' + q], axis=1) - .955 * full) for q in SIDE], 0) * (near > .5); kern = np.exp(-.5 * (np.arange(-8, 9) / 2.) ** 2); near = near + 3.2 * np.convolve(np.pad(miss, 8, mode='edge'), kern / kern.sum(), 'valid')
    look = lerp(K, w, np.maximum(bump(t, 1.22, 1.30, 1.50, 1.58) + key(t, [(2.60, 0), (2.70, 1)]), 1 - up(t, .10, .20))); s.gaze(look, nod=.04 * near + .05 * jerk + .09 * bump(t, 3.02, 3.16, 3.2, 3.42), tilt=key(t, [(-.1, -.02), (.6, .11), (1.15, .04), (1.6, -.11), (2.0, -.06), (2.32, .02), (2.55, .20), (2.72, .17), (3.1, -.04), (3.6, .06)]), lag=.09)
    s.face((.15, 1.22, 1.56, 2.40, 3.24), press=.55 * bump(t, .3, .6, 2.2, 2.42) * (1 - bump(t, 1.2, 1.32, 1.5, 1.62)), brow_down=.28 * bump(t, .4, .8, 2.2, 2.45), worry=.45 * bump(t, 2.3, 2.6, 2.8, 3.2) + .12, brow_up=.3 * bump(t, 2.62, 2.8, 3.0, 3.4), smile=.30 * bump(t, 1.22, 1.40, 1.50, 1.75) + .55 * key(t, [(2.36, 0), (2.60, .45), (2.8, .5), (3.25, 1)]) + .1, jaw_open=.08 * up(t, 2.8, 3.1)); s.hand_in(T, 'lady')
    # the silk: under his arm, up on both sides, crossed on top, then it folds into the bow that is part of White
    iR = spline(t, [(-.1, 9.), (.8, 10.), (1.18, 7.5), (1.45, 9.), (2., 9.)]); st = strip_start([PR[0] + [0, -.02, -.24], PR[0], K0[0] - Oh[0] * .17 - ch[0] * .07, K0[0] - Oh[0] * .17 + ch[0] * .07, PL[0], PL[0] + [0, -.02, -.24]], a[0]); X = silk(t, [(iR, PR, a), (40 - iR, PL, a)], 1.0, st, (K0 - a * .10, K0 + a * .12, ARM), wind=.25, sub=24)
    X = lerp(X.reshape(F, -1, 3), bow_curve(K0, O, c, a).reshape(F, -1, 3), up(t, 1.38, 1.78)[:, None]).reshape(X.shape); swap = t >= SWAP; T.d['r/ribbon'] = X.astype(np.float32); T.d['r/shown'] = ~swap; T.par('white', 'show_bow', swap.astype(float))
    T.event(.62, 'cloth', K[15], .5); T.event(1.15, 'cloth', K[28], .7); T.event(2.05, 'cloth', K[49], .8); T.event(2.30, 'cloth', K[55], .6); her = s.p.P['head']
    # the king strokes his beard while he watches, lets go, leans over to the queen and says something; the guard looks down at them for a moment and is a guard again
    kl = lerp(lerp(her, K, .4), V(QH, F), bump(t, 2.02, 2.14, 3.0, 3.12)); ql = glance(t, lerp(her, K, .5), KH, 1.75, 2.9); tk = bump(t, 2.15, 2.35, 2.95, 3.15)
    seated(T, 'king', kl, .14 + .10 * bump(t, .1, .6, 1.5, 2.1) + .05 * tk, 0., 1, side=.10 * bump(t, -.4, .0, 1.6, 2.3) - .15 * bump(t, 1.75, 2.35, 2.95, 3.6), twist=-.10 * bump(t, -.4, 0, 1.6, 2.2) + .20 * bump(t, 1.9, 2.4, 3.0, 3.6), beard=bump(t, -.35, .22, 1.52, 2.10), stroke=key(t, [(.25, 0), (.72, 1), (.95, .15), (1.42, 1), (1.6, .9)]), talk=tk, offer=.8 * bump(t, 2.2, 2.55, 2.85, 3.3), nod=.09 * bump(t, 3.12, 3.25, 3.3, 3.5) + .07 * bump(t, 1.18, 1.32, 1.36, 1.55), smile=.1 + .3 * up(t, 2.0, 2.4), brow_up=.25 * bump(t, 2.0, 2.2, 3.1, 3.5))
    seated(T, 'queen', ql, .14 + .08 * bump(t, .55, 1.05, 1.25, 1.75), 0., 2, side=.11 * bump(t, 1.9, 2.5, 3.0, 3.6), twist=-.14 * bump(t, 1.8, 2.3, 3.0, 3.6), nod=.12 * bump(t, 2.6, 2.75, 2.8, 3.0), smile=.30 + .2 * up(t, 1.8, 2.4), brow_up=.2 * bump(t, 1.8, 2., 2.8, 3.1)); guard(T, lerp(V(FIELD, F), her, .8 * bump(t, .55, .75, 1.75, 1.95)), turn=-.05 * bump(t, .7, 1.3, 1.9, 2.6), life=1.9, share=.85, nod=.12 * bump(t, .8, 1.05, 1.75, 2.1)); meet(T, 'white', face_of(s)); T.court = s
def bow_curve(K0, O, c, a, N=41, W=4, wide=.06):
    """The strip as a tied bow: once round the arm, two loops, two tails"""
    F = len(K0); P = np.zeros((F, N, 3)); D = np.zeros((F, N, 3)); r = ARM
    for i, u in enumerate(np.linspace(-1, 1, N)):
        k, g = abs(u), np.sign(u) or 1.
        if k < .36: an = PI * (1 - k / .36); q = [np.sin(an) * g * r * 1.03, np.cos(an) * r * 1.03, 0]; d = a
        elif k < .74: m = (k - .36) / .38 * 2 * PI; q = [g * (.040 - .040 * np.cos(m)), r + .012 + .025 * np.sin(m / 2), .024 * np.sin(m)]; d = unit(O * .5 + a * .8 * (np.cos(m) or .1))
        else: m = (k - .74) / .26; q = [g * (.010 + .035 * m), r + .016 - .045 * m * m, .17 * m]; d = c
        P[:, i] = K0 + c * q[0] + O * q[1] + a * q[2]; D[:, i] = d
    return P[:, :, None] + np.linspace(-.5, .5, W)[None, None, :, None] * (wide * D)[:, :, None]
def s8(T):
    """The stands roar. The king is pleased: he throws himself back, laughs, beats the arm of his throne twice and nods to the noise; the queen leans over and says something to him, he hears it late; the princess takes hold of the rail, goes up on her toes to see over the field, holds her breath and comes down again"""
    t, F = T.t, T.F; far = V([38, 1.05, 2.6], F); near = V([6, -1, 1.2], F); f = V([14, -3, 2.0], F); look = lerp(f, far, up(t, .28, .36)); rk = key(t, [(-.1, .0), (.30, .1), (.66, 1), (1.05, .8), (1.4, .35)]); knead = lambda d: .5 + .5 * np.sin(2 * PI * (1.25 * t - d))
    s = lady_rail(T, lerp(look, near, bump(t, 1.16, 1.22, 1.6, 1.7)), .55 + .45 * up(t, .25, .55) * knead(.1), .17 + .11 * rk, seed=2, jerk=.35 * rk, rock=.5, toes=spring(up(t, .42, .78), 2.2, .62) - up(t, 1.10, 1.38), slide=(.03 * up(t, .15, .45), .02 * up(t, .22, .5)), blink=(.32, 1.18), deep=key(t, [(-.1, -.3), (.62, 1.5), (1.05, 1.35), (1.4, -.5)]), wide=.45 * up(t, .3, .5), worry=.45, press=.3 * up(t, .95, 1.2), jaw_open=.16 * bump(t, .45, .65, .9, 1.1), brow_up=.35 * up(t, .40, .65), nod=-.07 * rk, tilt=.05 * rk)
    hits = (.52, .86); back = spring(up(t, -.05, .30), 1.8, .55)
    seated(T, 'king', lerp(lerp(V([16, 2, 2.6], F), f, up(t, .40, .50)), V(QH, F), up(t, .98, 1.08)), .22 - .16 * back + .15 * up(t, .34, .62) - .06 * up(t, .95, 1.3), .15, 1, side=.09 * up(t, .1, .5) - .16 * up(t, .92, 1.35), twist=-.10 * bump(t, -.2, .1, .4, .7) + .16 * up(t, .95, 1.35), slap=.17 * np.maximum(pulse(t, (hits[0] - .10,), .17, .06), pulse(t, (hits[1] - .10,), .15, .06)), smile=.35 + .35 * up(t, .0, .35), jaw_open=.30 * bump(t, .08, .25, .55, .85), brow_up=.35 * bump(t, .05, .25, .9, 1.2), nod=.09 * pulse(t, (hits[0] + .02, hits[1] + .02), .10, .2) - .08 * bump(t, -.1, .12, .25, .5) + .08 * bump(t, 1.12, 1.24, 1.27, 1.45)); [T.event(q, 'cloth', [-.4, 12.19, 2.1], .4) for q in hits]
    seated(T, 'queen', lerp(V([16, 2, 2.6], F), V(KH, F), up(t, .30, .40)), .10 + .13 * up(t, .30, .85), .1, 5, side=.13 * up(t, .30, .85), twist=.12 * (1 - up(t, .25, .7)) - .20 * up(t, .30, .85), talk=bump(t, .52, .64, 1.12, 1.28), nod=.08 * bump(t, .70, .82, .85, 1.0) + .05 * bump(t, 1.0, 1.1, 1.12, 1.25), tilt=.10 * up(t, .4, .8), smile=.22 + .22 * up(t, 1.0, 1.25), brow_up=.35 * bump(t, .45, .6, 1.0, 1.2), worry=.1); guard(T, lerp(V([10, 0, 2.6], F), V([20, -2, 2.2], F), up(t, .40, .55)), turn=.18 - .14 * up(t, .15, .9), life=2.)
def s15(T):
    """Relief: a last small breath held, then it goes out of her: shoulders fall, knees give a little, the hands slide down from her chest, she laughs without a sound, and turns after him: eyes, head, trunk, the other foot"""
    t, F = T.t, T.F; one = np.ones(F); out = up(t, .16, .56); fall = spring(up(t, .16, .40), 2.3, .50); go = up(t, .52, 1.12); laugh = up(t, .52, .66) * np.maximum(0, np.sin(2 * PI * 4.2 * (t - .50))) * (1 - .35 * up(t, .8, 1.1)); wt = key(t, [(-.1, -.9), (.30, -.8), (.98, 1), (1.3, 1)])
    look = np.stack([key(t, [(-.1, 11.), (.12, 11.5), (1.1, 24.)]), -1.05 * one, 2.4 * one], 1); s = Person(LADY, t, (LX, 10.72), .22, pel=np.stack([.010 - .020 * fall + .012 * go, .045 * wt, .006 - .024 * fall + .012 * go - .006 * abs(wt)], 1), hip=.06 - .03 * fall, back=.02 + .06 * fall - .05 * go + .012 * laugh, chest=-.03 + .11 * fall - .07 * go + .030 * laugh, twist=.12 + .30 * go, side=-.075 * wt + .02 * fall, seed=4, sway=.6, deep=1.2 + .5 * bump(t, -.1, .14, .15, .20) - 2.5 * out + 1.1 * up(t, .72, 1.12) + .5 * laugh); s.step((0, 0, 0, .45 * clamp(-wt)), (0, 0, 0, .60 * clamp(wt))); C = s.p.R['chest']
    # her hands are folded, fingers between fingers: wrung tight under her chin, let go of each other a little with the breath, sink, and are pressed together once more when she laughs
    low = up(t, .24, .90); wring = clamp(1 - .75 * out + .10 * np.sin(2 * PI * 1.6 * t) * (1 - out) + .55 * bump(t, .66, .84, .98, 1.3)); rub = .16 * np.sin(2 * PI * 1.1 * t + .6) * (.4 + .6 * low); mid = s.p.P['chest'] + ap(C, np.stack([.172 + .030 * np.sin(PI * low) + .012 * low - .010 * wring + .006 * laugh, .004 + .012 * np.sin(PI * low), .150 - .150 * low + .014 * wring + .012 * laugh], 1))
    for q in SIDE:
        g = SIDE[q]; s.shoulder(q, .17 - .23 * fall + .05 * laugh + .02 * go + .03 * wring, .20 - .10 * out + .05 * wring); roll = .30 * low + rub * g * .5; u, n = HAND['lady' + q]; h = LADY.length('hand' + q, 'fing1' + q)
        fu = unit(np.stack([.42 + .35 * low, -g * (.40 + .10 * low), .82 - .45 * low + g * rub * .5], 1)); pa = unit(np.stack([-.50 + 0 * t, -g * (.86 + 0 * t), -.12 + .25 * roll], 1)); cu = .86 + .34 * wring + .07 * np.sin(2 * PI * 1.3 * t + 1.3 * g)
        s.hand(q, mid + ap(C, [0, -g * (.004), .007 * g]), ap(C, fu), ap(C, pa), ap(C, unit([-.35, g * .85, -.75])), u * h * 1.02 + n * .020, curl=(cu, cu * .92, .55 + .15 * wring), th=.45 + .25 * wring); s.thumb(q, .70 + .25 * wring)
    s.gaze(look, tilt=.03 + .12 * bump(t, .2, .5, .75, 1.1), nod=.17 * bump(t, .16, .42, .50, .84) - .03 * go + .035 * laugh, lag=.12, share=.92); s.face((), worry=.6 * (1 - out) + .05, brow_up=.6 * (1 - up(t, .2, .6)) + .22 * up(t, .6, .9), wide=.55 - .45 * out, smile=.12 + .66 * up(t, .34, .78), jaw_open=.30 * bump(t, .14, .30, .42, .60) + .16 * up(t, .52, .68) + .05 * laugh, gasp=.35 * bump(t, .10, .26, .40, .62), asym=.25); s.par['sk_blink'] = np.maximum(s.par['sk_blink'], .96 * bump(t, .26, .34, .44, .56)); s.hand_in(T, 'lady'); T.court = s
    # the king: slaps the arm of his throne, falls back into it, nods to the queen; the guard's helmet comes round last
    T.event(.2, 'breath', s.p.P['head'][6], .8, who='lady'); hit = .47; lift = .19 * key(t, [(.10, 0), (.33, 1), (hit, 0), (hit + .10, .16), (hit + .19, 0)]); back = spring(up(t, .50, .82), 1.9, .5)
    seated(T, 'king', glance(t, look, QH, .80, 2.), .54 + .05 * up(t, .1, .33) - .46 * back, .5 - .4 * up(t, .5, .8), 2, side=.10 * up(t, .05, .33) - .17 * up(t, .55, 1.05), twist=.16 * up(t, .6, 1.1), slap=lift, nod=.13 * pulse(t, (hit + .03,), .09, .2) - .10 * bump(t, .52, .7, .8, 1.1), smile=.45 * up(t, .40, .70), brow_down=.35 * (1 - up(t, .3, .5)), brow_up=.35 * up(t, .45, .65), jaw_open=.34 * bump(t, .38, .50, .74, .95), lag=.10); T.event(hit, 'cloth', [-.4, 12.19, 2.1], .7)
    seated(T, 'queen', late(look, .08, t), .3 - .16 * up(t, .3, .9), .3, 3, clutch=1 - .8 * up(t, .45, 1.1), side=.08 * up(t, .5, 1.1), smile=.3 * out, worry=.4 * (1 - out)); guard(T, lerp(V([3, -9, 2.2], F), look, up(t, .30, .50)), turn=-.06 * up(t, -.1, .35) + .19 * up(t, .40, 1.1), share=.95, lag=.10, freq=1.8, nod=.05 * bump(t, .3, .5, .55, .8))
def s16(T):
    """Over her shoulder: she follows him with the whole body, steps up to the rail, leans out, nods back a beat after him, and the hand opens toward him"""
    t, F = T.t, T.F; one = np.ones(F); w = head_of(T, 'white', F); back = key(t, [(1.34, 0), (1.46, -.18), (1.70, 1), (1.82, .92), (2.12, 0), (2.4, 0)]); turn = np.arctan2(w[:, 0] - LX, 10.7 - w[:, 1]); st = up(t, .22, .62); out = key(t, [(-.1, 0), (.35, .1), (1.05, .75), (1.40, .7), (1.95, .85), (2.4, .62)]); wt = key(t, [(-.1, .9), (.20, 1), (.72, -.8), (1.25, -.6), (1.95, .7), (2.4, .6)]); hold = 1 - up(t, 1.60, 2.10)
    s = Person(LADY, t, (LX + .03, 10.72), .10 + .10 * turn[0], pel=np.stack([.09 + .055 * out, .045 * wt, -.012 - .006 * abs(wt) - .012 * back + .018 * up(t, 1.8, 2.2)], 1), hip=.08 + .20 * out + .04 * back, back=.03 + .07 * out + .03 * back, chest=.04 + .07 * out + .05 * back, twist=.25 * late(turn, .16, t) - .05, side=-.07 * wt, seed=6, rate=.34)
    s.step((.0 * t, 0, .012 * bump(t, 1.35, 1.48, 1.55, 1.7), .55 * clamp(-wt)), (.05 * st - .03, 0, .035 * bump(t, .22, .40, .45, .62), .35 * bump(t, .16, .3, .4, .6) + .55 * clamp(wt) * up(t, 1.2, 1.9))); s.shoulder('.L', .02 + .07 * clamp(wt), .30); s.shoulder('.R', .02 + .04 * bump(t, 1.5, 1.8, 2.0, 2.4), .15 + .12 * (1 - hold)); k = up(t, .92, 1.34); on_rail(s, '.L', x=.23 - .09 * k, hard=clamp(.2 + .5 * out + .3 * noise(t, 88, .5)))
    C = s.p.R['chest']; o = 1 - hold; to = unit(w - s.p.P['uarm.R']); tgt = lerp(s.p.point('chest', [.142, .035, .115]) + ap(C, np.stack([0 * t, 0 * t, .010 * noise(t, 89, .6)], 1)), s.p.P['uarm.R'] + to * .43 + ap(s.W, [0, -.05, -.10]), o) + np.sin(PI * o)[:, None] * ap(s.W, [.03, -.03, -.03]); cu = .20 + .10 * noise(t, 90, .7) + .10 * np.sin(PI * o)
    s.hand('.R', tgt, lerp(ap(C, unit([.12, .72, .60])), unit(to + [0, 0, .30]), o), lerp(ap(C, [-1, .2, .1]), unit(np.array([.75, -.1, .55])), o), lerp(ap(C, [-.25, -.75, -.8]), V([-.8, .2, -.9], F), o), 'palm', curl=(cu, cu + .05, cu), th=.1)
    s.gaze(w, nod=.21 * back, tilt=.10 * bump(t, .3, .9, 1.3, 1.7) - .06 * up(t, 1.8, 2.2), share=.88); s.face((.9, 1.5), smile=key(t, [(.4, .25), (.95, .42), (1.35, .40), (1.75, .62)]), worry=.25, brow_up=.2 * back); s.hand_in(T, 'lady'); T.event(.4, 'breath', s.p.P['head'][10], .4, who='lady')
    seated(T, 'king', glance(t, w, lerp(s.p.P['head'], V(QH, F), up(t, 1.85, 1.97)), 1.42, 2.6), .22 - .10 * up(t, 1.4, 2.), 0., 3, side=.12 * bump(t, .2, .9, 1.4, 2.1) - .10 * up(t, 1.6, 2.3), beard=bump(t, .35, .95, 1.45, 2.05), stroke=key(t, [(.9, 0), (1.4, 1)]), nod=.14 * bump(t, 1.45, 1.6, 1.65, 1.9), smile=.12 + .3 * up(t, 1.5, 1.95), brow_up=.2 * up(t, 1.5, 1.8)); seated(T, 'queen', glance(t, w, KH, 1.72, 2.6), .14 + .06 * bump(t, .4, 1.0, 1.5, 2.0), 0., 5, smile=.3 + .15 * up(t, 1.7, 2.1)); guard(T, w, turn=.16 * late(turn, .4, t), life=1.9); meet(T, 'white', face_of(s), up(t, .02, .10)); T.court = s
SHOTS = {1: s1, 3: s3, 4: s4, 8: s8, 9: quiet(.6, .3, .15), 10: quiet(.6, .3, .15), 11: quiet(.7, .3, .2), 12: quiet(.7, .4, .2, at=(-.1, .7)), 13: s13, 14: s14, 15: s15, 16: s16, 19: quiet(.6, .3, .15), 20: quiet(.8, .4, .2, who='dark'), 23: s23, 24: s24, 26: s26, 27: s27, 29: s29, 30: s30}
