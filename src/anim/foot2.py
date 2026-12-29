"""Shots 29 (White catches the sword and gets up) and 30 (swords crossed). By foot2. White looks along +X, Dark along -X; angles below are always the man's own: pitch + = leans forward, yaw + = turns to his left, roll + = leans to his right.
The sword leads and the hand follows it exactly: Man.sword(M) puts wrist and arm where the grip wants them. After the blow both swords are computed from the crossing point, so the blades stay together by construction. `keys` in both shots: hand path and turn of the blade, tuned so that wrist and elbow stay easy (LAST only serves outside checks)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from skel import *
from mocap import Clip, smooth, smooth_rot, joint
try: from ground import height
except Exception: height = lambda x, y: np.zeros(np.broadcast(x, y).shape)
def g3(x, y, face, yaw): c, q = np.cos(yaw) * face[0, 0], np.sin(yaw) * face[0, 0]; return np.mean([gz(x + c * d, y + q * d) for d in (-.06, 0, .06, .12)])     # mean height under a sole
def gz(x, y): return float(np.asarray(height(np.float64(x), np.float64(y))).reshape(-1)[0])
SHARE = ROOT + '/cache/share'; LAST = {}
v3 = lambda *a: np.stack(np.broadcast_arrays(*[np.asarray(x, float) for x in a]), -1)
def mv(R, v): return (np.asarray(R) @ np.asarray(v, float)[..., None])[..., 0]
def lag(x, tau):
    """Follows x with a delay of tau seconds, softly (two low passes)"""
    y = np.asarray(x, float).copy(); k = 1 - np.exp(-1 / FPS / max(1e-4, tau / 2))
    for _ in range(2):
        z = y[0] * 1.; o = []
        for q in y: z = z + (q - z) * k; o.append(np.copy(z))
        y = np.array(o)
    return y
def ring(t, t0, freq, damp, phase=0.):
    """0 before t0, then a decaying swing that starts at 0 (or at sin(phase))"""
    a = np.maximum(0, t - t0); return np.where(t >= t0, np.sin(2 * np.pi * freq * a + phase) * np.exp(-damp * a), 0)
def bump(t, t0, up, down):
    """A soft push: 0 before t0, 1 at t0 + up, back to 0 at t0 + up + down"""
    return ease((t - t0) / up) * (1 - ease((t - t0 - up) / down))

# ---------- hands ----------
def handframe(sk, s):
    """In the rest pose: f toward the knuckles, t toward the thumb, n out of the palm"""
    f = unit(sk.rest['fing1' + s] - sk.rest['hand' + s]); t = unit(np.array([1., 0, 0]) - f[0] * f); n = np.cross(f, t) * (-1 if s == '.L' else 1); n = n if n[1] * (1 if s == '.R' else -1) > 0 else -n; return f, t, n
def griplocal(sk, s): f, t, n = handframe(sk, s); k = sk.rest['hand.R'][2] / .977; return (sk.rest['fing1' + s] - sk.rest['hand' + s]) * .9 + n * .026 * k
TILT = .60                                                    # the blade leans this far out of the fist toward the knuckles
def swordhand(sk):
    """Rotation of the sword in the right hand's frame"""
    f, t, n = handframe(sk, '.R'); x = t * np.cos(TILT) + f * np.sin(TILT); y = -(f * np.cos(TILT) - t * np.sin(TILT)); return np.stack([x, y, np.cross(x, y)], -1)
def shieldhand(sk):
    """Rotation of the shield (face +X, top +Z) in the left hand's frame: thumb up, knuckles toward the man's right, forearm along the back of the shield"""
    f, t, n = handframe(sk, '.L'); z = t; y = -f; return np.stack([np.cross(y, z), y, z], -1)
FACE = {'white': np.eye(3), 'dark': rot('z', np.pi)}
def blade(face, pitch, yaw=0., roll=0.):
    """World rotation of a sword held by a man with this facing. pitch: 0 = point forward, pi/2 = up, more = back over the shoulder; the edge leads in this swing"""
    pitch, yaw, roll = np.broadcast_arrays(*[np.asarray(a, float) for a in (pitch, yaw, roll)]); return face @ rot('z', yaw) @ rot('y', -pitch) @ rot('x', np.pi / 2 + roll)

# ---------- feet ----------
def feet(t, sk, side, face, plants, y0, lift=.09, toe=.55, heel=.32, roll=.2, slap=.09, late=1.):
    """plants: [(lands, leaves, x, y, yaw)] in order; first lands = -9, last leaves = 99. Returns ankle (F,3), foot rotation, toe bend, on the ground (F,), landings.
    Planted: ankle still, sole flat; then the heel rises around the ball, the foot swings and lands on the heel."""
    F = len(t); f = sk.rest['foot' + side]; b = sk.rest['toe' + side] - f; k = f[2] / .094; A = np.zeros((F, 3)); R = np.zeros((F, 3, 3)); bend = np.zeros(F); on = np.zeros(F, bool); down = []; h = f[2]; ball = np.array([b[0], b[1], -h]); hl = np.array([-.055 * k, 0, -h])
    def at(p, x, y, yaw, pivot): Q = face @ rot('z', yaw); base = np.array([x, y, h + g3(x, y, face, yaw)]) + Q @ pivot; W = Q @ rot('y', p); return base - W @ pivot, W
    for i, u in enumerate(t):
        for j, (a, e, x, y, yaw) in enumerate(plants):
            nxt = plants[j + 1] if j + 1 < len(plants) else None
            if a <= u <= e:
                p = 0.
                if nxt is not None and u > e - roll: p = toe * ((u - e + roll) / roll) ** 2
                if a > -5 and u < a + slap: p = -heel * (1 - (u - a) / slap)
                A[i], R[i] = at(p, x, y, yaw, ball if p >= 0 else hl); bend[i] = -max(p, 0); on[i] = True; break
            if nxt is not None and e < u < nxt[0]:
                n0, n1 = at(toe, x, y, yaw, ball), at(-heel, *nxt[2:], hl); w = ((u - e) / (nxt[0] - e)) ** (late if np.isscalar(late) else late[j]); s = .88 * w * w * (3 - 2 * w) + .12 * w; q = toe + (-heel - toe) * ease(w * 1.05); yw = yaw + (nxt[4] - yaw) * ease(w); L = min(1., np.linalg.norm(n1[0] - n0[0]) / .45); far = lift if np.isscalar(lift) else lift[j]
                A[i] = n0[0] + (n1[0] - n0[0]) * s + [0, 0, far * np.sin(np.pi * w ** .85) * (.45 + .55 * L)]; R[i] = face @ rot('z', yw) @ rot('y', q); bend[i] = -toe * (1 - ease(w / .4)); low = min((A[i] + R[i] @ c)[2] - gz(*(A[i] + R[i] @ c)[:2]) for c in (ball, hl)); A[i, 2] += max(0, .025 * np.sin(np.pi * w) - low); break
    for a, e, x, y, yaw in plants:
        if a > -5: down.append((a, np.array([x, y, gz(x, y)])))
    return A, R, bend, on, down

# ---------- the man ----------
class Man:
    def __init__(s, sk, t): s.sk, s.t, s.F, s.face = sk, t, len(t), FACE[sk.name]; s.p = Pose(sk, s.F); s.k = sk.rest['pelvis'][2] / 1.016; s.short = {}
    def R(s, yaw=0., pitch=0., roll=0.): return s.face @ rot('z', np.broadcast_to(yaw, (s.F,))) @ rot('y', np.broadcast_to(pitch, (s.F,))) @ rot('x', np.broadcast_to(roll, (s.F,)))
    def trunk(s, pos, pelvis, chest, head, look=.5):
        """pelvis, chest, head: (yaw, pitch, roll) in the world, relative to the facing. The spine lies between"""
        P, C_, H = s.R(*pelvis), s.R(*chest), s.R(*head); p = s.p; p.root(pos, P); p.world('spine', slerp(P, C_, np.full(s.F, .5))); p.world('chest', C_); p.world('neck', slerp(C_, H, np.full(s.F, look))); p.world('head', H); return s
    def legs(s, L, Rr, out=(.16, .22)):
        for side, q, g, o in (('.L', L, 1, out[0]), ('.R', Rr, -1, out[1])):
            A, W, bend = q[:3]; fwd = W[..., :, 0].copy(); fwd[:, 2] = np.maximum(0, fwd[:, 2]); pole = unit(fwd) + mv(s.face, [0, o * g, 0]) + [0, 0, .15]; s.short['foot' + side] = s.p.ik('thigh' + side, 'shin' + side, 'foot' + side, A, pole); s.p.world('foot' + side, W); s.p.turn('toe' + side, rot('y', bend))
        return s
    def arm(s, side, grip, H, pole, clav=1.):
        """Hand with world rotation H closed around the point grip; the elbow toward pole (in the man's chest frame)"""
        p = s.p; g = -1 if side == '.R' else 1; W = grip - mv(H, griplocal(s.sk, side)); p.turn('clav' + side, np.eye(3)); d = mv(np.swapaxes(p.R['chest'], -1, -2), W - p.P['uarm' + side]) / s.k; up = np.clip(d[:, 2] / .5, -.25, 1) * .38 * clav; fw = np.clip(d[:, 0] / .5, -.6, 1) * .26 * clav
        p.turn('clav' + side, rot('z', -g * -fw if g < 0 else -fw) @ rot('x', g * up)); s.short['hand' + side] = p.ik('uarm' + side, 'farm' + side, 'hand' + side, W, s._elbow(side, W, H, mv(p.R['chest'], pole))); p.world('hand' + side, H)
        ax, tw = s._twist(side, H); s.twist = getattr(s, 'twist', {}); s.twist[side] = tw; p.world('farm' + side, s._about(ax, tw * .55) @ p.R['farm' + side]); p.world('hand' + side, H); return s
    def _about(s, ax, a):
        X = np.zeros((s.F, 3, 3)); X[:, 0, 1], X[:, 0, 2], X[:, 1, 0], X[:, 1, 2], X[:, 2, 0], X[:, 2, 1] = -ax[:, 2], ax[:, 1], ax[:, 2], -ax[:, 0], -ax[:, 1], ax[:, 0]; return np.eye(3) + np.sin(a)[:, None, None] * X + (1 - np.cos(a))[:, None, None] * (X @ X)
    def _twist(s, side, H):
        """How far the hand is turned around the forearm, against the rest pose"""
        p = s.p; ax = unit(p.P['hand' + side] - p.P['farm' + side]); r = unit(s.sk.rest['hand' + side] - s.sk.rest['farm' + side]); f, t_, n = handframe(s.sk, side); e = t_ - r * np.dot(t_, r); a = mv(p.R['farm' + side], e); b = mv(H, t_); b = b - ax * np.sum(b * ax, -1, keepdims=True); return ax, np.arctan2(np.sum(np.cross(a, b) * ax, -1), np.sum(a * b, -1))
    def _elbow(s, side, W, H, pole):
        """Swings the elbow away from `pole` as far as wrist and forearm like it, steadily in time (cheapest path)"""
        p = s.p; f = handframe(s.sk, side)[0]; ax = unit(W - p.P['uarm' + side]); q = unit(pole - ax * np.sum(pole * ax, -1, keepdims=True)); an = np.radians(np.arange(-90, 91, 6.)); C = []
        for a in an:
            po = mv(s._about(ax, np.full(s.F, a)), q); p.ik('uarm' + side, 'farm' + side, 'hand' + side, W, po); fa, tw = s._twist(side, H); w = np.arccos(np.clip(np.sum(fa * mv(H, f), -1), -1, 1)); C.append(np.maximum(0, w - .35) ** 2 * 2.2 + np.maximum(0, np.abs(tw) - .7) ** 2 * 1.3 + (a / 1.1) ** 2 * .5 + 3 * np.maximum(0, np.abs(w) - .95) ** 2)
        C = np.array(C).T; n = len(an); J = (an[:, None] - an[None]) ** 2 * 14; D = C[0]; back = []
        for c in C[1:]: M = D[:, None] + J; k = M.argmin(0); back.append(k); D = M[k, np.arange(n)] + c
        i = int(D.argmin()); path = [i]
        for k in back[::-1]: i = int(k[i]); path.append(i)
        a = an[path[::-1]]; e = np.pad(a, 3, mode='edge'); a = np.convolve(e, np.array([1, 2, 3, 4, 3, 2, 1]) / 16, 'valid'); r = mv(s._about(ax, a), q); w = getattr(s, 'steady', {}).get(side); return r if w is None else unit(r * (1 - w[:, None]) + q * w[:, None])     # steady: share of the plain pole, per row
    def sword(s, M, pole, w=None): s.arm('.R', M[:, :3, 3], M[:, :3, :3] @ swordhand(s.sk).T, pole); return s
    def wrist(s, side):
        p = s.p; f = handframe(s.sk, side)[0]; r = unit(s.sk.rest['hand' + side] - s.sk.rest['farm' + side]); ax = unit(p.P['hand' + side] - p.P['farm' + side]); return np.arccos(np.clip(np.sum(ax * mv(p.R['hand' + side], f), -1), -1, 1))
    def easy(s, M, pole, most=75., side='.R', stiff=60., keep=.10):
        """The same blade, turned about its own length (it has two edges, nobody sees it) so that the wrist stays as straight as possible, steadily in time"""
        an = np.radians(np.arange(-most, most + 1, 7.5)); C = []
        for a in an: s.sword(hold(M[:, :3, :3] @ rot('x', a), M[:, :3, 3]), pole); C.append(np.maximum(0, s.wrist(side) - .30) ** 2 * 6 + np.maximum(0, np.abs(s.twist[side]) - 1.) ** 2 + keep * (a / 1.) ** 2 + 40 * np.maximum(0, s.short['hand' + side]) ** 2)
        C = np.array(C).T; n = len(an); J = (an[:, None] - an[None]) ** 2 * stiff / 10; D_ = C[0]; back = []
        for c in C[1:]: Q = D_[:, None] + J; k = Q.argmin(0); back.append(k); D_ = Q[k, np.arange(n)] + c
        i = int(D_.argmin()); path = [i]
        for k in back[::-1]: i = int(k[i]); path.append(i)
        a = smooth(an[path[::-1]], .045); s.rolled = np.degrees(a); M = hold(M[:, :3, :3] @ rot('x', a), M[:, :3, 3]); s.sword(M, pole); return M
    def shield(s, M, pole): s.arm('.L', M[:, :3, 3], M[:, :3, :3] @ shieldhand(s.sk).T, pole); return s
    def fist(s, side, c=1., thumb=None):
        """c: 0 open hand, 1 closed around a grip"""
        f, t, n = handframe(s.sk, side); ax = np.cross(f, n); c = np.broadcast_to(c, (s.F,)); th = c if thumb is None else np.broadcast_to(thumb, (s.F,))
        for b, a0, a1 in (('fing1', .10, 1.25), ('fing2', .12, 1.55), ('fing3', .10, .75)): s.p.turn(b + side, rot(ax, a0 + (a1 - a0) * c))
        g3_ = np.eye(3); r = unit(s.sk.rest['thumb2' + side] - s.sk.rest['thumb1' + side]); sg = 1 if side == '.R' else -1; k = np.clip(th, 0, 1); one = np.ones(s.F)     # the thumb lies over the grip, across the fingers
        o1 = rot(ax, .1) @ rot(t, -.45 * sg); c1 = between(r, unit(.62 * f + .72 * n + .15 * t)); c2 = c1.T @ between(c1 @ r, unit(1. * f + .05 * n - .38 * t)) @ c1; up = lambda R: np.broadcast_to(R, (s.F, 3, 3))
        s.p.turn('thumb1' + side, slerp(up(o1), up(c1), k)); s.p.turn('thumb2' + side, slerp(up(g3_), up(c2), k)); return s
def hold(R, p): return mat4(R, p)
def closest(a, u, b, v):
    """Two lines a + x u, b + y v: x, y, distance (rows)"""
    w = a - b; uv = np.sum(u * v, -1); d = np.sum(u * w, -1); e = np.sum(v * w, -1); D = 1 - uv * uv; x = (uv * e - d) / D; y = (e - uv * d) / D; return x, y, np.linalg.norm(w + u * x[..., None] - v * y[..., None], axis=-1)

# ---------- shot 30 ----------
TC = 47 / FPS                                                 # the first picture with the blades together; they meet at 1.95
GAP = .006
def middle(y):
    """World x of the middle of the picture at depth y, per row"""
    c, _ = camera(30); f = -c[:, :3, 2]; o = c[:, :3, 3]; r = c[:, :3, 0]; out = []                    # plane of the picture's middle: (p - o) . right = 0
    for i in range(len(c)): out.append(o[i, 0] - (y - o[i, 1]) * r[i, 1] / r[i, 0])
    out = np.array(out); out[0] = 2 * out[1] - out[2]; out[-1] = 2 * out[-2] - out[-3]; return out
def life(t, clip, at, sec=.4):
    """What a recorded swordsman does between his big movements (CMU 02_07 to 02_09): small turns and shifts of hips, chest and head. Degrees (yaw, pitch, roll) and metres (forward, left, up), in his own frame"""
    c = Clip(clip); u = at + np.concatenate([t[0] - np.arange(36, 0, -1) / FPS, t, t[-1] + np.arange(1, 37) / FPS]); cut = slice(36, 36 + len(t)); out = {}; H = smooth_rot(c.rot('Hips', u), sec); f = H[:, :, 0] * [1, 1, 0]; B = frame_from(f, np.broadcast_to([0, 0, 1.], f.shape))
    for k, j in (('hips', 'Hips'), ('chest', 'Spine1'), ('head', 'Head')):
        R = c.rot(j, u); q = quat(R @ np.swapaxes(smooth_rot(R, sec), -1, -2)); q = q * np.where(q[:, :1] < 0, -1, 1); out[k] = np.degrees(2 * mv(np.swapaxes(B, -1, -2), q[:, 1:]))[cut][:, ::-1]
    p = c.pos('Hips', u); out['at'] = mv(np.swapaxes(B, -1, -2), p - smooth(p, sec))[cut]; return out
def place(M, face, pos, yaw, pitch, roll):
    """Shield: pos relative to the shoulders' middle, in the frame of the facing"""
    c = (M.p.P['uarm.L'] + M.p.P['uarm.R']) / 2; return hold(face @ rot('z', yaw) @ rot('y', pitch) @ rot('x', roll), c + mv(face, pos))
def pivot(t, sk, face, x, y, yaw, heel, back, sink):
    """A standing foot that turns on its ball: heel (rad, + = lifted), pushed `back` metres through the mud (against the facing), pressed `sink` into it. Returns ankle, rotation, toe bend"""
    s = '.R'; h = sk.rest['foot' + s][2]; b = sk.rest['toe' + s] - sk.rest['foot' + s]; piv = np.array([b[0], b[1], -h]); Q = face @ rot('z', yaw); xs = x - face[0, 0] * back
    base = v3(xs, y + 0 * t, h + np.array([g3(a, y, face, yaw) for a in xs]) - sink) + Q @ piv; W = Q @ rot('y', heel); return base - mv(W, piv), W, -np.maximum(heel, 0)
PW, PD = (25, -.4, -.3), (28, .3, .5)
SY0, SY1, SY2, SR0, SR1, SR2, SP = 60, 36, 66, 28, 35, 42, (-.35, .8, -.7)
BENT = (.66, .82), (.68, .84)                                 # shoulder to wrist after the blow, as a share of the whole arm: the elbows stay bent
def follow(man, M, pole, px, stand, after, lo, hi):
    """After the blow the hips go along with the blades, so that the push runs through trunk and knees and not through a straight arm"""
    L = man.sk.length('uarm.R', 'farm.R') + man.sk.length('farm.R', 'hand.R'); g = -man.face[0, 0]; w = np.convolve(np.pad(after.astype(float), 2, mode='edge'), np.ones(5) / 5, 'valid'); w = np.where(after, np.maximum(w, .6), w * .6)
    for _ in range(3):
        man.sword(M, pole); d = man.p.P['hand.R'] - man.p.P['uarm.R']; q = M[:, :3, 3] - mv(man.p.R['hand.R'], griplocal(man.sk, '.R')) - man.p.P['uarm.R']; r = np.linalg.norm(q[:, 1:], axis=1); T = np.clip(np.linalg.norm(q, axis=1) / L, lo, hi) * L
        dx = -g * q[:, 0] - np.sqrt(np.maximum(T * T - r * r, .0025)); px = px - g * smooth(dx * w, .035); stand(px)
def shot30(T):
    """The last picture. White is never still: he gives half a step, sidles, points the sword at Dark, takes it back to the shoulder. Dark tramps in with the sword held high. Both wind up over the shoulder, the blades swing in the plane of the picture and meet at 1.95; then they bear on each other, slip, heave and tremble until the end"""
    t = T.t; F = T.F; dg = np.radians; rel = lambda pts: spline(t, pts); W, D = Man(WHITE, t), Man(DARK, t); yw = yd = -2.60
    hit = np.maximum(0, t - 1.95); after = t >= TC - 1e-6; i0 = int(np.argmax(after)); k = after[:, None]
    # --- after the blow. shove: who wins (1 = Dark presses White back, below 0 = White heaves). strain: trembling under the load
    shove = rel([(-.05, 0), (2.06, 0), (2.20, .45), (2.38, 1), (2.48, .92), (2.64, -.35), (2.74, -.38), (2.88, .10), (3.05, .50)]); strain = ease((t - 2.02) / .2) * (1. + .5 * bump(t, 2.24, .14, .22) + .6 * bump(t, 2.52, .12, .3) + .4 * bump(t, 2.8, .12, .5)); sh = np.exp(-7 * hit) * after
    tr = lambda seed, f=7.: noise(t, seed, f) * strain                                                   # trembling
    C0 = v3(middle(yw), yw, 1.72 + gz(1.1, yw)); lift = rel([(-.05, 0), (1.95, 0), (2.03, -.130), (2.12, -.035), (2.24, -.115), (2.40, -.185), (2.50, -.180), (2.66, -.065), (2.76, -.050), (2.90, -.060), (3.05, -.090)]); give = rel([(-.05, 0), (1.95, 0), (2.03, -.075), (2.13, -.040), (2.26, -.130), (2.40, -.230), (2.50, -.225), (2.66, .010), (2.76, .040), (2.90, -.030), (3.05, -.095)])
    CR = C0 + v3(give + .030 * np.sin(2 * np.pi * 7.5 * hit) * sh + .0055 * tr(6), .012 * np.sin(2 * np.pi * 6 * hit) * sh, lift + .022 * np.sin(2 * np.pi * 8 * hit + .6) * sh + .0065 * tr(7))
    pw = dg(55) + dg(14) * ring(t, 1.95, 5.4, 5.5) + dg(11) * shove + dg(1.5) * tr(11); aw = dg(PW[0]) + dg(5) * ring(t, 1.95, 5, 8) + dg(3) * shove + dg(.8) * tr(12)
    pd = dg(47) + dg(14) * ring(t, 1.95, 5.8, 5.5, .5) - dg(8.) * shove + dg(1.3) * tr(13); ad = dg(PD[0]) - dg(4) * ring(t, 1.95, 5.6, 8) + dg(.8) * tr(14)
    grind = rel([(-.05, 0), (2.03, 0), (2.12, .25), (2.24, .30), (2.32, .72), (2.44, .78), (2.54, 1.25), (2.64, 1.30), (2.72, 1.50), (2.84, 1.55), (2.92, 1.72), (3.05, 1.76)]); du, dv = .46 - .085 * grind, .42 - .070 * grind     # the edges grate along each other in jerks while the men close in: a good hand's breadth
    def cross(pw, aw, pd, ad):
        Rw, Rd = blade(W.face, pw, aw), blade(D.face, pd, ad); u, v = Rw[..., :, 0], Rd[..., :, 0]; n = unit(np.cross(u, v)); n = np.where(n[:, 1:2] > 0, -n, n)     # White's blade on the camera side
        return Rw, Rd, CR + n * GAP / 2 - u * du[:, None], CR - n * GAP / 2 - v * dv[:, None]
    RwX, RdX, GwX, GdX = cross(pw, aw, pd, ad); gw1, gd1 = GwX[i0], GdX[i0]

    # --- White: gives half a step and sidles, tries the distance with a short step, coils over the back leg with the sword behind his shoulder, and throws himself into a long step; hips, chest, arm, blade one after the other
    RX = -.18
    Lf = feet(t, WHITE, '.L', W.face, [(-9, .03, .30, yw + .20, .16), (.28, .56, .02, yw + .05, .08), (.77, 1.58, .36, yw + .13, .14), (1.85, 99, .70, yw + .15, .10)], 0, lift=[.07, .08, .15, 0], toe=.34, heel=.24, late=[1, 1, 1.15, 1], roll=.12)
    Rf = feet(t, WHITE, '.R', W.face, [(-9, .29, -.46, yw - .20, -.78), (.49, .77, -.70, yw - .40, -.70), (1.02, 99, RX, yw - .22, -.66)], 0, lift=.07, toe=.30, heel=.08, roll=.12)
    dig = .080 * (1 - (1 - np.clip((t - 1.975) / .20, 0, 1)) ** 2.4) + .045 * ease((t - 2.22) / .20); late = t > 1.25; heel = .74 * ease((t - 1.56) / .30) - .26 * bump(t, 1.98, .09, .22) - .14 * bump(t, 2.24, .14, .24) + .12 * bump(t, 2.50, .14, .4) + .03 * tr(21, 5.)
    slip = .085 * (1 - (1 - np.clip((t - 1.965) / .20, 0, 1)) ** 2.4) + .050 * ease((t - 2.22) / .20); Lf = (Lf[0] - slip[:, None] * [1., 0, 0],) + tuple(Lf[1:])
    Q = pivot(t, WHITE, W.face, RX, yw - .22, -.66 + .20 * ease((t - 1.60) / .3), heel, dig, .014 * ease((t - 2.) / .2)); A, Rr, bend = [np.where(late.reshape((-1,) + (1,) * (a.ndim - 1)), a, b) for a, b in zip(Q, Rf[:3])]
    calm = 1 - ease((t - 1.15) / .3); br = np.sin(2 * np.pi * (t * 1.15 + .1)) + .25 * np.sin(2 * np.pi * (t * 2.3 + .3)); after_br = np.sin(2 * np.pi * (t - 2.1) * 1.6) * ease((t - 2.2) / .3); lw = life(t, '02_07', 12.3); lv = {q: .7 * (v - v[1]) * calm[:, None] for q, v in lw.items()}
    px = rel([(-.05, -.045), (.06, -.100), (.17, -.170), (.28, -.260), (.40, -.400), (.50, -.455), (.59, -.420), (.71, -.230), (.82, -.050), (.92, .025), (1.02, .030), (1.13, -.010), (1.26, -.060), (1.40, -.130), (1.54, -.170), (1.62, -.145), (1.73, .040), (1.84, .235), (1.95, .335), (2.01, .350), (2.12, .275), (2.24, .255), (2.40, .215), (2.50, .225), (2.66, .330), (2.78, .365), (2.90, .330), (3.05, .305)]) + lv['at'][:, 0] + .006 * tr(22, 6)
    pz = rel([(-.05, .925), (.07, .895), (.17, .925), (.28, .878), (.38, .915), (.50, .855), (.64, .915), (.80, .858), (.90, .872), (1.00, .905), (1.09, .872), (1.24, .905), (1.40, .872), (1.54, .815), (1.62, .815), (1.75, .880), (1.86, .872), (1.95, .845), (2.04, .735), (2.14, .835), (2.27, .790), (2.40, .715), (2.50, .725), (2.67, .865), (2.78, .872), (2.90, .840), (3.05, .805)]) + .007 * br * calm + .7 * lv['at'][:, 2] + .005 * tr(23, 6)
    py = yw + rel([(-.05, .0), (.09, -.055), (.24, -.08), (.40, -.17), (.54, -.19), (.74, -.09), (.92, -.01), (1.08, -.03), (1.30, -.05), (1.56, -.075), (1.70, -.04), (1.88, .01), (2.05, .025), (2.4, .005), (3.05, .010)]) + lv['at'][:, 1]
    kyaw = rel([(-.05, -38), (.08, -42), (.26, -30), (.46, -54), (.60, -50), (.78, -22), (.90, -18), (1.06, -38), (1.22, -40), (1.38, -50), (1.52, -60), (1.58, -58), (1.69, -32), (1.80, 0), (1.93, 16), (2.04, 9), (2.16, -5), (2.40, -14), (2.50, -13), (2.66, 10), (2.78, 12), (2.90, 4), (3.05, 8)]) + lv['hips'][:, 0]
    cyaw = rel([(-.05, -50), (.12, -48), (.30, -44), (.50, -68), (.63, -62), (.82, -26), (.93, -20), (1.10, -48), (1.24, -52), (1.42, -62), (1.58, -74), (1.66, -71), (1.75, -48), (1.85, -8), (1.95, 18), (2.01, 24), (2.10, -2), (2.22, 2), (2.40, -12), (2.52, -10), (2.68, 15), (2.80, 17), (2.92, 7), (3.05, 12)]) + lv['chest'][:, 0] + 1.6 * tr(24, 5)
    kp = rel([(-.05, 8), (.40, 2), (.74, 10), (.90, 13), (1.08, 9), (1.3, 8), (1.56, 2), (1.74, 8), (1.95, 14), (2.05, 18), (2.16, 8), (2.40, 4), (2.66, 16), (2.80, 17), (3.05, 15)]) + lv['hips'][:, 1]
    cp = rel([(-.05, 9), (.10, 7), (.26, 13), (.44, 1), (.56, 2), (.78, 17), (.90, 21), (1.06, 11), (1.24, 9), (1.42, 5), (1.58, 1), (1.68, 4), (1.80, 14), (1.90, 21), (1.95, 23), (2.03, 7), (2.14, 15), (2.26, 9), (2.40, -1), (2.50, 1), (2.66, 20), (2.78, 23), (2.90, 19), (3.05, 15)]) - 2.8 * br * calm - 8 * bump(t, 1.965, .06, .15) + 1.5 * tr(25, 6) - 1.4 * after_br + lv['chest'][:, 1]
    cr = rel([(-.05, 3), (.10, 6), (.28, -3), (.48, 9), (.66, 3), (.84, -6), (1.00, 1), (1.20, 5), (1.40, 9), (1.58, 14), (1.68, 14), (1.80, 4), (1.95, -10), (2.06, -9), (2.2, 0), (2.42, 8), (2.68, -8), (2.9, -2), (3.05, -6)]) + 6 * ring(t, 1.965, 4.5, 8) + lv['chest'][:, 2]
    hy = rel([(-.05, -2), (.3, 3), (.5, -4), (.9, 2), (1.2, -2), (1.40, -8), (1.60, -13), (1.76, -9), (1.92, 1), (2.42, -5), (2.7, 4), (3.05, 1)]) + .7 * lv['head'][:, 0]; hp = rel([(-.05, 6), (.40, 4), (.62, 8), (.86, 11), (1.08, 6), (1.40, 4), (1.60, 2), (1.86, 7), (1.97, 7), (2.09, 20), (2.22, 8), (2.40, -5), (2.52, -4), (2.70, 12), (2.9, 7), (3.05, 9)]) + 10 * ring(t, 1.98, 4.2, 6.) + .7 * lv['head'][:, 1] + 1.6 * tr(26, 6) - .8 * after_br; hr = lag(cr, .06) * .35 + rel([(-.05, 0), (2.1, 0), (2.42, 6), (2.7, -5), (3.05, 0)])
    stand = lambda px: W.trunk(v3(px, py, pz + gz(.1, yw)), (dg(kyaw), dg(kp), dg(cr * .3)), (dg(cyaw), dg(cp), dg(cr)), (dg(hy), dg(hp), dg(hr))); stand(px)
    m = 1 - ease((t - 1.70) / .22); jol = np.clip(spring(pz, 2.6, .35) - pz, -.05, .05); tip = noise(t, 41, .9)
    # the hand: forward from the hips, across from the middle line, height in the world; pt: the blade, 0 = pointing at Dark, 90 = up, more = back over the shoulder
    wk = [(-.05, (.25, -.43, 1.17)), (.09, (.27, -.44, 1.19)), (.20, (.25, -.44, 1.27)), (.32, (.16, -.44, 1.40)), (.44, (.10, -.44, 1.46)), (.55, (.13, -.43, 1.44)), (.66, (.27, -.41, 1.34)), (.78, (.46, -.36, 1.25)), (.87, (.54, -.33, 1.22)), (.96, (.49, -.35, 1.21)), (1.08, (.28, -.42, 1.21)), (1.20, (.19, -.44, 1.28)), (1.32, (.10, -.44, 1.44)), (1.44, (-.02, -.42, 1.58)), (1.56, (-.15, -.41, 1.63)), (1.66, (-.21, -.42, 1.62)), (1.73, (-.20, -.45, 1.61)), (1.79, (-.06, -.47, 1.64)), (1.85, (.14, -.42, 1.65)), (1.895, (.32, -.33, 1.58))]
    gw = rel([(a, (x + px[i0] * 1., yw + y, z)) for a, (x, y, z) in wk] + [(TC, tuple(gw1)), (TC + .05, tuple(gw1 + [.06, .02, -.12]))]) + np.stack([px - px[i0], py - yw, 0 * t], -1) * m[:, None] + np.stack([.012 * tip, .010 * noise(t, 42, .9), .014 * br + jol + .010 * noise(t, 44, 1.)], -1) * calm[:, None]
    pt = rel([(-.05, 47), (.08, 50), (.20, 66), (.32, 86), (.44, 97), (.55, 90), (.66, 64), (.77, 41), (.87, 33), (.96, 39), (1.08, 56), (1.20, 78), (1.32, 101), (1.44, 126), (1.56, 146), (1.66, 158), (1.73, 161), (1.79, 152), (1.85, 124), (1.895, 96), (TC, np.degrees(pw[i0])), (TC + .04, np.degrees(pw[i0]) - 26)]) + (4 * tip + 60 * jol) * calm
    yaw = rel([(-.05, 10), (.20, 12), (.42, 4), (.70, 8), (.90, 4), (1.12, 8), (1.40, 6), (1.60, 10), (1.80, 8), (TC, np.degrees(aw[i0]))]) + 3 * noise(t, 43, .9) * calm
    pole = v3(rel([(-.05, -.6), (1.1, -.6), (1.40, -.55), (1.70, -.3), (1.95, -.1), (3.05, -.3)]), rel([(-.05, -.8), (1.1, -.8), (1.5, -.9), (1.95, -.9), (3.05, -.9)]), rel([(-.05, -.6), (1.1, -.6), (1.5, -.35), (1.7, -.2), (1.95, PW[1]), (2.25, PW[2]), (3.05, PW[2])]))
    SwM = hold(np.where(k[..., None], RwX, blade(W.face, dg(pt), dg(yaw))), np.where(k, GwX, gw)); follow(W, SwM, pole, px, stand, after, *BENT[0]); SwM = W.easy(SwM, pole, most=40.); W.fist('.R')
    pos = rel([(-.05, (.49, .14, -.29)), (.14, (.50, .13, -.26)), (.42, (.56, .07, -.17)), (.56, (.55, .08, -.18)), (.84, (.46, .20, -.36)), (1.10, (.50, .11, -.24)), (1.40, (.56, .07, -.19)), (1.60, (.60, .05, -.17)), (1.74, (.50, .18, -.25)), (1.88, (.28, .32, -.40)), (2.00, (.20, .34, -.47)), (2.16, (.26, .27, -.34)), (2.40, (.28, .22, -.27)), (2.68, (.20, .30, -.45)), (2.9, (.24, .26, -.38)), (3.05, (.22, .27, -.40))]) + v3(-.05 * bump(t, 1.98, .06, .2), 0, .030 * ring(t, 1.98, 4.4, 7) + .010 * br * calm + jol * (t < 1.9) + .006 * tr(28, 5))
    sy = lag(rel([(-.05, 16), (.24, 46), (.5, 42), (.85, 54), (1.12, 48), (1.42, 44), (1.58, 44), (1.74, 50), (1.95, 66), (2.2, 56), (2.42, 42), (2.7, 66), (3.05, 60)]), .05)
    WsM = place(W, W.face, pos, dg(sy), dg(rel([(-.05, -8), (.30, -1), (.55, -10), (.88, 2), (1.15, -8), (1.55, -14), (1.95, 9), (2.4, -8), (2.70, 6), (3.05, 2)]) + 8 * ring(t, 1.98, 4.2, 7)), dg(rel([(-.05, 5), (.3, 4), (.5, 14), (.8, 0), (1.2, 2), (1.58, 14), (1.95, 18), (2.4, 24), (2.7, 14), (3.05, 12)]))); W.shield(WsM, (-.35, .8, -.7)).fist('.L')
    W.legs(Lf[:3], (A, Rr, bend), out=(.24, .34))

    # --- Dark: left, right, left, right: long strides, the heel strikes, the hips drop, the shoulders follow later; shield low, the sword upright beside his head. He rears up over the right leg, then the whole trunk comes down behind the blade
    dl = feet(t, DARK, '.L', D.face, [(-9, .20, 4.78, yd - .17, .08), (.62, 1.34, 3.24, yd - .17, .08), (1.85, 99, 1.80, yd - .17, .10)], 0, lift=[.15, .24, 0], toe=.62, heel=.42, late=[1., 1.3, 1]); Rf = feet(t, DARK, '.R', D.face, [(-9, -.30, 5.45, yd + .17, -.14), (.12, .72, 4.02, yd + .17, -.16), (1.10, 99, 2.55, yd + .20, -.50)], 0, lift=.15, toe=.62, heel=.42, late=1.)
    late = t > 1.3; dig = .070 * (1 - (1 - np.clip((t - 1.98) / .18, 0, 1)) ** 2.4) + .080 * ease((t - 2.52) / .20); heel = .62 * ease((t - 1.62) / .28) - .20 * bump(t, 1.98, .10, .22) + .18 * bump(t, 2.20, .18, .3) + .03 * tr(31, 5.)
    slid = .055 * (1 - (1 - np.clip((t - 1.97) / .18, 0, 1)) ** 2.4) + .060 * ease((t - 2.52) / .20); dl = (dl[0] + slid[:, None] * [1., 0, 0],) + tuple(dl[1:])
    Q = pivot(t, DARK, D.face, 2.55, yd + .20, -.50, heel, dig, .012 * ease((t - 2.) / .2)); A, Rr, bend = [np.where(late.reshape((-1,) + (1,) * (a.ndim - 1)), a, b) for a, b in zip(Q, Rf[:3])]
    ld = life(t, '02_08', 5.0); ad_ = .4 * (1 - ease((t - 1.1) / .3)); heave = np.sin(2 * np.pi * (t - 2.05) * 1.35) * ease((t - 2.15) / .3)
    px = rel([(-.05, 4.63), (.0, 4.56), (.12, 4.385), (.24, 4.225), (.40, 3.99), (.62, 3.655), (.74, 3.49), (.90, 3.255), (1.10, 2.945), (1.22, 2.80), (1.36, 2.725), (1.52, 2.735), (1.64, 2.695), (1.75, 2.52), (1.86, 2.300), (1.95, 2.140), (2.01, 2.090), (2.12, 2.130), (2.24, 2.080), (2.40, 1.945), (2.50, 1.950), (2.66, 2.090), (2.78, 2.125), (2.90, 2.045), (3.05, 1.985)]) + ad_ * ld['at'][:, 0] + .006 * tr(32, 6)
    pz = rel([(-.05, 1.085), (.03, 1.075), (.12, 1.035), (.20, .985), (.38, 1.085), (.52, 1.075), (.62, 1.030), (.70, .975), (.88, 1.085), (1.00, 1.075), (1.10, 1.020), (1.20, .945), (1.34, .970), (1.52, 1.085), (1.65, 1.100), (1.76, 1.050), (1.86, .985), (1.95, .930), (2.03, .835), (2.13, .945), (2.26, .910), (2.40, .865), (2.50, .870), (2.67, .945), (2.80, .930), (2.92, .900), (3.05, .875)]) + .005 * tr(33, 5.5)
    py = yd + rel([(-.05, -.04), (.10, .0), (.28, .065), (.46, .04), (.62, .0), (.78, -.065), (.96, -.03), (1.10, .03), (1.32, .10), (1.60, .08), (1.95, .0), (2.44, -.02), (3.05, .0)])
    kyaw = rel([(-.05, 6), (.12, 15), (.36, 0), (.62, -16), (.86, 0), (1.10, 13), (1.24, 0), (1.46, -28), (1.60, -30), (1.71, -14), (1.83, 6), (1.95, 14), (2.10, 5), (2.40, 10), (2.66, -4), (2.9, 4), (3.05, 3)]) + ad_ * ld['hips'][:, 0]
    cyaw = rel([(-.05, -6), (.19, -18), (.42, 0), (.69, 16), (.92, 0), (1.16, -18), (1.32, -30), (1.54, -42), (1.70, -42), (1.79, -26), (1.89, 4), (1.98, 20), (2.12, 4), (2.42, 13), (2.68, -5), (2.88, 6), (3.05, 2)]) + ad_ * ld['chest'][:, 0] + 1.5 * tr(34, 5)
    kroll = rel([(-.05, 2), (.10, 0), (.26, -8), (.46, -1), (.62, 0), (.76, 8), (.94, 1), (1.10, 0), (1.26, -9), (1.54, -4), (1.95, -2), (3.05, -1)])
    cp = rel([(-.05, 14), (.10, 11), (.25, 21), (.44, 13), (.61, 11), (.75, 22), (.94, 13), (1.09, 12), (1.22, 22), (1.38, 4), (1.54, -14), (1.67, -21), (1.76, -13), (1.86, 10), (1.95, 31), (2.02, 26), (2.11, 15), (2.24, 27), (2.40, 42), (2.50, 41), (2.67, 21), (2.78, 22), (2.90, 31), (3.05, 37)]) - 7 * bump(t, 1.965, .06, .14) + 1.5 * tr(35, 5.5) - 1.8 * heave + ad_ * ld['chest'][:, 1]
    cr = rel([(-.05, -4), (.12, 0), (.31, 11), (.50, 2), (.64, -1), (.81, -11), (.98, -1), (1.12, 2), (1.30, 8), (1.54, 9), (1.72, 7), (1.84, 2), (1.95, -8), (2.05, -9), (2.2, -1), (2.42, -8), (2.68, 3), (3.05, -4)]) + 5 * ring(t, 1.965, 4.2, 7.5); kp = rel([(-.05, 9), (.20, 13), (.42, 8), (.70, 13), (.92, 8), (1.20, 13), (1.54, -4), (1.68, -6), (1.84, 9), (2.04, 21), (2.20, 13), (2.42, 22), (2.68, 11), (3.05, 18)])
    hp = rel([(-.05, 11), (.14, 10), (.29, 17), (.48, 11), (.66, 10), (.80, 18), (.98, 11), (1.14, 10), (1.26, 17), (1.56, 0), (1.70, -3), (1.88, 10), (2.08, 30), (2.24, 15), (2.42, 26), (2.68, 10), (2.9, 18), (3.05, 19)]) + 10 * ring(t, 1.98, 3.8, 6.) + 1.4 * tr(36, 5.5) - .9 * heave; hy = rel([(-.05, 0), (1.2, 0), (1.56, -8), (1.72, -7), (1.95, 1), (2.42, 5), (2.68, -4), (3.05, 1)]) + .25 * cyaw * (1 - ease((t - 1.0) / .25)) + ad_ * ld['head'][:, 0]
    stand = lambda px: D.trunk(v3(px, py, pz + gz(2.6, yd)), (dg(kyaw), dg(kp), dg(kroll)), (dg(cyaw), dg(cp), dg(cr)), (dg(hy), dg(hp), dg(lag(cr, .06) * .4))); stand(px)
    jolt = np.clip(spring(pz, 2.3, .3) - pz, -.07, .07); m = 1 - ease((t - 1.68) / .24); w = 1 - ease((t - 1.2) / .3)
    # the hand rides with the hips: forward from them (toward White), across, height
    dk = [(-.05, (.36, .34, 1.50)), (.18, (.40, .33, 1.44)), (.42, (.38, .34, 1.53)), (.67, (.44, .32, 1.45)), (.90, (.38, .34, 1.53)), (1.10, (.38, .33, 1.46)), (1.22, (.36, .33, 1.52)), (1.34, (.26, .33, 1.74)), (1.45, (.13, .33, 1.92)), (1.57, (-.02, .32, 2.02)), (1.67, (-.10, .32, 2.04)), (1.74, (-.08, .32, 2.05)), (1.80, (.10, .30, 2.04)), (1.86, (.32, .26, 1.93)), (1.90, (.46, .20, 1.79))]
    gd = rel([(a, (px[i0] - x, yd + y, z)) for a, (x, y, z) in dk] + [(TC, tuple(gd1)), (TC + .05, tuple(gd1 + [-.08, -.02, -.20]))]) + np.stack([px - px[i0], py * 0, 0 * t], -1) * m[:, None] + v3(0, py - yd, jolt * .9) * w[:, None]
    pt = rel([(-.05, 66), (.17, 56), (.42, 70), (.66, 57), (.90, 70), (1.10, 60), (1.22, 72), (1.33, 95), (1.45, 119), (1.57, 139), (1.67, 151), (1.74, 154), (1.80, 143), (1.86, 114), (1.90, 88), (TC, np.degrees(pd[i0])), (TC + .04, np.degrees(pd[i0]) - 34)]) + 110 * jolt * w; yaw = rel([(-.05, 6), (.6, 2), (1.10, 6), (1.5, 4), (1.8, 6), (TC, np.degrees(ad[i0]))])
    SdM = hold(np.where(k[..., None], RdX, blade(D.face, dg(pt), dg(yaw))), np.where(k, GdX, gd))
    pole = v3(rel([(-.05, -.7), (1.1, -.7), (1.5, .1), (1.7, .5), (1.95, .0), (2.2, -.25), (3.05, -.25)]), rel([(-.05, -.8), (1.1, -.8), (1.5, -.9), (1.95, -.95), (3.05, -.95)]), rel([(-.05, -.5), (1.1, -.5), (1.5, .0), (1.7, .25), (1.95, PD[1]), (2.2, PD[2]), (3.05, PD[2])])); follow(D, SdM, pole, px, stand, after, *BENT[1]); SdM = D.easy(SdM, pole, most=40.); D.fist('.R')
    sy = lag(rel([(-.05, SY0), (1.1, SY0), (1.55, SY1), (1.95, SY2), (2.2, SY2 - 8), (2.42, SY2), (2.68, SY2 - 10), (3.05, SY2 - 4)]), .05); swing = lag(cyaw, .10) * .40 * (1 - ease((t - 1.2) / .3))
    pos = rel([(-.05, (.34, .28, -.50)), (.18, (.38, .27, -.48)), (.66, (.30, .30, -.54)), (1.12, (.38, .26, -.48)), (1.36, (.42, .22, -.38)), (1.62, (.44, .20, -.32)), (1.80, (.32, .28, -.46)), (1.95, (.16, .36, -.62)), (2.08, (.14, .37, -.64)), (2.24, (.18, .35, -.56)), (2.42, (.12, .36, -.62)), (2.68, (.18, .34, -.54)), (3.05, (.15, .35, -.58))]) + v3(-.05 * bump(t, 1.98, .06, .2), 0, .030 * ring(t, 1.98, 4.2, 7) + jolt * 1.1 * (t < 1.9) + .006 * tr(37, 5))
    DsM = place(D, D.face, pos, dg(sy + swing), dg(rel([(-.05, -2), (.22, 6), (.62, -7), (.72, 4), (1.05, -4), (1.22, 6), (1.60, -15), (1.95, 12), (2.4, 4), (2.68, -4), (3.05, 4)]) + 7 * ring(t, 1.98, 4., 7)), dg(rel([(-.05, SR0), (1.1, SR0), (1.55, SR1), (2, SR2), (3.05, SR2)]))); D.shield(DsM, SP).fist('.L')
    D.legs(dl[:3], (A, Rr, bend))
    T.actor('white', W.p); T.actor('dark', D.p); T.prop('sword_g', SwM); T.prop('sword_d', SdM); T.prop('shield_w', WsM); T.prop('shield_d', DsM)
    for q in [k for k in T.d if k[2:] in ('sword_g#3',)]: del T.d[q]
    # events
    for a, q in sorted(dl[4] + Rf[4], key=lambda e: e[0]):
        if a > 0: s = {.12: 1.1, .62: 1.2, 1.1: 1.4}.get(round(a, 2), 1.4); T.event(a, 'step', q, s, actor='dark'); T.event(a + .05, 'armour', q + [0, 0, 1.1], .8 * s, actor='dark')
    for a, x, y, s in ((.28, .02, yw + .05, .5), (.49, -.70, yw - .40, .5), (.77, .36, yw + .13, .6), (1.02, RX, yw - .22, .45), (1.85, .70, yw + .15, 1.1), (1.99, RX - .07, yw - .22, .5), (2.30, RX - .14, yw - .22, .45)): T.event(a, 'step', (x, y, gz(x, y)), s, actor='white')
    T.event(2.0, 'step', (2.59, yd + .2, gz(2.59, yd + .2)), .5, actor='dark'); T.event(2.58, 'step', (2.68, yd + .2, gz(2.68, yd + .2)), .45, actor='dark')
    for a, x, z, s, who in ((.12, .0, 1.1, .3, 'white'), (.40, -.1, 1.1, .35, 'white'), (.84, .1, 1., .4, 'white'), (1.34, 0, 1.3, .5, 'white'), (1.30, 2.7, 1.5, .6, 'dark'), (1.86, .2, 1.1, .8, 'white'), (1.97, .2, 1.2, 1., 'white'), (1.98, 2.1, 1.2, 1., 'dark'), (2.14, .4, 1.4, .45, 'white'), (2.32, 1.9, 1.5, .5, 'dark'), (2.56, .4, 1.3, .5, 'white')): T.event(a, 'armour', (x, yw, z), s, actor=who)
    for a in (.05, 1.0): T.event(a, 'breath', (0, yw, 1.7), .5, actor='white')
    T.event(.66, 'breath', (3.5, yw, 1.8), .6, actor='dark'); T.event(1.72, 'shout', (0, yw, 1.7), 1., actor='white'); T.event(1.68, 'shout', (2.5, yw, 1.8), 1., actor='dark'); T.event(1.95, 'clang', CR[i0], 1.5); T.event(2.34, 'breath', (.3, yw, 1.6), .7, actor='white'); T.event(2.55, 'breath', (1.9, yw, 1.7), .8, actor='dark')
    T.men = (W, D); T.cross = CR; LAST.update(white=W, dark=D, cross=CR); return T
# ---------- shot 29 ----------
def shot29(T):
    """On one knee, eyes on the sword; he leans onto the front foot and pushes up while the open hand rises to meet it. The sword arrives with 6 m/s: hand, elbow, shoulder and knees give one after the other, its weight swings the arm down and back past the hip, and on that swing he comes up; the right foot tears loose and stamps down, the blade comes round into guard, the shield last"""
    t = T.t; F = T.F; dg = np.radians; rel = lambda pts: spline(t, pts); W = Man(WHITE, t); f = W.face; tc = .70; y0 = -2.6; first = None; g0 = gz(.02, y0)
    q = np.load(SHARE + '/white_27_end.npz') if os.path.exists(SHARE + '/white_27_end.npz') else None
    if q is not None:
        first = Pose(WHITE, F)
        for b in WHITE.main:
            if b in q.files: first.L[b] = np.broadcast_to(q[b], (F, 3, 3)).copy()
        first.at = np.broadcast_to(q['at'], (F, 3)).copy(); first.fk()
    else: import foot1; first = foot1.kneel(F)
    fl = first.P['foot.L'][0]; ml = {q: v - v[-2] for q, v in life(t, '02_08', 6.2).items()}; am = .5 * ease((t - 1.45) / .2); br = np.sin(2 * np.pi * (t * 1.15 - .1)) * (1 + ease((t - 1.35) / .2)); jar = lambda f_, d_, l_=0.: ring(t, tc + l_, f_, d_)       # jar: the blow of the sword runs down through the body
    px = rel([(-.05, .02), (.06, .012), (.18, .050), (.34, .115), (.50, .155), (.62, .185), (.70, .200), (.80, .210), (.90, .245), (1.02, .325), (1.12, .355), (1.24, .325), (1.36, .240), (1.48, .150), (1.58, .090), (1.75, .075)]) + am * ml['at'][:, 0]
    pz = g0 + rel([(-.05, .592), (.08, .590), (.20, .572), (.30, .580), (.44, .628), (.58, .692), (.70, .722), (.76, .700), (.85, .652), (.93, .682), (1.03, .790), (1.13, .885), (1.23, .940), (1.32, .928), (1.41, .868), (1.51, .896), (1.60, .924), (1.75, .918)]) + am * ml['at'][:, 2]
    py = y0 + rel([(-.05, 0), (.20, .03), (.45, .042), (.70, .02), (.84, -.01), (1.00, .045), (1.16, .070), (1.33, .0), (1.44, -.035), (1.58, -.01), (1.75, -.005)])
    kyaw = rel([(-.05, 6), (.10, 6), (.28, 11), (.46, 5), (.62, -5), (.70, -8), (.84, -22), (.96, -27), (1.10, -19), (1.24, -14), (1.38, -28), (1.50, -41), (1.62, -36), (1.75, -39)]) + am * ml['hips'][:, 0]
    kp = rel([(-.05, 3.5), (.10, 4), (.27, 14), (.46, 10), (.62, 2), (.70, 1), (.80, 8), (.92, 20), (1.04, 20), (1.18, 9), (1.30, 5), (1.41, 14), (1.55, 7), (1.75, 8)]); kr = rel([(-.05, 0), (.30, -3), (.66, -4), (.86, 8), (1.05, 2), (1.22, -5), (1.40, 3), (1.75, 1)])
    cyaw = rel([(-.05, 6), (.08, 7), (.24, 18), (.40, 16), (.56, 10), (.70, 4), (.79, -9), (.91, -36), (1.04, -54), (1.16, -48), (1.29, -28), (1.39, -34), (1.51, -54), (1.63, -48), (1.75, -51)]) + am * ml['chest'][:, 0]
    cp = rel([(-.05, 9), (.07, 5.5), (.25, 19), (.42, 12), (.56, -2), (.66, -8), (.72, -6), (.83, 9), (.95, 24), (1.04, 24), (1.16, 10), (1.27, 5), (1.36, 9), (1.44, 20), (1.55, 8), (1.65, 10), (1.75, 9)]) + 2 * jar(4.5, 9, .03) + am * ml['chest'][:, 1] - 2.2 * br * (.4 + ease((t - 1.2) / .3))
    cr = rel([(-.05, 0), (.24, 4), (.42, -4), (.60, -12), (.70, -13), (.80, 9), (.91, 17), (1.03, 13), (1.17, 2), (1.29, -5), (1.42, 7), (1.53, 1), (1.75, 3)]) + am * ml['chest'][:, 2]
    hy = rel([(-.05, 14), (.05, 30), (.17, 50), (.34, 50), (.48, 36), (.60, 10), (.70, -10), (.80, -20), (.92, -16), (1.08, -3), (1.4, 0), (1.75, -2)]) + .6 * am * ml['head'][:, 0]; hp = rel([(-.05, -4), (.05, -16), (.17, -30), (.34, -37), (.52, -43), (.65, -40), (.73, -27), (.84, -4), (.96, 8), (1.10, 2), (1.27, 3), (1.45, 15), (1.57, 5), (1.75, 6)]) + 3 * jar(4.5, 8, .05) + .6 * am * ml['head'][:, 1]
    W.trunk(v3(px, py, pz), (dg(kyaw), dg(kp), dg(kr)), (dg(cyaw), dg(cp), dg(cr)), (dg(hy), dg(hp), dg(lag(cr, .05) * .35)))
    # the sword: free fall from the royal box, upright; in the hand from tc on
    a0 = np.array([-1.7, 4.2, 3.6]); gc = np.array([.31, -2.93, 1.70]); g = 9.81; v0 = (gc - a0) / tc + [0, 0, g * tc / 2]; fly = a0 + v0 * t[:, None] - [0, 0, g / 2] * (t * t)[:, None]; vc = v0 - [0, 0, g * tc]
    keys = dict(gw=[(tc, tuple(gc)), (tc + .05, tuple(gc + vc * .019)), (.83, (.58, -3.18, 1.28)), (.91, (.635, -3.21, .98)), (.99, (.46, -3.16, .87)), (1.07, (.20, -3.03, .87)), (1.15, (.08, -3.03, .925)), (1.23, (.10, -3.02, 1.01)), (1.32, (.20, -3.09, 1.08)), (1.41, (.33, -3.11, 1.07)), (1.50, (.38, -3.04, 1.18)), (1.60, (.35, -3.03, 1.185)), (1.75, (.335, -3.03, 1.17))],
        rl=[(-.05, 0), (.15, 0), (tc, 14), (.80, -5), (.90, -24), (1.00, -25), (1.12, -30), (1.22, -32), (1.32, -38), (1.46, -6), (1.60, 0), (1.75, 0)])
    fl_ = (t <= tc)[:, None]; go = lambda q: np.where(fl_, fly, rel(q['gw']) + am[:, None] * ml['at'] + v3(0, 0, -.006 * br * ease((t - 1.4) / .2)))
    pt = rel([(-.05, 92), (.15, 93), (tc, 112), (.75, 107), (.83, 75), (.91, 40), (.99, 17), (1.07, 1), (1.15, -7), (1.23, 3), (1.32, 26), (1.41, 50), (1.50, 57), (1.60, 48), (1.75, 47)]) + 2 * am * noise(t, 45, .9); yaw = rel([(-.05, 0), (tc, 0), (.92, 2), (1.08, 10), (1.20, 9), (1.36, 6), (1.50, 14), (1.75, 10)]); out = rel([(-.05, -5), (tc, 3), (.77, 15), (.87, 28), (.99, 22), (1.12, 8), (1.25, 0), (1.75, 0)])
    # the open hand: from the thigh forward and up, close past the face, stretching to the grip; it is there a moment early and goes along with it
    hs = first.point('hand.R', griplocal(WHITE, '.R'))[0]; hg = rel([(-.05, tuple(hs)), (.0, tuple(hs)), *[(a_, tuple(hs + (np.array([.48, -2.92, .95]) - hs) * k_ + [0, -.09 * np.sin(np.pi * k_), 0])) for a_, k_ in ((.07, .05), (.14, .22), (.21, .50), (.28, .80))], (.34, (.48, -2.92, .95)), (.42, (.55, -2.90, 1.17)), (.51, (.53, -2.89, 1.40)), (.59, (.445, -2.90, 1.59)), (.65, (.345, -2.915, 1.71)), (tc, tuple(gc))]); up_ = hg
    pole = v3(rel([(-.05, -.9), (.20, -.8), (.45, .1), (.70, .2), (.9, -.4), (1.1, -.6), (1.4, -.6), (1.75, -.6)]), rel([(-.05, -.25), (.20, -.35), (.45, -.55), (.70, -.75), (.9, -.7), (1.1, -.6), (1.4, -.8), (1.75, -.8)]), rel([(-.05, -.3), (.20, -.5), (.45, -.85), (.70, -.7), (.9, -1.), (1.1, -.6), (1.4, -.6), (1.75, -.6)]))
    W.steady = {'.R': 1 - ease((t - .56) / .16)}; w = ease((t - .42) / .22)                       # until shortly before the catch the wrist hangs loose in line with the forearm
    H0 = first.R['hand.R']
    def reach_(q, pt=pt, yaw=yaw, out=out):
        G = go(q); hg = np.where(fl_, up_, G)
        Sw = rot('x', dg(out)) @ blade(f, dg(pt), dg(yaw), dg(rel(q['rl']))); H = slerp(H0, Sw @ swordhand(WHITE).T, ease((t - .06) / .40)); W.arm('.R', hg, H, pole); ax, _ = W._twist('.R', H); FA = W.p.R['farm.R'].copy(); bare = W._about(ax, -W.twist['.R'] * .55) @ FA; loose = bare @ rot('x', dg(-10)); W.p.world('farm.R', slerp(bare, FA, w)); W.p.world('hand.R', slerp(loose, H, w)); return hold(Sw, G)
    SwM = reach_(keys); LAST.update(cut=reach_, keys=keys)
    W.fist('.R', key(t, [(-.05, .35), (.12, .35), (.30, .15), (.52, -.08), (.68, -.02), (.755, .85), (.82, 1)]), key(t, [(-.05, .3), (.30, .2), (.52, -.1), (.69, 0), (.78, .9), (.85, 1)]))
    # shield: on the knee, flung out for balance, hanging while he rises; up in front last of all
    pos = rel([(-.05, (.36, .24, -.42)), (.30, (.38, .27, -.40)), (.55, (.30, .36, -.31)), (.71, (.26, .41, -.25)), (.84, (.34, .40, -.15)), (.98, (.40, .34, -.18)), (1.12, (.38, .28, -.31)), (1.28, (.37, .25, -.41)), (1.42, (.42, .20, -.40)), (1.53, (.50, .13, -.21)), (1.62, (.50, .135, -.26)), (1.75, (.49, .14, -.285))])
    WsM = place(W, f, pos, dg(rel([(-.05, 40), (.40, 54), (.70, 62), (.9, 52), (1.1, 44), (1.3, 46), (1.42, 42), (1.54, 21), (1.64, 13), (1.75, 16)])), dg(rel([(-.05, 0), (.7, -14), (.9, 6), (1.1, 10), (1.3, -6), (1.43, 8), (1.54, -16), (1.64, -5), (1.75, -8)])), dg(rel([(-.05, 6), (.7, 14), (.9, 4), (1.3, 10), (1.54, 0), (1.75, 5)]))); W.shield(WsM, (-.35, .8, -.7)).fist('.L')
    # feet: the left one never moves and carries him up; the right one pushes off its toes, tears out of the mud, stamps down wide behind
    LR = first.R['foot.L']; LA = fl - v3(0 * t, 0 * t, .012 * ease((t - .30) / .4)); h = WHITE.rest['foot.R'][2]; b = WHITE.rest['toe.R'] - WHITE.rest['foot.R']; piv = np.array([b[0], b[1], -h]); R0 = first.R['foot.R'][0]; T0 = first.R['toe.R'][0]; toe = first.P['toe.R'][0]
    e, l = 1.00, 1.32; x1, y1, ya = fl[0] - .76, fl[1] - .40, -.78; Q = rot('z', ya); top = .34; up = ease((t - .30) / .34) * .12 + ease((t - .84) / (e - .84)) * (top - .12); RR = R0 @ rot('y', up); A = toe - mv(RR, b); TW = np.broadcast_to(T0, (F, 3, 3)).copy(); base = np.array([x1, y1, h + g3(x1, y1, f, ya)]); R1 = R0 @ rot('y', top); Aend = toe - R1 @ b; R2 = Q @ rot('y', .42); Aon = base + Q @ piv - R2 @ piv
    for i in range(F):
        if t[i] < e: continue
        w_ = min(1., (t[i] - e) / (l - e)); s = ease(w_) * .75 + w_ * .25
        if w_ >= 1: p_ = .42 * (1 - ease((t[i] - l) / .11)); RR[i] = Q @ rot('y', p_); A[i] = base + Q @ piv - RR[i] @ piv - [0, 0, .012 * ease((t[i] - l) / .12)]
        else: RR[i] = slerp(R1[None], R2[None], np.array([ease(w_)]))[0]; A[i] = Aend + (Aon - Aend) * s + [0, 0, .11 * np.sin(np.pi * w_ ** .85)]
        TW[i] = slerp(T0[None], Q[None], np.array([ease(w_)]))[0]
    p = W.p; knee = v3(rel([(-.05, .35), (.40, .45), (.85, .6), (1.1, 1), (1.72, .9)]), rel([(-.05, -.12), (.85, -.2), (1.1, -.45), (1.72, -.95)]), rel([(-.05, -1), (.40, -.9), (.85, -.5), (1.05, .1), (1.72, .1)]))
    def legs():
        for s, A_, R_, po in (('.L', LA, LR, v3(1, rel([(-.05, .12), (.84, .30), (1.2, .22), (1.72, .24)]), .1)), ('.R', A, RR, knee)): W.short['foot' + s] = p.ik('thigh' + s, 'shin' + s, 'foot' + s, A_, po); p.world('foot' + s, R_)
        p.world('toe.R', TW)
    legs(); k = 1 - ease((t + .06) / .33); p.blend(first, k); legs(); WsM = hold(p.R['hand.L'] @ shieldhand(WHITE), p.point('hand.L', griplocal(WHITE, '.L')))      # out of the last pose of shot 27
    T.actor('white', p); T.prop('sword_g', SwM); T.prop('shield_w', WsM)
    for q in [k for k in T.d if k[2:] == 'sword_g#3']: del T.d[q]
    T.event(.10, 'breath', (0, y0, 1.3), .6, actor='white'); T.event(.36, 'armour', (.1, y0, 1.), .4, actor='white'); T.event(tc, 'catch', gc, 1.); T.event(tc + .03, 'armour', gc, .7, actor='white'); T.event(.96, 'armour', (.2, y0, .9), .7, actor='white'); T.event(.98, 'shout', (.2, y0, 1.4), .6, actor='white'); T.event(l, 'step', (x1, y1, gz(x1, y1)), 1.1, actor='white'); T.event(l + .05, 'armour', (.2, y0, 1.1), 1., actor='white'); T.event(1.52, 'armour', (.5, y0, 1.2), .4, actor='white')
    T.men = (W, None); T.fly = fly; LAST.update(white=W); return T
SHOTS = {29: shot29, 30: shot30}
