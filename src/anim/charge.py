"""The two charges and the two hits: both knights on galloping horses (shots 9 to 13 and 20 to 23). Owner: charge.
Everything hangs on the horse's pose: horse_motion.saddle and stirrup. All springs run in REAL time (tau), so that slow motion slows them too.
Local frame of a rider: x = riding direction, y = his left, z = up (H turns it into the world)."""
import os
from scipy.interpolate import CubicSpline
from common import *
from skel import *
import horse_motion, mocap
ELBOW = (-1., -.30, -.52)                          # where the right elbow points when the lance is couched (from the chest: back, out, down)
HIT, SLOW, TIP, FACE = .42, .19, 2.90, .097          # moment of impact, speed after it, lance tip and shield face from their grips
V = lambda *a: np.array(a, float)
def real(n):
    """Real time of every row: after the impact the film runs at SLOW, and then up again (13: KEYS13 in fx.py, 23: pace.py)"""
    import fx; t = times(n); return fx.real(n, t) if n in (13, 23) else t
def lag(x, tau, f, z, back=28):
    """Damped spring of f Hz pulled along by x (rows, or rows x k), in real time; it is already swinging when the shot begins"""
    x = np.asarray(x, float); one = x.ndim == 1; x = x[:, None] if one else x; k = np.arange(min(back, len(x) - 1), 0, -1)
    if len(tau) > 12 and np.diff(tau).min() < .5 * (tau[1] - tau[0]): k = k[k <= 11]                     # hit shots: only the normal-speed part is mirrored
    X = np.concatenate([2 * x[0] - x[k], x]); T = np.concatenate([2 * tau[0] - tau[k], tau]); cs = CubicSpline(T, X); d = cs.derivative(); w = 2 * np.pi * f; y = X[0].copy(); v = d(T[0]).copy(); out = [y.copy()]
    for a, b in zip(T[:-1], T[1:]):
        m = max(1, int(np.ceil((b - a) * 480))); dt = (b - a) / m; ts = a + dt * (np.arange(m) + 1); g, gv = cs(ts), d(ts)
        for j in range(m): v = v + ((g[j] - y) * w * w + 2 * z * w * (gv[j] - v)) * dt; y = y + v * dt
        out.append(y.copy())
    r = np.array(out[len(k):]); return r[:, 0] if one else r
def seat_z(x): return np.where(x < 0, soft(x, .03), soft(x, .085))
def soft(x, c): return c * np.tanh(x / c)
def ori(yaw=0., pitch=0., roll=0.): return rot('z', yaw) @ rot('y', pitch) @ rot('x', roll)
def aim(elev, yaw): return np.stack([np.cos(elev) * np.cos(yaw), np.cos(elev) * np.sin(yaw), np.sin(elev)], -1)
def arr(v, F): return np.broadcast_to(np.asarray(v, float), (F,)).copy()
def vec(v, F): return np.broadcast_to(np.asarray(v, float), (F, 3)).copy()
def mv(R, v): return (R @ np.asarray(v, float)[..., None])[..., 0]
def grip_local(sk, s):
    """Middle of the closed fist, in the hand bone's axes"""
    g = 1 if s == '.L' else -1; return (sk.rest['fing1' + s] - sk.rest['hand' + s]) * .9 + V(0, -g * .022, 0)
def fist(p, s, k=1.):
    g = -1 if s == '.L' else 1; p.turn('fing1' + s, rot('x', g * 1.15 * k)); p.turn('fing2' + s, rot('x', g * 1.35 * k)); p.turn('fing3' + s, rot('x', g * .8 * k)); p.turn('thumb1' + s, ori(g * .5 * k, 0, g * .35 * k)); p.turn('thumb2' + s, rot('z', g * .5 * k)); return p
def bend_twist(p, s, Rh=None):
    """How far the hand is bent and twisted against the forearm (radians)"""
    ax = unit(p.sk.rest['hand' + s] - p.sk.rest['farm' + s]); Q = np.swapaxes(p.R['farm' + s], -1, -2) @ (p.R['hand' + s] if Rh is None else Rh); q = quat(Q); return np.arccos(np.clip(np.sum(mv(Q, ax) * ax, -1), -1, 1)), (2 * np.arctan2(q[:, 1:] @ ax, q[:, 0]) + np.pi) % (2 * np.pi) - np.pi
def hold(p, s, at, rod, pole, tilt=.6, w=1., n=48, soft_=None):
    """Closes the fist of side s around a rod: at = world point of the grip, rod = world direction on the thumb's side. The hand may turn round the rod: for the whole shot the most natural turn is found (least bend and twist of the wrist, no jumps); the forearm takes nearly half of the twist. w 0..1: how much of it. Returns how far the grip is out of reach."""
    sk, F = p.sk, p.F; kb, kt = soft_ or ((.55, 2.0) if s == '.R' and tilt > .8 else (1.0, 1.35)); loc = grip_local(sk, s);          # kb, kt: what bend and twist of the wrist cost; a couched lance lies on the upturned palm: the forearm turns, the wrist stays straight
    a = unit(sk.rest['fing1' + s] - sk.rest['hand' + s]); ex = unit(V(1, 0, 0) - a[0] * a); auto = s == '.R' and not np.ndim(tilt) and tilt > .8; rod = unit(rod); h = p.copy()
    e1 = mv(p.R['chest'], V(0, 1, 0)); e1 = unit(e1 - np.sum(e1 * rod, -1, keepdims=True) * rod); e2 = np.cross(rod, e1); an = lambda k: (np.asarray(k) * 2 * np.pi / n)
    def lay(tl): tl = np.broadcast_to(np.asarray(tl, float), (F,))[:, None]; r = np.cos(tl) * ex + np.sin(tl) * a; q = unit(a - np.sum(a * r, -1, keepdims=True) * r); return np.swapaxes(np.stack([r, q, np.cross(r, q)], -1), -1, -2)
    Lt = lay(tilt)
    def put(psi):
        hp = np.cos(psi)[:, None] * e1 + np.sin(psi)[:, None] * e2; R = np.stack([rod, hp, np.cross(rod, hp)], -1) @ Lt; out = h.ik('uarm' + s, 'farm' + s, 'hand' + s, at - mv(R, loc), pole); h.world('hand' + s, R); b, t = bend_twist(h, s); return out, b, t
    j_ = np.arccos(np.clip((np.einsum('nij,nij->n', p.R['chest'][:-1], p.R['chest'][1:]) - 1) / 2, -1, 1)); cut = int(np.argmax(j_)) + 1 if auto and j_.max() > .22 else 0          # the blow: what the hand does after it must not be felt before it
    even = lambda x, g_: gauss(x, g_) if cut < 6 or cut > F - 6 else np.concatenate([gauss(x[:cut], g_), gauss(x[cut:], g_)])
    for turn_ in range(3 if auto else 1):                    # couched the shaft lies slanting through the palm, upright it stands square in the fist: the hand goes on in the line of the forearm
        if turn_: g_ = even(np.pi / 2 - np.arccos(np.clip(np.sum(unit(h.P['hand' + s] - h.P['farm' + s]) * rod, -1), -1, 1)), 1.5); Lt = lay(np.clip(g_, -.15, 1.12))
        C = np.stack([(lambda o, b, t: (b / kb) ** 4 + (t / kt) ** 4 + .25 * (b * b + t * t) + 60 * np.maximum(0, o))(*put(np.full(F, an(k)))) for k in range(n)], 1); D = np.abs(np.arange(n)[:, None] - np.arange(n)); D = an(np.minimum(D, n - D)); J = 14 * D ** 2; c = C[0].copy(); back = []
        for i in range(1, F): m = c[:, None] + J * (.1 if i == cut else 1); b = m.argmin(0); back.append(b); c = m[b, np.arange(n)] + C[i]
        k = [int(c.argmin())]
        for b in back[::-1]: k.append(int(b[k[-1]]))
        psi = even(np.unwrap(an(np.array(k[::-1]))), 1.5 if auto else 2.); out, b, t = put(psi)
    Rh = h.R['hand' + s].copy(); h.L['farm' + s] = h.L['farm' + s] @ rot(sk.rest['hand' + s] - sk.rest['farm' + s], .45 * t); h.fk(); h.world('hand' + s, Rh)
    for b_ in ('uarm' + s, 'farm' + s, 'hand' + s): p.L[b_] = h.L[b_].copy() if not np.ndim(w) and w >= 1 else slerp(p.L[b_], h.L[b_], np.broadcast_to(w, (F,)))
    p.fk(); return out
def gauss(x, sig):
    """Smooths rows (sig in frames); the ends run on straight"""
    m = int(3 * sig); k = np.exp(-.5 * (np.arange(-m, m + 1) / sig) ** 2); x = np.asarray(x, float); one = x.ndim == 1; x = x[:, None] if one else x; X = np.concatenate([2 * x[0] - x[np.clip(np.arange(m, 0, -1), 0, len(x) - 1)], x, 2 * x[-1] - x[np.clip(len(x) - 2 - np.arange(m), 0, len(x) - 1)]]); r = np.stack([np.convolve(X[:, i], k / k.sum(), 'valid') for i in range(X.shape[1])], 1); return r[:, 0] if one else r
def wrist_angle(p, s): a = unit(p.sk.rest['fing1' + s] - p.sk.rest['hand' + s]); return np.arccos(np.clip(np.sum(mv(p.R['hand' + s], a) * unit(p.P['hand' + s] - p.P['farm' + s]), -1), -1, 1))
class Rider:
    """Body of a rider in gallop. Changes for a shot come in as arrays through `more`; after body() the arms follow with arms()."""
    def __init__(s, T, who):
        s.T, s.who, s.F, s.tau = T, who, T.F, real(T.n); s.sk = ACTORS[who]; s.big = 1.1 if who == 'dark' else 1.; s.horse = T.poses[who + 'Horse']; s.H = np.eye(3) if who == 'white' else np.diag([-1., -1., 1.]); s.S = horse_motion.saddle(s.horse); s.seed = 0 if who == 'white' else 50; s.out = .05; s.high = 0.
        tau = s.tau; ps = s.S[:, :3, 3] @ s.H; R = s.H.T @ s.S[:, :3, :3]; s.pitch = np.arctan2(-R[:, 2, 0], R[:, 0, 0]); s.roll = np.arcsin(np.clip(R[:, 2, 1], -1, 1)); s.ps = ps; s.yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        low = lag(ps[:, 2], tau, .55, .9); s.up = soft(ps[:, 2] - low, .12)                                      # how high the saddle is thrown above its middle height: hips and knees swallow part of it
        rel = lag(ps, tau, 4.1, .3) - ps; s.rel = np.stack([soft(rel[:, 0], .035), soft(rel[:, 1], .02), seat_z(.035 + .45 * rel[:, 2] + .40 * (low - ps[:, 2]))], -1)      # sinks a little into the seat, rises more
        s.press = soft((lag(ps[:, 2], tau, 2.6, .32) - ps[:, 2]) / .1, 1.3); s.surge = soft((lag(ps[:, 0], tau, 1.5, .6) - ps[:, 0]) / .1, 2.5); s.pl = lag(s.pitch, tau, 2.4, .45); s.pf = lag(s.pitch, tau, 5.5, .5)
    def body(s, lean=.3, seat=.06, yaw=-.1, head=.07, look=.1, **m):
        """lean: chest forward; seat: pelvis forward; yaw: chest to the left; head, look: head down and to the left (all in the world, radians). m: extra offsets pel (F,3), pel_p, chest_p, chest_y, chest_r, spine_p, head_p, head_y, head_r, foot (F,3), fold"""
        F, sk, H = s.F, s.sk, s.H; g = lambda k: arr(m.get(k, 0.), F); lean, yaw, head, look = arr(lean, F), arr(yaw, F), arr(head, F), arr(look, F); w_ = arr(m.get('heave', 1.), F); q = s.press * w_; t = s.tau; b = s.big
        cp = lean + 1.05 * s.up + .2 * (s.pl - s.pl.mean()) + .2 * s.pl.mean() * 0 - .055 * q + .17 * s.surge * .9 * w_ + .012 * noise(t, s.seed + 1, .9) + g('chest_p'); pp = seat + .3 * lean + .35 * s.up + .72 * s.pf + .1 * q + g('pel_p')
        cy = yaw + .02 * noise(t, s.seed + 2, .8) + g('chest_y') + g('swing') * s.surge; cr = g('swing') * .8 * s.press + .25 * s.roll + .018 * noise(t, s.seed + 3, 1.1) + g('chest_r'); P = s.ps + s.rel * np.stack([w_, w_, w_], -1) + vec(m.get('pel', 0.), F)
        s.Rp = ori(.35 * cy + .6 * s.yaw, pp, .7 * s.roll + .3 * cr); s.Rc = ori(cy, cp, cr); p = s.p = Pose(sk, F); p.root(P @ H.T, H @ s.Rp); p.world('spine', H @ slerp(s.Rp, s.Rc, np.full(F, .5)) @ rot('y', g('spine_p'))); p.world('chest', H @ s.Rc)
        dc = lag(cp, t, 4.5, .4) - cp; hp = head + .28 * (cp - lean - g('chest_p')) + .25 * soft(dc, .2) - .022 * q + g('head_p'); hy = look + .025 * noise(t, s.seed + 4, .7) + g('head_y'); hr = .15 * cr + .015 * noise(t, s.seed + 5, .9) + g('head_r'); s.Rh = ori(hy, hp, hr)
        p.world('neck', H @ slerp(s.Rc, s.Rh, np.full(F, .45))); p.world('head', H @ s.Rh); s.cp, s.cy = cp, cy
        z = p.P['chest'][:, 2]; s.sh = soft(lag(z, t, 3.1, .28) - z, .05); s.el = soft(lag(z, t, 2.3, .22) - z, .12); s.cv = lag(p.P['chest'] @ H, t, 3.4, .35) - p.P['chest'] @ H
        for i, g_ in (('.L', 1), ('.R', -1)): p.turn('clav' + i, rot('x', g_ * (s.sh / .16 * .55 + g('shrug' + i))) @ rot('z', g_ * -.05))
        s.legs(vec(m.get('foot', 0.), F)); return s
    def legs(s, foot):
        """Long leg: ball of the foot in the iron, heel a little down, knee turned out over the flap. When the horse throws him up the knees never lock: the hips give first."""
        p, sk, H, F = s.p, s.sk, s.H, s.F; hs = lag(s.ps[:, 2], s.tau, 3.6, .4) - s.ps[:, 2]; todo = []
        for i, g in (('.L', 1), ('.R', -1)):
            st = horse_motion.stirrup(s.horse, i) @ H; st = st + foot + np.stack([.12 * soft(s.rel[:, 0], .03), 0 * hs, .1 * soft(hs, .05) + .004], -1); Rf = ori(g * .13 + .5 * s.yaw, -.17 + .35 * s.pf - .5 * soft(hs, .05) - .8 * foot[:, 2], 0.); o = sk.rest['toe' + i] - sk.rest['foot' + i]; f = H @ Rf; todo.append((i, g, st @ H.T - mv(f, o), f))
        down = np.zeros(F)
        for i, g, a, f in todo: d = p.P['thigh' + i] - a; L = .955 * (sk.length('thigh' + i, 'shin' + i) + sk.length('shin' + i, 'foot' + i)); down = np.maximum(down, d[:, 2] - np.sqrt(np.maximum(.01, L * L - d[:, 0] ** 2 - d[:, 1] ** 2)))
        x = np.clip(np.pad(down, 6, mode='edge'), .012, .075); k = np.exp(-.5 * (np.arange(-6, 7) / 2.) ** 2); down = np.convolve(x, k / k.sum(), 'valid'); p.at = p.at - down[:, None] * V(0, 0, 1); p.fk()
        for i, g, a, f in todo: p.ik('thigh' + i, 'shin' + i, 'foot' + i, a, (V(1, g * .85, .12) + 0 * a) @ H.T); p.world('foot' + i, f); p.turn('toe' + i, rot('y', .12))
    def armpit(s):
        """Where the shaft is clamped: between the ribs and the upper arm, below the shoulder joint"""
        o = s.sk.rest['uarm.R'] - s.sk.rest['chest']; return s.p.P['chest'] @ s.H + mv(s.Rc, o + np.stack([arr(.0, s.F), arr(-s.out, s.F), arr(-.165 + s.high, s.F)], -1))
    def shield(s, at=(.37, .17, .06), yaw=.35, pitch=-.08, roll=0., off=None):
        """Shield in front of the chest: at = grip from the chest joint. Sets s.M (rows,4,4)"""
        F = s.F; v = vec(at, F) * s.big + (vec(off, F) if off is not None else 0); pos = s.p.P['chest'] @ s.H + mv(s.Rc, v) + .55 * np.stack([soft(s.cv[:, i], .04) for i in range(3)], -1)
        R = ori(arr(yaw, F) + .4 * s.cy, arr(pitch, F) + .35 * s.cp - .05 * s.press, .26 + arr(roll, F) + .03 * noise(s.tau, s.seed + 7, 1.3)); s.sR = R; s.sP = pos; s.M = mat4(s.H @ R, pos @ s.H.T); return s
    def left(s, pole=(.0, 1, -.35)):
        z = s.M[:, :3, 2]; pl = vec(pole, s.F); pl[:, 2] += 1.6 * s.el; s.outL = hold(s.p, '.L', s.M[:, :3, 3], z, mv(s.H @ s.Rc, pl)); fist(s.p, '.L'); s.T.prop('shield_' + s.who[0], s.M); return s
    def wobble(s, amp, seed=9):
        """The long pole's own swinging (elevation, yaw): driven by the bounce of the hand; amp = largest swing in radians while galloping freely"""
        t = s.tau; z = s.p.P['chest'][:, 2]; x = lag(z, t, 1.75, .16) - z; k = slice(0, max(6, int(np.searchsorted(t, HIT)))) if s.T.n in (13, 23) else slice(None); x = x - x[k].mean(); r = s.roll + .3 * noise(t, s.seed + seed, .8) * .05; y = lag(r, t, 1.5, .2) - r; q = lag(z, t, 5.2, .10) - z; q = q - q[k].mean(); m = lambda q, lo: q / max(lo, np.abs(q[k]).max()); return arr(amp, s.F) * (.85 * soft(m(x, .02), 1.2) + .50 * soft(m(q, .01), 1.2)), arr(amp, s.F) * .4 * soft(m(y, .01), 1.2)
    def grip(s, d, r, couch=1., up=(.27, -.37, .21), free=None, w=0.):
        """Where the right hand holds the lance (local): couched = r in front of the armpit along the lance; up = from the pelvis, butt on the thigh; free/w: a place from the chest joint, e.g. while thrown back"""
        e = np.arcsin(np.clip(d[:, 2], -1, 1)); y = np.arctan2(d[:, 1], d[:, 0]); c = arr(couch, s.F)[:, None]; A = s.armpit() + arr(r, s.F)[:, None] * aim(np.where(e > .1, .1 + .22 * np.tanh((e - .1) / .22), e), y);      # while the pole still stands steep the hand waits in front of the breast; its butt comes up under the arm as the tip falls
        U = s.p.P['pelvis'] @ s.H + mv(rot('z', .5 * s.cy) @ rot('y', .5 * s.cp), vec(up, s.F) * s.big) + .5 * np.stack([soft(s.cv[:, i], .03) for i in range(3)], -1)
        G = U + (A - U) * c + V(.02, -.09, .05) * (4 * c * (1 - c))
        if free is not None: w = arr(w, s.F)[:, None]; G = G + (s.p.P['chest'] @ s.H + mv(s.Rc, vec(free, s.F) * s.big) - G) * w + mv(s.Rc, vec((.20, 0, -.07), s.F)) * np.sin(np.pi * w ** .55) * (s.T.n == 13)          # the hand goes round the shoulder, not through it
        return G
    NECK = {'mane_base.01': .13, 'mane_base.02': .14, 'mane_base.03': .15, 'mane_base.04': .16, 'mane_base.05': .17, 'head': .14, 'skull': .14, 'ear.R.001': .03, 'jaw.001': .09, 'nose.R': .07, 'neck.003': .17, 'neck.002': .19}
    def beside(s, G, d, gap=.05):
        """How far (radians, per row) the lance must swing out to pass on the right of the horse's neck and head"""
        need = np.full(s.F, -9.); h = unit(d * [1, 1, 0])
        for b, r in s.NECK.items(): q = s.horse.P[b] @ s.H - G; x = np.sum(q * h, -1); lat = h[:, 0] * q[:, 1] - h[:, 1] * q[:, 0]; need = np.where((x > .3) & (x < TIP), np.maximum(need, (r * s.big + gap - lat) / np.maximum(x, .3)), need)
        return need
    def above(s, G, d, gap=.04):
        """How much higher (radians) it must point to pass over the neck where it crosses it"""
        need = np.full(s.F, -9.); h = unit(d * [1, 1, 0])
        for b, r in s.NECK.items(): q = s.horse.P[b] @ s.H - G; x = np.sum(q * h, -1); lat = np.abs(h[:, 0] * q[:, 1] - h[:, 1] * q[:, 0]); up = q[:, 2] + (.05 if 'mane' in b else 0) + gap - x * d[:, 2]; need = np.where((x > .1) & (x < TIP) & (lat < .08), np.maximum(need, up / np.maximum(x, .2)), need)
        return need
    def right(s, G, d, pole=ELBOW):
        """Lance at grip G in direction d (local); the hand closes round it"""
        pl = vec(pole, s.F); pl[:, 2] += 1.8 * s.el; pl = mv(s.H @ s.Rc, pl); Gw, dw = G @ s.H.T, d @ s.H.T; s.outR = hold(s.p, '.R', Gw, dw, pl, .85); fist(s.p, '.R'); s.L = mat4(frame_from(dw, vec((0, 0, 1), s.F) + .6 * (s.H @ V(-1, 0, 0))), Gw); s.G, s.d = G, d; return s
    def done(s): s.T.actor(s.who, s.p, s.T.d.get('v/' + s.who, True)); return s
    def jingle(s, k=.35):
        """Armour rattles every time the body drops into the saddle"""
        q = s.press; t = times(s.T.n); last = -9.
        for i in range(1, s.F - 2):
            if q[i] < q[i - 1] and q[i] <= q[i + 1] and q[i] < -.15 and t[i] >= 0 and s.tau[i] - last > .2: last = s.tau[i]; s.T.event(t[i], 'armour', s.p.P['chest'][i], k * min(1.5, .6 - q[i]) * (1.3 if s.who == 'dark' else 1), actor=s.who)
def lances(T, a, whole, stub=None):
    k = a.who[0]; T.prop('lance_' + k, a.L, whole)
    if stub is not None: T.prop('stub_' + k, a.L, stub)
    elif 'v/stub_' + k in T.d: T.prop('stub_' + k, a.L, False)
def cross(yaw): return yaw

# ---------- riding ----------
def toward(a, b, G, y=0., z=0.):
    """Direction (elevation, yaw) and distance from the grip G (local, of a) to the place y, z on the face of b's shield, per row"""
    d = spot(b, y, z) @ a.H - G; n = np.linalg.norm(d, axis=1); return np.arcsin(d[:, 2] / n), np.arctan2(d[:, 1], d[:, 0]), n
def swing_free(n, amp):
    """How much a heavy pole that is held on its target may swing (radians) when the target is n metres from the hand: about 0.4 m at 30 m, 0.2 m at 10 m, 0.1 m near the hit"""
    return np.minimum(amp, (.07 + .011 * n) / n)
def pair(T, W, D):
    """Both riders without impact. Each lance lies on the line from its grip to the OTHER MAN'S SHIELD, row by row; the hand's bounce and a small swing of the pole disturb it.
    W, D: up, side: how far the lance still points away from that line (radians, 0 = level and aimed); couch 0..1 (butt on the thigh .. under the arm); r grip before the armpit; amp; high, out: grip above and outside the armpit; at, syaw, spitch, sroll: shield; elbow; everything else for body()"""
    q = {}; F = T.F; res = {}
    for who, k in (('white', dict(W)), ('dark', dict(D))):
        o = {n: k.pop(n, v) for n, v in dict(up=0., side=0., couch=1., r=dict(white=.355, dark=.40)[who], amp=.05, high=HIGH[who], out=OUT[who], at=SH[who]['at'], syaw=SH[who]['yaw'], spitch=-.08, sroll=0., elbow=ELBOW, rest=(.27, -.37, .21)).items()}
        a = Rider(T, who).body(**k); a.out, a.high = o['out'], arr(o['high'], F); a.shield(at=vec(o['at'], F), yaw=o['syaw'], pitch=o['spitch'], roll=o['sroll']).left(); q[who] = a, o
    for who, foe in (('white', 'dark'), ('dark', 'white')):
        a, o = q[who]; b = q[foe][0]; c = arr(o['couch'], F); U, S = arr(o['up'], F), arr(o['side'], F); e = y = np.zeros(F)
        for _ in range(3):                                      # the grip depends on the direction and the direction on the grip
            G = a.grip(aim(e, y), o['r'], c, o['rest']); e1, y1, n = toward(a, b, G); we, wy = a.wobble(1.); k = np.where(np.abs(U) + (1 - c) > .02, 1, 0); m = swing_free(n, arr(o['amp'], F)); m = m + (arr(o['amp'], F) - m) * gauss(clamp(np.abs(U) / .5 + 1 - c), 2.)
            e, y = gauss(e1, 4.) * ease(c * 1.4) + U + we * m, gauss(y1, 2.) * ease(c * 1.4) + S + wy * m
        d = aim(e, y); G = a.grip(d, o['r'], c, o['rest']); el = vec(o['elbow'], F); pole = np.array([-.5, -.6, -.85]) + (el - [-.5, -.6, -.85]) * ease(c)[:, None]; a.right(G, d, pole); lv = c > .98
        print(f'  shot {T.n} {who}: yaw {np.degrees(y[1]):.1f} to {np.degrees(y[-2]):.1f} deg; over the neck by {-np.degrees(a.above(G, d)[lv].max()) if lv.any() else 99:.1f} deg; wrist bend and twist {np.degrees(np.abs(bend_twist(a.p, ".R")).max(1)).round()}, left {np.degrees(np.abs(bend_twist(a.p, ".L")).max(1)).round()}, out of reach {a.outR.max():.3f} {a.outL.max():.3f}')
        a.done(); a.jingle(); lances(T, a, T.d.get('v/lance_' + who[0], True)); res[who] = a
    return res
def stretch(T, name, neck, nose=-.30):
    """The horse stretches its neck forward and down in the full run, so that the lance passes over it"""
    f = (lambda t_: dict(neck=spline(t_, neck), nose=nose * spline(t_, neck) / neck[-1][1])) if isinstance(neck, list) else (lambda t_: dict(neck=neck + 0 * t_, nose=nose + 0 * t_)); horse_again(T, name, f)
def simple(T, who, elev, side, couch, r=.37, amp=.07, up=(.27, -.37, .21), shield=None, **b):
    """A rider with his lance upright on the thigh (9, 10). elev, side (lance to the left), couch: arrays or numbers"""
    a = Rider(T, who).body(**b); a.high = 0.; a.shield(**(shield or {})).left(); e, y = a.wobble(amp); e, y, c = arr(elev, a.F) + e, arr(side, a.F) + y, arr(couch, a.F); d = aim(e, y); G = a.grip(d, r, couch, up)
    pole = np.stack([-.5 + .1 * ease(c), -.6 - .4 * ease(c), -.85 + .55 * ease(c)], -1); a.right(G, d, pole); print(f'  shot {T.n} {who}: wrist bend and twist {np.degrees(np.abs(bend_twist(a.p, ".R")).max(1)).round()} deg, out of reach {a.outR.max():.3f} {a.outL.max():.3f}'); a.done(); a.jingle(); lances(T, a, T.d.get('v/lance_' + who[0], True)); return a
def s9(T):
    t = T.t; st = lambda dt=0.: spline(t - dt, [(0, .13), (.12, .16), (.34, .5), (.5, .58), (.72, .5), (1.1, .4), (1.8, .33)])
    for who, dt in (('white', 0.), ('dark', .05)):
        e = spline(t - dt, [(0, 1.42), (.3, 1.36), (.5, 1.3), (.72, 1.48), (.95, 1.36), (1.3, 1.2), (1.8, 1.16)]); simple(T, who, e, -.02, 0., amp=.05, lean=st(dt), head=spline(t - dt, [(0, .04), (.35, .12), (.62, -.04), (.9, .1), (1.8, .06)]), look=.05, seat=0., yaw=-.04)
def s10(T):
    t = T.t                                             # flat out: he urges the horse on, comes up once to look for the other man, and goes down again
    for who, w in (('white', 1.), ('dark', 1.3)): simple(T, who, 1.12 + .03 * noise(t, 3, .5) - .05 * spline(t, [(0, 0), (.5, 1), (1.3, 0)]), -.03, 0., amp=.075, lean=spline(t, [(0, .40), (.35, .36), (.62, .27), (.95, .31), (1.3, .28)]), yaw=spline(t, [(0, -.03), (.6, -.09), (1.3, -.04)]), head=spline(t, [(0, .10), (.40, .06), (.66, -.03), (1.0, .05), (1.3, .05)]), look=spline(t, [(0, .02), (.35, .04), (.62, .14), (1.0, .08), (1.3, .05)]), swing=.05 * w, heave=1.05 * w, shield=dict(at=LOW[who], yaw=.42, pitch=.04), **{'shrug.L': spline(t, [(0, .02), (.6, .10), (1.3, .03)])})
LOW = dict(white=(.46, .20, -.02), dark=(.40, .27, -.06))                       # where the shield hangs before the charge is decided (then it comes up to SH)
def raised(t, who, a, b, k=1.):
    """The shield comes up from LOW to its place of the hit between the moments a and b, a little too high first"""
    w = spline(t, [(a - 1, 0), (a, 0), (a + (b - a) * .7, 1.12), (b, 1), (b + 3, 1)]) * k; L, S = np.array(LOW[who]), np.array(SH[who]['at']); return L + (S - L) * w[:, None]
def s11(T):
    t = T.t                                             # White, with control: he breathes in and lifts the pole off his thigh, gives it to its own weight, leans away against it, brakes it, clamps it under the arm; only then shield and head go down behind it
    stretch(T, 'whiteHorse', [(0, .06), (.8, .16), (1.2, .48), (1.8, .56)]); stretch(T, 'darkHorse', [(0, .06), (.9, .16), (1.35, .50), (1.8, .58)], -.40)
    up = spline(t, [(0, 1.08), (.10, 1.09), (.30, 1.24), (.42, 1.20), (.60, .90), (.76, .58), (.90, .22), (1.04, -.05), (1.14, -.085), (1.27, .02), (1.37, .03), (1.52, .0), (1.8, .0)]); side = spline(t, [(0, -.04), (.30, -.12), (.55, -.06), (.85, .10), (1.08, .07), (1.30, .015), (1.5, 0), (1.8, 0)]); c = spline(t, [(0, 0), (.14, .0), (.36, .20), (.62, .58), (.92, .88), (1.12, .98), (1.24, 1), (1.8, 1)])
    lean = spline(t, [(0, .27), (.10, .28), (.32, .12), (.50, .13), (.78, .24), (1.00, .44), (1.17, .70), (1.38, .56), (1.58, .64), (1.8, .66)]); roll = spline(t, [(0, 0), (.30, -.07), (.55, -.10), (.85, -.02), (1.10, .15), (1.30, .07), (1.8, .05)]); cy = spline(t, [(0, -.03), (.28, -.16), (.60, -.06), (1.02, .14), (1.20, .10), (1.45, -.03), (1.8, -.05)])
    hd = spline(t, [(0, .04), (.16, -.05), (.36, .02), (.75, .13), (1.05, .15), (1.22, .10), (1.48, .0), (1.8, .03)]); shr = spline(t, [(0, 0), (.14, -.05), (.32, .16), (.65, .12), (1.02, -.16), (1.24, .16), (1.45, .08), (1.8, .09)]); sl = spline(t, [(0, 0), (.3, -.04), (1.1, .0), (1.42, .20), (1.6, .12), (1.8, .12)])
    pel = np.stack([spline(t, [(0, 0), (.32, -.02), (.8, -.03), (1.1, .035), (1.4, -.01), (1.8, -.015)]), spline(t, [(0, 0), (.55, .025), (1.1, -.03), (1.4, 0), (1.8, 0)]), spline(t, [(0, 0), (.32, .02), (1.1, .0), (1.45, .045), (1.8, .045)])], -1); foot = np.stack([spline(t, [(0, 0), (.5, .03), (1.0, .06), (1.25, .08), (1.8, .06)]), 0 * t, 0 * t], -1)
    W = dict(up=up, side=side, couch=c, r=spline(t, [(0, .30), (.55, .33), (.95, .43), (1.10, .43), (1.32, .33), (1.45, .36), (1.8, .355)]), amp=spline(t, [(0, .075), (.4, .06), (.9, .035), (1.2, .022), (1.5, .010), (1.8, .010)]), lean=lean, chest_r=roll, yaw=cy, head=hd, look=spline(t, [(0, .03), (.25, .14), (.8, .16), (1.8, .10)]), pel=pel, foot=foot, at=raised(t, 'white', 1.12, 1.6), syaw=spline(t, [(0, .42), (1.15, .42), (1.6, .20), (1.8, .20)]), spitch=spline(t, [(0, .06), (1.15, .06), (1.55, -.08), (1.8, -.08)]), **{'shrug.R': shr, 'shrug.L': sl})
    s = t - .06; D = {**W, 'at': raised(t, 'dark', 1.0, 1.4), 'elbow': ELBOW, 'chest_r': roll * .6}; r = pair(T, W, D); i = lambda x: int(x * FPS) + 1; T.event(1.14, 'armour', r['white'].p.P['chest'][i(1.14)], .7, actor='white'); T.event(1.26, 'armour', r['white'].p.P['chest'][i(1.26)], .5, actor='white')
def s12(T):
    t = T.t; stretch(T, 'whiteHorse', .80, -.43); stretch(T, 'darkHorse', .94, -.52)
    # White: quiet hands, long line; breathes once, then makes himself small behind the shield and stands into the stirrups against the blow
    lean = spline(t, [(0, .62), (.18, .61), (.45, .54), (.66, .56), (1.0, .66), (1.42, .69)]); W = dict(amp=.04, lean=lean, seat=.12, yaw=spline(t, [(0, -.05), (.6, -.03), (1.1, .04), (1.42, .09)]), head=spline(t, [(0, .0), (.45, -.05), (.95, .08), (1.42, .07)]), look=spline(t, [(0, .10), (1.42, .16)]), chest_r=spline(t, [(0, .03), (.5, .0), (1.0, .06), (1.42, .05)]), swing=.05,
        pel=np.stack([spline(t, [(0, 0), (.8, .0), (1.2, -.03), (1.42, -.035)]), 0 * t, .045 + 0 * t], -1), foot=np.stack([spline(t, [(0, .03), (.7, .04), (1.2, .10), (1.42, .11)]), 0 * t, 0 * t], -1), at=np.array(SH['white']['at']) + np.stack([spline(t, [(0, -.05), (.7, -.05), (1.42, 0)]), 0 * t, spline(t, [(0, -.07), (.65, -.08), (1.1, .02), (1.42, 0)])], -1), **{'shrug.R': spline(t, [(0, .06), (.8, .06), (1.15, .18), (1.42, .15)]), 'shrug.L': spline(t, [(0, .04), (.8, .04), (1.15, .2), (1.42, .18)])})
    # Dark: he rolls and works in the saddle, and throws his whole weight behind the lance
    D = dict(amp=.05, heave=1.25, swing=.14, seat=.12, lean=spline(t, [(0, .60), (.4, .55), (.75, .58), (1.1, .70), (1.42, .74)]), yaw=spline(t, [(0, -.03), (.7, -.02), (1.42, .10)]), head=spline(t, [(0, .02), (.6, .0), (1.1, .12), (1.42, .10)]), look=spline(t, [(0, .10), (1.42, .16)]), pel=np.stack([spline(t, [(0, 0), (.7, 0), (1.1, .04), (1.42, .03)]), 0 * t, .08 + 0 * t], -1), **{'shrug.R': spline(t, [(0, .1), (.8, .1), (1.1, .25), (1.42, .2)]), 'shrug.L': .1})
    pair(T, W, D); breaths(T, 'white', .45)
def breaths(T, who, k, step=.52):
    for i, a in enumerate(np.arange(.1, T.t[-1], step)): T.event(a, 'breath', T.poses[who].P['head'][int(a * FPS) + 1], k, actor=who, out=bool(i % 2))
def s20(T):
    T0 = T.t; t = spline(T0, [(-.05, -.05), (0, 0), (.27, .23), (.80, .62), (1.06, .87), (1.6, 1.42), (1.65, 1.47)])      # Dark, brutal: he tears the pole up and back, hurls it down with the whole trunk; it hammers through, is wrenched level, he kicks his horse and rams himself into the shield
    stretch(T, 'darkHorse', [(0, .06), (.45, .12), (.85, .62), (1.6, .72)], -.44); stretch(T, 'whiteHorse', [(0, .06), (.9, .16), (1.3, .46), (1.6, .56)])
    up = spline(t, [(0, 1.05), (.08, 1.10), (.23, 1.32), (.33, 1.18), (.44, .62), (.54, .08), (.62, -.20), (.68, -.17), (.78, .06), (.87, .075), (.98, -.03), (1.08, -.02), (1.2, .0), (1.6, 0)]); side = spline(t, [(0, -.05), (.23, -.26), (.36, -.12), (.52, .14), (.66, .12), (.85, -.02), (1.0, 0), (1.6, 0)]); c = spline(t, [(0, 0), (.10, 0), (.26, .22), (.46, .70), (.62, .97), (.74, 1), (1.6, 1)])
    lean = spline(t, [(0, .24), (.07, .22), (.23, -.05), (.40, .20), (.58, .66), (.69, .76), (.90, .56), (1.08, .68), (1.25, .64), (1.6, .68)]); roll = spline(t, [(0, 0), (.22, -.16), (.42, .02), (.62, .26), (.82, .05), (1.05, .10), (1.6, .05)]); cy = spline(t, [(0, -.02), (.22, -.30), (.46, .08), (.62, .22), (.90, .0), (1.15, -.05), (1.6, -.04)])
    hd = spline(t, [(0, .06), (.12, .10), (.25, -.06), (.44, .04), (.67, .20), (.86, .03), (1.06, .14), (1.6, .08)]); shr = spline(t, [(0, 0), (.2, .30), (.42, .10), (.62, -.26), (.84, .20), (1.05, .12), (1.6, .12)]); sl = spline(t, [(0, 0), (.22, .16), (.6, .0), (.95, .28), (1.15, .14), (1.6, .14)])
    kick = spline(t, [(0, 0), (.86, 0), (.97, 1.), (1.06, .75), (1.22, -.15), (1.4, 0), (1.6, 0)]); foot = np.stack([spline(t, [(0, 0), (.22, .05), (.6, .07), (.86, .05), (1.6, .03)]) - .13 * kick, 0 * t, .05 * kick], -1); pel = np.stack([spline(t, [(0, 0), (.24, -.05), (.60, .06), (.86, -.02), (1.1, .02), (1.6, .02)]), spline(t, [(0, 0), (.24, .03), (.62, -.04), (.9, 0), (1.6, 0)]), spline(t, [(0, 0), (.24, .02), (.5, .03), (.66, -.012), (.85, .04), (1.6, .045)])], -1)
    A = raised(t, 'dark', .70, 1.20); A = A + np.stack([spline(t, [(0, 0), (.24, -.10), (.55, -.04), (.8, 0), (1.6, 0)]), spline(t, [(0, 0), (.24, .06), (.55, .06), (.85, 0), (1.6, 0)]), spline(t, [(0, 0), (.24, .05), (.6, -.04), (.85, 0), (1.6, 0)])], -1)
    D = dict(up=up, side=side, couch=c, r=spline(t, [(0, .30), (.30, .34), (.54, .42), (.64, .41), (.82, .36), (.95, .405), (1.6, .40)]), amp=spline(t, [(0, .08), (.3, .05), (.6, .03), (.8, .04), (1.05, .012), (1.6, .010)]), lean=lean, chest_r=roll, yaw=cy, head=hd, look=spline(t, [(0, .05), (.3, .10), (1.6, .10)]), pel=pel, foot=foot, at=A, heave=1.2, swing=.08, **{'shrug.R': shr, 'shrug.L': sl})
    W = dict(up=spline(t, [(0, 1.05), (.4, 1.15), (.75, .7), (1.05, .05), (1.15, -.06), (1.3, .01), (1.4, 0), (1.6, 0)]), couch=spline(t, [(0, 0), (.45, 0), (1.1, 1), (1.6, 1)]), lean=spline(t, [(0, .3), (.4, .2), (1.1, .5), (1.6, .46)]), at=raised(t, 'white', .9, 1.3))
    r = pair(T, W, D); a = r['dark']; i = lambda x: int(x * FPS) + 1; T.event(.80, 'armour', a.p.P['chest'][i(.80)], 1.2, actor='dark'); T.event(.83, 'clang', a.L[i(.83)][:3, 3], .4, actor='dark'); T.event(1.16, 'armour', a.p.P['pelvis'][i(1.16)], .6, actor='dark'); breaths(T, 'dark', .4)
def s21(T):
    t = T.t; stretch(T, 'whiteHorse', .56); stretch(T, 'darkHorse', .76, -.45)               # seen from close by: the helmet nods with the gallop; he sees the lance come (0.5 s), lifts the chin, then ducks behind the shield
    look = spline(t, [(0, .04), (.40, .05), (.58, .13), (.8, .17), (1.1, .16)]); hd = spline(t, [(0, .09), (.36, .11), (.55, .02), (.74, .0), (.95, .09), (1.1, .10)])
    pair(T, dict(amp=.016, lean=spline(t, [(0, .56), (.42, .54), (.62, .48), (.9, .58), (1.1, .62)]), head=hd, look=look, seat=.12, yaw=spline(t, [(0, -.04), (1.1, .0)]), pel=np.array([0, 0, .045]), **{'shrug.L': spline(t, [(0, .04), (.6, .04), (.9, .16), (1.1, .16)])}), dict(amp=.05, lean=.66, seat=.12, yaw=-.02, pel=np.array([0, 0, .045]), heave=1.2, swing=.1)); breaths(T, 'white', 1.)
def s22(T):
    t = T.t; stretch(T, 'whiteHorse', .84, -.45); stretch(T, 'darkHorse', .97, -.53)
    # Dark from behind: shoulders roll with every stride, then the right one is driven forward behind the lance and the helmet sinks between them
    D = dict(amp=.05, heave=1.25, swing=.16, seat=.12, lean=spline(t, [(0, .66), (.32, .57), (.72, .67), (.92, .74), (1.1, .73)]), yaw=spline(t, [(0, -.02), (.35, -.05), (.8, .10), (1.1, .12)]), chest_r=spline(t, [(0, .03), (.35, -.03), (.8, .09), (1.1, .07)]), head=spline(t, [(0, .02), (.4, -.02), (.8, .12), (1.1, .10)]), look=spline(t, [(0, .10), (1.1, .18)]), pel=np.stack([spline(t, [(0, 0), (.35, -.01), (.8, .04), (1.1, .03)]), 0 * t, .08 + 0 * t], -1), **{'shrug.R': spline(t, [(0, .08), (.4, .05), (.8, .28), (1.1, .24)]), 'shrug.L': spline(t, [(0, .05), (.5, .05), (.9, .2), (1.1, .2)])})
    W = dict(amp=.04, swing=.05, seat=.12, lean=spline(t, [(0, .58), (.5, .61), (1.1, .67)]), yaw=spline(t, [(0, -.03), (1.1, .10)]), pel=np.array([0, 0, .045]), head=spline(t, [(0, .0), (.5, .02), (1.1, .08)]), look=spline(t, [(0, .10), (1.1, .18)]), foot=np.stack([spline(t, [(0, .04), (1.1, .10)]), 0 * t, 0 * t], -1), **{'shrug.R': .12, 'shrug.L': spline(t, [(0, .06), (1.1, .18)])})
    pair(T, W, D); breaths(T, 'dark', .6)

# ---------- the hits ----------
def horse_again(T, name, more=None, blow=None):
    """The horse of this shot once more, by its own module (hooves stay where they stand), with extra body movement: more(t), blow(frames since the hit) -> dict of horse_ride's body names (neck + = down, dzc croup, dzf withers, pitch, dx, dy, roll ...)"""
    H = horse_motion; keep = H.lively, H.blow; t = times(T.n); way = H.track
    def further(n, nm):
        """13: the horses follow the clock of the shot, which runs up again after the slow motion"""
        import fx; M, vis = way(n, nm)
        if n != 13: return M, vis
        M = M.copy(); p = M[:, :3, 3]; p += M[:, :3, 0] * (H.REAL[13] * (fx.real(13, t) - np.where(t <= HIT, t, HIT + (t - HIT) * SLOW)))[:, None]; p[0] = 2 * p[1] - p[2]; p[-1] = 2 * p[-2] - p[-3]; return M, vis
    try:
        if T.n == 13: H.track = further; H.counter.cache_clear()
        if more: H.lively = lambda *a, **k: H.plus(keep[0](*a, **k), more(t))
        if blow: H.blow = lambda n, t_, M, nm: blow((t_ - HIT) * FPS)
        r = H.horse(T.n, name); T.actor(name, r[0], r[1])
    finally:
        H.lively, H.blow = keep; H.track = way
        if T.n == 13: H.counter.cache_clear()
def staggered(s, low=.60, up=.30, rise=6., keep=0.):
    """What the lance does to the horse, by film frames since the hit k: quarters sink, chest is thrown back and aside, then it catches itself. low: neck stretched out before the blow, so that the meeting of lance and shield is seen above it"""
    low = max(low, .95)                                      # any less and the lance, which now really crosses the neck, would go through the mane
    def f(k):
        c = lambda *p: spline(k, [(0, 0), *p]); lo = low * (.9 + .1 * ease((k + 9) / 5.)) * (1 - (1 - keep) * ease((k - rise * .5) / (rise * 2.2))); return dict(neck=lo - s * up * c((rise * .5, .0), (rise * 1.7, 1.), (rise * 2.8, .75), (rise * 4.5, .15), (56, 0)), nose=-.88 * lo + s * c((1.5, .06), (5, .28), (10, .22), (20, -.1), (34, .04), (56, 0)),
            pitch=-s * c((1, .02), (3, .07), (6, .11), (12, .10), (24, .02), (34, -.02), (50, 0)), dzc=-s * c((1, .02), (3, .08), (6, .125), (12, .11), (22, .04), (34, .0), (56, 0)), dzf=s * c((1.5, -.015), (5, .03), (10, .05), (20, .01), (30, -.02), (50, 0)), dx=-.07 * (1 - ease(k / 14.)) - s * c((1, .03), (3, .09), (7, .12), (16, .07), (32, 0), (56, 0)),
            dy=-.03 * (1 - ease(k / 20.)) - s * c((1.5, .01), (5, .06), (12, .09), (24, .06), (44, .01), (56, 0)), roll=-s * c((1, .015), (4, .06), (9, .07), (18, .0), (28, -.02), (50, 0)), yaw=-s * c((2, .01), (7, .05), (16, .04), (32, 0), (56, 0)), ears=-.4 * c((2, 1), (24, .8), (56, .2)), jaw=.16 * c((3, 1), (18, .6), (50, 0)), tail=.5 * c((4, 1), (20, .5), (56, 0)), tilt=-.12 * s * c((2, .3), (6, 1), (18, .2), (40, 0)))
    return f
SHARE = os.environ.get('HITS_SHARE', ROOT + '/cache/share')
def at_hit(tau, x):
    """Value of rows x at the moment of impact"""
    i = int(np.searchsorted(tau, HIT)) - 1; k = (HIT - tau[i]) / (tau[i + 1] - tau[i]); return x[i] + (x[i + 1] - x[i]) * k
def spot(a, y=0., z=0.):
    """World point on the face of rider a's shield"""
    return a.M[:, :3, 3] + mv(a.M[:, :3, :3], np.stack([arr(FACE, a.F), arr(y, a.F), arr(z, a.F)], -1))
OUT = dict(white=.0, dark=.025); HIGH = dict(white=.0, dark=.02); BASE = dict(white=dict(lean=.62, seat=.12, yaw=.26, head=.05, look=.18, pel=np.array([-.02, 0, .06])), dark=dict(lean=.66, seat=.12, yaw=.28, head=.07, look=.18, pel=np.array([-.02, 0, .08]))); SH = dict(white=dict(at=(.40, .30, .17), yaw=.30), dark=dict(at=(.38, .32, .12), yaw=.40))
class Aim(tuple):
    """(elevation, yaw, grip distance, place) at the moment of the hit, as before; .line: (elevation, yaw) of the line to the other man's shield for every row, .far: distance"""
def brace(tau, who):
    """The last strides before the blow, as body offsets that are gone at the moment of the hit: he comes up a little, breathes, then packs himself behind the lance"""
    k = lambda *p: spline(tau, [*p, (HIT - .02, 0), (HIT + 9, 0)]); w = who == 'white'
    return dict(chest_p=k((-.1, -.02), (.0, -.03), (.16, -.11 if w else -.15), (.30, -.05)), chest_y=k((-.1, -.17), (.0, -.15), (.18, -.10), (.32, -.03)), chest_r=k((-.1, .04), (.18, -.02 if w else -.06)), head_p=k((-.1, .05), (.0, .05), (.16, -.05), (.30, .0)), **{'shrug.R': k((-.1, .15), (.0, .15), (.18, .03), (.32, .12)), 'shrug.L': k((-.1, .16), (.18, .05))})
def raise_(tau, who): z = spline(tau, [(-.1, -.0), (.0, -.01), (.17, -.06), (.36, .02), (HIT, 0), (HIT + 9, 0)]); return np.array(SH[who]['at']) + np.stack([-.0 * z, 0 * z, z], -1)
def targets(T, where):
    """Both riders without the impact, and where each lance has to point: at the moment of the hit (elevation, yaw, grip distance), and on the way there (.line). A place far beside the shield (a miss) is only drawn to in the last tenth of a second"""
    q = {w: Rider(T, w) for w in ('white', 'dark')}; out = {}
    for w, a in q.items(): a.body(**merge(BASE[w], brace(a.tau, w))).shield(**{**SH[w], 'at': raise_(a.tau, w)}); a.out = OUT[w]; a.high = HIGH[w]
    for w, o in (('white', 'dark'), ('dark', 'white')):
        a = q[w]; p = at_hit(a.tau, spot(q[o], *where[w])) @ a.H; A = at_hit(a.tau, a.armpit()); d = p - A; n = np.linalg.norm(d); g = Aim((np.arcsin(d[2] / n), np.arctan2(d[1], d[0]), n - TIP, p)); late = ease((a.tau - HIT + (.10 if np.hypot(*where[w]) > .3 else .30)) / .10); e, y, g.far = toward(a, q[o], a.armpit(), where[w][0] * late, where[w][1] * late); pre = int(np.searchsorted(a.tau, HIT))
        ex = lambda x, s: np.concatenate([gauss(x[:pre], s), np.full(a.F - pre, x[pre - 1])]); g.line = ex(e, 3.), ex(y, .7); out[w] = g; print(f'  {w}: grip {n - TIP:.3f} m before the armpit, elevation {np.degrees(g[0]):.1f}, yaw {np.degrees(g[1]):.1f} degrees')
    return out
def approach(a, tg, amp=.035, start=None):
    """Direction of the lance before the hit, row by row: on the line to the other man's shield, with the pole's own swing, which dies away; after it the direction of the hit"""
    e, y = a.wobble(1.); t = a.tau; m = swing_free(tg.far, amp); w = ease((t - .10) / (HIT - .10)); post = t >= HIT; E, Y = tg.line; return np.where(post, tg[0], E + e * m * (1 - w)), np.where(post, tg[1], Y + y * m * (1 - w))
def thrown(k, s, late=0.):
    """What the blow does to a rider who stays in the saddle. k: FILM frames since the hit (the blow itself is quick, only what follows hangs in slow motion); s: strength"""
    k = np.maximum(0, k - late); c = lambda *p: s * spline(k, [(0, 0), *p])
    pel = np.stack([c((1.5, -.025), (4, -.10), (8, -.15), (14, -.16), (24, -.09), (38, -.01), (56, 0)), c((2, -.01), (7, -.05), (14, -.09), (22, -.09), (34, -.03), (46, 0)), c((2, .01), (5, .035), (9, .03), (16, -.01), (28, -.02), (40, 0))], -1)
    b = dict(pel=pel, pel_p=c((1, -.05), (2.5, -.20), (5, -.38), (9, -.46), (14, -.45), (24, -.27), (36, -.04), (44, .05), (56, 0)), chest_p=c((.9, -.34), (1.9, -.76), (2.9, -1.00), (5, -1.20), (8, -1.31), (12, -1.30), (18, -1.16), (25, -.88), (32, -.50), (40, -.10), (46, .08), (57, .0)),
             chest_y=c((.9, .26), (1.9, .52), (3.5, .66), (8, .52), (14, .28), (24, .12), (35, -.14), (46, -.04), (57, 0)), chest_r=c((1, .05), (3, .17), (8, .27), (14, .38), (20, .40), (28, .26), (37, .0), (45, -.07), (57, 0)),
             head_p=c((.9, .16), (1.9, .30), (2.9, .20), (4.5, -.22), (7, -.80), (10, -1.10), (13, -1.10), (18, -.78), (23, -.66), (29, -.52), (36, -.02), (42, .24), (49, .06), (57, 0)), head_y=c((1, -.10), (3, .0), (7, .32), (12, .28), (20, -.05), (28, -.16), (38, .1), (50, 0)), head_r=c((1.5, -.14), (4, -.05), (9, .26), (15, .36), (22, .22), (32, .02), (42, -.05), (57, 0)),
             foot=np.stack([c((2, .05), (6, .15), (14, .13), (24, .05), (36, .0), (57, 0)), 0 * k, c((2, .03), (6, .11), (14, .13), (24, .05), (36, 0), (57, 0))], -1))
    b['shrug.R'] = c((1, .06), (4, .32), (12, .36), (26, .2), (46, 0)); b['shrug.L'] = c((.9, .30), (3, .38), (10, .25), (26, .15), (46, 0))
    sh = dict(off=np.stack([c((.9, -.21), (1.9, -.27), (3.2, -.24), (6, -.12), (11, -.02), (18, .0), (30, -.04), (50, 0)), c((.9, -.03), (2, -.05), (5, .08), (10, .24), (17, .28), (28, .16), (44, .02), (57, 0)), c((.9, .02), (2, .05), (5, .02), (10, .10), (17, .16), (28, .06), (44, 0), (57, 0))], -1),
              yaw=c((.9, .20), (1.9, .50), (4, .80), (9, .70), (16, .5), (28, .32), (44, .05), (57, 0)), pitch=c((.9, -.16), (1.9, -.34), (4, -.52), (9, -.50), (16, -.55), (28, -.2), (42, .05), (57, 0)), roll=c((.9, -.10), (2, -.28), (5, -.50), (10, -.38), (18, -.42), (30, -.12), (46, 0)))
    ln = dict(r=c((.9, -.05), (1.9, -.09), (4, -.05), (9, 0), (57, 0)), e=c((.9, .02), (1.9, .08), (2.9, .20), (5, .46), (8, .80), (12, 1.08), (17, 1.16), (25, .86), (34, .55), (44, .30), (57, .2)), y=c((.9, -.01), (1.9, -.08), (3.5, -.24), (8, -.66), (13, -.88), (20, -.70), (32, -.40), (46, -.22), (57, -.2)), w=clamp(spline(k, [(0, 0), (1, .02), (2.5, .16), (5.5, .58), (10, 1), (20, 1), (32, .75), (46, .35), (57, .25)]))); return b, sh, ln
def merge(a, b):
    r = dict(a)
    for k, v in b.items(): r[k] = r.get(k, 0) + v
    return r
def struck(T, who, tg, u, k, late=0., amp=.035, start=None, free=(.20, -.62, .44)):
    """u: film frames since the hit"""
    b, sh, ln = thrown(u, k, late); b['chest_y'] = b['chest_y'] - .40 * ease((np.maximum(0, u - late) - 1.) / 9.); a = Rider(T, who); a.body(**merge(merge(BASE[who], brace(a.tau, who)), b)); a.out = OUT[who]; a.high = HIGH[who]; s = SH[who]; a.shield(at=raise_(a.tau, who), yaw=s['yaw'] + sh['yaw'], pitch=-.08 + sh['pitch'], roll=sh['roll'], off=sh['off']); a.left(pole=np.stack([-.25 + 0 * u, 1 + 0 * u, -.55 + .9 * clamp(ln['w'])], -1)); e, y = approach(a, tg, amp, start); d = aim(e + ln['e'], y + ln['y']); w_ = ease(u / 5.)[:, None]; a.pole = np.array(ELBOW) * (1 - w_) + np.stack([-.4 + 0 * u, -.95 + 0 * u, -.38 - .1 * ln['w']], -1) * w_; a.right(a.grip(d, tg[2] + ln['r'], 1., free=free, w=ln['w']), d, pole=a.pole); a.done(); a.jingle(); return a
def check(T, a, b, name):
    """Prints how near a's lance tip is to the face of b's shield around the hit"""
    M = np.linalg.inv(b.M) @ a.L @ np.array([TIP, 0, 0, 1.]); t = T.t; print(f'  tip of {a.who} in the shield of {b.who} (x = {FACE} is the face), {name}:', '  '.join(f'f{i - 1}: {M[i][0]:.3f} {M[i][1]:.3f} {M[i][2]:.3f}' for i in range(8, 13)), f'| over the neck by {-np.degrees(a.above(a.G, a.d)[:12].max()):.1f} deg', '| hand out of reach max', a.outR.max().round(4), a.outL.max().round(4))
def stay(T, a, b, where, till=(1.1, 3.2)):
    """Until the crack the point stays on the spot of b's shield that it struck; then the lance goes its own way. The hand gives a little when the shield does not"""
    k = (a.tau - HIT) * FPS / SLOW; w = np.where(k > 0, 1 - ease((k - till[0]) / (till[1] - till[0])), 0.); D = spot(b, *where) @ a.H - a.G; n = np.linalg.norm(D, axis=1); d = unit(a.d + (D / n[:, None] - a.d) * w[:, None]); G = a.G + d * (np.clip(n - TIP, -.10, .10) * w)[:, None]
    a.right(G, d, pole=a.pole); a.done(); return a
def knocked(k):
    """13, White: struck on the shield at his left shoulder. The hips are pushed back, the trunk folds back over them and twists away, the head stays, then is thrown after it; the right arm is flung out low behind him.
    Then he pulls himself up: first the pelvis with the thighs, then the trunk, last the head, which turns to look back over the right shoulder. k: film frames since the hit"""
    c = lambda *p: spline(k, [(0, 0), *p])
    b = dict(pel=np.stack([c((1.5, -.02), (5, -.10), (10, -.17), (16, -.17), (23, -.09), (31, .02), (40, .03), (57, .01)), c((3, -.03), (9, -.08), (16, -.09), (26, -.04), (38, .0), (57, 0)), c((2, .01), (5, .03), (10, .015), (17, -.03), (26, -.04), (33, .02), (42, -.02), (57, -.03))], -1),
        pel_p=c((2, -.14), (5, -.42), (9, -.60), (15, -.58), (22, -.28), (29, .05), (38, .12), (57, .02)), chest_p=c((1, -.12), (2.5, -.62), (4.5, -1.22), (8, -1.58), (13, -1.62), (18, -1.42), (24, -.92), (30, -.36), (36, -.12), (44, -.24), (57, -.30)),
        chest_y=c((1, .10), (3, .34), (7, .52), (12, .42), (18, .12), (25, -.16), (33, -.58), (41, -1.05), (49, -1.32), (57, -1.26)), chest_r=c((3, .10), (8, .24), (14, .30), (22, .22), (31, .04), (42, -.05), (57, -.02)),
        head_p=c((1.5, .12), (3, .22), (5, .08), (8, -.50), (12, -1.00), (16, -.98), (21, -.58), (27, -.08), (33, .14), (41, .05), (57, .04)), head_y=c((3, -.04), (8, .24), (14, .22), (21, .0), (27, -.36), (33, -1.05), (39, -1.85), (45, -2.36), (51, -2.52), (57, -2.44)), head_r=c((2, -.10), (8, .20), (15, .26), (24, .04), (35, -.10), (48, -.04), (57, -.03)),
        foot=np.stack([c((2, .04), (6, .13), (14, .12), (23, .04), (31, -.03), (44, .02), (57, .02)), 0 * k, c((2, .02), (6, .09), (14, .10), (23, .03), (32, 0), (57, 0))], -1), **{'shrug.R': c((3, .16), (8, .30), (16, .26), (28, .10), (45, .06), (57, .04)), 'shrug.L': c((1, .28), (3, .36), (10, .22), (24, .10), (45, .0), (57, 0))})
    sh = dict(off=np.stack([c((1, -.07), (2.5, -.16), (5, -.20), (11, -.17), (20, -.12), (31, -.05), (57, -.08)), c((2, .0), (6, .05), (12, .08), (20, .07), (32, .05), (57, .08)), c((1.5, .01), (4, -.06), (9, -.24), (15, -.31), (23, -.25), (32, -.14), (45, -.17), (57, -.18))], -1),
        yaw=c((1, .10), (3, .34), (7, .60), (14, .58), (24, .42), (38, .50), (57, .52)), pitch=c((1, -.06), (4, -.20), (9, -.22), (16, -.18), (26, -.02), (40, .02), (57, 0)), roll=c((2, -.08), (6, -.18), (14, -.12), (28, -.05), (57, -.05)))
    arm = dict(at=np.stack([spline(k, [(0, .12), (6, .08), (10, -.20), (14, -.42), (19, -.50), (25, -.42), (32, -.28), (40, -.22), (48, -.26), (57, -.24)]), spline(k, [(0, -.42), (6, -.56), (10, -.70), (15, -.72), (22, -.70), (32, -.62), (42, -.60), (57, -.60)]), spline(k, [(0, .44), (6, .46), (10, .42), (15, .28), (21, .20), (28, .12), (36, .08), (46, .14), (57, .11)])], -1), w=clamp(spline(k, [(0, 0), (2, .0), (5, .30), (9, .86), (12, 1), (57, 1)])),
        r=c((1, -.05), (2.5, -.10), (5, -.10), (57, 0)), e=[(1.5, .04), (4, .06), (7, .08), (11, .04), (16, .16), (22, .22), (30, .14), (38, .02), (46, .10), (57, .05)], y=[(1.5, -.02), (4, -.16), (7, -.80), (11, -1.75), (16, -2.55), (22, -2.80), (30, -2.70), (38, -2.62), (46, -2.72), (57, -2.68)])
    return b, sh, arm
def rock(k):
    """13, Dark: the same blow moves him a hand's breadth. He takes it with shoulder and shield, sits down on it, and turns his visor after White while he passes"""
    c = lambda *p: spline(k, [(0, 0), *p])
    b = dict(pel=np.stack([c((3, -.02), (7, -.05), (14, -.035), (26, .0), (57, 0)), c((4, -.01), (9, -.03), (20, -.01), (57, 0)), c((4, .01), (12, -.02), (24, -.04), (57, -.05))], -1), pel_p=c((3, -.08), (8, -.15), (17, -.06), (28, -.02), (57, -.02)), chest_p=c((1, -.06), (3, -.27), (6, -.43), (10, -.42), (16, -.30), (24, -.24), (36, -.30), (46, -.24), (57, -.28)),
        chest_y=c((1, .08), (3, .30), (7, .42), (13, .22), (22, .05), (30, .10), (40, .02), (57, -.12)), chest_r=c((3, .05), (8, .10), (16, .03), (30, -.03), (57, 0)), head_p=c((1.5, .09), (4, .02), (7, -.12), (12, -.06), (20, .05), (32, .06), (57, .02)), head_y=c((3, -.05), (8, .02), (14, .30), (20, .80), (26, 1.22), (33, 1.34), (40, 1.05), (48, .40), (57, .02)), head_r=c((3, -.05), (8, .05), (20, -.04), (40, 0), (57, 0)),
        foot=np.stack([c((3, .03), (8, .05), (18, .01), (57, 0)), 0 * k, c((3, .01), (8, .03), (18, 0), (57, 0))], -1), **{'shrug.L': c((1, .24), (3, .32), (10, .16), (24, .06), (57, .02)), 'shrug.R': c((3, .10), (9, .10), (24, .02), (57, 0))})
    sh = dict(off=np.stack([c((1, -.05), (3, -.13), (7, -.13), (14, -.07), (26, -.03), (57, -.04)), c((3, .01), (8, .03), (20, .02), (57, .02)), c((1.5, -.05), (4, -.17), (8, -.27), (16, -.26), (28, -.22), (57, -.18))], -1), yaw=c((1, .10), (3, .32), (7, .48), (13, .38), (26, .18), (57, .12)), pitch=c((1, -.05), (4, -.12), (9, -.08), (18, .0), (57, .02)), roll=c((3, -.12), (8, -.20), (16, -.14), (28, -.04), (57, 0)))
    arm = dict(at=np.stack([0 * k + .24, 0 * k - .40, 0 * k + .22], -1), w=clamp(spline(k, [(0, 0), (5, 0), (12, .35), (22, .9), (28, 1), (57, 1)])), r=c((1, -.04), (3, -.07), (8, -.03), (57, 0)), e=[(2, .05), (6, .16), (12, .28), (22, .34), (34, .26), (57, .30)], y=[(3, -.04), (8, -.18), (16, -.42), (28, -.62), (57, -.64)])
    return b, sh, arm
def hit13(T, who, tg, k, act):
    """A rider of shot 13: the approach as before, then the blow as acted in act(k)"""
    b, sh, arm = act(k); a = Rider(T, who); a.body(**merge(merge(BASE[who], brace(a.tau, who)), b)); a.out = OUT[who]; a.high = HIGH[who]; s = SH[who]; w = arm['w']; a.shield(at=raise_(a.tau, who), yaw=s['yaw'] + sh['yaw'], pitch=-.08 + sh['pitch'], roll=sh['roll'], off=sh['off']); a.left(pole=np.stack([-.25 + 0 * k, 1 + 0 * k, -.55 + 0 * k], -1))
    e, y = approach(a, tg, .035); c = lambda p: spline(k, [(0, 0), *p]); d = aim(e + c(arm['e']), y + c(arm['y'])); G = a.grip(d, tg[2] + arm['r'], 1.); H = a.p.P['pelvis'] @ a.H + mv(rot('z', .35 * a.cy), arm['at'] * a.big); G = G + (H - G) * w[:, None]
    q = ease(k / 9.)[:, None]; a.pole = np.array(ELBOW) * (1 - q) + np.array([-.55, -.60, -.62]) * q; a.right(G, d, pole=a.pole); a.done(); a.jingle(); return a
def s13(T):
    k = np.maximum(0, (T.t - HIT) * FPS); whole = T.t < HIT; where = dict(white=(.0, .20), dark=(.0, -.05)); horse_again(T, 'whiteHorse', None, staggered(.9, .35, rise=12., keep=.45)); horse_again(T, 'darkHorse', None, staggered(.45, .20, rise=12., keep=.4)); tg = targets(T, where)
    w = hit13(T, 'white', tg['white'], k, knocked); d = hit13(T, 'dark', tg['dark'], k, rock); till = (2.5, 6.)
    stay(T, w, d, where['white'], till); stay(T, d, w, where['dark'], till); lances(T, w, whole, ~whole); lances(T, d, whole, ~whole); check(T, w, d, '13'); check(T, d, w, '13')
    print('  hand out of reach', w.outR.max().round(3), w.outL.max().round(3), d.outR.max().round(3), d.outL.max().round(3), 'wrist bend, twist', [np.degrees(np.abs(bend_twist(a.p, s_)).max(1)).round().tolist() for a in (w, d) for s_ in ('.R', '.L')])
    for a, q in ((w, 'white'), (d, 'dark')): p = tg[q][3] @ a.H.T; T.event(HIT, 'hit', p, 1., actor=q, dir=[round(float(x), 3) for x in a.d[11] @ a.H.T]); T.event(HIT, 'splinter', p, 1., actor=q, dir=[round(float(x), 3) for x in a.d[11] @ a.H.T]); T.event(HIT + .02 / SLOW, 'armour', a.p.P['chest'][13], 1.3, actor=q)
    T.event(HIT + .9, 'armour', w.p.P['chest'][33], .5, actor='white'); T.event(HIT + .16, 'breath', w.p.P['head'][15], 1., actor='white', out=True); T.event(HIT + 1.45, 'armour', w.p.P['chest'][46], .6, actor='white')
def first_matrix(ms): return next(m for m in ms if m is not None)
def nice(m): return m / np.linalg.norm(m[:3, :3], axis=0).tolist()[0] if 0 else mat4(m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0), m[:3, 3])
def rotvec(R): a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)); v = V(R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]); n = np.linalg.norm(v); return v / n * a if n > 1e-9 else V(0, 0, 0)
SHOTS = {9: s9, 10: s10, 11: s11, 12: s12, 13: s13, 20: s20, 21: s21, 22: s22}
