"""Both horses in every shot (owner: gait). horse(n, name) -> (Pose, visible, events). Riders sit on what this returns, so the names and results of these functions stay.
Gallop from Muybridge's photographs (gait_a), engine and other gaits in horse_ride, rearing in shot 9 from gait_rear. A hoof that carries weight never moves."""
from common import *
from skel import *
import sys, os, functools; sys.path.insert(0, ROOT + '/src/anim')
import gait_a, horse_ride as hr, horse_motion_act as HA
from horse_ride import Path, plan, ride, WALK, Stand, Gallop, trot
from gait_a import SCALE
def saddle(p):
    """(F,4,4): where the rider's pelvis joint belongs, X forward, Z up along the horse's back. p: the horse's Pose"""
    sk = p.sk; k = (sk.rest['spine.004'] + sk.rest['spine.005']) / 2; R = slerp(p.R['spine.004'], p.R['spine.005'], np.full(p.F, .5)); at = p.P['spine.004'] + (p.R['spine.004'] @ (np.array([.02, 0, 1.78 * sk.rest['spine.004'][2] / 1.541]) - sk.rest['spine.004'])); return mat4(R, at)
def stirrup(p, side):
    """Where the ball of the rider's foot rests (F,3). side '.L' or '.R'"""
    S = saddle(p); g = 1 if side == '.L' else -1; x, y, z = (.36, .46, -.88) if p.sk.name == 'whiteHorse' else (.38, .53, -.92); return (S @ np.array([x, g * y, z, 1]))[:, :3]          # a knight's long leg, outside blanket and flap

FIRST = {10: {'whiteHorse': 0., 'darkHorse': .87}, 20: {'whiteHorse': .55, 'darkHorse': .5}, 14: {'whiteHorse': .2, 'darkHorse': .65}}      # stride counter at the first frame of the first shot of a charge; the later shots go on counting
CHAIN = {11: 10, 12: 11, 13: 12, 21: 20, 22: 21, 23: 22, 24: 23}
REAL = {13: 8.5, 23: 8.6}                                                                  # slow motion: how fast the horses really go
G = {'whiteHorse': Gallop('whiteHorse'), 'darkHorse': Gallop('darkHorse')}; TROT = {'whiteHorse': trot('.R'), 'darkHorse': trot('.L')}
heavy = lambda name: 1.25 if name == 'darkHorse' else 1.
try: from ground import height as _h; _h(0., 0.)
except Exception: _h = lambda x, y: np.zeros(np.broadcast(x, y).shape)
gz = lambda q: _h(q[..., 0], q[..., 1])
BACK = {13: .12, 23: .16}                                                                 # hits: both horses this much further back than staged, so that the men have room for a bent arm behind the lance
def track(n, name):
    """The horse's way in the approved staging, the rows before and after the shot straightened, and its visibility"""
    import first
    M, vis = first.fill(staged(n, name))
    if M is None: return None, None
    M = first.nice(M); p = M[:, :3, 3]; p -= M[:, :3, 0] * BACK.get(n, 0.)
    if n in (23, 24): from anim import pace; p += M[:, :3, 0] * pace.extra(n, times(n))[:, None]          # the slow motion runs up to normal speed before the cut
    p[0] = 2 * p[1] - p[2]; p[-1] = 2 * p[-2] - p[-3]; return M, vis
def speed(M): return np.linalg.norm(np.diff(M[:, :3, 3], axis=0), axis=1) * FPS          # between the rows
@functools.lru_cache(None)
def counter(n, name):
    """Strides counted at every row of a galloping shot; goes on from the shot before"""
    M, _ = track(n, name); v = speed(M); s = G[name].stride(np.full(len(v), REAL[n]) if n in REAL else v); c = np.concatenate([[0], np.cumsum(v / s / FPS)]); return c - c[1] + (counter(CHAIN[n], name)[-1] if n in CHAIN else FIRST[n][name])
def beyond(t, M, phase, weights, more):
    """Fine time axis reaching `more` seconds beyond the shot on both sides, with everything carried on"""
    q = np.arange(t[0] - more, t[-1] + more, 1 / 240); r0, r1 = (phase[1] - phase[0]) * FPS, (phase[-1] - phase[-2]) * FPS; ph = np.interp(q, t, phase) + np.minimum(q - t[0], 0) * r0 + np.maximum(q - t[-1], 0) * r1; return q, ph, [np.interp(q, t, np.broadcast_to(w, t.shape)) for w in weights]
def blow(n, t, M, name):
    """What the lance does to the horse: it is thrown back on its haunches, head up, and catches itself. In the horse's own time, so slow motion slows it"""
    v = speed(M); v = np.append(v, v[-1]); i = int(np.argmax(v < .75 * v[0])) if (v < .75 * v[0]).any() else len(v); tau = np.cumsum(np.where(np.arange(len(v)) >= i, v / REAL[n], 0)) / FPS; a = {13: {'whiteHorse': 1.6, 'darkHorse': 1.25}, 23: {'whiteHorse': 1.9, 'darkHorse': .6}}[n][name]
    f = lambda up, away, late=0.: a * (1 - np.exp(-(np.maximum(0, tau - late) / up) ** 2)) * np.exp(-np.maximum(0, tau - late) / away); side = -1.
    return dict(pitch=-.10 * f(.05, .22), dzc=-.07 * f(.06, .25), dzf=.035 * f(.07, .2), neck=-.34 * f(.06, .20) + .16 * f(.10, .3, .16), nose=.30 * f(.05, .16) - .12 * f(.1, .25, .12), roll=.055 * side * f(.05, .25), dy=.05 * side * f(.08, .5), yaw=.03 * side * f(.08, .3), ears=-.35 * f(.03, .5), jaw=.16 * f(.04, .3), tail=.5 * f(.08, .4), tilt=.10 * side * f(.05, .25))
def alive(n, t, name, tired=0., calm=1.):
    """A standing horse: breath, slow weight shifts, ears, tail"""
    T = t + shot(n)['start'] / FPS; o = 11 if name == 'darkHorse' else 0; N = lambda s, f: noise(T, 31 * s + o, f); b = np.sin(2 * np.pi * T * (.28 + .75 * tired) + o); fl = lambda s, f: np.maximum(0, noise(T, 77 + s + o, f) - .55) * 2.2
    return dict(dz=.004 * b * (1 + 1.6 * tired), dzf=.004 * b * (1 + 2 * tired), dy=.018 * N(1, .16) * calm, dx=.012 * N(2, .2) * calm, roll=.012 * N(3, .16) * calm, neck=.05 * N(4, .22) * calm + .012 * b * (1 + tired), nose=.05 * N(5, .3) * calm, look=.10 * N(6, .2) * calm, tilt=.03 * N(7, .3), jaw=.02 + .03 * np.maximum(0, N(8, .8)), **{'ear.L': -.7 * fl(1, .55) + .12 * N(9, .4), 'ear.R': -.7 * fl(2, .5) + .12 * N(10, .4)}, swish=.22 * N(11, .55), swish3=.12 * N(12, .9), swish4=.16 * N(13, .9), ears=-.12 * tired)
def plus(*ds):
    r = {}
    for d in ds:
        for k, v in d.items(): r[k] = r.get(k, 0) + v
    return r
def pulse(t, a, b, c):
    """0 up to a, 1 at b, 0 from c on"""
    return ease((t - a) / (b - a)) * (1 - ease((t - b) / (c - b)))
def stand_steps(sk, path, at): return {k: [(-99., 999., path.spot(np.array(at), sk, k, Stand.reach[k], Stand.wide[k[0]], gz))] for k in hr.KEYS}
def halt(sk, name, path, steps, tc, tail):
    """Ends the walk: no step begins after tc that the last picture does not need; then the feet close up one after the other. tail: seconds a last step takes"""
    end = stand_steps(sk, path, path.t[-1]); n = 0
    for k in sorted(hr.KEYS, key=lambda k: max(s[0] for s in steps[k] if s[0] < tc)):
        L = [s for s in steps[k] if s[0] < tc]; e = end[k][0][2]; a, b, q = L[-1][:3]; R = Stand.reach[k] * SCALE[sk.name][0]; f = rot('z', path.y[-1])[:, 0]; ahead = lambda q, T: float((q - path.at(T)) @ f) - R
        for _ in range(4):
            if np.linalg.norm(q - e) <= .09: break
            late = [T for T in np.arange(a + .2, tc + .3, .02) if ahead(q, T) < -.62]; lo = max(a + .20, min(b, late[0] if late else 99., tc - .10 + .13 * n)); td = lo + tail; r = float((e - path.at(td)) @ f) - R; L[-1] = (a, lo, q)
            q = e.copy() if r < .6 else e - f * (r - .45); q[2] = gz(q); a, b = td, 99.; L.append((a, b, q))
        L[-1] = (a, 999., q); steps[k] = L; n += 1
    return steps
def events(n, name, t, info, strength, extra=()):
    out = []
    for k, q in info.items():
        for td, sp in q['strikes']:
            if t[1] - .5 / FPS <= td < t[-1] - .5 / FPS: out.append(dict(t=round(float(td), 4), kind='hoof', pos=[round(float(x), 3) for x in sp], strength=round(float(np.interp(td, t, np.broadcast_to(strength, t.shape))) * q.get('load', 1.) * (1 + .08 * np.sin(7.3 * td + 2.1 * len(out))), 3), actor=name, leg=('r_hoof' if k[0] == 'H' else 'f_hoof') + k[1:]))
    return out + [dict(t=a, kind=b, pos=[round(float(x), 3) for x in c], strength=d, actor=name) for a, b, c, d in extra]
def on_phase(steps, q, ph): f = lambda a: float(np.interp(a, q, ph)); return {k: [(f(a), f(b), *r) for a, b, *r in L] for k, L in steps.items()}
def lively(t, phase, name, a=1.): o = 5 if name == 'darkHorse' else 0; N = lambda s, f: noise(phase, 100 + s + o, f); return dict(dz=.007 * a * N(1, .5), roll=.012 * a * N(2, .5), neck=.035 * a * N(3, .5), nose=.04 * a * N(4, .6), look=.05 * a * N(5, .3), pitch=.012 * a * N(6, .5), **{'ear.L': .15 * N(7, 1.), 'ear.R': .15 * N(8, 1.)})
DROP = {(11, 'whiteHorse'): (1.10, .6), (11, 'darkHorse'): (1.10, .6), (20, 'darkHorse'): (.63, 1.2), (20, 'whiteHorse'): (1.1, .5)}
def drop(t, at, a):
    """The falling lance pulls rider and forehand down for a moment; the horse throws up its head"""
    b, c = pulse(t, at - .06, at + .07, at + .34), pulse(t, at + .02, at + .20, at + .55); return dict(dzf=-.035 * a * b, neck=.05 * a * b - .13 * a * c, nose=-.04 * a * b + .12 * a * c, ears=-.4 * a * c, jaw=.08 * a * c, roll=-.02 * a * b)
def charge(n, name, t, M):
    sk = ACTORS[name]; ph = counter(n, name); q, pq, w = beyond(t, M, ph, [1.], 4.5 if n in REAL else 1.6); path = Path(t, M); st = plan(sk, path, q, pq, [(G[name], 1.)], gz); x = lively(t, ph, name); x = plus(x, blow(n, t, M, name)) if n in REAL else x; x = plus(x, drop(t, *DROP[n, name])) if (n, name) in DROP else x; strikes = {k: list(L) for k, L in st.items()}
    p, info = ride(sk, ph, M, ph, on_phase(st, q, pq), [(G[name], 1.)], gz, x, nominal=9.)
    lead = {k[1] + gait_a.mirror(k, G[name].G.lead): v for k, v in dict(TH=.85, LH=1.02, TF=1.14, LF=.96).items()}                 # how hard each leg lands in the gallop
    for k in info: info[k]['strikes'] = [(s[0], s[2]) for s in strikes[k]]; info[k]['load'] = lead[k]
    return p, info, heavy(name)
def slowing(n, name, t, M):
    """14: gallop falls into a trot"""
    sk = ACTORS[name]; v = speed(M); v = np.append(v, v[-1]); w = ease((t - (.30 if name == 'whiteHorse' else .45)) / .75); s = 1 / ((1 - w) / G[name].stride(v) + w / TROT[name].stride(v)); c = np.cumsum(v / s) / FPS; ph = c - c[1] + FIRST[n][name]; ga = [(G[name], 1 - w), (TROT[name], w)]
    q, pq, W = beyond(t, M, ph, [1 - w, w], 1.8); st = plan(sk, Path(t, M), q, pq, [(G[name], W[0]), (TROT[name], W[1])], gz); b = pulse(t, .15, .7, 1.6); p, info = ride(sk, t, M, ph, st, ga, gz, plus(lively(t, ph, name), HA.reined(t, ph, name)), nominal=9.); return p, info, heavy(name) * (1 - .45 * w)
def walking(n, name, t, M):
    if n == 16: M = M.copy(); e = M[-1, :3, 3]; M[:, :3, 3] = e + (M[:, :3, 3] - e) * .80                      # an easy walk: starts a little nearer than staged
    sk = ACTORS[name]; v = speed(M); v = np.append(v, v[-1]); ph = np.cumsum(v / WALK.stride(v)) / FPS / (1.1 if n == 16 else 1.) + .15; q, pq, W = beyond(t, M, ph, [1.], 2.2); st = plan(sk, Path(t, M), q, pq, [(WALK, 1.)], gz); p, info = ride(sk, t, M, ph, st, [(WALK, 1.)], gz, plus(lively(t, ph, name, .7), HA.w16(t, ph) if n == 16 else {}), nominal=9.); return p, info, .4 * heavy(name)
def stopping(n, name, t, M):
    """6: walk, halt. 26: gallop, hard on the haunches, two short trot steps, halt"""
    sk = ACTORS[name]; v = np.append(speed(M), 0); hard = n == 26; tc = float(t[int(np.argmax(v < .45))]); path = Path(t, M); path.b = path.b * 0
    brake = ease((t - (tc - 1.5)) / .65) * (1 - ease((t - (tc - .12)) / .65)) if hard else pulse(t, tc - .5, tc, tc + .5)
    if hard: w1 = ease((t - (tc - .95)) / .5); w2 = ease((t - (tc - .30)) / .55); s = 1 / ((1 - w1) / G[name].stride(v) + w1 / TROT[name].stride(np.maximum(v, 2.))); ga = [(G[name], (1 - w1) * (1 - w2)), (TROT[name], w1 * (1 - w2)), (Stand(-.05), w2)]
    else: w2 = ease((t - (tc - .35)) / .7); s = WALK.stride(v); ga = [(WALK, 1 - w2), (Stand(), w2)]
    ph = np.cumsum(v / s) / FPS + (.1 if hard else .55); q, pq, W = beyond(t, M, ph, [w for _, w in ga], 1.8); st = plan(sk, path, q, pq + 1e-6 * np.arange(len(q)), [(ga[0][0], 1.)] if not hard else [(ga[0][0], W[0] + 1e-6), (ga[1][0], W[1] + W[2] + 1e-6)], gz, {'H': .34 * np.interp(q, t, brake), 'F': .10 * np.interp(q, t, brake)}); st = halt(sk, name, path, st, tc, .26 if hard else .36)
    rock = np.where(t > tc, np.exp(-(t - tc) / .35) * np.sin((t - tc) * 2 * np.pi * 1.5), 0); a = ease((t - tc) / .5)
    x = dict(pitch=-.15 * brake, dzc=-.22 * brake, dzf=.02 * brake, neck=-.24 * brake + .10 * rock, nose=.30 * brake, dx=.05 * rock, dz=-.02 * rock, jaw=.12 * brake, ears=-.3 * brake) if hard else dict(pitch=-.025 * brake, dzc=-.02 * brake, neck=-.10 * brake + .05 * rock, nose=.16 * brake, dx=.03 * rock, dz=-.008 * rock)
    if hard: j = pulse(t, tc + .15, tc + .45, tc + 1.1); x = plus(x, dict(roll=.035 * j, dy=.05 * j, look=-.12 * j, neck=-.12 * j, ears=-.3 * j))                       # the big man leaves the saddle
    if n == 6:                                                                               # the stop goes through the whole horse; then one step back
        x = HA.w6(t, tc); f = rot('z', path.y[-1])[:, 0]
        for k, lo, td, back in (('F.R', .10, .34, .20), ('H.L', .16, .42, .17), ('F.L', .40, .62, .13)): u, _, q = st[k][-1][:3]; lo = max(tc + lo, u + .10); q2 = q - f * back; q2[2] = gz(q2); st[k] = st[k][:-1] + [(u, lo, q, .10), (max(tc + td, lo + .20), 999., q2)]
    p, info = ride(sk, t, M, ph, st, ga, gz, plus(x, {k: v_ * a for k, v_ in alive(n, t, name, .8 if hard else .1).items()}, lively(t, ph, name, 1.) if hard else {}), nominal=.35 if not hard else .28); return p, info, np.where(t < tc, (1.2 if hard else .4) * heavy(name), .3)
def standing(n, name, t, M):
    sk = ACTORS[name]; path = Path(t, M); st = stand_steps(sk, path, t[1]); tired = .9 if n in (17, 18, 19) else .5 if n in (27, 29, 30) else .15 if name == 'darkHorse' else 0.; x = alive(n, t, name, tired); ev = []; ga = [(Stand(-.04 if name == 'darkHorse' else .02), 1.)]; f = path.at(t[1]) - path.at(t[1]); d = M[1, :3, 0]; l = M[1, :3, 1]; head = path.at(t[1]) + d * 1.6 + [0, 0, 2.0]
    def again(k, lo, td, move=(0, 0), lift=None): a, b, s = st[k][-1][:3]; s2 = s + d * move[0] + l * move[1]; s2 = np.append(s2[:2], gz(s2)); st[k] = st[k][:-1] + [(a, lo, s) + ((lift,) if lift else ()), (td, 999., s2)]
    if (n, name) in HA.ACT:                                                                  # the quiet shots: horse_motion_act
        x, more, said = HA.act(n, name, t); ev = [(a, b, head, c) for a, b, c in said if b != 'step']
        for k, lo, td, move, high in more: again(k, lo, td, move, high)
    p, info = ride(sk, t, M, np.zeros(len(t)), st, ga, gz, x, nominal=.4); return p, info, .3 * heavy(name), ev
def horse(n, name):
    sk = ACTORS[name]; M, vis = track(n, name); t = times(n)
    if M is None: return None
    if n == 9:
        try: import gait_rear; r = gait_rear.shot9(name); horse.info = None; return r
        except Exception as e: print('WARNING horse_motion: shot 9 without rearing:', e)
    v = speed(M); ev = []
    if n in CHAIN or n in (10, 20): r = charge(n, name, t, M)
    elif n == 14: r = slowing(n, name, t, M)
    elif v.max() < .05: r = standing(n, name, t, M)
    elif v[-3] < .3: r = stopping(n, name, t, M)
    elif v.max() < 4: r = walking(n, name, t, M)
    else: FIRST.setdefault(n, {name: 0.}); FIRST[n].setdefault(name, 0.); r = charge(n, name, t, M)
    horse.info = r[1]; return r[0], vis, events(n, name, t, r[1], r[2], r[3] if len(r) > 3 else ())
