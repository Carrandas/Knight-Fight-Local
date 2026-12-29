"""Shot 9: both horses gather themselves, sit on their hocks, rise, strike with the forelegs, come down reaching and dig into the first bounds, growing into the gallop of shot 10.
  shot9('whiteHorse') -> (Pose, visible, events)      made with the trunk, leg and footfall tools of gait_b"""
import gait_b as g
from common import *
from skel import *
D = np.radians
try: from ground import height as _h; _h(0., 0.)
except Exception: _h = g.FLAT
PHASE_END = {'whiteHorse': 0., 'darkHorse': .9}                                # phase of the gallop at the first frame of shot 10; the last row of shot 9 is that same moment
LAND = {'whiteHorse': .84, 'darkHorse': .90}                                   # when the first foreleg comes down
def way(t, name):
    """How far the galloping body is (m from where the horse stood), and its speed, from the first landing on: the push grows into 8.4 m/s"""
    t0 = LAND[name]; v0, v1, k = (4.3, 8.4, .40) if name == 'whiteHorse' else (4.0, 8.0, .46); s = np.maximum(0, t - t0); x = 1.02 + v0 * (t - t0) + (v1 - v0) * (s - k * (1 - np.exp(-s / k))); return x, v0 + (v1 - v0) * (1 - np.exp(-s / k))
def rear_trunk(sk, t, name):
    """Hips over planted hind hooves. Angles nose up, degrees"""
    w = g.heavy(sk); q = LAND[name] - .84; T = lambda *p: [(a + (q if a > .45 else q * .6 if a > .2 else 0), *b) if 0 else (a + (q if a > .45 else q * .6 if a > .2 else 0), b[0]) for a, *b in p]; z0 = g.scale(sk)[2]; big = .88 if w else 1.
    up = spline(t, T((-.40, 5), (-.12, 9), (0, 17), (.12, 30), (.26, 43), (.38, 47.5), (.47, 46.5), (.58, 38), (.70, 23), (.84, 6), (1.1, 2))) * big
    hz = spline(t, T((-.40, 1.46), (-.12, 1.38), (.0, 1.335), (.10, 1.35), (.26, 1.44), (.38, 1.50), (.47, 1.50), (.58, 1.45), (.70, 1.44), (.84, 1.475), (1.1, 1.5))) * z0
    hx = spline(t, T((-.40, -.74), (-.12, -.80), (.0, -.85), (.10, -.86), (.26, -.82), (.38, -.76), (.47, -.68), (.58, -.48), (.70, -.17), (.84, .32), (1.1, 1.4)))
    B = spline(t, T((-.40, 8), (0, 15), (.2, 9), (.38, 2), (.50, 3), (.62, 0), (.78, -9), (1.1, -6)))                      # croup tucked, then the loins stretch and push
    ro = D(2.2) * np.sin(2 * np.pi * (t * 1.1 + (.1 if w else 0))) * ease((t + .1) / .3); ya = D(3.) * np.sin(2 * np.pi * (t * .8 + .15)) * ease((t + .1) / .3) * (-1 if w else 1); p = Pose(sk, len(t)); W = {}
    for b, k in {'spine.001': 1, 'spine.002': .72, 'spine.003': .42, 'spine.004': .15, 'spine.005': 0, 'spine.006': -.25}.items(): W[b] = rot('z', ya * (1 - .5 * k)) @ Ry_(-D(up + B * k)) @ rot('x', ro * (1 - .8 * k)); pa = sk.parent[b]; p.L[b] = W[b] if pa is None else g.T_(W[pa]) @ W[b]
    hip = (sk.rest['thigh.L'] + sk.rest['thigh.R']) / 2 - sk.rest['spine.001']; p.at = np.stack([hx, 0 * t, hz], -1) - g.mul(W['spine.001'], hip)
    late = lambda y, d: np.interp(t - d, t, y)
    n1 = spline(t, T((-.4, -4), (-.05, -9), (.12, -13), (.28, 2), (.42, 13), (.56, 17), (.72, 20), (.90, 17), (1.1, 12))); n2 = late(n1, .035); h = spline(t, T((-.4, 20), (-.02, 27), (.14, 22), (.30, 4), (.44, 0), (.58, 9), (.74, -3), (.92, 2), (1.1, 8)))        # neck up and back, then forward over the feet; the nose goes up in the whinny
    p.L['neck.001'] = Ry_(D(n1 * .62)) @ rot('z', -ya * .7); p.L['neck.002'] = Ry_(D(n1 * .42)) @ rot('z', -ya * .5); p.L['neck.003'] = Ry_(D(n2 * .34)); p.L['neck.004'] = Ry_(D(n2 * .26 + 3)); p.L['head'] = Ry_(D(late(h, .02))) @ rot('x', ro * -.6) @ rot('z', D(4) * np.sin(2 * np.pi * (t * 1.9 + .2)))
    p.L['jaw'] = Ry_(D(spline(t, T((-.4, 1), (0, 2), (.12, 13), (.34, 15), (.5, 9), (.7, 3), (1.1, 2)))))
    for s in ('.L', '.R'): p.L['ear' + s + '.001'] = Ry_(-D(spline(t, T((-.4, 5), (.1, 34), (.6, 36), (1.1, 28)))))
    tl = spline(t, T((-.4, 6), (0, -6), (.25, 14), (.45, 30), (.7, 36), (.95, 26), (1.1, 24))); si = D(16) * np.sin(2 * np.pi * (t * 1.25))
    for i, k in enumerate((.9, .1, -.25, -.3, -.2)): p.L[f'tail.00{i + 1}'] = Ry_(D(late(tl, .05 * i) * k)) @ rot('z', np.interp(t - .06 * i, t, si) * .5)
    return p.fk()
Ry_ = lambda a: rot('y', a)
def fore_free(sk, name, near):
    """Forelegs in the air, angles in the frame of the chest: folded under it, then each strikes out once, then they reach for the ground. near: the leg that strikes first and lands last"""
    q = LAND[name] - .84; k = 1.06 if g.heavy(sk) else 1.
    if near: r = [(-.40, 4, -6, 0, 0, 0, -4), (-.10, 2, -12, 14, 10, 6, -6), (.03, -8, -46, 38, 40, 16, -8), (.15, -20, -74, 34, 48, 22, -10), (.27, -30, -86, -8, 34, 14, -12), (.37, -33, -78, -36, 10, 5, -13), (.48, -26, -72, 10, 36, 16, -10), (.60, -22, -70, 14, 34, 14, -9), (.73, -26, -70, -26, 16, 6, -12)]
    else: r = [(-.40, 6, -4, 0, 0, 0, -3), (-.02, 6, -12, 10, 8, 6, -4), (.10, -4, -48, 46, 44, 18, -7), (.22, -16, -72, 40, 50, 22, -9), (.34, -20, -76, 24, 44, 18, -10), (.45, -29, -86, -16, 28, 12, -12), (.54, -31, -76, -34, 10, 5, -13), (.64, -25, -66, -16, 20, 8, -11), (.75, -22, -54, -36, 8, 2, -13)]
    r = np.array(r, float); t = r[:, 0] + np.where(r[:, 0] > .45, q, np.where(r[:, 0] > .2, q * .6, 0)); A = np.zeros((len(r), 7)); A[:, :3] = D(r[:, 1:4]); A[:, 1] *= k; A[:, 4:6] = D(r[:, 4:6]); A[:, 6] = D(r[:, 6]); A[:, 3] = D(-3. if near else 3.) * (-1 if name == 'darkHorse' else 1); return t, A
def shot9(name, end=None):
    sk = ACTORS[name]; w = g.heavy(sk); t = times(9); tt, ix = g.fine(t); lead = '.L' if w else '.R'; tr = '.R' if w else '.L'; x, v = way(tt, name); t0 = LAND[name]; end = PHASE_END[name] if end is None else end
    M = [m for m in staged(9, name) if m is not None]; W = np.eye(4); W[:3, :3] = M[0][:3, :3] / np.linalg.norm(M[0][:3, :3], axis=0); W[:3, 3] = M[0][:3, 3]; gz = lambda a, b: _h(W[0, 0] * a + W[0, 1] * b + W[0, 3], W[1, 0] * a + W[1, 1] * b + W[1, 3])                                          # the mud under the hooves
    on = g.style(sk, 6.)['on']; T1 = t[-1]; n = (end - on[2]) % 1 + 1; rate = n / (T1 - t0); pp = on[2] + (tt - t0) * rate                                                              # one to two strides from the first landing to the cut
    amp = 1 + .35 * np.exp(-np.maximum(0, tt - t0) / .45); R = rear_trunk(sk, tt, name); G = g.trunk(sk, pp, np.clip(v, 5.5, 9), x, 0., lead, amp); k = ease((tt - t0 + .17) / .34); p = R.blend(G, k); p.at[:, 2] -= .02 * np.exp(-((tt - t0 - .16) / .12) ** 2); p.fk()
    st = g.footfalls(sk, tt, x, pp, np.clip(v, 5.2, 9), 0., lead); s = g.scale(sk); hx = {'h' + tr: -.52, 'h' + lead: -.36}; off = {'h' + tr: t0 - .02, 'h' + lead: t0 + .055}; S = {}
    for leg, l in st.items():
        S[leg] = [q for q in l if q[0] > t0 - .02 + (.1 if leg[0] == 'h' else 0)]
        if leg[0] == 'h': S[leg] = [(off[leg] - 3., off[leg], hx[leg] * s[0] - .02, (.17 if leg[-1] == 'L' else -.17) * s[1], 1.15, .15 / 3.)] + S[leg]
    fr = {'f' + a: fore_free(sk, name, a == lead) for a in (lead, tr)}; g.roll_over(p, np.maximum(x, 0), 0., gz); U, miss = g.legs(p, tt, S, free=fr, gz=gz)
    P = g.place(g.pick(p, ix), np.repeat(W[None], len(t), 0)); at = lambda a, b: tuple((W @ [a, b, float(gz(a, b)), 1])[:3]); ev = g.hoof_events(sk, S, t[0], t[-1], at)
    for q in ev: q['strength'] = round(q['strength'] * (1.5 if q['t'] < t0 + .55 else 1.2), 2)
    ev += [dict(t=off[l], kind='hoof', pos=at(S[l][0][2], S[l][0][3]), strength=1.6 * (1.25 if w else 1), actor=name, leg=g.LEGS[l][5], push=True) for l in off] + [dict(t=.0, kind='rear', pos=at(0, 0), strength=1., actor=name), dict(t=.1, kind='snort', pos=at(1.2, 0), strength=1., actor=name)]
    shot9.last = (sk, tt, p, S, U, miss, pp, x); return P, np.array([m is not None for m in staged(9, name)]), sorted(ev, key=lambda q: q['t'])
