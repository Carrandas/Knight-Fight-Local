"""Recorded human movement (input/motion/cmu/*.bvh, 120 per second) on our skeletons. By foot1; for foot1 and foot2.
  c = Clip('77_18'); c.dur (seconds), c.P['Hips'] (N,3) and c.R[..] (N,3,3): world, metres, X forward, Y left, Z up, floor near z = 0. Names: BVH joints ('LeftFoot', 'RightHand', 'Spine1', 'Head' ..)
  src = spline(T.t, [(0, 2.1), (1.2, 3.0), (2.4, 4.6)])      seconds in the recording for every row = time warp
  p = c.pose(WHITE, src, to=(0, -2.6), face=0.0, at=2.1)     Pose; at recording moment `at` the hips are over `to`; `face` = the direction (radians, 0 = +X) in which the hips look then, or lying=True: the direction hips -> head
      or turn=angle: simply turn the recording. z=: raise (number or per row). mirror=True: left and right swapped.
  for s in contacts(p, 'foot.L'): print(s)                   (first row, last row) where it stands still near the ground
  lock(p, 'foot.L', [(3, 20), (30, 45)], above=.09)          the foot stands exactly still on the ground in those rows, flat; in between the correction flows over. Spans may carry a place and a rotation: (3, 20, (x, y) or (x, y, z) or None, R or None)
  lock(p, 'hand.R', [(8, 30)], above=.05, flat=False)
  report(p, 'foot.L', spans)                                 how much it still slides, how high it is
Afterwards layer corrections with p.add(bone, R) (then lock again) or p.blend(). smooth(x, .1) / smooth_rot(R, .1): soften over seconds."""
import os, functools
import numpy as np
from common import *
UNIT = .0254 / .45                                          # one unit of these files in metres
B = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.]])            # BVH (x left, y up, z forward) -> ours
LIMB = {'foot.L': ('thigh.L', 'shin.L', 'foot.L'), 'foot.R': ('thigh.R', 'shin.R', 'foot.R'), 'hand.L': ('uarm.L', 'farm.L', 'hand.L'), 'hand.R': ('uarm.R', 'farm.R', 'hand.R')}
# our bone: (BVH joint whose turning it takes, BVH child that shows its direction, our child that shows its direction)
MAP = {'pelvis': ('Hips', None, None), 'chest': ('Spine1', None, None), 'neck': ('Neck1', None, None), 'head': ('Head', None, None)}
for _s, _n in (('.L', 'Left'), ('.R', 'Right')):
    MAP |= {'clav' + _s: (_n + 'Shoulder', None, None), 'uarm' + _s: (_n + 'Arm', _n + 'ForeArm', 'farm' + _s), 'farm' + _s: (_n + 'ForeArm', _n + 'Hand', 'hand' + _s), 'hand' + _s: (_n + 'Hand', _n + 'HandIndex1', 'fing1' + _s),
            'thigh' + _s: (_n + 'UpLeg', _n + 'Leg', 'shin' + _s), 'shin' + _s: (_n + 'Leg', _n + 'Foot', 'foot' + _s), 'foot' + _s: (_n + 'Foot', _n + 'ToeBase', 'toe' + _s)}
def _euler(a, axis):
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a); return np.stack({'X': [o, z, z, z, c, -s, z, s, c], 'Y': [c, z, s, z, o, z, -s, z, c], 'Z': [c, -s, z, s, c, z, z, z, o]}[axis], -1).reshape(a.shape + (3, 3))
@functools.lru_cache(None)
def _read(name):
    f = open(f'{ROOT}/input/motion/cmu/{name}.bvh').read().split(); i = 0; par, off, chan, order, stack, cur = {}, {}, {}, [], [], None
    while f[i] != 'MOTION':
        w = f[i]
        if w in ('ROOT', 'JOINT'): cur = f[i + 1]; par[cur] = stack[-1] if stack else None; order.append(cur); i += 2
        elif w == 'End': cur = 'end:' + stack[-1]; par[cur] = stack[-1]; order.append(cur); chan[cur] = []; i += 2
        elif w == '{': stack.append(cur); i += 1
        elif w == '}': stack.pop(); i += 1
        elif w == 'OFFSET': off[cur] = np.array([float(x) for x in f[i + 1:i + 4]]); i += 4
        elif w == 'CHANNELS': k = int(f[i + 1]); chan[cur] = f[i + 2:i + 2 + k]; i += 2 + k
        else: i += 1
    n = int(f[f.index('Frames:', i) + 1]); d = np.array(f[f.index('Time:', i) + 2:], float).reshape(n, -1)[1:]     # the first row is only the T pose
    P, R, k = {}, {}, 0
    for j in order:
        L = np.broadcast_to(np.eye(3), (len(d), 3, 3)); t = np.zeros((len(d), 3))
        for c in chan[j]:
            v = d[:, k]; k += 1
            if c[1:] == 'position': t[:, 'XYZ'.index(c[0])] = v
            else: L = L @ _euler(np.radians(v), c[0])
        if par[j] is None: R[j] = L; P[j] = off[j] + t
        else: q = par[j]; R[j] = R[q] @ L; P[j] = P[q] + R[q] @ off[j]
    P = {j: v @ B.T * UNIT for j, v in P.items()}; R = {j: B @ v @ B.T for j, v in R.items()}; O = {j: B @ v * UNIT for j, v in off.items()}
    lo = np.percentile(np.minimum(P['LeftToeBase'][:, 2], P['RightToeBase'][:, 2]), 3) - .02
    for j in P: P[j][:, 2] -= lo
    return P, R, O
class Clip:
    def __init__(s, name): s.name = name; s.P, s.R, s.O = _read(name); s.n = len(s.P['Hips']); s.dur = (s.n - 1) / 120.
    def _at(s, a, t): f = np.clip(np.asarray(t, float) * 120, 0, s.n - 1.001); i = f.astype(int); return i, f - i
    def pos(s, j, t): i, k = s._at(j, t); a = s.P[j]; return a[i] * (1 - k)[..., None] + a[i + 1] * k[..., None]
    def rot(s, j, t): i, k = s._at(j, t); a = s.R[j]; return slerp(a[i], a[i + 1], k)
    def pose(s, sk, src, to=(0, 0), face=None, at=None, turn=0., z=0., lying=False, mirror=False, scale=None, soft=.03):
        """See the top of this file. soft: seconds (film time) of smoothing against jitter"""
        from skel import Pose
        src = np.asarray(src, float); p = Pose(sk, len(src)); leg = lambda a, b: np.linalg.norm(s.O[a]) + np.linalg.norm(s.O[b]); k = scale or (sk.length('thigh.L', 'shin.L') + sk.length('shin.L', 'foot.L')) / leg('LeftLeg', 'LeftFoot')
        M = np.diag([1, -1, 1.]) if mirror else np.eye(3); sw = lambda n: n.replace('Left', '#').replace('Right', 'Left').replace('#', 'Right') if mirror else n
        def G(j, t): return M @ s.rot(sw(j), t) @ M
        def X(j, t): return s.pos(sw(j), t) @ M
        def O(j): return M @ s.O[sw(j)]
        if at is None: at = src[0]
        a1 = np.array([float(at)])
        if face is not None: d = (X('Head', a1) - X('Hips', a1))[0] if lying else G('Hips', a1)[0][:, 0]; turn = face - np.arctan2(d[1], d[0])
        T = rot('z', turn); R = {}
        for b, (j, cj, ct) in MAP.items():
            C0 = np.eye(3) if cj is None else between(sk.rest[ct] - sk.rest[b], O(cj)); R[b] = T @ G(j, src) @ C0
        R['spine'] = slerp(R['pelvis'], R['chest'], np.full(len(src), .5)); R['toe.L'], R['toe.R'] = (T @ G(n, src) @ between(sk.rest['toe' + q] - sk.rest['foot' + q], O(n)) for n, q in (('LeftToeBase', '.L'), ('RightToeBase', '.R')))
        mid = lambda t: (X('LeftUpLeg', t) + X('RightUpLeg', t)) / 2
        path = (mid(src) - mid(a1) * [1, 1, 0]) * k @ T.T + np.array([to[0], to[1], 0]); path[:, 2] += z
        if soft: R = {b: smooth_rot(v, soft) for b, v in R.items()}; path = smooth(path, soft)
        p.root(path, R['pelvis']); off = (sk.rest['thigh.L'] + sk.rest['thigh.R']) / 2 - sk.rest['pelvis']; p.at = path - R['pelvis'] @ off; p.fk()
        for b in sk.main:
            if b in R and b != 'pelvis': pa = sk.parent[b]; p.L[b] = np.swapaxes(p.R[pa], -1, -2) @ R[b]; p.R[b] = R[b]
        return p.fk()
def smooth(x, sec, fps=FPS):
    """Gaussian softening over rows; sec = its width"""
    x = np.asarray(x, float); s = sec * fps
    if s < .05: return x
    r = int(np.ceil(3 * s)); w = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); w /= w.sum(); n = len(x); a = x[0] * 2 - x[np.minimum(np.arange(r, 0, -1), n - 1)]; b = x[-1] * 2 - x[np.maximum(n - 1 - np.arange(1, r + 1), 0)]
    y = np.concatenate([a, x, b]); return sum(w[i] * y[i:i + n] for i in range(2 * r + 1))
def smooth_rot(R, sec, fps=FPS):
    q = quat(R)
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0: q[i] = -q[i]
    return unquat(smooth(q, sec, fps))
def flat(R, yaw=0.):
    """The same heading, but level (sole flat on the ground)"""
    x = R[..., :, 0] * [1, 1, 0]; return frame_from(x, np.broadcast_to([0, 0, 1.], x.shape))
def hinge(p, limb):
    """Direction in which the knee or elbow points now, also when the limb is nearly straight"""
    a, b, c = LIMB[limb]; m = p.P[b] - (p.P[a] + p.P[c]) / 2; u = unit(p.P[c] - p.P[a]); m = m - np.sum(m * u, -1, keepdims=True) * u; g = p.R[a][:, :, 0] * (1 if 'foot' in limb else -1); g = g - np.sum(g * u, -1, keepdims=True) * u; return unit(m * 8 + unit(g) * .25)
def contacts(p, limb, speed=.25, high=.17, least=3, ground=None):
    """Spans of rows in which the joint moves slower than `speed` m/s and is lower than `high` above the ground"""
    x = p.P[limb]; v = np.linalg.norm(np.gradient(x, axis=0), axis=-1) * FPS; g = np.array([ground(*q[:2]) for q in x]) if ground else 0; ok = (v < speed) & (x[:, 2] - g < high); out, a = [], None
    for i, o in enumerate(list(ok) + [False]):
        if o and a is None: a = i
        if not o and a is not None:
            if i - a >= least: out.append((a, i - 1))
            a = None
    return out
def lock(p, limb, spans, above=.09, flat_=True, ground=None, ease_rows=6, pole=None, flat=None):
    """Holds a foot or hand still in the spans [(first row, last row, place=None, R=None)]. Between two spans the correction goes over smoothly; before the first and after the last it fades out in `ease_rows` (None: it stays)."""
    flat_ = flat_ if flat is None else flat; a, b, c = LIMB[limb]; x = p.P[c].copy(); R = p.R[c].copy(); F = p.F; po = hinge(p, limb) if pole is None else pole; D = np.full((F, 3), np.nan); Q = [None] * F; g = ground or (lambda x, y: 0.); W = np.zeros(F)
    for s in spans:
        i, j = max(0, s[0]), min(F - 1, s[1]); at = np.array(s[2], float) if len(s) > 2 and s[2] is not None else np.median(x[i:j + 1], 0)[:2]
        if len(at) == 2: at = np.array([at[0], at[1], g(at[0], at[1]) + above])
        r = s[3] if len(s) > 3 and s[3] is not None else (_level(R[(i + j) // 2]) if flat_ else None); D[i:j + 1] = at - x[i:j + 1]; W[i:j + 1] = 1
        for k in range(i, j + 1): Q[k] = r
    on = np.where(W > 0)[0]
    if not len(on): return p
    for k in range(F):
        if W[k]: continue
        l, h = on[on < k], on[on > k]; dl = D[l[-1]] if len(l) else None; dh = D[h[0]] if len(h) else None
        if dl is not None and dh is not None: q = float(ease((k - l[-1]) / (h[0] - l[-1]))); D[k] = dl * (1 - q) + dh * q
        else: e, n = (dl, k - l[-1]) if dl is not None else (dh, h[0] - k); D[k] = e * (1 if ease_rows is None else float(1 - ease(n / ease_rows)))
    n = 4; Rn = R.copy()
    for k in range(F):                                      # rotation: exact in the spans, the turning error fades within n rows
        if W[k]: Rn[k] = Q[k] if Q[k] is not None else R[k]; continue
        l, h = on[on < k], on[on > k]
        for m, d in ((l[-1] if len(l) else None, 1), (h[0] if len(h) else None, -1)):
            if m is None or Q[m] is None: continue
            w = float(1 - ease(abs(k - m) / n)); E = Q[m] @ R[m].T; Rn[k] = slerp(np.eye(3)[None], E[None], np.array([w]))[0] @ Rn[k]
    p.ik(a, b, c, x + D, po); p.world(c, Rn); return p
def _level(R): return frame_from(R[:, 0] * [1, 1, 0], np.array([0, 0, 1.]))
def report(p, limb, spans, ground=None):
    x = p.P[limb]; v = np.linalg.norm(np.diff(x, axis=0), axis=-1) * 1000
    for s in spans: i, j = s[0], min(s[1], p.F - 1); print(f'{limb} rows {i}-{j}: slides at most {v[i:j].max() if j > i else 0:.1f} mm per frame, height {x[i:j + 1, 2].min():.3f} to {x[i:j + 1, 2].max():.3f}, place {np.round(x[i], 3)}')
# ---------- hands and what they hold (same formula for everybody) ----------
def fist(p, side='.R'):
    """Middle of the closed fist, where a grip lies"""
    r = p.sk.rest; return p.point('hand' + side, (r['fing1' + side] - r['hand' + side]) * .9 + np.array([0, .02 if side == '.R' else -.02, 0]))
def curl(p, side='.R', k=1.):
    """Fingers: 0 stretched, .25 relaxed, 1 closed fist; number or per row"""
    k = np.broadcast_to(np.asarray(k, float), (p.F,)); g = 1 if side == '.R' else -1
    for b, a in (('fing1', 1.25), ('fing2', 1.45), ('fing3', .9)): p.L[b + side] = rot('x', g * a * k)
    p.L['thumb1' + side] = rot('x', g * .5 * k) @ rot('y', .5 * k); p.L['thumb2' + side] = rot('x', g * .7 * k); return p.fk()
def _hand(sk, side):
    """In the rest pose: f toward the knuckles, t toward the thumb (same as in foot2)"""
    f = unit(sk.rest['fing1' + side] - sk.rest['hand' + side]); t = unit(np.array([1., 0, 0]) - f[0] * f); return f, t
def _sword(sk, side, cock):
    f, t = _hand(sk, side); c, d = np.cos(cock), np.sin(cock); x = t * c + f * d; y = -(f * c - t * d); return np.stack([x, y, np.cross(x, y)], -1)
def in_hand(p, side='.R', cock=.6):
    """Matrices of a sword (or stub) in the fist: blade out of the thumb side, leaning `cock` radians toward the knuckles"""
    return mat4(p.R['hand' + side] @ _sword(p.sk, side, cock), fist(p, side))
def aim_hand(p, side, blade, cock=.6, w=1.):
    """Turns the hand (after the arm is placed) so that the sword in it points along the world direction `blade`; as little other turning as possible"""
    d = p.R['hand' + side] @ _sword(p.sk, side, cock)[:, 0]; R = between(d, np.broadcast_to(blade, d.shape)) @ p.R['hand' + side]; return p.world('hand' + side, slerp(p.R['hand' + side], R, np.broadcast_to(w, (p.F,))) if np.ndim(w) or w < 1 else R)
def shield(p):
    """Matrices of the shield on the left forearm: hand at the grip, forearm along its back, its top on the thumb side"""
    f, t = _hand(p.sk, '.L'); return mat4(p.R['hand.L'] @ np.stack([np.cross(-f, t), -f, t], -1), fist(p, '.L'))
def plumb(p, w=1., most=1.0):
    """Turns the left forearm and hand about the forearm's own length until the shield stands upright (w 0..1, number or per row)"""
    M = shield(p)[:, :3, :3]; ax = -M[:, :, 1]; up = np.array([0, 0, 1.]) - ax * ax[:, 2:]; a = np.arctan2(np.sum(np.cross(M[:, :, 2], unit(up)) * ax, -1), np.sum(M[:, :, 2] * unit(up), -1)); a = np.clip(a, -most, most) * w * ease(np.linalg.norm(up, axis=-1) / .5)
    K = np.zeros((p.F, 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -ax[:, 2], ax[:, 1], ax[:, 2], -ax[:, 0], -ax[:, 1], ax[:, 0]; Q = np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K); h = Q @ p.R['hand.L']
    d = unit(p.P['hand.L'] - p.P['farm.L']); K = np.zeros((p.F, 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -d[:, 2], d[:, 1], d[:, 2], -d[:, 0], -d[:, 1], d[:, 0]; p.world('farm.L', (np.eye(3) + np.sin(a * .7)[:, None, None] * K + (1 - np.cos(a * .7))[:, None, None] * (K @ K)) @ p.R['farm.L']); return p.world('hand.L', h)
def about(ax, a):
    """Rotations about one fixed axis by a (rows)"""
    return rot(np.asarray(ax, float), np.asarray(a, float))
def joint(p, b, want, bend=1.2, twist=.9, give=0.):
    """Sets the world rotation `want` of a hand or foot, but never further than the joint can go: bend and twist (radians) against the forearm or shin. give: the part of the twist that the forearm takes over (a forearm turns, a shin does not)."""
    pa = p.sk.parent[b]; ax = unit(p.sk.rest[b] - p.sk.rest[pa]); want = np.broadcast_to(want, (p.F, 3, 3))
    def split(Q):
        q = quat(Q); q = q * np.where(q[:, :1] < 0, -1, 1); tw = 2 * np.arctan2(q[:, 1:] @ ax, q[:, 0]); S = Q @ about(ax, -tw); d = S @ ax; an = np.arccos(np.clip(d @ ax, -1, 1)); return tw, d, an
    tw, _, _ = split(np.swapaxes(p.R[pa], -1, -2) @ want); g = np.clip(tw * give, -1.3, 1.3)
    if np.ndim(give) or give: ch = p.R[b].copy(); p.world(pa, p.R[pa] @ about(ax, g))
    tw, d, an = split(np.swapaxes(p.R[pa], -1, -2) @ want); side = np.cross(np.broadcast_to(ax, d.shape), d); side = unit(side + 1e-9 * np.array([1., 0, 0])); m = bend * np.tanh(an / bend) if False else np.minimum(an, bend); c = np.cos(m)[:, None] * ax + np.sin(m)[:, None] * np.cross(side, np.broadcast_to(ax, d.shape))
    p.world(b, p.R[pa] @ between(np.broadcast_to(ax, d.shape), c) @ about(ax, np.clip(tw, -twist, twist))); return p
