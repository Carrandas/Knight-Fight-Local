"""Corrections of the approved cameras (round 3). The staging gives matrices (rows,4,4) camera to world and the lens; FIX[n](M, lens, t) returns them changed. t: shot time of every row.
Keep cuts, places and what is in the picture; only calmer, or a little different where a better movement asks for it."""
import numpy as np
def calmer(M, sig):
    """Position and direction smoothed over the rows (sig in frames); the ends run on in a straight line"""
    m = int(3 * sig); k = np.exp(-.5 * (np.arange(-m, m + 1) / sig) ** 2); k /= k.sum()
    def f(x): n = len(x); X = np.concatenate([2 * x[0] - x[np.clip(np.arange(m, 0, -1), 0, n - 1)], x, 2 * x[-1] - x[np.clip(n - 2 - np.arange(m), 0, n - 1)]]); return np.stack([np.convolve(X[:, i], k, 'valid') for i in range(X.shape[1])], 1)
    P, z = f(M[:, :3, 3]), f(M[:, :3, 2]); z /= np.linalg.norm(z, axis=1, keepdims=True); u = f(M[:, :3, 1]); x = np.cross(u, z); x /= np.linalg.norm(x, axis=1, keepdims=True); R = M.copy(); R[:, :3, 0], R[:, :3, 1], R[:, :3, 2], R[:, :3, 3] = x, np.cross(z, x), z, P; return R
def quiet(sig):
    """The staging is rounded to a thousandth, which made the picture tremble by one or two pixels in calm shots, and some turns change speed. Same first and last picture, an even glide between them"""
    def f(M, lens, t):
        q = calmer(M[1:-1], sig); R = np.concatenate([M[:1], q, M[-1:]]).copy()                # the row before the first and the one after the last frame: straight on
        for a, b, c in ((0, 1, 2), (-1, -2, -3)): R[a, :3, 3] = 2 * R[b, :3, 3] - R[c, :3, 3]; W = R[b, :3, :3] @ R[c, :3, :3].T; R[a, :3, :3] = W @ R[b, :3, :3]
        return R, lens
    return f
CALM = {1: 20., 3: 9., 4: 9., 5: 9., 6: 9., 7: 7., 8: 7., 14: 9., 15: 6., 16: 9., 17: 7., 18: 7., 19: 5., 25: 7., 28: 7.}
FIX = {}
for _n, _s in CALM.items(): FIX.setdefault(_n, quiet(_s))

# ---------- the charges (owner: lances) ----------
def seen_from(P, look):
    """Camera matrices at P (rows,3) looking along `look` (rows,3), upright"""
    z = -look / np.linalg.norm(look, axis=1, keepdims=True); x = np.cross([0., 0., 1.], z); x /= np.linalg.norm(x, axis=1, keepdims=True); R = np.tile(np.eye(4), (len(P), 1, 1)); R[:, :3, 0], R[:, :3, 1], R[:, :3, 2], R[:, :3, 3] = x, np.cross(z, x), z, P; return R
def along(off, yaw, pitch, lens2, back=0.):
    """Nearer behind the rider and more in line with his lance, so that one sees it cross the fence toward the other man, and his lance coming at us. off: from the staged place; yaw (left +, from the direction +X, or -X when back = pi), pitch: degrees at the first and the last frame"""
    def f(M, lens, t):
        k = (t - t[1]) / (t[-2] - t[1]); g = lambda a: np.radians(a[0] + (a[1] - a[0]) * k); y, p = back + g(yaw), g(pitch); n = lambda s, q: np.sin(2 * np.pi * (q * t + s)); P = calmer(M, 3.)[:, :3, 3] + np.array(off) + np.stack([0 * t, .012 * n(.1, 1.9), .016 * n(.4, 2.3)], -1)
        y, p = y + .003 * n(.7, 1.7), p + .004 * n(.2, 2.3); return seen_from(P, np.stack([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)], -1)), lens2
    return f
# the way of White's eye slit in shot 21, smoothed (measured in the finished ride by tools/lances.py --slit): the camera keeps him in the picture and only the gallop's own bounce is left
SLIT = np.array([[-19.906, -1.06, 2.283], [-19.527, -1.048, 2.294], [-19.147, -1.041, 2.305], [-18.774, -1.039, 2.316], [-18.411, -1.045, 2.331], [-18.063, -1.055, 2.347], [-17.731, -1.068, 2.357], [-17.407, -1.079, 2.353], [-17.078, -1.086, 2.335], [-16.733, -1.087, 2.315], [-16.373, -1.082, 2.303], [-16.001, -1.074, 2.306], [-15.624, -1.062, 2.319], [-15.249, -1.05, 2.335], [-14.875, -1.04, 2.346], [-14.503, -1.035, 2.353], [-14.136, -1.036, 2.363], [-13.781, -1.041, 2.375], [-13.44, -1.049, 2.383], [-13.108, -1.058, 2.377], [-12.772, -1.063, 2.356], [-12.421, -1.064, 2.327], [-12.053, -1.059, 2.304], [-11.673, -1.05, 2.295], [-11.286, -1.039, 2.298], [-10.897, -1.028, 2.305], [-10.509, -1.02, 2.309], [-10.123, -1.015, 2.31]])
def slit(M, lens, t):
    """Extreme close-up: two eyes in the slit; a third of the picture wide, seen from a little beside the horse's head, creeping nearer"""
    k = np.clip((t - t[1]) / (t[-2] - t[1]), 0, 1)[:, None]; n = lambda s, q: np.sin(2 * np.pi * (q * t + s)); P = SLIT + np.array([1.14, -.36, .015]) * (1 - .08 * k) + np.stack([0 * t, .003 * n(.3, 3.1), .004 * n(.6, 3.7)], -1); return seen_from(P, SLIT + np.array([0, .0, .0]) - P), 70.
FIX.update({12: along((2.8, .20, .20), (34., 37.5), (-12.6, -13.2), 28.5), 21: slit, 22: along((-.51, 2.36, .90), (35.5, 39.5), (-12.4, -13.), 31., np.pi)})      # over the right shoulder: arm, hand guard and shaft in one, and the lance runs into the picture toward the other man
def fix27(M, lens, t):
    """The camera rises a little ahead of White and steps back, so that the plume stays in the picture when he comes up onto his knee"""
    from common import key, spline, rot
    M = M.copy(); back = spline(t, [(-.05, 0), (.55, .05), (1.00, .28), (1.45, .65), (1.9, 1.0), (2.45, 1.2)]); M[:, :3, 3] += M[:, :3, 2] * back[:, None]
    up = np.radians(spline(t, [(-.05, 0), (.70, 0), (1.2, 0), (1.7, -.3), (2.45, -1.05)])); M[:, :3, :3] = M[:, :3, :3] @ rot('x', up); return M, lens
FIX[27] = fix27
def fix2(M, lens, t):
    """The people cheer, seen as a photographer at the fence sees them: from close by, long lens, half into the sun. The front row stands out of focus before the faces; hand-held, drifting to the right with the knight"""
    k = np.clip((t - t[1]) / (t[-2] - t[1]), 0, 1); n = lambda s, q: np.sin(2 * np.pi * (q * t + s)); P = np.stack([-17.0 + .45 * k, 6.9 + .1 * k, 2.10 + 0 * k], -1) + np.stack([0 * t, .008 * n(.2, 1.3), .010 * n(.5, 1.7)], -1)
    A = np.stack([-14.35 + .60 * k + .020 * n(.1, 1.1), 12.2 + 0 * k, 2.62 + .018 * n(.7, 1.6) + .010 * n(.3, 2.9)], -1); return seen_from(P, A - P), 56.
FIX[2] = fix2

# ---------- the royal box (owner: court) ----------
def fix28(M, lens, t):
    """A step back and a little wider, and the camera looks up with the heave, so that her arms and the whole upright sword are in the picture when it leaves her hands"""
    from common import key, rot
    M, _ = quiet(7.)(M, lens, t); M = M.copy(); M[:, :3, 3] += M[:, :3, 2] * key(t, [(-.05, .10), (.35, .20), (.62, .50), (1.25, .45), (1.62, .25)])[:, None]; up = np.radians(key(t, [(-.05, .6), (.40, 1.6), (.64, 3.2), (1.0, 3.2), (1.26, 4.6), (1.40, 4.4), (1.62, 2.8)])); M[:, :3, :3] = rot('z', np.radians(2.6) + 0 * t) @ M[:, :3, :3] @ rot('x', up); return M, 30.
FIX[28] = fix28
def fix3(M, lens, t):
    """The bow, after AI clip C (28 December): close on his arm and her hands; then one glide up, soft at both ends, to the two profiles"""
    from common import ease
    k = ease((t - 1.35) / 1.30); n = lambda s, q: np.sin(2 * np.pi * (q * t + s)); d0, d1 = np.array([.945, .25, -.21]), np.array([.955, .27, -.09]); d = d0 + (d1 - d0) * k[:, None]; d /= np.linalg.norm(d, axis=1, keepdims=True); G = np.stack([-1.38 + 0 * t, 9.80 - .135 * k + .002 * n(.2, .35), 2.165 + .365 * k + .002 * n(.6, .3)], -1); D = 2.12 + .16 * k - .04 * np.clip(t / 1.35, 0, 1); return seen_from(G - d * D[:, None], d), 85.
FIX[3] = fix3
def fix25(M, lens, t):
    """The way in as approved, looking a little lower, so that the rail and both her hands stay in the picture while she comes down over it"""
    M, _ = quiet(7.)(M, lens, t); M = M.copy(); k = np.clip(t / 1.5, 0, 1); M[:, 2, 3] += .04; z = M[:, :3, 2]; M[:, :3, 3] += z * (.10 + .55 * k)[:, None]; G = np.stack([-1.38 + 0 * t, 10.4 + 0 * t, 2.70 - .10 * k * k * (3 - 2 * k)], -1); return seen_from(M[:, :3, 3], G - M[:, :3, 3]), 45.
FIX[25] = fix25
def fix8(M, lens, t):
    """The roaring stand beside the royal box, first almost at rest; then the camera glides in past the corner post and rests on king, queen and princess: from about .75 s the picture hardly moves"""
    k = np.clip((t + .10) / .95, 0, 1); k = k * k * (3 - 2 * k); a, b = np.radians(108.), np.radians(122.2); y = a + (b - a) * k + np.radians(.5) * t; p = np.radians(1.2 - .5 * k); P = np.array([6.50, 3.05, 2.45]) + np.array([-2.75, 3.10, .17]) * k[:, None] + np.array([-.13, .10, .0]) * t[:, None]
    return seen_from(P, np.stack([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)], -1)), 32.
FIX[8] = fix8

# ---------- the second hit and the fall (owner: fall) ----------
def turned(M, yaw, el, shake=0.):
    """Camera rotations from the way it looks: yaw from +X toward +Y and elevation, in degrees; the horizon stays level but for a little shake"""
    y, e, s = np.radians(yaw), np.radians(el), np.radians(shake) + 0 * np.radians(yaw); z = -np.stack([np.cos(e) * np.cos(y), np.cos(e) * np.sin(y), np.sin(e)], -1); x = np.stack([np.sin(y), -np.cos(y), 0 * y], -1); u = np.cross(z, x); c, d = np.cos(s)[:, None], np.sin(s)[:, None]; M = M.copy(); M[:, :3, 0], M[:, :3, 1], M[:, :3, 2] = c * x + d * u, c * u - d * x, z; return M
def fix23(M, lens, t):
    """The jolt of the blow stays as approved; after it the hand-held tremble dies down (it smeared the slow motion). From film frame 1040 the camera looks up at White as he goes over, hangs a moment on him and then falls after him, a little late, like a man at the camera who is surprised"""
    from common import ease, spline
    C = calmer(M, 4.); w = (.88 * ease((t - .58) / .40))[:, None]; mix = lambda i: M[:, :3, i] + (C[:, :3, i] - M[:, :3, i]) * w; u_ = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True); z = u_(mix(2)); x = u_(np.cross(mix(1), z)); M = M.copy(); M[:, :3, 0], M[:, :3, 1], M[:, :3, 2], M[:, :3, 3] = x, np.cross(z, x), z, mix(3)
    yaw, el = np.degrees(np.arctan2(-z[:, 1], -z[:, 0])), np.degrees(np.arcsin(-z[:, 2])); f = lambda n: (n - 1002) / 24.; q = ease((t - f(1034)) / (f(1046) - f(1034)))
    E = spline(t, [(-1, 7.0), (f(1036), 7.0), (f(1044), 7.1), (f(1050), 7.1), (f(1056), 6.7), (f(1059), 5.7), (f(1061), 4.4), (f(1063), 2.6), (f(1065), .4)]); Y = spline(t, [(-1, 80.5), (f(1040), 80.5), (f(1048), 80.4), (f(1056), 78.6), (f(1061), 76.0), (f(1065), 73.5)]); N = turned(M, yaw + (Y - yaw) * q, el + (E - el) * q); return np.where((q > 0)[:, None, None], N, M), lens
FIX[23] = fix23
SLAM = ((.155, 1.), (.55, .40))                              # moments in 24 when the ground shakes: shoulders, then hips and heels after the bounce
def fix24(M, lens, t):
    """Nearer than approved and low over the mud (4 m, then 3.2 for 6.5): the camera falls with White, overshoots, is shaken by his blow on the ground, follows his slide a little late and then moves slowly closer"""
    from common import spline
    M = M.copy(); k = spline(t, [(-1, -.1), (0, 0), (.3, .12), (.9, .62), (1.5, .85), (2.2, 1.), (4, 1.2)])[:, None]; M[:, :3, 3] = np.array([-2.55, -5.60, .56]) + np.array([.48, .42, -.08]) * k
    el = spline(t, [(-1, 9.), (-.042, 7.6), (.042, 6.2), (.125, 3.4), (.21, .2), (.30, -1.8), (.42, -1.9), (.65, -1.2), (1.2, -1.1), (2.2, -1.5), (4, -1.6)]); yaw = spline(t, [(-1, 59.6), (0, 59.), (.2, 58.5), (.42, 57.2), (.70, 53.4), (1.0, 49.8), (1.4, 47.9), (2.2, 47.), (4, 46.)]); r = 0 * t
    for t0, a in SLAM: u = np.maximum(0, t - t0); d = a * np.exp(-u / .13) * (u > 0); el = el - 1.15 * d * np.sin(2 * np.pi * 6.3 * u); yaw = yaw + .35 * d * np.sin(2 * np.pi * 8.1 * u); r = r + .8 * d * np.sin(2 * np.pi * 5.2 * u); M[:, 2, 3] = M[:, 2, 3] + .035 * d * np.sin(2 * np.pi * 6.3 * u + .5)
    b = lambda f, p: np.sin(2 * np.pi * f * t + p); return turned(M, yaw + .10 * b(.7, 1.) + .05 * b(1.9, 2.), el + .08 * b(.9, .3) + .05 * b(2.3, 1.), r), lens
FIX[24] = fix24

# ---------- Dark's face (director, round 4) ----------
def fix5(M, lens, t):
    """Nearer to his face than approved (lens 44 for 36); the camera looks up a little when the helmet comes down over his head"""
    from common import key, rot
    M, _ = quiet(9.)(M, lens, t); M = M.copy(); up = np.radians(key(t, [(-.05, .5), (.95, .8), (1.55, 2.9), (2.15, 2.5), (3.0, 1.2)])); M[:, :3, :3] = M[:, :3, :3] @ rot('x', up); return M, 44.
FIX[5] = fix5


# ---------- the first hit (owner: hit) ----------
def fix13(M, lens, t):
    """A little further to the right, higher and nearer, so that the two men stand apart from each other; when they have passed it goes with White, who stays right of the middle until the cut"""
    from common import spline
    c = lambda *p: spline(t * 24, list(p)); near = c((-1, 0), (10, .9), (18, 1.9), (28, 2.1), (42, .9), (56, .35), (68, .2)); mid = c((-1, .2), (10, .3), (30, .25), (38, .32), (45, .66), (52, 1.24), (60, 1.92), (68, 2.62)); R = calmer(M, 4.); shake = M[:, :3, 2] - R[:, :3, 2]
    P = np.stack([1.42 + .55 * (mid - .3), -7.35 + .60 * near, 2.24 + .06 * near], -1) + (M[:, :3, 3] - R[:, :3, 3]); z = np.stack([mid, 0 * t - 1.1, 1.93 + .08 * near], -1) - P; return seen_from(P, z / np.linalg.norm(z, axis=1, keepdims=True) - .8 * shake), 30.
FIX[13] = fix13

# ---------- the last duel (owner: duel, round 5) ----------
def fix30(M, lens, t):
    """The last picture, laid out anew in round 5: from a little to the right, so that the royal box stands behind the blades and Dark's horse stays clear of him; the camera goes along with Dark, slowly lower, and wide enough for boots and blades in the swing; after the blow it closes in on the crossed blades"""
    from common import spline
    q = spline(t, [(-.05, (2.05, 1.30, 10.0, 6.45, 1.36)), (.6, (1.86, 1.33, 11.4, 6.34, 1.28)), (1.2, (1.50, 1.40, 13.0, 6.24, 1.18)), (1.65, (1.27, 1.48, 14.4, 6.14, 1.10)), (1.95, (1.17, 1.52, 14.4, 5.98, 1.05)), (2.4, (1.12, 1.66, 12.6, 4.95, 1.02)), (2.8, (1.10, 1.76, 10.6, 3.95, 1.04)), (3.05, (1.00, 1.62, 9.8, 3.50, 1.05))])     # looks at x, z over White's and Dark's line y = -2.6; degrees from the right; distance; own height
    a = np.radians(q[:, 2]); n = lambda s, f: np.sin(2 * np.pi * (f * t + s)); G = np.stack([q[:, 0], -2.6 + 0 * t, q[:, 1]], -1); P = G + np.stack([np.sin(a) * q[:, 3], -np.cos(a) * q[:, 3], 0 * t], -1); P[:, 2] = q[:, 4] + .006 * n(.3, 1.3); return seen_from(P, G - P), 32.
FIX[30] = fix30
