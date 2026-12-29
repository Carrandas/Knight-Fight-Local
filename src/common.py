"""Shared basics. Plain Python + numpy, works inside and outside Blender.
World = Blender: metres, X = White's riding direction (toward Dark's end), Y = toward the royal box, Z = up. The camera side is -Y, the fence is y = 0.
The previz (three.js) has y up and z toward the camera: (x, y, z) there is (x, -z, y) here. Everything that walks or rides looks along its own +X; its left is +Y."""
import json, os, functools
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace('\\', '/')
FPS = 24
C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])   # three.js -> Blender

@functools.lru_cache(None)
def _staging():
    with open(ROOT + '/assets/staging/staging.json', encoding='utf8') as f: return json.load(f)
META = _staging()['meta']; SHOTS = {s['n']: s for s in META['shots']}
def shot(n): return SHOTS[n]
def frames(n): return SHOTS[n]['frames']
def times(n):
    """Shot time in seconds of every stored moment: one frame before the shot, all its frames, one after (for motion blur). Row i is shot frame i - 1."""
    return (np.arange(frames(n) + 2) - 1) / FPS
def _m(a): return C @ np.array(a, float).reshape(4, 4).T @ C.T
def staged(n, name):
    """World matrices (rows as in times()) of something in the approved previz, or None where it is absent. Names: see META['names'], e.g. 'white.hips', 'whiteHorse', 'dark.sword', 'flying'."""
    s = SHOTS[n]; r = [(_m(x['m'][name]) if name in x['m'] else None) for x in _staging()['rows'][s['start']:s['start'] + s['frames']]]
    return [r[0]] + r + [r[-1]]
def staged_pos(n, name):
    """Positions (rows, 3); nan where absent. The first and last row are extrapolated."""
    r = np.array([m[:3, 3] if m is not None else [np.nan] * 3 for m in staged(n, name)]); r[0] = 2 * r[1] - r[2]; r[-1] = 2 * r[-2] - r[-3]; return r
def camera(n):
    """The approved camera with its corrections (cams.py): (matrices (rows,4,4) camera to world, lens)"""
    import cams; M, lens = staged_camera(n); return cams.FIX[n](M, lens, times(n)) if n in cams.FIX else (M, lens)
def staged_camera(n):
    """(matrices (rows,4,4) camera to world, lens in mm on a 36 mm wide picture)"""
    s = SHOTS[n]; q = _staging()['rows'][s['start']:s['start'] + s['frames']]; m = np.array([C @ np.array(x['cam'], float).reshape(4, 4).T for x in q])
    a, b = m[0].copy(), m[-1].copy(); a[:3, 3] = 2 * m[0][:3, 3] - m[1][:3, 3]; b[:3, 3] = 2 * m[-1][:3, 3] - m[-2][:3, 3]; return np.concatenate([[a], m, [b]]), q[0]['lens']
def bits(n, what):
    """Splinters ('splinters' or 'litter') at the first frame of shot n: list of matrices"""
    r = _staging()['rows'][SHOTS[n]['start']][what]; return [_m(x) for x in r] if r else []

# ---------- small maths ----------
def clamp(x, a=0., b=1.): return np.minimum(b, np.maximum(a, x))
def ease(k): k = clamp(k); return k * k * (3 - 2 * k)
def key(t, pts):
    """Smooth value through moments: key(t, [(0, 1), (.5, 3)]). t: number or array; values: numbers or lists. Eases in and out at every moment (stops there)."""
    t = np.asarray(t, float); ts = [p[0] for p in pts]; vs = np.array([p[1] for p in pts], float); i = np.clip(np.searchsorted(ts, t, side='right') - 1, 0, len(ts) - 2)
    k = ease((t - np.take(ts, i)) / np.maximum(1e-9, np.take(ts, i + 1) - np.take(ts, i))); k = k[..., None] if vs.ndim > 1 else k; return vs[i] + (vs[i + 1] - vs[i]) * k
def spline(t, pts):
    """Like key, but flows through the moments without stopping (monotone cubic). Better for bodies and weapons."""
    from_t = np.array([p[0] for p in pts], float); v = np.array([p[1] for p in pts], float); one = v.ndim == 1; v = v[:, None] if one else v
    h = np.diff(from_t)[:, None]; d = np.diff(v, axis=0) / h; m = np.zeros_like(v)
    if len(v) > 2:
        a, b = d[:-1], d[1:]; w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        with np.errstate(divide='ignore', invalid='ignore'): m[1:-1] = np.where(a * b > 0, (w1 + w2) / (w1 / np.where(a == 0, 1, a) + w2 / np.where(b == 0, 1, b)), 0)
    t = np.clip(np.asarray(t, float), from_t[0], from_t[-1]); i = np.clip(np.searchsorted(from_t, t, side='right') - 1, 0, len(h) - 1); hh = h[i]; k = ((t - from_t[i])[..., None]) / hh
    r = (1 + 2 * k) * (1 - k) ** 2 * v[i] + k * (1 - k) ** 2 * hh * m[i] + k * k * (3 - 2 * k) * v[i + 1] + k * k * (k - 1) * hh * m[i + 1]; return r[..., 0] if one else r
def spring(x, freq=2., damp=.35, fps=FPS, sub=8, warm=60):
    """Lets a value (rows, or rows x n) lag behind, overshoot and settle: a damped spring of `freq` Hz pulled by x. Starts at rest at x[0]."""
    x = np.asarray(x, float); w = 2 * np.pi * freq; y = x[0] * 1.; v = np.zeros_like(y); dt = 1 / fps / sub; out = []; last = x[0]
    for q in x:
        for j in range(sub): g = last + (q - last) * (j + 1) / sub; v = v + ((g - y) * w * w - 2 * damp * w * v) * dt; y = y + v * dt
        last = q; out.append(np.copy(y))
    return np.array(out)
def noise(t, seed=0, freq=1.):
    """Smooth random movement between about -1 and 1"""
    t = np.asarray(t, float) * freq; r = np.random.default_rng(seed); q = 0
    for k in range(4): q = q + np.sin(2 * np.pi * (t * (.55 + .5 * k + .3 * r.random()) + r.random())) / (1 + k)
    return q / 1.6
def rot(axis, a):
    """Rotation matrix/matrices about 'x' (roll), 'y' (positive leans the body forward / swings a hanging leg back), 'z' (turn left) or a vector. a: number or array, radians."""
    v = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}[axis] if isinstance(axis, str) else np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.asarray(a, float); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + np.sin(a)[..., None, None] * K + (1 - np.cos(a))[..., None, None] * (K @ K)
def unit(v): v = np.asarray(v, float); return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))
def between(a, b):
    """Shortest rotation that turns direction a into b (both (...,3))"""
    a, b = np.broadcast_arrays(unit(a), unit(b)); c = np.cross(a, b); d = np.sum(a * b, -1)[..., None, None]; K = np.zeros(a.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -c[..., 2], c[..., 1], c[..., 2], -c[..., 0], -c[..., 1], c[..., 0]
    return np.eye(3) + K + K @ K / np.maximum(1e-6, 1 + d)
def frame_from(x, z):
    """Rotation whose X axis is x and whose Z axis lies as near to z as possible"""
    x = unit(x); y = unit(np.cross(z, x)); return np.stack([x, y, np.cross(x, y)], -1)
def quat(R):
    R = np.asarray(R); m = R.reshape(-1, 3, 3); K = np.zeros((len(m), 4, 4)); a, b, c = m[:, 0], m[:, 1], m[:, 2]
    K[:, 0, 0] = a[:, 0] + b[:, 1] + c[:, 2]; K[:, 0, 1] = K[:, 1, 0] = c[:, 1] - b[:, 2]; K[:, 0, 2] = K[:, 2, 0] = a[:, 2] - c[:, 0]; K[:, 0, 3] = K[:, 3, 0] = b[:, 0] - a[:, 1]
    K[:, 1, 1] = a[:, 0] - b[:, 1] - c[:, 2]; K[:, 1, 2] = K[:, 2, 1] = b[:, 0] + a[:, 1]; K[:, 1, 3] = K[:, 3, 1] = c[:, 0] + a[:, 2]; K[:, 2, 2] = b[:, 1] - a[:, 0] - c[:, 2]; K[:, 2, 3] = K[:, 3, 2] = c[:, 1] + b[:, 2]; K[:, 3, 3] = c[:, 2] - a[:, 0] - b[:, 1]
    return np.linalg.eigh(K)[1][:, :, -1].reshape(R.shape[:-2] + (4,))
def unquat(q):
    w, x, y, z = np.moveaxis(unit(q), -1, 0); return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1), np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1), np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
def slerp(A, B, k):
    """Between rotations A (k = 0) and B (k = 1)"""
    a, b = np.broadcast_arrays(quat(A), quat(B)); d = np.sum(a * b, -1, keepdims=True); b = np.where(d < 0, -b, b); d = np.clip(np.abs(d), 0, 1); w = np.arccos(d); s = np.sin(w); k = np.asarray(k, float)[..., None]
    with np.errstate(divide='ignore', invalid='ignore'): p = np.where(s < 1e-5, 1 - k, np.sin((1 - k) * w) / s); q = np.where(s < 1e-5, k, np.sin(k * w) / s)
    return unquat(p * a + q * b)
def mat4(R, p):
    R, p = np.asarray(R, float), np.asarray(p, float); n = np.broadcast_shapes(R.shape[:-2], p.shape[:-1]); M = np.zeros(n + (4, 4)); M[..., :3, :3] = R; M[..., :3, 3] = p; M[..., 3, 3] = 1; return M
