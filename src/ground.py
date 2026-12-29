"""Height of the mud in metres: ground.height(x, y) is the solid ground (also under water), ground.surface(x, y) the ground or the water on it, ground.water(x, y) how deep the water stands (0 = dry). x, y: numbers or arrays. Relief about +-4 cm, mean 0 inside the field; 0 outside it."""
import functools, os
import numpy as np
from common import ROOT
@functools.lru_cache(None)
def _load(): q = np.load(os.environ.get('ARENA_OUT', ROOT + '/assets') + '/ground_height.npz'); return float(q['x0']), float(q['y0']), float(q['d']), q['h'], q['level']
def _bi(a, u, v):
    u, v = np.clip(u, 0, a.shape[1] - 1.001), np.clip(v, 0, a.shape[0] - 1.001); i, j = v.astype(int), u.astype(int); p, q = u - j, v - i; a0, a1, b0, b1 = (a[i + k, j + m] * 1e-4 for k in (0, 1) for m in (0, 1)); return (a0 * (1 - p) + a1 * p) * (1 - q) + (b0 * (1 - p) + b1 * p) * q
def height(x, y):
    x0, y0, d, h, _ = _load(); x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); r = _bi(h, (x - x0) / d, (y - y0) / d); return np.where((abs(x) < 48) & (abs(y) < 10.2), r, 0.)
def level(x, y): x0, y0, d, _, l = _load(); x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); return _bi(l, (x - x0) / d / 16, (y - y0) / d / 16)
def water(x, y): return np.maximum(0, level(x, y) - height(x, y))
def surface(x, y): return height(x, y) + water(x, y)
