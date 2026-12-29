"""One clock for the slow motion of shot 23 (owner: fall). Everybody reads it: horses (horse_motion.track), springs (charge.real), mud and pieces (fx.slow follows the horses).
KEYS: film second of shot 23 -> speed of the picture. .19 = as it was filmed in the staging; 1 = normal speed. The horses then get `extra` metres further than staged, and stay that much further in shot 24."""
import numpy as np
HIT, SLOW, SPEED = .42, .19, 8.6
KEYS = [(HIT, .19), (1.68, .19), (1.92, .24), (2.12, .38), (2.32, .63), (2.49, .89), (62 / 24., 1.), (9., 1.)]      # slow while he is torn off (to film frame 1042), then the clock runs up; normal speed at the cut. Real seconds from the blow to the cut: .67
_t = np.linspace(-1, 4, 5001)
def _rate(t, keys): q = np.interp(t, [k[0] for k in keys], [k[1] for k in keys]); return np.where(t <= HIT, 1., q)
_real = np.cumsum(_rate(_t, KEYS)) * (_t[1] - _t[0]); _real = _real - np.interp(0., _t, _real)
_flat = np.cumsum(_rate(_t, [(HIT, SLOW), (9, SLOW)])) * (_t[1] - _t[0]); _flat = _flat - np.interp(0., _t, _flat)
END = 62 / 24.                                          # the cut
def real(t):
    """Real seconds since the start of the shot at film second t"""
    return np.interp(np.asarray(t, float), _t, _real)
def extra(n, t):
    """Metres that a horse is further along its way than staged"""
    t = np.asarray(t, float)
    if n == 23: return SPEED * (real(t) - np.interp(t, _t, _flat))
    if n == 24: return np.full(t.shape, SPEED * float(real(END) - np.interp(END, _t, _flat)))
    return np.zeros(t.shape)
