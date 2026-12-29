"""Last touches on faces, after all other authors: the cut and the sweat after the first charge, White's searching eyes in 16, and the eyes behind the slit in shot 21."""
import numpy as np
from common import *
def after(T): T.par('white', 'cut', 1.); T.par('white', 'sweat', .7)
def s16(T):
    """The box's author turns his eyes to her from the first frame; until he has found her he looks where he searches (calm.s16)"""
    after(T); w = ease((T.t - .40) / .10); own = getattr(T, 'own', {})
    for k, v in own.items(): n = 'n/white/sk_look_' + k; q = v + (T.d.get(n, v) - v) * w; T.par('white', 'sk_look_' + k, np.minimum(q, .42) if k == 'u' else q)                        # bowing his head he does not roll his eyes up
def s3(T):
    """While she ties he glances down at the bow and back to her (calm.s3); the rest of the time the box's author has his eyes on hers"""
    w = ease((T.t - 1.16) / .08) * (1 - ease((T.t - 1.80) / .08))
    for k, v in getattr(T, 'own', {}).items(): n = 'n/white/sk_look_' + k; T.par('white', 'sk_look_' + k, T.d.get(n, v) + (v - T.d.get(n, v)) * w)
def s21(T):
    """The eyes narrow, then the lids snap wide open; they flick once to the approaching lance (on his left)"""
    after(T); t = T.t; w = spline(t, [(0, 0), (.42, 0), (.50, 1.), (.62, .85), (1.1, .9)]); n = spline(t, [(0, .4), (.18, .8), (.40, .85), (.48, 0), (1.1, 0)])
    T.par('white', 'sk_wide', w); T.par('white', 'sk_brow_up', w * .5); T.par('white', 'sk_blink', n * .34); T.par('white', 'sk_brow_down', n * .8); T.par('white', 'sk_look_l', spline(t, [(0, .1), (.64, .1), (.69, .45), (1.1, .38)]))
SHOTS = {n: after for n in (14, 17, 19, 20, 22, 23, 24, 26, 27, 29, 30)} | {3: s3, 16: s16, 21: s21}
