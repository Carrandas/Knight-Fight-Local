"""Shots 24 (White falls), 26 (Dark jumps down), 27 (White gets up). By foot1. World: X toward Dark, Y toward the royal box, Z up; White lies at y = -2.6, head toward -X."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from skel import *
from mocap import *
SHARE = os.environ.get('HITS_SHARE', ROOT + '/cache/share')
try: from ground import height
except Exception: height = lambda x, y: np.zeros(np.broadcast(x, y).shape)
def gz(x, y): return float(np.asarray(height(np.float64(x), np.float64(y))).reshape(-1)[0])
SOLE = {'white': .10, 'dark': .098}
def rows(T, a, b): return np.where((T.t >= a - 1e-6) & (T.t <= b + 1e-6))[0]
def store(name, p, i):
    """One row of a pose for a colleague's neighbouring shot"""
    f, t = f'{SHARE}/{name}.npz', f'{SHARE}/{name}.{os.getpid()}.npz'
    try:
        if os.path.exists(f):
            with np.load(f) as q:
                if np.allclose(q['at'], p.at[i], atol=1e-5) and all(np.allclose(q[b], p.L[b][i], atol=1e-5) for b in p.sk.main): return
        os.makedirs(SHARE, exist_ok=True); np.savez(t, at=p.at[i], **{b: p.L[b][i] for b in p.sk.main}); os.replace(t, f)
    except (OSError, KeyError, ValueError): print('could not write', f, '(in use); the old one stays')
def fetch(name, sk, F):
    f = f'{SHARE}/{name}.npz'
    if not os.path.exists(f): return None
    with np.load(f) as z: q = {k: z[k] for k in z.files}
    p = Pose(sk, F)
    if any(b not in q for b in sk.main): return None
    for b in sk.main: p.L[b] = np.broadcast_to(q[b], (F, 3, 3)).copy()
    p.at = np.broadcast_to(q['at'], (F, 3)).copy(); return p.fk()
def reach(p, side, target, pole, w=1.): return p.ik('uarm' + side, 'farm' + side, 'hand' + side, target, pole, w)
def step(p, side, target, pole, w=1.): return p.ik('thigh' + side, 'shin' + side, 'foot' + side, target, pole, w)
def loc(p, bone, v): return p.point(bone, np.asarray(v, float) - p.sk.rest[bone])          # a place given in rest-pose coordinates, carried along by a bone

# ---------- White on one knee: the pose between shot 27 and shot 29 ----------
KX, KY = .02, -2.6                                          # pelvis
def kneel(F, look=0., lean=.10):
    """Right knee and toes on the ground, left foot in front, shield on the left arm, right hand open near the left hip"""
    p = Pose(WHITE, F); g = gz(KX, KY); p.root([KX, KY, .592 + g], rot('z', .10) @ rot('y', .06)); p.turn('spine', rot('y', lean * .4)); p.turn('chest', rot('y', lean * .6)); p.turn('neck', rot('y', -.04))
    step(p, '.L', [KX + .43, KY + .17, SOLE['white'] + gz(KX + .43, KY + .17)], [1, .12, .1]); p.world('foot.L', np.broadcast_to(rot('z', .12), (F, 3, 3)))
    step(p, '.R', [KX - .47, KY - .15, .165 + gz(KX - .47, KY - .15)], [.35, -.12, -1]); p.world('foot.R', np.broadcast_to(rot('z', -.05) @ rot('y', .95), (F, 3, 3))); p.world('toe.R', np.broadcast_to(rot('z', -.05) @ rot('y', .05), (F, 3, 3)))
    return p
def palm_down(f):
    """World rotation of a right hand flat on the ground, fingers toward f (x, y)"""
    f = unit([f[0], f[1], -.12]); y = unit(np.array([0, 0, -1.]) - f * np.dot([0, 0, -1.], f)); return np.stack([np.cross(y, -f), y, -f], -1)
BODY = {'white': [('pelvis', (-.160, 0, 1.0)), ('spine', (-.150, 0, 1.15)), ('chest', (-.178, .08, 1.38)), ('chest', (-.178, -.08, 1.38)), ('chest', (-.150, .17, 1.50)), ('chest', (-.150, -.17, 1.50)), ('head', (-.150, 0, 1.76)), ('head', (-.135, .06, 1.72)), ('head', (-.135, -.06, 1.72)), ('pelvis', (-.06, .18, .97)), ('pelvis', (-.06, -.18, .97)), ('pelvis', (-.176, .10, .868)), ('pelvis', (-.176, -.10, .868)), ('pelvis', (-.07, .09, .85)), ('pelvis', (-.07, -.09, .85)), ('uarm.L', (-.06, .22, 1.45)), ('uarm.R', (-.06, -.22, 1.45))]}
def low(p):
    """How far the trunk's armour is above (+) or in (-) the ground, per row"""
    h = []
    for b, v in BODY['white']: q = loc(p, b, v); h.append(q[:, 2] - np.array([gz(*a[:2]) for a in q]))
    return np.array(h)
def lift_out(p, sink=.02, soft=.05):
    """Raises the whole man where his armour would go more than `sink` into the mud"""
    d = np.maximum(0, -(low(p).min(0) + sink)); d = np.maximum(d, smooth(d, soft)); p.at = p.at + d[:, None] * [0, 0, 1]; return p.fk()
def limbs_up(p, feet=.075, knees=.075, elbows=.06, hands=.05):
    """No joint of the limbs deeper than its armour allows: feet and hands are raised, knees and elbows swing round as little as needed"""
    th = np.radians(np.arange(-170, 171, 2.)); th = th[np.argsort(np.abs(th))]
    for s in ('.L', '.R'):
        for a, b, c, hb, hc in (('thigh', 'shin', 'foot', knees, feet), ('uarm', 'farm', 'hand', elbows, hands)):
            t = p.P[c + s].copy(); need = np.maximum(0, np.array([gz(*q[:2]) for q in t]) + hc - t[:, 2]); R = p.R[c + s].copy(); po = hinge(p, ('foot' if a == 'thigh' else 'hand') + s)
            if need.max() > 1e-4: t[:, 2] += need; p.ik(a + s, b + s, c + s, t, po)
            A, K, C = p.P[a + s], p.P[b + s], p.P[c + s]; u = unit(C - A); m = A + u * np.sum((K - A) * u, -1, keepdims=True); e = K - m; f = np.cross(u, e); z = m[:, 2:] + e[:, 2:] * np.cos(th) + f[:, 2:] * np.sin(th); g = np.array([gz(*q[:2]) for q in K])[:, None] + hb
            ok = z >= g; pick = np.where(ok.any(1), ok.argmax(1), z.argmax(1)); an = smooth(th[pick], .03); an = np.where(np.abs(an) < 1e-3, 0, an)
            if np.abs(an).max() > 0 or need.max() > 1e-4: p.ik(a + s, b + s, c + s, C.copy(), unit(e) * np.cos(an)[:, None] + unit(f) * np.sin(an)[:, None] if np.linalg.norm(e, axis=-1).min() > 1e-3 else po); p.world(c + s, R)
    return p

# ---------- White on his back (end of 24, all of 26, start of 27) ----------
LX, LY = -.02, -2.6                                         # pelvis; in shot 27 he starts further from Dark, because he comes forward while he gets up (other camera, not visible)
L27 = -.45
def lying(F, t=None, breath=1., LX=LX):
    """Flat on his back, head toward -X; legs nearly straight, shield on the left arm, right arm flung out toward us. t: he breathes hard"""
    p = Pose(WHITE, F); t = np.zeros(F) if t is None else np.asarray(t, float); b = breath * np.sin(2 * np.pi * (t * .95 + .08 * np.sin(2 * np.pi * t * .31)))
    back = rot('y', -np.pi / 2) ; roll = rot('z', -.10)            # pitched back, then rolled a little to his right, around his own long axis
    p.root([LX, LY, .145 + gz(LX, LY)], rot('z', .03) @ back @ roll); p.turn('spine', rot('y', .02 - .008 * b)); p.turn('chest', rot('y', .05 - .022 * b)); p.turn('neck', rot('y', .10 + .01 * b)); p.turn('head', rot('z', -.32) @ rot('y', .02 + .025 * b)); lift_out(p, .015)
    def g(x, y, h): return np.array([x, y, h + gz(x, y)])
    step(p, '.R', g(LX + .755, LY - .27, .085), [.1, -.62, .9]); p.world('foot.R', np.broadcast_to(rot('z', -.12) @ rot('x', .55) @ rot('y', -1.15), (F, 3, 3)))
    step(p, '.L', g(LX + .89, LY + .22, .085), [.1, .35, .9]); p.world('foot.L', np.broadcast_to(rot('z', .1) @ rot('x', -.38) @ rot('y', -1.22), (F, 3, 3)))
    for s, q in (('.L', 1), ('.R', -1)): p.turn('clav' + s, rot('x', q * .012 * b))
    reach(p, '.R', g(LX - .50, LY - .72, .075), [-.6, -.3, .25]); joint(p, 'hand.R', palm_down((.45, -1.)), .7, .5, .6); curl(p, '.R', .35)
    reach(p, '.L', loc(p, 'spine', (.17, .20, 1.10)), [-.3, 1, -.35]); curl(p, '.L', 1.); return limbs_up(p)


# ---------- Dark on foot ----------
DX, DY = 4.5, -1.55
def dark_stand(F, t=None):
    """Full height, looking toward -X, left foot in front, sword low in the right hand (away from us), breathing"""
    t = np.zeros(F) if t is None else np.asarray(t, float); b = np.sin(2 * np.pi * t * .62 + .6); sway = noise(t, 5, .35); p = Pose(DARK, F); g = gz(DX, DY); W = rot('z', np.pi)
    p.root(np.stack([DX + .010 * sway, DY + .014 * noise(t, 9, .3), 1.080 + g + .004 * b], -1), W @ rot('z', -.22) @ rot('y', .03)); p.turn('spine', rot('y', .03 - .008 * b)); p.turn('chest', rot('z', .10) @ rot('y', .05 - .02 * b)); p.turn('neck', rot('z', .05) @ rot('y', .06 + .01 * b)); p.turn('head', rot('z', .06 + .03 * sway) @ rot('y', .10 + .01 * b))
    for q, x, y, yaw in (('.L', DX - .27, DY - .25, -.05), ('.R', DX + .25, DY + .20, -.55)): step(p, q, [x, y, SOLE['dark'] + gz(x, y)], rot('z', np.pi + yaw) @ np.array([1, 0, .1])); p.world('foot' + q, np.broadcast_to(rot('z', np.pi + yaw), (F, 3, 3))); p.turn('clav' + q, rot('x', (.02 if q == '.L' else -.02) * b))
    return dark_arms(p, b)
def dark_arms(p, b=0.):
    b = np.broadcast_to(b, (p.F,))[:, None]; reach(p, '.R', loc(p, 'chest', (.36, -.42, 1.14)) + b * [0, 0, .006], p.R['chest'] @ np.array([-.7, -.7, -.5])); d = p.R['chest'] @ unit([.72, .16, .72]); aim_hand(p, '.R', d); curl(p, '.R', 1.)
    reach(p, '.L', loc(p, 'chest', (.37, .02, 1.30)) + b * [0, 0, .006], p.R['chest'] @ np.array([-.2, .8, -.7])); p.turn('hand.L', np.eye(3)); plumb(p, .85); curl(p, '.L', 1.); return p

def lance_rest(T): pass

def herm(t, pts):
    """Curve through (moment, value, speed): for bodies whose speed is known (a fall, a landing)"""
    t = np.asarray(t, float); T_ = np.array([q[0] for q in pts], float); x = np.array([q[1] for q in pts], float); v = np.array([q[2] for q in pts], float); i = np.clip(np.searchsorted(T_, t, side='right') - 1, 0, len(T_) - 2); h = T_[i + 1] - T_[i]; k = np.clip((t - T_[i]) / h, 0, 1)
    if x.ndim > 1: h, k = h[:, None], k[:, None]
    return (1 + 2 * k) * (1 - k) ** 2 * x[i] + k * (1 - k) ** 2 * h * v[i] + k * k * (3 - 2 * k) * x[i + 1] + k * k * (k - 1) * h * v[i + 1]
def look_at(p, target, w=1., chest=.22, neck=.26, most=1.75):
    """Turns chest, neck and helmet toward a world point; w per row"""
    w = np.broadcast_to(np.asarray(w, float), (p.F,)); d = np.broadcast_to(target, (p.F, 3)) - p.point('head', (.05, 0, .12)); l = (np.swapaxes(p.R['pelvis'], -1, -2) @ unit(d)[..., None])[..., 0]; yaw = np.clip(np.arctan2(l[:, 1], l[:, 0]), -most, most) * w; pit = -np.arcsin(np.clip(l[:, 2], -1, 1)) * w
    p.add('chest', rot('z', yaw * chest) @ rot('y', pit * .15)); p.add('neck', rot('z', yaw * neck) @ rot('y', pit * .25)); a = p.R['chest'] @ np.eye(3)
    want = rot('z', yaw) @ rot('y', pit); want = p.R['pelvis'] @ want; p.world('head', slerp(p.R['head'], want, w * .92)); return p

# ---------- Dark leaves the saddle ----------

# ---------- White falls ----------
# ---------- the fall as a body with weight: joints as heavy points, stiff trunk plates, limited joints, mud with friction ----------
import functools
BANG = .56                                                  # about when the shoulders strike; the real moments come out of the body itself (BLOWS)
BLOWS, HITS = [], {}
SHOTS = {}
