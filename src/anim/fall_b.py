"""Shot 24, and the falling body of shot 23, version B: acted by hand. The centre of mass flies a true ballistic path; round it every limb is keyed at its own time (ACT below)."""
import sys, os
sys.path.insert(0, os.environ.get('KF_SRC') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import foot1
globals().update({k: v for k, v in vars(foot1).items() if not k.startswith("__") and k != "SHOTS"})      # everything of foot1.py, by name
import functools
_SIDE = (('.L', 1.), ('.R', -1.))
# ---------- the whole fall is one movement: from the blow in shot 23 to the last bounce in shot 24, worked out once and kept in assets/white_fall_b.npz (python src/anim/fall_b.py bake) ----------
BAKE = os.environ.get('FALL_BAKE', ROOT + '/assets/white_fall_b.npz'); HZ = 240
HIT23 = .42                                                  # moment of the blow in shot 23
import pace                                                  # one clock for everything in shot 23: slow at the blow, normal speed at the cut
def man_clock(t):
    """Real seconds since the blow at film second t of shot 23"""
    return np.maximum(0., pace.real(t) - pace.real(HIT23))
CUT = float(man_clock(62 / FPS))                             # shot 24 goes on here: same height, same pose, same speed
# ---------- the acted body. Times: real seconds since the blow (one film frame of shot 23 is about .008 s); T0: the shoulders strike the mud ----------
MASS = [('pelvis', 'spine', 16.), ('spine', 'chest', 8.), ('chest', 'neck', 28.), ('neck', 'head', 3.), ('head', None, 8.)] + [(a + s, b + s if b else None, m) for s in ('.L', '.R') for a, b, m in (('thigh', 'shin', 12.), ('shin', 'foot', 6.5), ('foot', None, 2.), ('uarm', 'farm', 4.), ('farm', 'hand', 2.8), ('hand', None, 1.2))] + [('hand.L', None, 4.)]
def com(p):
    """Centre of mass of the man in his armour, with his shield (rows)"""
    return sum(m * (p.P[a] + (p.P[b] if b else p.point(a, (0, 0, .10 if a == 'head' else 0)))) / 2 for a, b, m in MASS) / sum(m for *_, m in MASS)
FLY = dict(vz=2.4, stay=[(0, 1), (.008, .5), (.02, .22), (.05, .12), (.10, 0), (9, 0)], lift=.020, mu=.25, q0=.10)              # speed upward out of the saddle; the part of the speed of the horse that he still has, and how long it takes to lift him; friction of the mud
def acts(T0):
    """Keys of the fall. Degrees; pitch: 0 upright, -90 flat on his back; twist: + to his left; flex, out, knee, calf: hip bent forward, thigh outward, knee bent, calf outward; arms: directions of upper arm and forearm in the chest's axes (forward, outward, up)"""
    h = lambda *q: [(T0 + a, b, 0) for a, b in q]; k_ = (T0 - .15) / .733      # the keys in the air were set for a fall of .883 s; they stretch with the real one
    A = dict(
        pitch=[(0, 13), (.010, 7), (.030, -13), (.06, -30), (.10, -47), (.15, -61), (.20, -71), (.27, -81), (.35, -90), (.44, -99), (.54, -108), (.66, -118), (.78, -126)] + h((-.05, -130), (0, -131), (.035, -128), (.075, -112), (.115, -94), (.155, -90), (.20, -91), (.28, -94), (.36, -95), (.44, -91), (.52, -86), (.62, -84.3), (3, -84.3)),
        twist=[(0, -4), (.03, 8), (.07, 13), (.14, 8), (.22, -5), (.35, -20), (.50, -32), (.65, -41), (.78, -45)] + h((-.04, -45), (0, -44), (.09, -28), (.2, 2), (.31, 10), (.44, 0), (.56, -5), (.70, -1.72), (3, -1.72)),
        yaw=[(0, 0), (.07, 3), (.2, 8), (.5, 17), (.78, 23)] + h((0, 24), (.2, 19), (.5, 8), (.85, 1.72), (3, 1.72)),
        spine=[(0, 8), (.010, -8), (.038, -42), (.052, -39), (.085, -6), (.12, 14), (.165, 16), (.24, -4), (.33, -21), (.43, -14), (.55, 8), (.67, 20), (.79, 12)] + h((-.05, 9), (0, 12), (.04, 25), (.09, 10), (.15, -10), (.23, 5), (.33, -3), (.44, 7), (.58, 1.15), (3, 1.15)),
        chest=[(0, 8), (.010, 2), (.026, -4), (.055, 8), (.10, 28), (.16, 24), (.25, -2), (.35, -20), (.46, -12), (.58, 10), (.70, 19), (.79, 14)] + h((-.05, 12), (0, 15), (.04, 27), (.09, 8), (.15, -10), (.22, 6), (.32, 0), (.45, 8), (.60, 2.86), (3, 2.86)),
        cyaw=[(0, -3.5), (.010, 16), (.026, 32), (.05, 26), (.12, 8), (.20, -12), (.30, -24), (.42, -8), (.54, 16), (.66, 10), (.78, -10)] + h((0, -14), (.1, 6), (.25, -6), (.42, 2), (.6, 0), (3, 0)),
        croll=[(0, 1.3), (.03, 10), (.1, 6), (.24, -10), (.40, 9), (.56, -6), (.72, -12)] + h((0, -8), (.08, 8), (.22, -5), (.4, 0), (3, 0)),
        neck=[(0, -12), (.012, 8), (.038, 40), (.054, 28), (.086, -20), (.115, -27), (.16, -10), (.21, 12), (.28, 4), (.36, -19), (.44, -20), (.54, 4), (.65, 20), (.78, 26)] + h((-.05, 28), (0, 28), (.03, 30), (.09, 15), (.14, 5), (.19, 11), (.245, 17), (.30, 9), (.36, -2), (.43, 11), (.51, 5), (.60, 5.73), (3, 5.73)),
        head=[(0, -14), (.012, -4), (.040, 30), (.054, 20), (.088, -24), (.12, -26), (.165, -6), (.22, 14), (.29, 0), (.37, -20), (.46, -16), (.56, 6), (.67, 20), (.78, 22)] + h((-.05, 20), (0, 18), (.03, 20), (.09, 9), (.14, 0), (.19, 5), (.245, 12), (.30, 5), (.36, -5), (.43, 7), (.51, 0), (.60, 1.15), (3, 1.15)),
        hyaw=[(0, 10), (.03, -8), (.10, 6), (.20, 22), (.32, -10), (.44, -26), (.56, 4), (.70, 20)] + h((0, 14), (.06, -8), (.16, 14), (.28, -20), (.42, -10), (.6, -20), (.85, -18.3), (3, -18.3)),
        flexR=[(0, 40), (.025, 50), (.05, 66), (.09, 80), (.155, 91), (.25, 38), (.34, 62), (.44, 98), (.52, 104), (.62, 74), (.73, 40), (.81, 46)] + h((-.05, 56), (0, 66), (.05, 88), (.10, 96), (.155, 72), (.21, 34), (.26, 6), (.33, 29), (.42, 17), (.53, 31), (.68, 33), (3, 33)),
        outR=[(0, 30), (.025, 46), (.08, 48), (.14, 28), (.22, 16), (.34, 30), (.46, 12), (.60, 30), (.74, 26)] + h((0, 20), (.2, 28), (.34, 18), (.5, 26), (.68, 29.3), (3, 29.3)),
        kneeR=[(0, 30), (.03, 32), (.07, 22), (.11, 10), (.16, 8), (.21, 42), (.28, 102), (.35, 98), (.44, 22), (.49, 5), (.575, 24), (.69, 66), (.79, 80)] + h((-.05, 68), (0, 54), (.05, 62), (.10, 54), (.155, 26), (.21, 10), (.26, 16), (.33, 54), (.42, 44), (.53, 68), (.68, 71.7), (3, 71.7)),
        flexL=[(0, 39), (.015, 46), (.035, 64), (.065, 80), (.11, 84), (.185, 98), (.29, 15), (.38, 24), (.48, 58), (.58, 88), (.66, 92), (.78, 54)] + h((-.05, 64), (0, 62), (.06, 80), (.12, 92), (.18, 82), (.24, 42), (.31, -3), (.39, 20), (.48, 4), (.62, 8.7), (3, 8.7)),
        outL=[(0, 33), (.025, 46), (.10, 50), (.16, 30), (.25, 18), (.36, 34), (.48, 22), (.62, 14), (.76, 32)] + h((0, 26), (.2, 10), (.36, 20), (.5, 13.8), (3, 13.8)),
        kneeL=[(0, 30), (.03, 30), (.06, 26), (.11, 50), (.17, 88), (.24, 94), (.34, 6), (.42, 16), (.51, 70), (.59, 100), (.67, 74), (.77, 18)] + h((-.05, 10), (0, 16), (.05, 40), (.12, 62), (.18, 48), (.24, 18), (.31, 10), (.39, 44), (.48, 26), (.62, 37.6), (3, 37.6)),
        calf=[(0, 8), (.04, 24), (.09, 32), (.15, 18), (.3, 4), (.45, 16), (.65, 4)] + h((0, 8), (.2, 4), (.6, -4.3), (3, -4.3)),
        toes=[(0, 0), (.06, -14), (.12, 6), (.20, 24), (.29, -8), (.40, 30), (.52, 4), (.64, -10), (.76, 26)] + h((0, 18), (.12, -8), (.20, 20), (.3, -10), (.4, 8), (.55, 4), (3, 4)),
        elR=[(0, (1., .06, -.04)), (.02, (.9, .35, -.10)), (.05, (.92, .42, .05)), (.09, (.96, .32, .06)), (.15, (.84, .46, .28)), (.21, (.50, .56, .66)), (.28, (-.10, .55, .83)), (.35, (-.52, .72, .45)), (.42, (-.45, .88, -.15)), (.49, (.18, .90, -.40)), (.56, (.72, .68, -.12)), (.64, (.70, .56, .44)), (.72, (.24, .66, .71)), (.80, (-.20, .72, .66))] + h((-.06, (-.32, .76, .56)), (0, (-.24, .82, .50)), (.05, (.10, .90, .30)), (.11, (.55, .78, .10)), (.18, (.62, .70, .34)), (.26, (.26, .80, .54)), (.34, (-.04, .87, .49)), (.42, (.18, .84, .51)), (.54, (.06, .85, .52)), (3, (.074, .852, .518))),
        haR=[(0, (-.6, .71, .38)), (.02, (.75, .30, .10)), (.05, (.96, .10, -.05)), (.09, (.98, -.02, .06)), (.15, (.95, .06, .28)), (.22, (.78, .14, .60)), (.30, (.30, .16, .94)), (.38, (-.25, .42, .87)), (.46, (.06, .92, .38)), (.53, (.78, .58, -.20)), (.60, (.92, .26, .28)), (.68, (.84, .20, .50)), (.76, (.28, .46, .84))] + h((-.09, (-.18, .56, .80)), (-.04, (-.28, .62, .72)), (0, (-.10, .74, .66)), (.05, (.42, .66, .60)), (.11, (.86, .42, .28)), (.18, (.90, .36, .24)), (.26, (.62, .70, .32)), (.35, (-.22, .92, .06)), (.43, (.16, .96, -.16)), (.54, (-.34, .82, -.44)), (.66, (-.369, .782, -.502)), (3, (-.369, .782, -.502))),
        elL=[(0, (.9, .15, -.4)), (.010, (.62, .30, -.62)), (.030, (.25, .72, -.50)), (.06, (.28, .92, -.05)), (.10, (.30, .88, .38)), (.17, (.05, .82, .57)), (.25, (-.15, .70, .70)), (.34, (.05, .55, .83)), (.44, (.48, .60, .64)), (.54, (.74, .66, .14)), (.64, (.58, .80, -.16)), (.74, (.26, .95, .12)), (.81, (.10, .90, .40))] + h((-.05, (.06, .86, .50)), (0, (.12, .88, .44)), (.06, (.38, .88, .22)), (.14, (.66, .74, -.02)), (.24, (.40, .76, -.50)), (.33, (.10, .64, -.76)), (.40, (.30, .58, -.75)), (.48, (.16, .48, -.86)), (.60, (.20, .42, -.88)), (3, (.2, .42, -.88))),
        haL=[(0, (.94, -.35, -.03)), (.010, (.60, -.72, .10)), (.030, (.62, -.50, .45)), (.06, (.80, .10, .56)), (.10, (.58, .42, .70)), (.17, (.22, .52, .82)), (.25, (-.04, .26, .96)), (.34, (.16, -.10, .98)), (.44, (.62, .02, .78)), (.54, (.92, .10, .36)), (.64, (.98, .14, -.05)), (.74, (.80, .58, .10)), (.81, (.52, .70, .48))] + h((-.05, (.44, .66, .60)), (0, (.46, .62, .62)), (.06, (.78, .52, .32)), (.14, (.96, .0, .22)), (.24, (.84, -.48, -.18)), (.33, (.58, -.62, -.52)), (.40, (.72, -.52, -.46)), (.48, (.50, -.66, -.56)), (.60, (.48, -.66, -.58)), (3, (.48, -.66, -.58))),
        shrug=[(0, 0), (.012, .20), (.04, .26), (.12, .16), (.24, .05), (.40, .20), (.56, .04), (.74, .18)] + h((0, .22), (.05, .26), (.12, -.05), (.3, .04), (.5, 0), (3, 0)))
    return {n: [(q[0] if len(q) == 3 or q[0] < .15 else .15 + (q[0] - .15) * k_, q[1]) for q in v] for n, v in A.items()}
LEAVE = dict(pelvis=(.005, .07), spine=(0, .032), chest=(0, .028), neck=(0, .032), head=(0, .034), **{'clav.L': (0, .015), 'clav.R': (0, .03), 'thigh.R': (.010, .085), 'shin.R': (.010, .095), 'foot.R': (.02, .10), 'thigh.L': (.015, .095), 'shin.L': (.015, .105), 'foot.L': (.02, .11), 'uarm.L': (0, .03), 'farm.L': (0, .03), 'hand.L': (0, .05), 'uarm.R': (0, .05), 'farm.R': (0, .05), 'hand.R': (0, .05)})      # when each part lets go of the way he sat
def jolt(s, t0, f, fade, a): u = np.maximum(0, s - t0); return a * np.sin(2 * np.pi * f * u) * np.exp(-u / fade)
def body(s, start, T0):
    """The pose for every moment s, still without a place in the world (pelvis in the origin)"""
    N = len(s); A = {k: spline(s, q) for k, q in acts(T0).items()}; D = {k: np.radians(v) if v.ndim == 1 and k != 'shrug' else v for k, v in A.items()}; p = Pose(WHITE, N); y = lambda a: rot('y', a); z = lambda a: rot('z', a); lie = lying(1, np.zeros(1), 0.)
    p.root(np.zeros((N, 3)), z(D['yaw']) @ y(D['pitch']) @ z(D['twist'])); p.turn('spine', y(D['spine']) @ z(D['cyaw'] * .35)); p.turn('chest', y(D['chest'] + jolt(s, T0 + .02, 11, .07, .05)) @ z(D['cyaw'] * .65) @ rot('x', D['croll'])); p.turn('neck', y(D['neck']) @ z(D['hyaw'] * .3)); p.turn('head', z(D['hyaw'] * .7) @ y(D['head']) @ rot('x', .25 * D['hyaw']))
    for q, g in _SIDE:
        k = q[1]; p.turn('clav' + q, z(-g * A['shrug'] * (1.2 if k == 'L' else .8)) @ rot('x', g * A['shrug'] * .8)); d = lambda f, o: np.stack([np.sin(f) * np.cos(o), g * np.sin(o), -np.cos(f) * np.cos(o)], -1); R = p.R['pelvis']; mv = lambda R, v: (R @ v[..., None])[..., 0]
        f, o, kn = D['flex' + k], D['out' + k], np.maximum(.06, D['knee' + k]); H = p.P['thigh' + q]; K = H + mv(R, d(f, o)) * WHITE.length('thigh' + q, 'shin' + q); C = K + mv(R, d(f - kn, D['calf'])) * WHITE.length('shin' + q, 'foot' + q); step(p, q, C, unit(K - (H + C) / 2) + .15 * mv(R, d(f + 1.2, o))); p.turn('foot' + q, y(D['toes'] + jolt(s, T0 + (.17 if k == 'R' else .21), 7, .08, .22)))
        R = p.R['chest']; G = np.array([1., g, 1.]); H = p.P['uarm' + q]; K = H + mv(R, unit(A['el' + k]) * G) * WHITE.length('uarm' + q, 'farm' + q); C = K + mv(R, unit(A['ha' + k]) * G) * WHITE.length('farm' + q, 'hand' + q); reach(p, q, C, unit(K - (H + C) / 2)); p.turn('hand' + q, rot('x', g * (.25 * np.sin(2 * np.pi * 1.6 * s) + jolt(s, T0 + .05, 8, .09, .35))))
    for b, (a, e) in LEAVE.items():                              # out of the saddle: each part at its own time
        w = ease((s - a) / (e - a)); p.L[b] = slerp(np.broadcast_to(np.asarray(start[b], float), (N, 3, 3)), p.L[b], w)
    p.fk(); sett = ease((s - T0 - .40) / .5)                     # what the keys leave open at the end is his way of lying
    for b in ('clav.L', 'clav.R', 'hand.L', 'hand.R', 'foot.L', 'foot.R', 'uarm.L', 'farm.L'): p.L[b] = slerp(p.L[b], np.broadcast_to(lie.L[b][0], (N, 3, 3)), sett)
    return p.fk()
def bake(start, to=BAKE, show=print):
    """start: White's pose at the moment of the blow (dict bone -> 3x3, 'at')"""
    N = int(2.6 * HZ) + 1; s = np.arange(N) / HZ; g = 9.81; at0 = np.asarray(start['at'], float); T0 = .83; still = lying(1, np.zeros(1), 0.); Vh = 8.6
    ramp = lambda k: np.where(k < 1, np.clip(k, 0, 1) ** 3 - np.clip(k, 0, 1) ** 4 / 2, np.maximum(k, 1) - .5)       # integral of ease
    for it in range(6):
        p = body(s, start, T0); off = com(p); c0 = at0 + off[0]; end = still.P['pelvis'][0] + off[-1]; L_ = FLY['lift']; st = np.cumsum(spline(s, FLY['stay'])) / HZ; st = st - st[0]; e_ = st[-1]
        A, B = end[0] - c0[0], end[1] - c0[1]; v = np.array([1.2, -1.5]); La = T0 * (1 + FLY['q0']) / 2      # q0: the lance has stopped him; he picks up speed along the ground while he falls, so that he strikes it moving and slides a metre
        for _ in range(60):                                     # speeds along the ground that bring him, after the slide, to where he lies
            sp = np.hypot(*v); ts = sp / (FLY['mu'] * g); T1 = La + ts / 2; v = np.array([(A - Vh * e_) / (T1 - e_), B / (T1 - .04)])
        u = np.clip(s - T0, 0, ts); a_ = np.minimum(s, T0); way = FLY['q0'] * a_ + (1 - FLY['q0']) * a_ * a_ / (2 * T0) + u - u * u / (2 * ts); r = way - st; x = c0[0] + v[0] * r + Vh * st; y = c0[1] + v[1] * (way - .04 * ease(s / .09)); hold_ = 1 - ease((s - .018) / .035); x = x + (at0[0] + Vh * s - .12 * ease(s / .05) + off[:, 0] - x) * hold_; z = c0[2] + FLY['vz'] * L_ * ramp(s / L_) - g / 2 * np.maximum(0, s - L_ * .4) ** 2 + .15 * ease((s - .010) / .065) * (1 - ease((s - .12) / .27))      # the last term: the cantle and the horse's back push him up as they pass under him
        p.root(np.stack([x, y, z], -1) - off, p.R['pelvis']); lo = low(p).min(0); i = int(np.argmax((lo < -.01) & (s > .3))); show(f'  acted fall {it}: strikes at {s[i]:.3f}, speed along the ground {v.round(2)}, slide {sp * ts / 2:.2f} m, top {z.max() - c0[2]:.2f} m at {s[z.argmax()]:.2f}, falls at {np.gradient(z)[i] * HZ:.1f} m/s')
        if abs(s[i] - T0) < .003: T0 = float(s[i]); break
        T0 = float(s[i])
    u = s - T0; hop = lambda a, d, h: h * 4 * np.clip((u - a) / d, 0, 1) * (1 - np.clip((u - a) / d, 0, 1)); sink = spline(s, [(0, .01), (T0, .01), (T0 + .035, .075), (T0 + .09, .06), (T0 + .16, .02), (T0 + .43, .045), (T0 + .5, .03), (T0 + .64, .035), (T0 + .8, .015), (4, .015)]); goal = -sink + hop(.10, .33, .134) + hop(.43, .17, .034)
    lift = np.where(u >= 0, goal - lo, 0); lift = lift + (smooth(lift, .030, HZ) - lift) * ease((u - .05) / .04); p.at = p.at + lift[:, None] * [0, 0, 1]; p.fk()
    sett = ease((u - .62) / .5); p.at = p.at + (still.at[0] - p.at) * sett[:, None]; p.fk(); limbs_up_fast(p, s, T0)
    e = p.at[-1] - still.at[0]; show('  ends', p.at[-1].round(3), 'should be', still.at[0].round(3))
    # the blows: when shoulders, head, hips, hands and feet strike
    bl = []
    for b, lim in (('hand.R', .10), ('chest', None), ('pelvis', None), ('head', None), ('foot.R', .13), ('foot.L', .19)):
        if lim is None: q = np.min([(lambda w: w[:, 2] - _hgt(w))(loc(p, b, x)) for a, x in BODY['white'] if a == b], 0); lim = .0 if b != 'head' else .05
        else: q = p.P[b][:, 2] - _hgt(p.P[b])
        v_ = -np.gradient(p.P[b][:, 2]) * HZ; on = np.where((q[1:] < lim) & (q[:-1] >= lim) & (s[1:] > T0 - .15))[0] + 1
        for n_, j in enumerate(on[:2]):                         # the first blow, and the one after the bounce
            w_ = float(v_[max(0, j - 12):j + 1].max())
            if n_ == 0 or w_ > .5: bl.append((float(s[j]), b, min(6., max(1., w_))))
    bl.sort()
    show('  blows', [(round(float(a) - CUT, 2), b, round(v_, 1)) for a, b, v_ in bl]); X = [p.P[b][int(a * HZ)] for a, b, _ in bl]; Q = {'q/' + b: quat(p.L[b]).astype(np.float32) for b in WHITE.main}
    for q in Q.values():
        for i in range(1, len(q)):
            if np.dot(q[i], q[i - 1]) < 0: q[i] = -q[i]
    np.savez(to + '.new.npz', at=p.at.astype(np.float32), hit=T0, blow_t=np.array([q[0] for q in bl]), blow_b=np.array([q[1] for q in bl]), blow_v=np.array([q[2] for q in bl]), blow_x=np.array(X), **Q); os.replace(to + '.new.npz', to); return p
def _hgt(X): return np.asarray(height(X[:, 0], X[:, 1])).reshape(-1)
def limbs_up_fast(p, s, T0):
    """No limb in the mud after the strike (limbs_up of foot1, only on the rows that need it)"""
    i = np.where(s > T0 - .12)[0]; q = Pose(WHITE, len(i)); q.L = {b: p.L[b][i].copy() for b in WHITE.main}; q.at = p.at[i].copy(); q.fk(); r = q.copy(); keep = foot1.smooth; foot1.smooth = lambda x, sec, fps=HZ: keep(x, sec, HZ)
    try: limbs_up(q)
    finally: foot1.smooth = keep
    w = ease((s[i] - T0 + .12) / .06)
    for b in WHITE.main: p.L[b][i] = slerp(r.L[b], q.L[b], w)
    return p.fk()

@functools.lru_cache(None)
def baked():
    with np.load(BAKE) as z: return {k: z[k] for k in z.files}
def falling(tau):
    """White's body at real seconds since the blow (rows): dict of local rotations and the pelvis' place"""
    D = baked(); x = np.clip(np.asarray(tau, float) * HZ, 0, len(D['at']) - 1.001); i = x.astype(int); k = (x - i)[:, None]; at = D['at'].astype(float); p = Pose(WHITE, len(x)); p.L = {b: unquat(D['q/' + b][i] * (1 - k) + D['q/' + b][i + 1] * k) for b in WHITE.main}; p.at = at[i] * (1 - k) + at[i + 1] * k; return p.fk()
DIG, SLAP = .60, .80                                         # White's lance: its butt digs in, its tip slaps down (real seconds since the blow)
def lance_fall(tau, G=None, e0=0., y0=.5):
    """White's lance after the blow (rows): Dark's shield throws its point up and back over the horse's neck to our side; it drops along the horse's flank and falls behind it, butt first. G, e0, y0: grip, elevation and yaw at the blow"""
    tau = np.asarray(tau, float); way = lambda e, y: np.stack([np.cos(e) * np.cos(y), np.cos(e) * np.sin(y), np.sin(e)], -1); z = gz(-2.6, -1.5) + .075; rest = np.array([-2.6, -1.5, z]) - .4 * way(0., .08); ec, yc = .27, -.06; b0 = rest + [.34, -.10, -.05]; G = np.array([-1.35, -1.40, 1.9]) if G is None else np.asarray(G, float); B = 1.25
    u = np.clip((tau - DIG) / (SLAP - DIG), 0, 1); e = spline(tau, [(0, e0), (.010, e0 + .10), (.026, e0 + .30), (.055, e0 + .35), (.12, .16), (.20, .07), (.35, .12), (DIG, ec)]); e = np.where(tau < DIG, e, ec * (1 - u ** 1.8) + .045 * np.maximum(0, np.sin(np.pi * np.clip((tau - SLAP) / .13, 0, 1))))
    y = np.where(tau < DIG, spline(tau, [(0, y0), (.018, y0 - .02), (.040, y0 * .60), (.068, .06), (.10, -.12), (.22, -.16), (DIG, yc)]), yc + (.08 - yc) * ease(u)); d = way(e, y)
    c0 = G + B * way(e0, y0); c1 = b0 + (B + .4) * way(ec, yc); zp = c0[2] + .33      # middle of the pole: up a little, then it falls
    cz = spline(tau, [(0, c0[2]), (.010, c0[2] + .13), (.028, zp), (.075, zp - .05), (.13, zp - .42), (.20, zp - .78), (.34, zp - 1.10), (DIG, c1[2])])
    cx = spline(tau, [(0, c0[0]), (.02, c0[0] + .10), (.06, c0[0] + .17), (.12, c0[0] + .05), (DIG, c1[0])]); cy = spline(tau, [(0, c0[1]), (.018, c0[1] - .03), (.040, c0[1] - .46), (.068, -1.62), (.10, -1.84), (.20, -1.90), (.36, -1.76), (DIG, c1[1])]); c = np.stack([cx, cy, cz], -1); s = np.clip((tau - DIG) / .24, 0, 1); b = b0 + (rest - b0) * (1 - (1 - s) ** 2)[:, None]
    return mat4(frame_from(d, np.array([-.3, 0, 1.])), np.where((tau < DIG)[:, None], c - B * d, b + .4 * d))
def white24(T):
    s, F = T.t, T.F; D = baked(); HB = float(D['hit']) - CUT; HITS['chest'] = HB; BLOWS[:] = [(float(t) - CUT, str(b), float(v), x) for t, b, v, x in zip(D['blow_t'], D['blow_b'], D['blow_v'], D['blow_x']) if t > CUT]; still = lying(F, np.zeros(F), 0.); end = lying(F, s - .2, key(s, [(.75, 0), (1.2, 2.2), (2.1, 1.)]))
    p = falling(s + CUT); br = lambda b: np.swapaxes(still.L[b], -1, -2) @ end.L[b]                      # breathing, on top of the body's own movement
    for b in ('spine', 'chest', 'head'): p.L[b] = p.L[b] @ br(b)
    w_ = ease((s - HB - .58) / .45)                              # when the slide is over he lies as shot 26 finds him
    for b in WHITE.main: p.L[b] = slerp(p.L[b], end.L[b], w_)
    p.at = p.at + (end.at - p.at) * w_[:, None]; up_ = spline(s, [(-1, 0), (1.22, 0), (1.42, .55), (1.58, 1.), (1.68, .82), (1.76, .9), (1.86, .25), (1.92, -.06), (1.98, .05), (2.06, 0), (4, 0)])      # dazed: one breath, one weak try to lift the head; it trembles and drops back
    p.L['spine'] = p.L['spine'] @ rot('y', .035 * up_); p.L['chest'] = p.L['chest'] @ rot('y', .05 * up_); p.L['neck'] = p.L['neck'] @ rot('y', .26 * up_); p.L['head'] = p.L['head'] @ rot('y', .20 * up_ + .016 * np.sin(2 * np.pi * 6.5 * s) * np.maximum(0, up_)) @ rot('z', .16 * up_); p.L['clav.R'] = p.L['clav.R'] @ rot('x', -.05 * up_); p.fk()
    curl(p, '.R', key(s, [(0, .25), (HB + .08, .05), (HB + .45, .38), (1.2, .35), (1.5, .62), (1.8, .5), (2.1, .35), (4, .35)])); curl(p, '.L', 1.); limbs_up(p)
    for _ in range(4):                                           # the shield's edge goes no deeper into the mud than a hand's breadth
        M = shield(p); e = np.min([(lambda x: x[:, 2] - np.array([gz(*v[:2]) for v in x]))(M[:, :3, 3] + M[:, :3, 1] * y + M[:, :3, 2] * z) for y, z in ((-.24, .36), (.24, .36), (0, -.55), (-.25, 0), (.25, 0), (-.17, -.3), (.17, -.3))], 0); up = np.maximum(0, -.05 - e) * (s > .1); up = np.maximum(up, smooth(up, .05))
        if up.max() < .01: break
        RH = p.R['hand.L'].copy(); po = hinge(p, 'hand.L'); reach(p, '.L', p.P['hand.L'] + up[:, None] * [0, 0, .8], po); p.world('hand.L', RH)
    return p
def s24(T):
    from horse_motion import saddle, stirrup
    AHEAD = .60; h = T.poses['whiteHorse']; h.at = h.at + [AHEAD, 0, 0]; T.actor('whiteHorse', h.fk())      # his horse has shot away from under him (see freed in flight_b.py)
    for q in T.events:
        if q.get('actor') == 'whiteHorse': q['pos'][0] = round(q['pos'][0] + AHEAD, 3)
    s, F = T.t, T.F; p = white24(T); T.actor('white', p); M = shield(p)
    B0 = HITS['chest']; T.prop('shield_w', M); T.par('white', 'mud', key(s, [(B0 - .01, 0), (B0 + .07, .30), (B0 + .37, .55), (B0 + .46, .85), (B0 + .95, 1.)])); at = lambda b, t: p.P[b][min(F - 1, int(round(t * FPS)) + 1)]; seen = set()
    for t, b, v, x in BLOWS:                                     # every blow of the falling body: mud, splash and sound at its own moment
        if t > 1.6 or (b in seen and v < .9): continue
        k = min(2., .32 * v); new = b not in seen; seen.add(b)
        if b == 'chest' and new: T.event(t, 'fall', at('chest', t) * [1, 1, 0], 2., actor='white')
        elif b == 'chest': T.event(t, 'land', at('chest', t) * [1, 1, 0], min(1.2, .6 * v), actor='white', part='hips')      # the second blow, after the bounce
        elif b == 'head': T.event(t, 'clang', at('head', t), min(.9, max(.55 if new else .2, .15 * v)), actor='white')
        elif b[:4] in ('foot', 'hand') or b == 'pelvis': T.event(t, 'land', at(b, t) * [1, 1, 0], min(1.3, .22 * v), actor='white', part={'foot': 'heel', 'hand': 'hand', 'pelv': 'hips'}[b[:4]])
        T.event(t + .01, 'armour', at(b if b in p.P else 'chest', t), k * (1. if new else .6), actor='white')
    for t, v, b in ((B0 + .30, .7, 'chest'), (B0 + .62, .35, 'hand.R'), (1.88, .3, 'head')): T.event(t, 'armour', at(b, t), v, actor='white')
    for t in (1.0,): T.event(t, 'breath', at('head', t), 1., actor='white')
    T.prop('lance_w#2', lance_fall(s + CUT)); L = T.d['p/lance_w#2']; T.event(max(0., SLAP - CUT), 'land', lance_fall(np.array([SLAP]))[0] @ np.array([2.7, 0, 0, 1.]) @ np.eye(4)[:, :3], .5, prop='lance_w#2')
    # Dark: rides on, opens his hand and lets the broken lance go
    h = T.poses['darkHorse']; S = saddle(h); ps, Rs = S[:, :3, 3], S[:, :3, :3]; d = Pose(DARK, F); up = smooth(np.gradient(np.gradient(ps[:, 2])) * FPS * FPS, .03) / 9.81; seat = slerp(Rs, np.broadcast_to(rot('z', np.pi), Rs.shape), np.full(F, .5)); d.root(ps + [0, 0, .03], seat @ rot('y', .05)); q = np.clip(np.roll(up, 1), -1.2, 1.2)
    d.turn('spine', rot('y', .05 + .05 * q)); d.turn('chest', rot('y', .07 + .09 * np.roll(q, 1)) @ rot('z', .12 * key(s, [(0, 0), (.5, 1)]))); d.turn('neck', rot('y', -.05 - .05 * np.roll(q, 2)) @ rot('z', .3 * key(s, [(.05, 0), (.5, 1)]))); d.turn('head', rot('z', .75 * key(s, [(.05, 0), (.5, 1), (2.2, .8)])) @ rot('y', .10 * key(s, [(.05, 0), (.5, 1)])))
    for g, sg in (('.L', 1), ('.R', -1)): R = seat @ rot('z', sg * .13) @ rot('y', -.20); o = d.sk.rest['toe' + g] - d.sk.rest['foot' + g]; step(d, g, stirrup(h, g) - R @ (o * [1, 1, .6]), R @ np.array([1, sg * .85, .12])); d.world('foot' + g, R)
    LET = .17; cl = lambda pts: d.P['chest'] + (d.R['chest'] @ (spline(s, pts) - d.sk.rest['chest'])[..., None])[..., 0]; reach(d, '.R', cl([(0, (.22, -.44, 1.28)), (LET, (.10, -.66, 1.34)), (.36, (-.05, -.72, 1.20)), (.7, (.22, -.50, 1.12)), (2.3, (.26, -.46, 1.12))]), d.R['chest'] @ np.array([-.6, -.8, -.4])); aim = spline(s, [(0, (1, .10, .02)), (LET, (.92, -.30, -.06)), (.5, (.85, .1, .3)), (2.4, (.85, .1, .3))]); aim_hand(d, '.R', (d.R['chest'] @ unit(aim)[..., None])[..., 0], .55); curl(d, '.R', key(s, [(LET - .05, 1), (LET + .03, .15), (.5, .5), (2.4, .6)]))
    reach(d, '.L', ps + (Rs @ np.array([.40, .10, .28])), d.R['chest'] @ np.array([-.4, .8, -.6])); curl(d, '.L', 1.); T.actor('dark', d); T.prop('shield_d', shield(d)); held = in_hand(d, '.R', .55); T.prop('stub_d', held, s < LET)
    j = int(np.searchsorted(s, LET)); M0 = held[j]; rest = [m for m in staged(24, 'stubD') if m is not None][-1]; R1 = rest[:3, :3] / np.linalg.norm(rest[:3, :3], axis=0); P1 = rest[:3, 3]; tf = .56; u = np.clip((s - s[j]) / tf, 0, 1); pos = M0[:3, 3] + (P1 - M0[:3, 3]) * (1 - (1 - u) ** 1.25)[:, None]; vz = (P1[2] - M0[2, 3] + 4.905 * tf * tf) / tf; tq = np.clip(s - s[j], 0, tf); pos[:, 2] = M0[2, 3] + vz * tq - 4.905 * tq ** 2; after = s - s[j] - tf; pos[:, 2] += .12 * np.maximum(0, np.sin(np.pi * np.clip(after / .22, 0, 1))) * (after > 0)
    T.prop('stub_d#2', mat4(slerp(np.broadcast_to(M0[:3, :3], (F, 3, 3)), np.broadcast_to(R1, (F, 3, 3)), ease(u) * .85 + .15 * u) @ rot('y', .5 * np.sin(np.pi * u)), pos), s >= s[j]); T.event(s[j], 'throw', M0[:3, 3], .5, actor='dark'); T.event(s[j] + tf, 'fall', P1, .3, prop='stub_d#2')
SHOTS = {24: s24}
if __name__ == '__main__':                                      # works the fall out again, from the rider as he sits at the moment of the blow
    import tracks, first, horse_motion, charge
    T = tracks.Tracks(23); first.shot_first(23, T); [T.actor(h, *horse_motion.horse(23, h)[:2]) for h in ('whiteHorse', 'darkHorse')]; import flight_b; bake(flight_b.rider_at_hit(T))
