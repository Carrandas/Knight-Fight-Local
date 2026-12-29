"""Shot 23: the second hit. White misses, is struck and torn out of the saddle. His fall is one movement through 23 and 24: fall.py works it out (weights, gravity, mud); here it is only joined to the rider."""
import sys, os
sys.path.insert(0, os.environ.get('KF_SRC') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import charge, fall
globals().update({k: v for k, v in vars(charge).items() if not k.startswith("__") and k != "SHOTS"})      # everything of charge.py, by name
WHERE = dict(white=(.24, .36), dark=(-.01, .16))
def at_blow(tau, R):
    """Rotations R (rows) at the moment of the blow"""
    i = int(np.searchsorted(tau, HIT)) - 1; return slerp(R[i], R[i + 1], np.array((HIT - tau[i]) / (tau[i + 1] - tau[i])))
def rider_at_hit(T, tg=None):
    """How White sits at the moment of the blow, before it does anything"""
    a = struck(T, 'white', (tg or targets(T, WHERE))['white'], np.zeros(T.F), 1.); return dict({b: at_blow(a.tau, a.p.L[b]) for b in a.sk.main}, at=at_hit(a.tau, a.p.at))
def s23(T):
    tau = real(23); t = T.t; k = (t - HIT) * FPS; u = np.maximum(0, k); whole = t < HIT; F = T.F; gone = 2.6; I = np.eye(3)      # u, gone: film frames since the blow; gone: White's hand loses the lance
    horse_again(T, 'whiteHorse', None, staggered(1.15, .90, .30, 8.)); horse_again(T, 'darkHorse', None, staggered(.4, .45)); tg = targets(T, WHERE)
    d = struck(T, 'dark', tg['dark'], u * 1.2, .72, free=(.34, -.46, .20)); back = ease((u - 24) / 26.); d.p.add('chest', rot('z', .10 * back)); d.p.add('neck', rot('z', .28 * back)); d.p.add('head', rot('z', .55 * ease((u - 20) / 24.)) @ rot('y', .10 * back)); d.right(d.G, d.d, pole=(-.4, -.95, -.45)).left().done()      # Dark rides through the blow and looks round at him
    act = rider_at_hit(T, tg); a = struck(T, 'white', tg['white'], u, 1.); seat = a.p; m = fall.man_clock(t); f = fall.falling(m); f0 = fall.falling(np.zeros(1)); p = seat.copy(); fly = u > 0; w = ease(m / .10)      # what the rider of today differs from the one the fall was worked out for fades away
    for b in p.sk.main: p.L[b] = np.where(fly[:, None, None], f.L[b] @ slerp(np.broadcast_to(f0.L[b][0].T @ act[b], (F, 3, 3)), I, w), seat.L[b])
    p.root(np.where(fly[:, None], f.at + (act['at'] - f0.at[0]) * (1 - w)[:, None], seat.at)); a.p = p; a.Rc = p.R['chest']
    kick = spline(u, [(0, 0), (1, .40), (2.4, 1), (4, 1.02), (8, .85), (17, .38), (28, 0), (99, 0)]); p.add('spine', rot('y', -.22 * kick)); p.add('chest', rot('z', .20 * kick) @ rot('y', -.42 * kick)); p.add('neck', rot('y', .26 * kick)); p.add('head', rot('y', .16 * spline(u, [(0, 0), (2, 1), (5, .6), (10, -.5), (18, 0), (99, 0)])))      # the first jolt goes through him faster than the body as a whole can follow
    # the shield is driven against his chest, then the arm flings it out
    b, sh, ln = thrown(u, 1.); a.cv = a.cv * (u <= 0)[:, None]; a.el = a.el * (u <= 0); a.press = a.press * (1 - ease(u / 5.)); a.shield(at=SH['white']['at'], yaw=SH['white']['yaw'] + sh['yaw'], pitch=-.08 + sh['pitch'], roll=sh['roll'], off=sh['off']); wl = 1 - ease((u - 2.) / 8.); hold(p, '.L', a.M[:, :3, 3], a.M[:, :3, 2], mv(a.Rc, V(-.25, 1, -.3) + 0 * u[:, None]), w=wl); fist(p, '.L')
    M2 = mocap.shield(p); q = ease((u - 2.) / 10.); a.M = mat4(slerp(a.M[:, :3, :3], M2[:, :3, :3], q), a.M[:, :3, 3] + (M2[:, :3, 3] - a.M[:, :3, 3]) * q[:, None]); T.prop('shield_w', a.M)
    # his own lance glances off the edge of Dark's shield, is knocked up and out of his hand, and falls behind him
    e, y = approach(a, tg['white'], .035, (.03, .64)); di = aim(e, y); Gr = a.grip(di, tg['white'][2] + 0 * u, 1.); L = mat4(frame_from(di, vec((0, 0, 1), F) + V(-.6, 0, 0)), Gr); L = np.where(fly[:, None, None], fall.lance_fall(m, at_hit(tau, Gr), at_hit(tau, e), at_hit(tau, y)), L); held = u < gone; wr = np.where(held, 1., 1 - ease((u - gone + .7) / 10.)); hd = u + 0.
    out = hold(p, '.R', L[:, :3, 3], L[:, :3, 0], mv(a.Rc, np.stack([-.4 + 0 * u, -.95 + 0 * u, -.38 + 0 * u], -1)), .85, w=wr); open_ = 1 - .8 * ease((u - gone + .5) / 4.)
    way = spline(u, [(0, (.45, -.40, .10)), (3, (.45, -.48, .12)), (8, (.34, -.72, .22)), (14, (.10, -.80, .30)), (21, (.02, -.74, .46)), (30, (.20, -.62, .60)), (99, (.20, -.62, .60))]); p.ik('uarm.R', 'farm.R', 'hand.R', p.P['chest'] + mv(a.Rc, way), mv(a.Rc, V(-.6, -.1, -.7) + 0 * way), ease((u - gone) / 6.) * (1 - ease((u - 17) / 17.)))      # the empty arm is flung out to the side
    for b_, z in dict(fing1=1.15, fing2=1.35, fing3=.8).items(): p.turn(b_ + '.R', rot('x', z * open_))
    p.turn('thumb1.R', rot('x', -.5 * open_) @ rot('z', .35 * open_)); a.L = L; a.G, a.d, a.outR, a.outL = L[:, :3, 3], L[:, :3, 0], out * held, 0 * u; a.done(); T.prop('lance_w', L, held); T.prop('lance_w#2', L, ~held); lances(T, d, whole, ~whole)
    if 'v/stub_w' in T.d: T.prop('stub_w', a.L, False)
    check(T, d, a, '23'); check(T, a, d, '23'); hp = tg['dark'][3] @ d.H.T; mp = tg['white'][3]; dd = [round(float(x), 3) for x in d.d[11] @ d.H.T]; T.event(HIT, 'hit', hp, 1.5, actor='dark', dir=dd); T.event(HIT, 'splinter', hp, 1.4, actor='dark', dir=dd); T.event(HIT, 'clang', mp, .4, actor='white'); T.event(HIT + .1, 'armour', p.P['chest'][13], 1.6, actor='white'); T.event(HIT + .12, 'breath', p.P['head'][14], 1.2, actor='white', out=True); T.event(HIT + gone / FPS, 'armour', p.P['hand.R'][int(12 + gone)], .4, actor='white')
SHOTS = {23: s23}
