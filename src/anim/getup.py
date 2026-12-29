"""Shot 27: White rolls over, heaves himself up out of the mud onto one knee, finds no sword and looks up at the royal box."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import foot1
globals().update({k: v for k, v in vars(foot1).items() if not k.startswith("__") and k != "SHOTS"})      # everything of foot1.py, by name
START = -.32                                                # where his pelvis lies: the left foot then only has to be dragged in a hand's breadth
H0 = H1 = (-.47, -3.06)                                     # the right hand in the mud: stands where it was planted until the weight is over the foot
def trunk_R(up, fwd):
    """Rotation with the trunk's own axis along `up` and the chest facing as near to `fwd` as possible"""
    z = unit(up); y = unit(np.cross(z, fwd)); return np.stack([np.cross(y, z), y, z], -1)
def rspline(t, pts):
    """Flows through rotations (moment, R)"""
    q = quat(np.array([p[1] for p in pts], float))
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0: q[i] = -q[i]
    return unquat(spline(t, [(p[0], v) for p, v in zip(pts, q)]))
# body clock and right-hand clock (real moment, moment in the keys): rolls, plants the hand, pushes, trembles, gives way (.62-.80), hangs there and draws the foot in (.80-1.14), then one long heave over the foot (1.14-2.08), sways, gropes for the sword
SLOW = [(-.05, -.05), (.09, .11), (.23, .28), (.37, .38), (.49, .455), (.57, .475), (.68, .53), (.80, .60), (.90, .665), (1.01, .75), (1.14, .86), (1.30, .97), (1.46, 1.07), (1.62, 1.165), (1.78, 1.27), (1.96, 1.40), (2.13, 1.55), (2.28, 1.71), (2.46, 1.90)]
SLOWH = [(-.05, -.05), (.09, .12), (.32, .34), (.56, .45), (.80, .60), (1.04, .72), (1.34, .90), (1.52, 1.06), (1.80, 1.32), (1.96, 1.55), (2.10, 1.79), (2.24, 1.89), (2.46, 1.95)]
SLOWN = SLOW[:-4] + [(1.94, 1.48), (2.00, 1.68), (2.06, 1.88), (2.16, 2.06), (2.28, 2.20), (2.46, 2.32)]      # the helmet: looks where the hand pats, then up at the royal box
HIP = [(.90, .228), (1.00, .243), (1.12, .265), (1.24, .295), (1.36, .332), (1.48, .376), (1.60, .424), (1.72, .472), (1.84, .516), (1.96, .551), (2.08, .576), (2.18, .586), (2.28, .584), (2.46, .574)]      # height of the hips while he comes up: slow, slowest at both ends, and a little too far
VAULT = [(1.30, (-.455, .035)), (1.42, (-.432, .012)), (1.54, (-.400, .004)), (1.66, (-.355, .008)), (1.78, (-.292, .018)), (1.90, (-.208, .03)), (2.02, (-.116, .042)), (2.13, (-.040, .05)), (2.23, (.012, .054)), (2.33, (.026, .056)), (2.46, (.012, .05))]      # hips (right joint) from the right knee, seen from above
def white27(T):
    """Keyed by hand (axes of hips and chest, places of hands and feet), then the hips give way so that whatever carries him stands still. Real moments: 0-.3 rolls onto his side and plants the hand; .35-.57 pushes, the arm trembles; .57-.76 it gives way, he sinks back; .8-1.1 hangs there, draws the left foot in; 1.0-2.1 one long heave over foot and knee, the hand leaves the mud about 1.4; 2.1-2.3 a little too far, sways, gropes for the sword that is not there"""
    r = T.t; s = spline(r, SLOW); sh = spline(r, SLOWH); F = T.F; one = np.ones((F, 1)); dg = np.radians; end = kneel(F); KN = end.P['shin.R'][0].copy(); FT = end.P['foot.L'][0].copy(); a = lying(F, s, LX=START); a0 = lying(F, s, breath=0., LX=START); W = WHITE
    mix = lambda a, b, k: a + (b - a) * np.reshape(k, (-1, 1)); L1, L2 = W.length('thigh.R', 'shin.R'), W.length('shin.R', 'foot.R')
    # ---- the trunk: (moment, axis from hips to shoulders, where the front looks)
    hipR = rspline(s, [(-.05, a0.R['pelvis'][0]), (.07, trunk_R((-1, -.03, .01), (0, -.16, 1))), (.27, trunk_R((-.98, -.06, .14), (.06, -.76, .64))), (.44, trunk_R((-.72, -.18, .67), (.42, -.78, .44))), (.54, trunk_R((-.93, -.18, .32), (.18, -.80, .58))), (.76, trunk_R((-.70, -.24, .67), (.50, -.72, .42))), (.96, trunk_R((-.38, -.42, .82), (.76, -.58, .10))), (1.12, trunk_R((-.06, -.36, .93), (.88, -.42, -.12))), (1.29, trunk_R((.17, -.20, .96), (.94, -.24, -.22))), (1.46, trunk_R((.22, -.03, .97), (.94, -.26, -.22))), (1.61, trunk_R((.12, .04, .99), (.92, -.38, -.12))), (1.78, trunk_R((.17, .05, .98), (.91, -.40, -.17))), (2.02, trunk_R((.10, .02, 1), (.97, -.24, -.1))), (2.45, end.R['pelvis'][0])])
    chR = rspline(s, [(-.05, a0.R['chest'][0]), (.09, trunk_R((-.98, -.04, .17), (.15, -.22, .97))), (.17, trunk_R((-.98, -.08, .15), (.13, -.45, .88))), (.30, trunk_R((-.90, -.16, .42), (.25, -.84, .48))), (.46, trunk_R((-.36, -.30, .88), (.72, -.64, .24))), (.58, trunk_R((-.86, -.46, .22), (.24, -.86, .40))), (.66, trunk_R((-.82, -.47, .33), (.32, -.84, .36))), (.82, trunk_R((-.44, -.54, .72), (.74, -.64, .08))), (.96, trunk_R((-.16, -.64, .75), (.86, -.50, -.22))), (1.10, trunk_R((.30, -.58, .70), (.78, -.34, -.62))), (1.28, trunk_R((.66, -.36, .64), (.66, -.16, -.76))), (1.42, trunk_R((.72, -.12, .66), (.66, -.14, -.74))), (1.58, trunk_R((.54, .03, .84), (.80, -.30, -.50))), (1.71, trunk_R((.44, .19, .88), (.84, -.38, -.35))), (1.83, trunk_R((.31, .17, .93), (.87, -.42, -.25))), (1.94, trunk_R((.36, .06, .93), (.90, -.28, -.35))), (2.14, trunk_R((.15, .01, .99), (.96, .20, -.14))), (2.30, trunk_R((.12, -.03, .99), (.94, .30, -.12))), (2.45, trunk_R((.16, .02, .99), (.93, .32, -.15)))])
    pos = spline(s, [(-.05, (START, -2.6, .19)), (.10, (START, -2.605, .19)), (.27, (START + .015, -2.65, .195)), (.45, (START + .04, -2.67, .262)), (.57, (START, -2.68, .19)), (.66, (START, -2.68, .195)), (.76, (-.29, -2.675, .24)), (.88, (-.30, -2.70, .28)), (1.00, (-.275, -2.72, .345)), (1.12, (-.205, -2.70, .435)), (1.27, (-.09, -2.665, .525)), (1.44, (.025, -2.625, .565)), (1.60, (.015, -2.60, .555)), (1.78, (.035, -2.61, .565)), (2.0, (.02, -2.595, .575)), (2.45, tuple(end.at[0]))]); shake = (key(r, [(.32, 0), (.46, 2.4), (.59, 3.), (.72, .3), (.95, .2), (1.2, 1.5), (1.5, 1.5), (1.7, .3), (2.4, .2)])) * np.sin(2 * np.pi * 7.3 * r); pos = pos + np.stack([.014 * noise(r, 3, 1.2), .026 * noise(r, 8, 1.1), 0 * s], -1) * key(r, [(1.4, 0), (1.62, 1), (2.15, 1), (2.46, .25)])[:, None]
    pos[:, 2] += .0022 * shake; p = Pose(W, F); p.root(pos, hipR); spR = slerp(hipR, chR, np.full(F, .5)); p.world('spine', spR); p.world('chest', chR)
    pant = key(r, [(-.05, .35), (.5, .5), (1.15, .3), (1.60, .4), (1.78, 1.3), (2.05, 1.3), (2.42, .8)]) * np.sin(2 * np.pi * (1.75 * r + .03 * np.sin(4 * r) + .12))
    p.add('spine', rot('y', -.012 * pant)); p.add('chest', rot('y', -.040 * pant + .016 * shake))
    # ---- helmet: turn, nod, tilt against the chest (degrees); heavy, so it comes late and overshoots
    hd = spline(spline(r, SLOWN), [(-.05, (-18, 7, 0)), (.02, (-16, 12, 0)), (.11, (-8, 42, 0)), (.20, (-26, 4, 4)), (.31, (-20, 14, 0)), (.44, (-8, 28, -4)), (.53, (-6, 14, -5)), (.62, (-14, 48, 7)), (.73, (-10, 26, 0)), (.89, (-8, 42, 6)), (1.05, (-5, 32, 6)), (1.21, (-2, 22, 4)), (1.40, (4, 14, 2)), (1.56, (12, 24, -2)), (1.70, (35, 34, 5)), (1.79, (40, 27, 5)), (1.88, (33, 37, 2)), (1.97, (44, 26, 0)), (2.18, (70, -8, -4)), (2.33, (75, -15, -4)), (2.45, (73, -12, -3))]); hd = spring(hd, 4.2, .55)
    p.turn('neck', rot('z', dg(hd[:, 0] * .4)) @ rot('y', dg(hd[:, 1] * .4 + .9 * pant + 1.2 * shake))); p.turn('head', rot('z', dg(hd[:, 0] * .6)) @ rot('y', dg(hd[:, 1] * .6 + .6 * pant)) @ rot('x', dg(hd[:, 2])))
    # ---- shoulders: pushed up into the neck by the arm that carries, dropping after each push
    load = spline(s, [(.16, 0), (.35, .8), (.47, 1), (.57, .1), (.66, .9), (.95, 1.1), (1.10, .4), (1.26, 0), (2.4, 0)]); sag = spring(key(s, [(.44, 0), (.57, 1), (.72, 0), (1.2, 0), (1.42, 1), (1.65, .3), (2.4, .1)]), 3, .4); gr = key(s, [(1.22, 0), (1.54, 1), (1.88, .9), (2.12, 0)])
    p.turn('clav.R', rot('x', -.26 * load + .10 * sag - .05 * pant) @ rot('z', .50 * gr)); p.turn('clav.L', rot('x', -.10 * sag + .05 * pant))
    # ---- contacts
    G = lambda x, y, h: np.array([x, y, h + gz(x, y)]); kp = spline(s, [(-.05, a0.P['shin.R'][0]), (.08, a0.P['shin.R'][0] + [0, -.01, -.03]), (.31, G(START + .40, -3.03, .12)), (.60, G(.03, -2.99, .09)), (.82, G(.015, -2.93, .08)), (1.02, KN + [0, -.05, 0]), (1.16, KN), (2.45, KN)]); down = ease((s - .72) / .26)
    kd = spline(s, [(-.05, unit(a0.P['foot.R'][0] - a0.P['shin.R'][0])), (.10, unit((.80, .16, -.55))), (.31, unit((.90, .42, -.06))), (.54, unit((.80, .60, .0))), (.74, unit((.50, .86, .02))), (.92, unit((.0, .99, .04))), (1.04, unit((-.62, .78, .08))), (1.19, unit((-.96, .30, .17))), (1.32, unit(end.P['foot.R'][0] - KN)), (2.45, unit(end.P['foot.R'][0] - KN))]); kd = unit(kd)
    slip = ease((sh - .47) / .13); hz = np.array([gz(*H0), gz(*H1)]) + .052; hold = np.stack([H0[0] + (H1[0] - H0[0]) * slip, H0[1] + (H1[1] - H0[1]) * slip, hz[0] + (hz[1] - hz[0]) * slip - .012 * np.sin(np.pi * slip)], -1); ON, OFF = .34, 1.06; peel = ease((sh - .90) / .15); hold = hold + peel[:, None] * [.02, -.035, .095]
    kf = ease((r - .74) / .40); fl0 = a0.P['foot.L'][0]; skid = key(s, [(.05, 0), (.30, .03), (.5, 0)]); fl = mix(fl0 * one, FT, kf) + skid[:, None] * [1, .3, 0]; fl[:, 2] += .035 * np.sin(np.pi * kf) ** 2
    dz = np.zeros((F, 3)); hand_w = ease((sh - ON + .12) / .12) * ease((OFF + .02 - sh) / .16)
    for _ in range(30):                                     # the hips move as little as needed so that hand, knee and foot can stay where they stand and no armour sinks in
        d = p.P['uarm.R'] - hold; n = np.linalg.norm(d, axis=1); c = -unit(d) * (np.maximum(0, n - .553) * hand_w)[:, None]
        d = p.P['thigh.L'] - fl; n = np.linalg.norm(d, axis=1); c += -unit(d) * np.maximum(0, n - .90)[:, None]
        d = p.P['thigh.R'] - kp; n = np.linalg.norm(d, axis=1); c += -unit(d) * ((n - L1) * down)[:, None]
        c[:, 2] += np.maximum(0, -(low(p).min(0) + .02)); p.at = p.at + c * .6; p.fk(); dz += c * .6
    p.at = p.at - dz + smooth(dz, .05); p.fk()
    for _ in range(3): d = p.P['thigh.R'] - kp; n = np.linalg.norm(d, axis=1); p.at = p.at - unit(d) * ((n - L1) * down)[:, None]; p.fk()
    zw_ = ease((r - .90) / .12); p.at = p.at + ((spline(r, HIP) - p.at[:, 2]) * zw_)[:, None] * [0, 0, 1]; p.fk()
    for _ in range(4): d = p.P['thigh.R'] - kp; h_ = np.linalg.norm(d[:, :2], axis=1); p.at[:, :2] -= d[:, :2] / h_[:, None] * ((h_ - np.sqrt(np.maximum(1e-4, L1 ** 2 - d[:, 2] ** 2))) * down)[:, None]; p.fk()
    ox, oy = spline(r, VAULT).T; vault = kp + np.stack([ox, oy, np.sqrt(L1 ** 2 - ox ** 2 - oy ** 2)], -1) - p.P['thigh.R']; p.at = p.at + vault * ease((r - 1.34) / .22)[:, None]; p.fk()      # from here on the hips swing up over the standing knee like a ladder being raised
    # ---- right leg: the knee falls out to the ground, drags in; the shin sweeps back under the lifted hips
    K = p.P['thigh.R'] + unit(kp - p.P['thigh.R']) * L1; fr = K + kd * L2; fr[:, 2] = np.maximum(fr[:, 2], .085 + np.array([gz(*v[:2]) for v in fr])); u = unit(fr - p.P['thigh.R']); po = K - p.P['thigh.R']; po = po - np.sum(po * u, -1, keepdims=True) * u; step(p, '.R', fr, unit(po))
    side = np.broadcast_to(rot('z', -.5) @ rot('x', 1.15) @ rot('y', -.5), (F, 3, 3)); w1, w2 = ease(s / .35), ease((s - .72) / .44); lay = p.R['shin.R'] @ rot('y', .75); joint(p, 'foot.R', slerp(slerp(a0.R['foot.R'], lay, w1), end.R['foot.R'], w2), .95, .5); p.turn('toe.R', slerp(np.eye(3), end.L['toe.R'], w2))
    # ---- left leg: heel drags in, the sole comes down, the knee rises
    step(p, '.L', fl, mix(unit([.25, .25, .9]) * one, [1, .12, .1], ease((s - .75) / .5))); joint(p, 'foot.L', slerp(a0.R['foot.L'], end.R['foot.L'], ease((r - .80) / .34)), .85, .5)
    # ---- right hand
    st = a.P['hand.R']; k = ease((sh - .06) / (ON - .06)); h = mix(st, hold, k); h[:, 2] += .10 * np.sin(np.pi * k) ** 1.2
    A, B2, C_ = loc(p, 'pelvis', (.278, .03, 1.235)), loc(p, 'pelvis', (.252, .125, 1.215)), loc(p, 'pelvis', (.20, -.31, 1.00)); out = p.R['pelvis'] @ np.array([.13, -.09, .07])
    t1, t2 = 1.55, 1.79; fly = spline(sh, [(OFF, (0, 0, 0)), (1.15, (.12, .10, .20)), (1.27, (.40, .30, .52)), (1.42, (.78, .68, .84)), (t1, (1, 1, 1)), (2.5, (1, 1, 1))]); h2 = hold + (A - hold) * fly; h2 = h2 + (key(sh, [(OFF, 0), (1.32, 1), (t1, 0)])[:, None]) * np.array([.05, -.04, .06]); h2 = mix(h2, B2, ease((sh - t1 - .06) / (t2 - t1 - .06))); h2 += out * key(sh, [(t1 - .1, 0), (t1 + .10, .55), (t2, 0), (t2 + .05, 0)])[:, None]
    h2 = mix(h2, C_, ease((sh - 1.93) / .45)); h = np.where((sh > OFF)[:, None], h2, h); el = mix(mix(np.array([-.92, -.10, .0]) * one, np.array([-.85, -.45, .25]) * one, ease((sh - .4) / .4)), p.R['chest'] @ np.array([.10, -1, .05]), ease((sh - OFF) / .25)); el = mix(el, np.array([-.35, -1, -.15]) * one, ease((sh - 1.92) / .4))
    reach(p, '.R', h, el); flatR = np.broadcast_to(rot((.50, .85, 0), .10) @ palm_down((.85, -.50)), (F, 3, 3)); acr = p.R['farm.R'] @ rot('x', .25); joint(p, 'hand.R', slerp(slerp(a0.R['hand.R'], flatR, ease((sh - .10) / .28)), acr, ease((sh - OFF) / .22)), 1.2, .8, .6)
    curl(p, '.R', key(sh, [(-.05, .35), (.12, .45), (.36, .05), (.55, .12), (.63, .45), (.9, .30), (1.13, .22), (1.3, .35), (1.46, .12), (t1 + .06, .95), (t1 + .13, .3), (t2 - .02, .15), (t2 + .07, 1.0), (t2 + .13, .75), (t2 + .17, .9), (2.05, .7), (2.3, .3), (2.45, .33)]))
    # ---- left arm with the shield: lies on his flank, slides off, its edge drops into the mud, dragged up again
    lyL = p.P['chest'] + p.R['chest'] @ (a0.R['chest'][0].T @ (a0.P['hand.L'][0] - a0.P['chest'][0])); carry = loc(p, 'chest', (.27, .40, 1.20)); carry = carry[-1] + (carry - carry[-1]) * [.25, .1, .5] + [0, .02, 0]
    mud = spline(s, [(-.05, (-.42, -2.30, .48)), (.18, (-.42, -2.24, .56)), (.36, (-.45, -2.16, .40)), (.50, (-.38, -2.11, .345)), (.78, (-.22, -2.11, .28)), (1.00, (-.10, -2.05, .31)), (1.2, (.06, -2.02, .56)), (1.45, (.2, -2.10, .7)), (2.45, (.2, -2.15, .7))])
    tgt = mix(mix(lyL, mud, ease((s - .03) / .34)), carry, ease((s - .96) / .54)); lag = np.clip(spring(tgt, 2.6, .42) - tgt, -.10, .10); tgt = tgt + lag * ease((s - 1.0) / .3)[:, None]
    d = tgt - p.P['uarm.L']; n = np.linalg.norm(d, axis=1); tgt = p.P['uarm.L'] + d * (np.minimum(n, .46 + .07 * np.tanh((n - .46) / .07)) / n)[:, None]
    reach(p, '.L', tgt, mix(mix(np.array([-.3, 1, -.35]) * one, np.array([-.8, .5, .2]) * one, ease(s / .35)), np.array([-.75, .35, -.6]) * one, ease((s - .50) / .4))); p.turn('hand.L', np.eye(3))
    # the board is turned about the forearm: first flat on him, then upright with its edge in the mud
    want = slerp(a0.R['chest'][0].T @ shield(a0)[0, :3, :3], np.eye(3), np.zeros(F)); zf = (p.R['chest'] @ want)[:, :, 2]; zw = unit(mix(mix(zf, np.array([-.2, .25, 1.]) * one, ease((s - .05) / .36)), np.array([.10, -.10, 1.]) * one, ease((s - .50) / .34))); S = shield(p); ax = S[:, :3, 1]; zz = unit(zw - np.sum(zw * ax, -1, keepdims=True) * ax); an = np.unwrap(np.arctan2(np.sum(np.cross(S[:, :3, 2], zz) * ax, -1), np.sum(S[:, :3, 2] * zz, -1))); an = smooth(an, .03)
    def spin(ax, a): K = np.zeros((F, 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -ax[:, 2], ax[:, 1], ax[:, 2], -ax[:, 0], -ax[:, 1], ax[:, 0]; return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)
    hR = spin(ax, an) @ p.R['hand.L']; p.world('farm.L', spin(unit(p.P['farm.L'] - p.P['hand.L']), an * .7) @ p.R['farm.L']); p.world('hand.L', hR); curl(p, '.L', 1.)
    p2 = limbs_up(p, feet=.085, knees=.048); a.blend(p2, ease((s + .02) / .13)); return a
def s27(T):
    p = white27(T); T.actor('white', p); T.prop('shield_w', shield(p)); store('white_27_end', p, T.F - 2); store('white_27_after', p, T.F - 1)
    d = dark_stand(T.F, T.t + 3.3); T.actor('dark', d); T.prop('sword_d', in_hand(d)); T.prop('shield_d', shield(d)); T.par('white', 'mud', 1.)
    for t, k, b, v in ((.08, 'breath', 'head', 1.), (.20, 'armour', 'chest', .5), (.31, 'step', 'hand.R', .5), (.35, 'armour', 'hand.L', .5), (.50, 'breath', 'head', .8), (.77, 'armour', 'chest', 1.3), (.79, 'step', 'hand.R', .6), (.90, 'breath', 'head', 1.), (1.12, 'step', 'foot.L', .6), (1.22, 'armour', 'pelvis', .5), (1.36, 'breath', 'head', .7), (1.56, 'armour', 'chest', .6), (1.67, 'land', 'shin.R', .35), (1.88, 'armour', 'pelvis', .8), (2.09, 'grab', 'hand.R', .8), (2.18, 'breath', 'head', 1.), (2.28, 'armour', 'head', .4)): T.event(t, k, p.P[b][int(round((t * FPS))) + 1], v, actor='white')
    T.event(.9, 'breath', d.P['head'][0], .5, actor='dark')
SHOTS = {27: s27}
