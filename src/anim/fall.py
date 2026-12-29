"""Shot 24: White falls (weighted body, starts from the pose that flight.py leaves in cache/share)."""
import sys, os
sys.path.insert(0, os.environ.get('KF_SRC') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import foot1
globals().update({k: v for k, v in vars(foot1).items() if not k.startswith("__") and k != "SHOTS"})      # everything of foot1.py, by name
import functools
_SIDE = (('.L', 1.), ('.R', -1.))
def _x(v): return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
def _hgt(X): return np.asarray(height(X[:, 0], X[:, 1])).reshape(-1)
_G1 = ['pelvis', 'spine', 'thigh.L', 'thigh.R']; _G2 = ['chest', 'neck', 'uarm.L', 'uarm.R']
_G1 = ['pelvis', 'spine', 'thigh.L', 'thigh.R']; _G2 = ['chest', 'neck', 'uarm.L', 'uarm.R']
_S1 = [(-.160, 0, 1.0), (-.176, .10, .868), (-.176, -.10, .868), (-.06, .18, .97), (-.06, -.18, .97), (.12, 0, 1.0)]
_S2 = [(-.178, .08, 1.38), (-.178, -.08, 1.38), (-.150, .17, 1.50), (-.150, -.17, 1.50), (-.150, 0, 1.15), (-.06, .22, 1.45), (-.06, -.22, 1.45), (.16, 0, 1.30)]
def ragdoll(a, start, aim, target, F, sub=40, seed=0, hook=None, every=40, cap=13.):
    """a: start pose (row 0); start(X, names, trunk1, trunk2, head, limbs): speed of every point at t = 0; hook(t, X, V, limbs, bodies, masses): other forces; aim(t): pulls per second of the muscles; target: lying pose. Returns rows of points and trunk rotations, and the blows (time, name, speed)."""
    sk = a.sk; r_ = sk.rest; names = _G1 + ['s1'] * len(_S1) + _G2 + ['s2'] * len(_S2) + ['head'] + [b + s for s in ('.L', '.R') for b in ('shin', 'foot', 'farm', 'hand')]
    n1, n2 = len(_G1) + len(_S1), len(_G2) + len(_S2); g1, g2 = np.arange(n1), np.arange(n1, n1 + n2); H = n1 + n2; ix = lambda b: names.index(b); LB = {b + s: H + 1 + 4 * k + j for k, s in enumerate(('.L', '.R')) for j, b in enumerate(('shin', 'foot', 'farm', 'hand'))}
    Q1 = np.array([r_[b] for b in _G1] + [np.array(v) for v in _S1]); Q2 = np.array([r_[b] for b in _G2] + [np.array(v) for v in _S2]); hc = r_['head'] + [0, 0, .115]
    N = len(names); m = np.ones(N); m[g1] = 26. / n1; m[g2] = 38. / n2; m[H] = 8.
    for s, _ in _SIDE: m[LB['shin' + s]] = 11.; m[LB['foot' + s]] = 7.; m[LB['farm' + s]] = 5.; m[LB['hand' + s]] = 3.5 if s == '.R' else 7.
    w = 1 / m; rad = np.zeros(N); rad[H] = .155
    for s, _ in _SIDE: rad[LB['shin' + s]] = .075; rad[LB['foot' + s]] = .095; rad[LB['farm' + s]] = .06; rad[LB['hand' + s]] = .055
    c1, c2 = Q1.mean(0), Q2.mean(0); q1, q2 = Q1 - c1, Q2 - c2
    X = np.zeros((N, 3)); X[g1] = a.P['pelvis'][0] + (Q1 - r_['pelvis']) @ a.R['pelvis'][0].T; X[g2] = a.P['chest'][0] + (Q2 - r_['chest']) @ a.R['chest'][0].T; X[H] = a.P['head'][0] + a.R['head'][0] @ (hc - r_['head'])
    for b, i in LB.items(): X[i] = a.P[b][0]
    V = start(X, names, g1, g2, H, LB)
    L = lambda p, q: sk.length(p, q); bones = []                 # stiff limbs in two rounds that share no point
    R1 = [(ix('thigh' + s), LB['shin' + s], L('thigh' + s, 'shin' + s)) for s in ('.L', '.R')] + [(ix('uarm' + s), LB['farm' + s], L('uarm' + s, 'farm' + s)) for s in ('.L', '.R')] + [(ix('neck'), H, float(np.linalg.norm(hc - r_['neck'])))]
    R2 = [(LB['shin' + s], LB['foot' + s], L('shin' + s, 'foot' + s)) for s in ('.L', '.R')] + [(LB['farm' + s], LB['hand' + s], L('farm' + s, 'hand' + s)) for s in ('.L', '.R')]
    RR = [tuple(np.array(q) for q in zip(*R)) for R in (R1, R2)]
    lo = [(ix('thigh' + s), LB['foot' + s], .52, .990 * (L('thigh' + s, 'shin' + s) + L('shin' + s, 'foot' + s))) for s in ('.L', '.R')] + [(ix('uarm' + s), LB['hand' + s], .26, .955 * (L('uarm' + s, 'farm' + s) + L('farm' + s, 'hand' + s))) for s in ('.L', '.R')]; lA, lB, lmin, lmax = (np.array(q) for q in zip(*lo))
    def match(g, q):
        x = X[g]; c = x.mean(0); u, _, vt = np.linalg.svd((x - c).T @ q); D = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]); R = u @ D @ vt; X[g] = c + q @ R.T; return R, c
    sp1 = r_['spine'] - c1; sp2 = r_['spine'] - c2; dt = 1 / FPS / sub; out, blows, touched = [], [], {}; Tp = target
    toP = lambda b: (Tp.R['pelvis'][0].T @ (Tp.P[b][0] - Tp.P['pelvis'][0])); toC = lambda b: (Tp.R['chest'][0].T @ (Tp.P[b][0] - Tp.P['chest'][0])); rnd = np.random.default_rng(seed)
    Ra, Ca = match(g1, q1); Rb, Cb = match(g2, q2); lie = {b: (toP(b) if b[:4] in ('shin', 'foot') else toC(b)) for b in LB}; tq = Tp.L['spine'][0] @ Tp.L['chest'][0]; hl = Tp.R['chest'][0].T @ (Tp.point('head', hc - r_['head'])[0] - Tp.P['neck'][0])
    now = [0.]
    def limb_limits():
        for s, sg in _SIDE:
            h, k, f = ix('thigh' + s), LB['shin' + s], LB['foot' + s]; l1 = L('thigh' + s, 'shin' + s); q = Ra.T @ (X[k] - X[h]) / l1; p = q.copy(); p[1] = sg * np.clip(sg * p[1], -.02, .52); p[0] = max(p[0], -.22); p[2] = min(p[2], .30)
            if abs(p - q).max() > 1e-6: d = Ra @ (unit(p) - q) * l1 * .5; X[k] += d; X[g1] -= d * m[k] / 26.
            u = unit(X[f] - X[h]); fr = Ra @ (between(np.array([0, 0, -1.]), Ra.T @ u) @ np.array([1., 0, 0])); la = np.cross(u, fr); o = X[k] - (X[h] + u * ((X[k] - X[h]) @ u)); e, y = o @ fr, o @ la
            d = fr * max(0, .03 - e) + la * (np.clip(y, -.55 * max(e, .03), .55 * max(e, .03)) - y); X[k] += d * .5; X[f] -= d * .25 * m[k] / m[f]; X[g1] -= d * .25 * m[k] / 26.
            h, k, f = ix('uarm' + s), LB['farm' + s], LB['hand' + s]; l1 = L('uarm' + s, 'farm' + s); q = Rb.T @ (X[k] - X[h]) / l1; p = q.copy(); p[1] = sg * max(sg * p[1], -.15); p[0] = max(p[0], -.35); p[2] = min(p[2], .55)
            if abs(p - q).max() > 1e-6: d = Rb @ (unit(p) - q) * l1 * .5; X[k] += d; X[g2] -= d * m[k] / 38.
            u = unit(X[f] - X[h]); fr = Rb @ (between(np.array([0, 0, -1.]), Rb.T @ u) @ np.array([-1., 0, 0])); o = X[k] - (X[h] + u * ((X[k] - X[h]) @ u)); e = o @ fr; d = fr * max(0, -.14 + .16 * min(1., now[0] / .4) - e) * .5; X[k] += d; X[f] -= d * .5 * m[k] / m[f]; X[g2] -= d * .5 * m[k] / 38.
    for _ in range(80):                                          # the start pose fits the limbs' lengths before anything moves
        for a_, b_, l in RR: d = X[b_] - X[a_]; n = np.linalg.norm(d, axis=1); X[b_] -= d * ((n - l) / n)[:, None] * .5
        d = X[lB] - X[lA]; n = np.linalg.norm(d, axis=1); X[lB] -= d * ((n - np.clip(n, lmin, lmax)) / n)[:, None] * .5; limb_limits(); X[g1] = Ca + q1 @ Ra.T; X[g2] = Cb + q2 @ Rb.T
    for i in range((F - 1) * sub + 1):
        t = i * dt; now[0] = t
        if i % every == 0: out.append((X.copy(), Ra.copy(), Ca.copy(), Rb.copy(), Cb.copy()))
        A = aim(t); V[:, 2] -= 9.81 * dt; Vi = V.copy(); X0 = X.copy(); X = X + V * dt; Ra, Ca = match(g1, q1); Rb, Cb = match(g2, q2)
        for _ in range(3):
            Ra, Ca = match(g1, q1); Rb, Cb = match(g2, q2)
            for a_, b_, l in RR: d = X[b_] - X[a_]; n = np.linalg.norm(d, axis=1); k = (d * ((n - l) / n / (w[a_] + w[b_]))[:, None]); X[a_] += k * w[a_][:, None]; X[b_] -= k * w[b_][:, None]
            d = X[lB] - X[lA]; n = np.linalg.norm(d, axis=1); e = n - np.clip(n, lmin, lmax); k = d * (e / n / (w[lA] + w[lB]))[:, None]; X[lA] += k * w[lA][:, None]; X[lB] -= k * w[lB][:, None]
        limb_limits()
        # neck: how far the helmet can go
        nk = X[n1 + 1]; q = Rb.T @ (X[H] - nk); l = np.linalg.norm(q); u = q / l; p = u.copy(); p[0] = np.clip(p[0], -.40, .62); p[1] = np.clip(p[1], -.35, .35); p[2] = max(p[2], .55); d = Rb @ (unit(p) - u) * l * .5; X[H] += d; X[g2] -= d * 8. / 38.
        V = (X - X0) / dt
        if i < sub: d = V - Vi; n = np.linalg.norm(d, axis=1); V = Vi + d * np.minimum(1, .06 / np.maximum(n, 1e-9))[:, None]       # what the start pose does not fit is put right without a kick
        n = np.linalg.norm(V, axis=1); V *= np.minimum(1, cap / np.maximum(n, 1e-6))[:, None]
        def body(g): c = X[g].mean(0); v = V[g].mean(0); x = X[g] - c; I = (np.eye(3) * (x * x).sum() - x.T @ x); return c, v, np.linalg.solve(I, np.cross(x, V[g] - v).sum(0)), I * m[g[0]], m[g[0]] * len(g)
        B = [list(body(g1)), list(body(g2))]
        # muscles and the friction of the armour: they pull at the speeds, and the trunk feels the counter-pull
        E = quat((Ra.T @ Rb @ A['back'].T)[None])[0]; E = E * (1 if E[0] >= 0 else -1); an = 2 * np.arccos(min(1, E[0])); ax = Ra @ unit(E[1:] + 1e-12); dO = B[1][2] - B[0][2]; lim = A.get('lim', .24); k = A['trunk'] ** 2 * an + (900 * (an - lim) if an > lim else 0); dw = -ax * k * dt - dO * min(1, (A['brake'] * 1.5 + 1.5 * A['trunk'] + (25 if an > lim else 0)) * dt); B[1][2] = B[1][2] + dw * .45; B[0][2] = B[0][2] - dw * .55
        def pull(i_, goal, om_, bod, damp): v = bod[1] + np.cross(bod[2], X[i_] - bod[0]); dv = (goal - X[i_]) * om_ ** 2 * dt + (v - V[i_]) * min(1, (damp + 1.2 * om_) * dt); V[i_] += dv; bod[1] = bod[1] - dv * m[i_] / bod[4]
        pull(H, nk + Rb @ A['head'], A['neck'], B[1], A['brake'] * 1.5)
        for b, i_ in LB.items():
            leg = b[:4] in ('shin', 'foot'); goal = A['pose'].get(b, lie[b]); pull(i_, (Ca + Ra @ (goal + r_['pelvis'] - c1)) if leg else (Cb + Rb @ (goal + r_['chest'] - c2)), A['legs' if leg else 'arms'], B[0 if leg else 1], A['brake'])
        if hook: hook(t, X, V, LB, B, m, (Ra, Rb))
        # mud: gives a little, brakes, throws back a little
        dep = _hgt(X) + rad - .012 - X[:, 2]; hit = np.where(dep > 0)[0]; J = [np.zeros(3), np.zeros(3)]; Jr = [np.zeros(3), np.zeros(3)]
        for j in hit:
            o = 0 if j < n1 else 1 if j < H else -1; bo = B[o] if o >= 0 else None; r = X[j] - bo[0] if bo else None; v = bo[1] + np.cross(bo[2], r) if bo else V[j]; vn = v[2]; me = 10. if bo else m[j]; b = 'pelvis' if o == 0 else 'chest' if o == 1 else names[j]
            if vn < -.6 and t - touched.get(b, -1) > .10: blows.append((t, b, float(-vn), X[j].copy()))
            touched[b] = t; fn = max(0., A['firm'] * me * min(dep[j], .08) - (95. if vn < 0 else 45.) * me * vn); vt = v * [1, 1, 0]; sp = np.linalg.norm(vt); I_ = np.array([0, 0, fn * dt]) - vt / max(sp, 1e-6) * min(A['mu'] * fn * dt, .3 * me * sp)
            if bo: J[o] += I_; Jr[o] += np.cross(r, I_)
            else: V[j] = V[j] + I_ / m[j]
        for o in (0, 1): B[o][1] = B[o][1] + J[o] / B[o][4]; B[o][2] = B[o][2] + np.linalg.solve(B[o][3], Jr[o])
        r1, r2 = Ca + Ra @ sp1 - B[0][0], Cb + Rb @ sp2 - B[1][0]; K = np.eye(3) * (1 / B[0][4] + 1 / B[1][4]) - _x(r1) @ np.linalg.inv(B[0][3]) @ _x(r1) - _x(r2) @ np.linalg.inv(B[1][3]) @ _x(r2)      # the waist holds together
        gap = (B[1][0] + r2) - (B[0][0] + r1); I_ = np.linalg.solve(K, B[1][1] + np.cross(B[1][2], r2) - B[0][1] - np.cross(B[0][2], r1) + gap * .08 / dt)
        B[0][1] = B[0][1] + I_ / B[0][4]; B[0][2] = B[0][2] + np.linalg.solve(B[0][3], np.cross(r1, I_)); B[1][1] = B[1][1] - I_ / B[1][4]; B[1][2] = B[1][2] - np.linalg.solve(B[1][3], np.cross(r2, I_))
        for g, bo in ((g1, B[0]), (g2, B[1])): V[g] = bo[1] + np.cross(bo[2], X[g] - bo[0])
        if A['rest'] > 0: V *= np.exp(-A['rest'] * dt)
    P = np.array([q[0] for q in out]); return dict(P=P, names=names, LB=LB, H=H, Ra=np.array([q[1] for q in out]), Rb=np.array([q[3] for q in out]), pel=np.array([q[2] + q[1] @ (r_['pelvis'] - c1) for q in out]), blows=blows)
def _leg(sk, sg, flex, out, knee):
    """Knee and foot from the pelvis, in the pelvis' own directions: hip flexed forward, leg swung out, knee bent (radians)"""
    s = '.L' if sg > 0 else '.R'; h = sk.rest['thigh' + s] - sk.rest['pelvis']; l1, l2 = sk.length('thigh' + s, 'shin' + s), sk.length('shin' + s, 'foot' + s); d = lambda q: np.array([np.sin(q) * np.cos(out), sg * np.sin(out), -np.cos(q) * np.cos(out)]); k = h + l1 * d(flex); return {'shin' + s: k, 'foot' + s: k + l2 * d(flex - knee)}
def _arm(sk, sg, el, ha):
    """Elbow and hand from the chest joint: directions of upper arm and forearm in the chest's own directions (forward, outward, up)"""
    s = '.L' if sg > 0 else '.R'; h = sk.rest['uarm' + s] - sk.rest['chest']; e = h + sk.length('uarm' + s, 'farm' + s) * unit(np.array(el) * [1, sg, 1]); return {'farm' + s: e, 'hand' + s: e + sk.length('farm' + s, 'hand' + s) * unit(np.array(ha) * [1, sg, 1])}
# ---------- the whole fall is one movement: from the blow in shot 23 to the last bounce in shot 24, worked out once and kept in assets/white_fall.npz (python src/anim/fall.py bake) ----------
BAKE = os.environ.get('FALL_BAKE', ROOT + '/assets/white_fall.npz'); HZ = 240
HIT23, SLOW23, RAMP = .42, .19, .05                          # moment of the blow in shot 23, speed of the picture after it, and how much faster it runs for the falling man at the end of the shot
def man_clock(t):
    """Real seconds since the blow at film second t of shot 23: slowest at the blow, then it picks up speed"""
    a = np.maximum(0, np.asarray(t, float) - HIT23); k = np.clip((a - .35) / 1.7, 0, 1); return SLOW23 * a + RAMP * (1.7 * (k ** 3 - k ** 4 / 2) + np.maximum(0, a - 2.05))
CUT = float(man_clock(62 / FPS))                             # shot 24 begins here
def bake(start, to=BAKE, show=print):
    """start: White's pose at the moment of the blow (dict bone -> 3x3, 'at')"""
    import foot1
    N = int(2.4 * HZ) + 1; s = np.arange(N) / HZ; one = Pose(WHITE, 1); one.L = {b: np.asarray(start[b], float)[None].copy() for b in WHITE.main}; one.at = np.asarray(start['at'], float)[None].copy(); one.fk(); still = lying(1, np.zeros(1), 0.); p0 = one.P['pelvis'][0]; hit = [.70]; loose = {}
    legs = lambda l, r: _leg(WHITE, 1, *l) | _leg(WHITE, -1, *r); arms = lambda r, l: _arm(WHITE, -1, *r) | _arm(WHITE, 1, *l); mix = lambda a, b, k: {q: a[q] * (1 - k) + b[q] * k for q in a}
    fling = legs((1.10, .16, .80), (1.25, .16, .70)) | arms(((.05, .97, -.10), (.25, .88, .15)), ((.65, .60, .0), (.60, .10, .60)))      # torn loose: legs still forward, arms go up
    air = legs((1.02, .13, .95), (1.25, .15, 1.15)) | arms(((.50, .85, .0), (.80, .50, .15)), ((.80, .50, -.30), (.70, -.15, .10)))              # on the way down: everything trails above him
    lie = {b: (still.R['pelvis'][0].T @ (still.P[b][0] - still.P['pelvis'][0]) if b[:4] in ('shin', 'foot') else still.R['chest'][0].T @ (still.P[b][0] - still.P['chest'][0])) for b in air}
    chin, flat_ = np.array([.105, 0, .185]), still.R['chest'][0].T @ (still.point('head', (0, 0, .115))[0] - still.P['neck'][0]); e_ = lambda x: float(ease(x))
    def aim(t):
        h = hit[0]; k = e_((t - h) / .12); q = e_((t - h - .10) / .5); r = e_((t - h - .45) / .5); f = e_((t - .06) / .20); lag_ = e_((t - .05) / .15)
        return dict(back=rot('y', -.10 * (1 - k) * (1 - f) + .14 * f * (1 - k) + .05 * k), trunk=(1 + 6 * f) * (1 - k) + 1.2 * k + 3 * q, head=chin * (1 - k) + flat_ * k, neck=(1.5 + 8 * f) * (1 - k) + 3 * k + 3 * r, arms=(4. + 9. * f) * (1 - k) + 6.5 * k + 4. * q, legs=(2. + 7. * f) * (1 - k) + 5. * q, pose=lie if t > h else mix(fling, air, e_((t - .12) / .25)), mu=.42 - .15 * k, firm=1700., brake=.6 + 4.2 * k, rest=8. * r, lim=.75 - .51 * e_((t - .12) / .3))
    RUN = 8.6; OFF = {'.L': .100, '.R': .080}                    # his horse runs on at 8.6 m/s: the irons drag his feet along until the legs are stretched
    F0 = {q: one.P['foot' + q][0].copy() for q in ('.L', '.R')}
    def hook(t, X, V, LB, B, m, Rs):
        if t < hit[0] + .6: steer(t, X, V, LB, B, Rs, m)
        for q in ('.L', '.R'):
            i = LB['foot' + q]
            if t < OFF[q]:
                goal = F0[q] + [RUN * t, 0, .5 * t]; dv = ((goal - X[i]) / .03 + [RUN, 0, .5] - V[i]) * .045 * (1 - .6 * t / OFF[q]); V[i] += dv; B[0][1] = B[0][1] - dv * m[i] / B[0][4] * .2
    PLAN = dict(chest=([(0, .45), (.02, .12), (.05, -.45), (.10, -1.02), (.17, -1.38), (.28, -1.68), (.42, -1.94), (.55, -2.0), (.68, -1.90), (.95, -1.75)], [(0, -.2), (.03, .25), (.08, .48), (.16, .40), (.35, .12), (.7, .03), (.9, .03)], [(0, 0), (.08, .16), (.3, .08), (.7, -.08), (.9, -.08)]),
                hips=([(0, .17), (.03, .12), (.06, -.05), (.10, -.38), (.16, -.76), (.26, -1.16), (.38, -1.45), (.5, -1.62), (.68, -1.64), (.95, -1.55)], [(0, -.05), (.10, .18), (.3, .12), (.7, .03), (.9, .03)], [(0, 0), (.12, .10), (.3, .06), (.7, -.08), (.9, -.08)]))      # what the lance does to him: chest first, hips after it; pitch, yaw, roll. The limbs are free
    def turn_(w, t): a = [float(spline(np.array([t]), q)[0]) for q in PLAN[w]]; return rot('z', a[1]) @ rot('y', a[0]) @ rot('x', a[2])
    def steer(t, X, V, LB, B, Rs, m):
        J = np.zeros(3)
        for o, (w, R) in enumerate(zip(('hips', 'chest'), Rs)):
            A_, A1 = turn_(w, t), turn_(w, t + .01); rv = lambda M: (lambda q: 2 * np.arccos(np.clip(abs(q[0]), 0, 1)) * unit(q[1:] * (1 if q[0] >= 0 else -1) + 1e-12))(quat(M[None])[0]); h = hit[0] - .03
            if t > h: A_ = A1 = still.R['pelvis' if o == 0 else 'chest'][0]                      # flat on his back: the ground takes the turning out of him at once
            want = rv(A1 @ A_.T) / .01 + rv(A_ @ R.T) * (14 if t < h else 9); dw = (want - B[o][2]) * min(1., (130. if t < .13 else 40. if t < h else 30.) * .001); B[o][2] = B[o][2] + dw
            for b, i in LB.items():
                if t < h and (b[:4] in ('shin', 'foot')) == (o == 0): q = np.cross(dw, X[i] - B[o][0]) * .8; V[i] += q; J += q * m[i]
        J = J / m.sum(); V -= J; B[0][1] = B[0][1] - J; B[1][1] = B[1][1] - J                        # it only turns him: it does not lift or push
    v = np.array([-1.1, -3.7, SPIN['up']])
    def begin(X, names, g1, g2, H, LB):
        V = np.zeros_like(X); c = X[g1].mean(0); w1, w2 = np.array(SPIN['hips']), np.array(SPIN['chest']); waist = one.P['spine'][0]; V[:] = v; V[g1] += np.cross(w1, X[g1] - c); up = v + np.cross(w1, waist - c); f = lambda x: up + np.cross(w2, x - waist); V[g2] = f(X[g2]); V[H] = f(X[H]) * [.35, 1, .6] + [1.2, 0, 0]
        for b, i in LB.items(): V[i] = np.array([RUN * .65, v[1] * .5, .3]) if b[:4] == 'foot' else V[g1].mean(0) * [.6, 1, 1] + np.array([RUN, 0, 0]) * .35 if b[:4] == 'shin' else f(X[i]) + (np.array([.6, -4.5, -.8]) if b[-1] == 'R' else np.array([-1.0, .3, .8])) * (1. if b[:4] == 'hand' else .5)
        return V
    best = None; tell = lambda D: [show(f"  at the {w_}: hips {D['pel'][i].round(2)}, pitch of hips and chest {[round(float(np.degrees(np.arctan2(-R[i][2, 0], R[i][2, 2]))), 0) for R in (D['Ra'], D['Rb'])]}, head {D['P'][i][D['H']].round(2)}") for w_, i in (('0.1', 24), ('0.2', 48), ('0.35', 84), ('cut', int(CUT * HZ)), ('strike', int(hit[0] * HZ)), ('+.1', int(hit[0] * HZ) + 24), ('+.3', int(hit[0] * HZ) + 72))]
    for it in range(4):
        D = ragdoll(one, begin, aim, still, N // 10 + 1, hook=hook, every=4); e = np.array([LX, LY]) - D['pel'][-1][:2]; c = [q[0] for q in D['blows'] if q[1] == 'chest']; hit[0] = c[0] if c else hit[0]; show(f'  fall {it}: v {v.round(2)}, error {e.round(3)}, shoulders strike at {hit[0]:.3f}')
        if best is None or np.abs(e).max() < np.abs(best[1]).max(): best = D, e, hit[0]
        if it and np.abs(best[1]).max() < .12: break
        v[:2] += e / 1.05
    D, e, hit[0] = best; go = np.arange(len(D['P'])) / HZ; hb = hit[0]; go = np.where(go < hb, go / hb, 1 + .15 / hb * (1 - np.exp(-(go - hb) / .15))); go = go / go[-1]; e = np.append(e, 0) * go[:, None]; D['P'] = D['P'] + e[:, None]; D['pel'] = D['pel'] + e      # the little that is missing: a touch more or less speed
    tell(D)
    P, Ra, Rb = D['P'][:N], D['Ra'][:N], D['Rb'][:N]; N = len(P); s = s[:N]; HB = hit[0]; pt = lambda b: P[:, D['LB'][b]]; a = Pose(WHITE, N); a.L = {b: np.broadcast_to(one.L[b][0], (N, 3, 3)).copy() for b in WHITE.main}; a.at = np.broadcast_to(p0, (N, 3)).copy(); a.fk(); still = lying(N, np.zeros(N), 0.); keep = foot1.smooth; foot1.smooth = lambda x, sec, fps=HZ: keep(x, sec, HZ)
    p = a.copy(); hop = 4 * np.clip((s - HB - .06) / .25, 0, 1); hop = .076 * hop * (1 - hop / 4) + .012 * np.sin(np.pi * np.clip((s - HB - .33) / .11, 0, 1)); p.root(D['pel'][:N] + hop[:, None] * [0, 0, 1.], Ra); p.world('spine', slerp(Ra, Rb, np.full(N, .5))); p.world('chest', Rb)
    for q in ('.L', '.R'): p.L['clav' + q] = slerp(a.L['clav' + q], still.L['clav' + q] @ rot('x', (1 if q == '.L' else -1) * .22 * key(s, [(.02, 0), (.16, 1), (HB - .1, .7), (HB + .15, 0)])), ease(s / .25))
    p.fk(); hc = WHITE.rest['head'] + [0, 0, .115] - WHITE.rest['neck']; u = unit(P[:, D['H']] - P[:, D['names'].index('neck')]); d0 = p.R['chest'] @ unit(hc); full = between(d0, u); hy = spline(s, [(0, 0), (.10, -.25), (.30, .12), (HB, .05), (HB + .10, .12), (HB + .42, -.34), (HB + .62, -.30), (4, -.32)]); k0 = ease(s / .06); cT = np.swapaxes(p.R['chest'], -1, -2)
    p.L['neck'] = slerp(a.L['neck'], cT @ slerp(np.broadcast_to(np.eye(3), full.shape), full, np.full(N, .45)) @ p.R['chest'], k0); p.fk(); d1 = unit(P[:, D['H']] - p.P['head']); want = between(p.R['chest'] @ np.array([0, 0, 1.]), d1) @ p.R['chest'] @ rot('z', hy); p.world('head', p.R['chest'] @ slerp(a.L['neck'] @ a.L['head'], cT @ want, k0)); p.fk()
    lift_out(p, .035); BL = D['blows']; first_ = lambda b, d: next((q[0] for q in BL if q[1] == b and q[0] > .3), d)
    def clear(X, b, sg):                                         # the legs are dragged over the rump, not through it
        x = X[:, 0] - RUN * s; k = ease((x + 2.85) / .3) * ease((-.75 - x) / .3) * ease((s - .02) / .05); y, z = (X[:, 1] + 1.05) / .52, (X[:, 2] - 1.20) / .56; n = np.stack([y + (-.5 if sg < 0 else 0), z + (0 if sg < 0 else .35)], -1); n = n / np.maximum(1e-6, np.linalg.norm(n, axis=1))[:, None]; q = y * n[:, 0] + z * n[:, 1]; d = np.maximum(0, -q + np.sqrt(np.maximum(0, q * q + 1 - y * y - z * z))) * (y * y + z * z < 1) * k; d = keep(d, .018 if sg < 0 else .042, HZ); return X + np.stack([0 * d, d * n[:, 0] * .52, d * n[:, 1] * .56], -1)
    def bow(w, limb): k = ease(s / .10)[:, None]; w = keep(unit(w), .02 if 'foot' in limb else .03, HZ); return unit(hinge(a, limb) * (1 - k) + unit(w) * k)      # where knee or elbow points
    for q, sg in _SIDE:
        A, K, C = p.P['thigh' + q], clear(pt('shin' + q), 'shin', sg), clear(pt('foot' + q), 'foot', sg); m = K - (A + C) / 2; step(p, q, C, bow(m + .02 * p.R['pelvis'][:, :, 0], 'foot' + q)); t0 = first_('foot' + q, HB + .3); lc = lambda w: np.swapaxes(w.R['shin' + q], -1, -2) @ w.R['foot' + q]; flop = rot('y', .30 + .25 * np.sin(np.pi * clamp((s - .12) / .22)) + .22 * np.exp(-((s - t0 - .04) / .05) ** 2)); p.L['foot' + q] = slerp(slerp(lc(a), flop, ease((s - .06) / .16)), lc(still), ease((s - t0 + .03) / .20)); p.fk(); joint(p, 'foot' + q, p.R['foot' + q], .9, .5)
        A, K, C = p.P['uarm' + q], pt('farm' + q), pt('hand' + q); m = K - (A + C) / 2; reach(p, q, C, bow(m - .02 * p.R['chest'][:, :, 0], 'hand' + q)); t0 = first_('hand' + q, HB + .2); lc = lambda w: np.swapaxes(w.R['farm' + q], -1, -2) @ w.R['hand' + q]; p.L['hand' + q] = slerp(slerp(lc(a), rot('x', -sg * -.15), ease(s / .25)), lc(still), ease((s - t0 + .02) / .22)); p.fk(); joint(p, 'hand' + q, p.R['hand' + q], 1.1, .8, .5)
    foot1.smooth = keep; Q = {'q/' + b: quat(p.L[b]).astype(np.float32) for b in WHITE.main}
    for q in Q.values():
        for i in range(1, len(q)):
            if np.dot(q[i], q[i - 1]) < 0: q[i] = -q[i]
    np.savez(to + '.new.npz', at=p.at.astype(np.float32), hit=HB, vel=np.gradient(p.at, axis=0)[1] * HZ, blow_t=np.array([q[0] for q in BL]), blow_b=np.array([q[1] for q in BL]), blow_v=np.array([q[2] for q in BL]), blow_x=np.array([q[3] for q in BL]), **Q); os.replace(to + '.new.npz', to); return to
SPIN = dict(up=1.65, hips=(0, -1., 1.), chest=(0, -16.0, 12.))      # speed upward; turning speeds that the blow gives to hips and chest
@functools.lru_cache(None)
def baked():
    with np.load(BAKE) as z: return {k: z[k] for k in z.files}
def falling(tau):
    """White's body at real seconds since the blow (rows): dict of local rotations and the pelvis' place"""
    D = baked(); x = np.clip(np.asarray(tau, float) * HZ, 0, len(D['at']) - 1.001); i = x.astype(int); k = (x - i)[:, None]; at = D['at'].astype(float); p = Pose(WHITE, len(x)); p.L = {b: unquat(D['q/' + b][i] * (1 - k) + D['q/' + b][i + 1] * k) for b in WHITE.main}; p.at = at[i] * (1 - k) + at[i + 1] * k; return p.fk()
DIG, SLAP = .42, .62                                         # White's lance: its butt digs in, its tip slaps down (real seconds since the blow)
def lance_fall(tau, G=None, e0=0., y0=.5):
    """White's lance after the blow (rows): knocked up by the edge of Dark's shield, it drops behind him, butt first. G, e0, y0: grip, elevation and yaw at the blow"""
    tau = np.asarray(tau, float); way = lambda e, y: np.stack([np.cos(e) * np.cos(y), np.cos(e) * np.sin(y), np.sin(e)], -1); z = gz(-2.6, -1.5) + .075; rest = np.array([-2.6, -1.5, z]) - .4 * way(0., .08); ec, yc = .34, .10; b0 = rest + [.34, .03, -.05]; G = np.array([-1.35, -1.13, 1.9]) if G is None else G
    e = np.where(tau < DIG, e0 + spline(tau, [(0, 0), (.012, .05), (.03, .13), (.07, .22), (DIG, ec - e0)]), 0); u = np.clip((tau - DIG) / (SLAP - DIG), 0, 1); e = np.where(tau < DIG, e, ec * (1 - u ** 1.8) + .045 * np.maximum(0, np.sin(np.pi * np.clip((tau - SLAP) / .13, 0, 1)))); y = y0 + (yc - y0) * spline(tau, [(0, 0), (.03, .30), (.08, .60), (DIG, 1)]); y = np.where(tau < DIG, y, yc + (.08 - yc) * u); d = way(e, y)
    c0 = G + 1.25 * way(e0, y0); c1 = b0 + 1.65 * way(ec, yc); v = (c1 - c0) / DIG + np.array([0, 0, 4.905 * DIG]); c = c0 + v * tau[:, None] - np.array([0, 0, 4.905]) * (tau ** 2)[:, None]; s = np.clip((tau - DIG) / .24, 0, 1); b = b0 + (rest - b0) * (1 - (1 - s) ** 2)[:, None]
    return mat4(frame_from(d, np.array([-.6 * (1 - .9 * u.max()) if 0 else -.3, 0, 1.])), np.where((tau < DIG)[:, None], c - 1.25 * d, b + .4 * d))
def white24(T):
    s, F = T.t, T.F; D = baked(); HB = float(D['hit']) - CUT; HITS['chest'] = HB; BLOWS[:] = [(float(t) - CUT, str(b), float(v), x) for t, b, v, x in zip(D['blow_t'], D['blow_b'], D['blow_v'], D['blow_x']) if t > CUT]; still = lying(F, np.zeros(F), 0.); end = lying(F, s - .2, key(s, [(1.0, 0), (1.5, 1.5)]))
    p = falling(s + CUT); br = lambda b: np.swapaxes(still.L[b], -1, -2) @ end.L[b]                      # breathing, on top of the body's own movement
    for b in ('spine', 'chest', 'head'): p.L[b] = p.L[b] @ br(b)
    calm = ease((s - HB - .30) / .65)
    for b in ('neck', 'head'): p.L[b] = slerp(p.L[b], end.L[b], calm)
    p.fk()
    for b_ in WHITE.main:                                        # when all is still he stirs: one knee is drawn up, then the other leg and the arms, into the pose in which shot 26 finds him
        t0, t1 = {'thigh.R': (.95, 1.75), 'shin.R': (.92, 1.72), 'foot.R': (1.0, 1.8), 'thigh.L': (1.25, 2.05), 'shin.L': (1.2, 2.0), 'foot.L': (1.25, 2.05), 'uarm.R': (1.1, 1.95), 'farm.R': (1.05, 1.9), 'hand.R': (1.2, 2.05)}.get(b_, (1.0, 2.05)); p.L[b_] = slerp(p.L[b_], end.L[b_], ease((s - t0) / (t1 - t0)))
    p.at = p.at + (end.at - p.at) * ease((s - 1.0) / 1.05)[:, None]; p.fk()
    curl(p, '.R', key(s, [(0, .25), (HB + .08, .05), (HB + .45, .38), (3, .35)])); curl(p, '.L', 1.); limbs_up(p)
    for _ in range(4):                                           # the shield's edge goes no deeper into the mud than a hand's breadth
        M = shield(p); e = np.min([(lambda x: x[:, 2] - np.array([gz(*v[:2]) for v in x]))(M[:, :3, 3] + M[:, :3, 1] * y + M[:, :3, 2] * z) for y, z in ((-.24, .36), (.24, .36), (0, -.55), (-.25, 0), (.25, 0), (-.17, -.3), (.17, -.3))], 0); up = np.maximum(0, -.05 - e) * (s > .1); up = np.maximum(up, smooth(up, .05))
        if up.max() < .01: break
        RH = p.R['hand.L'].copy(); po = hinge(p, 'hand.L'); reach(p, '.L', p.P['hand.L'] + up[:, None] * [0, 0, .8], po); p.world('hand.L', RH)
    return p
def s24(T):
    from horse_motion import saddle, stirrup
    s, F = T.t, T.F; p = white24(T); T.actor('white', p); M = shield(p)
    B0 = HITS['chest']; T.prop('shield_w', M); T.par('white', 'mud', key(s, [(B0 - .01, 0), (B0 + .10, .75), (B0 + .5, 1.)])); at = lambda b, t: p.P[b][min(F - 1, int(round(t * FPS)) + 1)]; seen = set()
    for t, b, v, x in BLOWS:                                     # every blow of the falling body: mud, splash and sound at its own moment
        if t > 1.6 or (b in seen and v < .9): continue
        k = min(2., .32 * v); new = b not in seen; seen.add(b)
        if b == 'chest' and new: T.event(t, 'fall', at('chest', t) * [1, 1, 0], 2., actor='white')
        elif b == 'head': T.event(t, 'clang', at('head', t), min(.9, .15 * v), actor='white')
        elif b[:4] in ('foot', 'hand') or b == 'pelvis': T.event(t, 'land', at(b, t) * [1, 1, 0], min(1.3, .22 * v), actor='white', part={'foot': 'heel', 'hand': 'hand', 'pelv': 'hips'}[b[:4]])
        T.event(t + .01, 'armour', at(b if b in p.P else 'chest', t), k * (1. if new else .6), actor='white')
    for t, v, b in ((B0 + .30, .7, 'chest'), (B0 + .62, .35, 'hand.R'), (1.45, .2, 'head')): T.event(t, 'armour', at(b, t), v, actor='white')
    for t in (1.05, 1.9): T.event(t, 'breath', at('head', t), 1., actor='white')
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
    T = tracks.Tracks(23); first.shot_first(23, T); [T.actor(h, *horse_motion.horse(23, h)[:2]) for h in ('whiteHorse', 'darkHorse')]; import flight; bake(flight.rider_at_hit(T))
