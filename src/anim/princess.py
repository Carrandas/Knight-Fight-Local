"""The princess, played small (28 December, after the user's remarks: "a bit too over the top, we're going for more realism"). Runs after court.py and gasp.py and replaces only her body and face in 3, 8, 15, 16 and 25; in 28 also the sword from the moment she has it.
Rules: one thought per shot, one movement at a time, nothing springs or bounces, faces small and whole: cheeks and lids go with the mouth (glad, fear, will, shout: tools/lady_keys.py), hands stay where they are unless the story needs them."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import court, gasp
globals().update({k: v for k, v in vars(gasp).items() if not k.startswith("__") and k != "SHOTS"})
def fresh(T, events=()):
    """Forget her old face and the sounds that belonged to the old movements"""
    for k in [k for k in T.d if k.startswith('n/lady/sk_')]: del T.d[k]
    T.events[:] = [e for e in T.events if not (e['kind'] in events)]
# ---------- the bow, after the AI clip the user chose (knight-fight/clips/3-bow-c-close-up) ----------
PINCH = dict(t1=(-0.0139, 0.3728, 0.7151), t2=(-0.0137, 0.0883, -0.0218), c=(0.6601, 0.5755, 0.2209), at=(0.0619, 0.0420, -0.1117))      # right hand: pad of the thumb against pad of the forefinger, worked out from the finished hand (work/princess/pv/pinch.py); rotation vectors, curls, and the place between the pads from the wrist
def pinched(q):
    """(place between the pads in hand axes, curls)"""
    return np.array(PINCH['at']) * [1, 1 if q == '.R' else -1, 1], PINCH['c']
def pinch(s, q, w):
    """Thumb and forefinger close on something thin; w 0..1 from the pose the hand has now"""
    m = np.array([1, 1, 1.]) if q == '.R' else np.array([-1, 1, -1.])
    for b, x in (('thumb1' + q, PINCH['t1']), ('thumb2' + q, PINCH['t2'])): x = np.array(x) * m; s.p.turn(b, slerp(s.p.L[b], np.broadcast_to(rot(unit(x), np.linalg.norm(x) * np.ones(s.F)), (s.F, 3, 3)), w * np.ones(s.F)))
def forearm_turns(s, q, share=.6):
    """A hand turns because the whole forearm turns: the twist between forearm and hand is shared out along the sleeve, instead of wringing the wrist"""
    f, h = 'farm' + q, 'hand' + q; ax = unit(LADY.rest[h] - LADY.rest[f]); Rh = s.p.R[h].copy(); Rf = s.p.R[f].copy(); w = quat(T_(Rf) @ Rh); tw = np.unwrap(2 * np.arctan2(w[:, 1:] @ ax, w[:, 0])); tw = tw - 2 * PI * np.round(np.median(tw) / 2 / PI); s.p.world(f, Rf @ rot(ax, share * tw)); s.p.world(h, Rh)
def grid(nu, nv, closed=False):
    i, j = np.meshgrid(np.arange(nu if closed else nu - 1), np.arange(nv - 1), indexing='ij'); k = (i + 1) % nu; q = np.stack([i * nv + j, k * nv + j, k * nv + j + 1, i * nv + j + 1], -1).reshape(-1, 4); return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
def bow_mesh(t, K0, O, c, a, tips, held, tight, r=.0725):
    """The tied bow as one mesh per moment: band, two loops, knot, two tails. O outward from the arm, c along the loops, a toward the elbow; tips {+1, -1}: how far and where each loop reaches (rows,3); held 0..1: pinched there; tight 0..1"""
    F = len(t); V, T_all, base = [], [], 0; I = lambda x: np.asarray(x)[:, None, None]; loose = 1 - tight; K = K0 + O * (r + .010 + .010 * loose)[:, None]
    def put(X, nu, nv, closed=False): nonlocal base; V.append(X.reshape(F, -1, 3)); T_all.append(grid(nu, nv, closed) + base); base += nu * nv
    at = lambda C, x, y, z, e=(c, O, a): C[:, None, None] + e[0][:, None, None] * x[..., None] + e[1][:, None, None] * y[..., None] + e[2][:, None, None] * z[..., None]
    u, v = np.meshgrid(np.linspace(0, 1, 72, endpoint=False), np.linspace(0, 1, 11), indexing='ij'); th = u * 2 * PI; w = v - .5; fold = .0018 * np.sin(v * 3 * PI + 2.5 * np.sin(th * 2)) + .0010 * np.sin(v * 7 * PI + th * 3)
    under = np.clip(-np.cos(th), 0, 1) ** 1.5; R = r + fold[None] + I(loose) * (.003 + .016 * under[None]); put(at(K0, np.sin(th)[None] * R, np.cos(th)[None] * R, (w * .036 * (1 + .12 * np.sin(th * 3)) - .010 * under)[None] - I(loose) * .010 * under[None]), 72, 11, True)
    for g in (1, -1):
        d = tips[g] - K; L = np.linalg.norm(d, axis=1); e1 = unit(d); e3 = unit(a - np.sum(a * e1, 1, keepdims=True) * e1); e2 = np.cross(e1, e3); e2 = e2 * np.sign(np.sum(e2 * O, 1, keepdims=True)); u, v = np.meshgrid(np.linspace(0, 1, 61), np.linspace(-1, 1, 15), indexing='ij'); q = np.sin(PI * u); s = np.sign(np.cos(PI * u)); x = q ** .72; pinch = ease((x - .50) / .32); H = I(held); open_ = .5 + .5 * I(tight)
        wide = (.0085 + .0315 * q ** .60)[None] * (1 - .46 * H * pinch[None]); belly = (.026 * np.sin(2 * PI * u) * q ** .3)[None] * (1 - .93 * H * pinch[None]) * (.85 + .3 * I(loose)); pin = 1 - np.clip(q / .55, 0, 1) ** 2
        fold = (.0048 * np.cos(v * 2.5 * PI) * pin + .0022 * np.sin(v * 4 * PI + g) * (1 - q ** 2) * pin + .0036 * np.sin(v * 1.5 * PI + u * 5) * q + .0014 * np.sin(v * 6.5 + u * 11 + g * 2) * q ** .5)[None] * (1 - .45 * H * pinch[None]); sag = (1 - H) * .012 * q[None] ** 2
        put(at(K, I(L) * x[None] * 1.0, belly + fold + .004 - .010 * (v * v * q)[None], v[None] * wide + .010 * (q ** 2)[None], (e1, e2, e3)) - np.array([0, 0, 1.]) * sag[..., None], 61, 15)
    u, v = np.meshgrid(np.linspace(0, 1, 40, endpoint=False), np.linspace(-1, 1, 13), indexing='ij'); th = u * 2 * PI; rr = .0145 * (1 - .28 * v * v) + .0010 * np.sin(th * 5 + v * 4) + .0007 * np.sin(v * 9); k = 1 + .45 * I(loose); put(at(K, (v * .0145 + .002 * np.sin(th))[None] * (1 + .25 * I(loose)), .006 + (rr * .95 * np.cos(th))[None] * k, (rr * 1.12 * np.sin(th))[None] * k), 40, 13, True)
    one = np.ones(F)
    for i, (ln, off, lean) in enumerate(((.27, -.012, -.30), (.215, .012, .35))):
        N = 25; W = 7; p0 = K + O * .012 + c * off; p1 = p0 + a * .022 + O * .006 + c * lean * .03 - np.array([0, 0, .012]); ac = unit(a - a[:, 2:] * np.array([0, 0, 1.]) + O * .30 * (1 if i else -1)); st = strip_start([p0[0], p1[0], p1[0] + unit(a[0] * .3 + np.array([0, 0, -1.]) + O[0] * .25 + c[0] * lean * .4) * ln], ac[0], N, W, .044)
        X = silk(t, [(0. * one, p0, ac), (1.9 * one, p1, ac)], ln, st, (K0 - a * .30, K0 + a * .30, r + .003), wind=.22, N=N, W=W, wide=.044, sub=10); f = np.linspace(0, 1, N); pin = 1 - .60 * (1 - np.clip(f / .35, 0, 1)) ** 2; mid = X.mean(2, keepdims=True); Y = mid + (X - mid) * pin[None, :, None, None]; nn = unit(np.cross(np.gradient(X, axis=1), np.gradient(X, axis=2))); e = np.linspace(-1, 1, W); wave = (.0045 * np.cos(e * 2.2 * PI + i)[None] * (1 - f[:, None]) ** 1.5 + .0050 * np.sin(f[:, None] * 7.5 + 2.1 * i) * (e[None] + .25) + .0022 * np.sin(f[:, None] * 17 + e[None] * 2.4 + i)) * np.clip(f[:, None] / .12, 0, 1); put(Y + nn * wave[None, :, :, None], N, W)        # silk never hangs flat: pleats from the knot, a slow twist, small waves
    return np.concatenate(V, 1).astype(np.float32), np.concatenate(T_all).astype(np.int32)
def s3(T):
    """The bow is on his arm already, loosely tied. Close on the arm: she takes the two loops between thumb and fingers and draws them slowly apart; lets go; her hands lie still on his arm. The camera goes up to the two faces: she looks at him, her lids go down for a moment, and a small closed smile comes. She stays leaning toward him"""
    fresh(T, ('cloth',)); t, F = T.t, T.F; one = np.ones(F); wp = T.poses['white']; X3 = lambda v: V(v, F)
    h = np.interp(t, [0, 1.3, 2.0, 2.8, 4.], [0, 1.3, 1.78, 1.95, 2.0]); x = np.clip((h - t[0]) * FPS, 0, F - 1.001); i0 = x.astype(int); fx = x - i0; wp.at = lerp(wp.at[i0], wp.at[i0 + 1], fx); wp.L = {b: slerp(m[i0], m[i0 + 1], fx) for b, m in wp.L.items()}; wp.fk()      # he comes to rest with her; the staged turn to the field belongs to the next shot
    for b, k_ in (('spine', .04), ('chest', .05)): wp.add(b, rot('x', k_ * up(t, 1.3, 2.7)))      # he leans a little toward her
    # his arm: held out to her, the elbow lower than the shoulder, the forearm hangs down in front of him
    S = wp.P['uarm.R']; l1, l2 = WHITE.length('uarm.R', 'farm.R'), WHITE.length('farm.R', 'hand.R'); br = .006 * np.sin(2 * PI * .26 * t + 1.); d1 = unit(np.stack([-.30 + 0 * t, .84 + 0 * t, -.38 + br * 2], 1)); d2 = unit(np.array([-.62, .10, -.78])); E = S + d1 * l1; Hn = E + d2 * l2; r0 = wp.R['farm.R'].copy(); h0 = wp.R['hand.R'].copy(); wp.ik('uarm.R', 'farm.R', 'hand.R', Hn, d1 * 1. + np.array([0, .2, 0])); wp.world('hand.R', wp.R['farm.R'] @ T_(r0) @ h0); vis = T.d['v/white']; T.actor('white', wp, vis)
    S, E = wp.P['uarm.R'], wp.P['farm.R']; a = unit(E - S); O = knot_dir(wp, a); O = unit(O * .55 + unit(np.array([-1., -.10, .30]) - np.sum(np.array([-1., -.10, .30]) * a, 1, keepdims=True) * a) * .6); K0 = S + (E - S) * BOW_AT; c = np.cross(a, O); c = c * np.sign(c[:, 2:].mean()); w = head_of(T, 'white', F) + [0, 0, .08]
    pull = up(t, .10, 1.02); tight = up(t, .22, 1.05); free = up(t, 1.12, 1.30); lay = up(t, 1.16, 1.62); K = K0 + O * .088
    Lr = .066 + .034 * pull - .004 * free; Ll = .062 + .034 * up(t, .16, 1.06) - .004 * free; tipR = K - c * Lr[:, None] + O * (.014 * (1 - free) + .004)[:, None] - a * .004; tipL = K + c * Ll[:, None] + O * (.016 * (1 - free) + .004)[:, None] + a * .002
    T.d['v/whiteHorse'] = np.zeros(F, bool); Vb, Tb = bow_mesh(t, K0, O, c, a, {1: tipL, -1: tipR}, 1 - free, tight); T.d['m/bow/v'], T.d['m/bow/T'] = Vb, Tb; T.par('white', 'show_bow', 0 * one); T.d['r/shown'] = np.zeros(F, bool)
    gripR, gripL = K + (tipR - K) * .86, K + (tipL - K) * .86; restR, restL = K0 - c * .034 + a * .088 + O * .108, K0 + c * .046 + a * .092 + O * .066; near = 1.02 + .13 * up(t, 1.5, 2.8)
    for again in range(7):
        s = Person(LADY, t, (LX + .10, 10.50), .14, pel=np.stack([.05 * near, .010 * noise(t, 61, .2), -.115 + 0 * t], 1), hip=.05 + .42 * near, back=.02 + .24 * near, chest=.03 + .27 * near - .010 * pull, twist=.06 + 0 * t, seed=5, rate=.27, sway=.35); s.feet(); s.wrist = lambda *a_, **k_: Person.wrist(s, *a_, **{'lim': 30., **k_})       # her wrists stay nearly straight
        for q, G, rest, fd0, pd0, fd1, pd1, pole in (('.R', gripR, restR, [.22, -.86, .42], [.72, .30, .55], [-.05, -.93, -.22], -O, [-.55, .45, -.75]), ('.L', gripL, restL, [-.35, -.72, -.55], [-.62, .25, -.70], [-.12, -.90, -.35], -unit(O * .8 + c * .6), [.80, .35, -.35])):
            g = SIDE[q]; s.shoulder(q, .03, .22 * near); u, n = HAND['lady' + q]; h = LADY.length('hand' + q, 'fing1' + q); tgt = lerp(G, rest, lay) + (.020 * np.sin(PI * lay))[:, None] * O; fd = unit(lerp(X3(unit(fd0)), X3(unit(fd1)), lay)); pd = unit(lerp(X3(unit(pd0)), np.broadcast_to(pd1, (F, 3)), lay)); pt, cu = pinched(q); at = lerp(X3(pt), X3(u * h * 1.05 + n * .016), lay); op = bump(t, 1.08, 1.24, 1.30, 1.55)
            s.hand(q, tgt, fd, pd, pole, at, curl=tuple(c_ + (z - c_) * lay - .16 * op for c_, z in zip(cu, (.24, .26, .20))), th=.12); pinch(s, q, 1 - up(t, 1.10, 1.32)); forearm_turns(s, q)
        full = LADY.length('uarm.L', 'farm.L') + LADY.length('farm.L', 'hand.L'); miss = np.max([s.res[q] + np.maximum(0, np.linalg.norm(s.p.P['hand' + q] - s.p.P['uarm' + q], axis=1) - .94 * full) for q in SIDE], 0) * (t < 1.9); near = near + 1.6 * np.convolve(np.pad(miss, 14, mode='edge'), np.ones(29) / 29, 'valid')
    print('3: hands miss by', {q: round(float(v.max()), 3) for q, v in s.res.items()}, 'near', near.min().round(2), near.max().round(2))
    s.gaze(lerp(K, w, up(t, 1.10, 1.38)), tilt=.04 + .12 * up(t, 1.2, 2.3), lag=.10, freq=1.4, share=.52 + .24 * up(t, 1.1, 1.6), dart_=.6); s.face((2.62,), smile=.05 + .30 * up(t, 2.55, 3.25), glad=.28 * up(t, 2.60, 3.30), will=.18 * (1 - up(t, 1.6, 2.4)), jaw_open=.05 * (1 - up(t, 2.3, 2.7)), asym=.25); s.hand_in(T, 'lady'); T.court = s
    # his head is turned to her, level with hers; he only looks, and at the end the corner of his mouth answers a little
    C = wp.R['chest'].copy(); eye = wp.P['head'] + ap(C, [.09, 0, .095]); go = unit(late(face_of(s), .12, t) - eye); Rl = frame_from(go, np.array([0, 0, 1.])) @ rot('x', .03 + .012 * noise(t, 77, .3)) @ rot('y', -.02 + .012 * noise(t, 78, .35)); wp.world('neck', slerp(C, Rl, .45 * np.ones(F))); wp.world('head', slerp(C, Rl, .90 * np.ones(F))); T.actor('white', wp, vis); T.own = {}
    T.par('white', 'sk_blink', blinks(t, (.7, 2.16))); T.par('white', 'sk_smile', .08 + .10 * up(t, 2.9, 3.6)); T.par('white', 'sk_brow_up', .04 * one); meet(T, 'white', face_of(s)); T.event(.55, 'cloth', K[14], .5)
def rail_body(T, lean, x=(.20, .20), hard=.3, seed=7, y=10.665, yaw=.03, twist=0., pel=0., drop=0., elbows=0., deep=None, lift=0., side=0., at=LX):
    """She stands at the rail, both hands on it from the first to the last frame. lean 0..1: goes forward from the hips over her hands; elbows 0..1: they bend outward as she comes down"""
    t, F = T.t, T.F; one = np.ones(F); lean = lean * one; s = Person(LADY, t, (at, y), yaw, pel=np.stack([.060 + .045 * lean + pel, 0 * t, 0 * t - drop * lean], 1), hip=.09 + .36 * lean, back=.05 + .15 * lean, chest=.04 + .16 * lean, twist=twist, side=side, seed=seed, rate=.28, sway=.35, deep=deep); s.feet(); s.wrist = lambda *a_, **k_: Person.wrist(s, *a_, **{'lim': 46., **k_})
    for q in SIDE:
        g = SIDE[q]; k = elbows * lean; h = hard * one; s.shoulder(q, .02 + .10 * lean + lift, .10 + .16 * lean); X = (x[0] if q == '.L' else x[1]) * one
        s.hand(q, V([0, RAIL_Y - .052, RAIL_Z + .010], F) + (LX + g * X)[:, None] * np.array([1., 0, 0]), V([g * -.12, -1, -.18], F), V([0, -.1, -1], F), lerp(V([g * .8, .75, -.25], F), V([g * 1., .30, .25], F), k), 'palm', curl=(.62 + .22 * h, .70 + .25 * h, .40 + .15 * h), th=.30 + .15 * h); forearm_turns(s, q)      # the palm lies on the rail (its front edge: y 10.235), the fingers go round the edge
    return s
def s8(T):
    """After the AI example (refs/ai-princess-acting.mp4, first cut): she has found him far down the field and goes slowly forward from the hips to see better. That is all"""
    fresh(T); t, F = T.t, T.F; go = .10 + .42 * up(t, -.35, 1.45); s = rail_body(T, go, seed=2, hard=.25 + .25 * go, elbows=.6, twist=.10)
    s.gaze(lerp(V([14, -3, 2.0], F), V([30, .5, 2.4], F), up(t, .0, .7)), lag=.10, freq=1.4, share=.80, dart_=.7, nod=-.05 * go); s.face((.72,), will=.22 + .14 * go, fear=.12, jaw_open=.05, asym=.3); s.hand_in(T, 'lady'); T.court = None
def s15(T):
    """Second cut of the example: she held her breath; he is still in the saddle; it goes out of her through open lips, the shoulders sink, and only then the smile comes, eyes and mouth together. Both hands stay on the rail"""
    fresh(T, ('breath',)); t, F = T.t, T.F; one = np.ones(F); out = up(t, .10, .62); smile = up(t, .34, .86); look = np.stack([key(t, [(-.1, 11.), (1.2, 17.)]), -1.05 * one, 2.4 * one], 1)
    s = rail_body(T, .30 - .16 * out, seed=4, hard=.75 - .55 * out, yaw=.10, twist=.10 + .06 * up(t, .3, 1.2), deep=1.3 - 2.1 * out, lift=.09 * (1 - out), side=.02 * out, elbows=.4)
    s.gaze(look, tilt=.07 * up(t, .30, .95), lag=.12, freq=1.5, share=.85, dart_=.6); s.face((.30,), fear=.55 * (1 - up(t, .16, .60)), glad=.78 * smile, jaw_open=.04 + .15 * bump(t, .08, .32, .42, .95) + .03 * smile, asym=.25); s.hand_in(T, 'lady'); T.event(.2, 'breath', s.p.P['head'][6], .4, who='lady'); T.court = s
def s16(T):
    """Third cut: hands quiet on the rail. She follows him with her eyes, a small smile with closed lips; when he has bowed she answers with one slow nod, her eyes stay on him"""
    fresh(T, ('breath',)); t, F = T.t, T.F; w = head_of(T, 'white', F); turn = np.arctan2(w[:, 0] - LX, 10.7 - w[:, 1]); out = .10 + .22 * up(t, .2, 1.6); nod = spline(t, [(-1, 0), (1.34, 0), (1.78, 1), (1.94, .92), (2.35, .15), (2.6, 0)])
    s = rail_body(T, out, x=(.10, .30), seed=6, hard=.25, y=10.70, yaw=.10 + .10 * turn[0], twist=.25 * late(turn, .16, t) - .05, elbows=.3, at=LX + .03)
    s.gaze(w + [0, 0, .08], nod=.15 * nod, tilt=.05 * up(t, .3, 1.2), freq=1.5, share=.86, dart_=.6); s.face((.9, 1.70), smile=.14 + .14 * up(t, .5, 1.5) - .10 * up(t, 1.9, 2.4), glad=.12 + .16 * up(t, .5, 1.5) - .12 * up(t, 1.9, 2.4), asym=.25); s.hand_in(T, 'lady'); meet(T, 'white', face_of(s), up(t, .02, .10)); T.court = s
def s25(T):
    """Last cut: she sees him go down. For a moment nothing moves; her lips part, the hands close on the rail, and she pulls herself forward and down over it, quickly and then slower, the head low between the shoulders. After that only her eyes and her breath. Brows go down and together, not up"""
    fresh(T, ('breath', 'cloth')); t, F = T.t, T.F; look = V([-.05, -2.6, .40], F); grab = up(t, .16, .36); k = np.clip((t - .32) / .92, 0, 1); go = 1 - (1 - ease(k ** .72)) ** 1.25 + .03 * up(t, 1.1, 1.8)
    s = rail_body(T, .02 + .98 * go, x=(.235, .235), hard=.25 + .75 * grab, seed=7, deep=-.2 + 1.4 * grab - .7 * up(t, .8, 1.3), elbows=.72, drop=.03, lift=.03 * grab)
    s.gaze(look, lag=.05, nod=-.04 * go, freq=1.8, share=.86, dart_=1.2); s.face((), will=.30 * (1 - grab), fear=.12 + .80 * grab, wide=.26 * grab, jaw_open=.03 + .11 * grab - .03 * go, tears=.4 * go, asym=.25); s.hand_in(T, 'lady'); T.event(.22, 'breath', s.p.P['head'][4], .6, who='lady', gasp=True); T.event(.62, 'cloth', s.p.P['chest'][14], .4); T.court = s
def on_rail(s, q, w=1., x=.21, hard=0.):
    """court.on_rail, but the palm lies on the rail and the fingers go round its front edge"""
    g = SIDE[q]; hard = hard * np.ones(s.F); s.hand(q, V([0, RAIL_Y - .052, RAIL_Z + .010], s.F) + (LX + g * x * np.ones(s.F))[:, None] * np.array([1., 0, 0]), [g * -.12, -1, -.18], [0, -.1, -1], [g * .8, .75, -.25], 'palm', w, curl=(.62 + .22 * hard, .70 + .25 * hard, .40 + .15 * hard), th=.30 + .15 * hard); return s
SLIP, GO = .43, 1.24                                                       # the sword is hers; it leaves her hand
def s28(T):
    """The throw, acted after the AI clip the user liked (knight-fight/clips/compare-6-local-and-ai.mp4): a quick look at the hilt, both hands take it, then her eyes are on White and stay there. The right hand swings the sword up and back over her shoulder, the left finds the rail, she leans on it; hips, shoulder, arm come through one after the other, the sword goes, the arm swings on down. Her face is only determined; one short shout as it leaves her.
    The guard, king and queen stay as gasp.s28 made them: until SLIP the sword follows the same path"""
    old = T.d['p/sword_g#3'].astype(float).copy(); fresh(T, ('throw', 'cry')); T.events[:] = [e for e in T.events if e['t'] < .7]
    t, F = T.t, T.F; one = np.ones(F); W0 = V([0, -2.6, .95], F); G0 = old[int(np.searchsorted(t, .43))]
    reach = bump(t, .08, .32, .40, .58); cock = up(t, .60, .96); heave = up(t, 1.02, GO + .03); on = up(t, GO - .02, 1.60)
    at = np.stack([key(t, [(-.05, LX), (.04, LX), (.32, -1.51), (.40, -1.50), (.68, -1.60), (1.6, -1.62)]), key(t, [(-.05, 10.66), (.04, 10.66), (.32, 10.79), (.42, 10.80), (.70, 10.68), (1.0, 10.68), (1.35, 10.56), (1.6, 10.56)])], 1)
    yaw = key(t, [(.05, .03), (.32, .66), (.42, .62), (.72, -.14), (1.0, -.20), (1.30, .10), (1.6, .14)]); twist = key(t, [(.08, .02), (.33, .34), (.44, .28), (.72, -.28), (1.0, -.46), (1.10, -.36), (1.30, .30), (1.6, .40)])
    s = Person(LADY, t, at, yaw, pel=np.stack([.03 * reach + .05 * cock + .035 * heave, .02 * cock - .02 * heave, -.02 * reach - .045 * cock + .030 * heave - .015 * on], 1), hip=.05 + .06 * reach + .08 * cock + .05 * heave + .05 * on, back=.04 + .04 * reach + .01 * cock + .05 * heave + .04 * on, chest=.04 + .04 * reach - .05 * cock + .09 * heave + .05 * on, twist=twist, side=.09 * cock - .10 * heave, seed=8, sway=.3, deep=key(t, [(0, 0), (.30, .8), (.60, .3), (1.0, 1.6), (1.30, -1.0), (1.6, .2)]))
    ft = {}; ftz = {}; spot = lambda x, y, a, r: V([x + r[1] * np.cos(a) + r[0] * np.sin(a), y + r[1] * np.sin(a) - r[0] * np.cos(a), FLOOR + r[2]], F)
    for q, steps_ in (('.L', ((LX, 10.66, .03), (-1.54, 10.78, .60, .05, .21), (-1.55, 10.56, .0, .42, .62))), ('.R', ((LX, 10.66, .03), (-1.48, 10.84, .52, .13, .33), (-1.70, 10.88, -.40, .50, .74)))):
        r = LADY.rest['foot' + q]; ft[q] = spot(*steps_[0], r); an = .03 * one
        for x, y, a, st, en in steps_[1:]: w = up(t, st, en); ft[q] = lerp(ft[q], spot(x, y, a, r), w); ft[q][:, 2] += .05 * np.sin(PI * w); an = an + (a - an) * w
        ftz[q] = an
    push = up(t, 1.02, 1.32); ft['.R'][:, 2] += .09 * push; ft['.R'][:, 1] -= .05 * push; s.feet(ft['.L'], ft['.R']); [s.p.world('foot' + q, rot('z', ftz[q] - PI / 2 + SIDE[q] * .18) @ rot('y', c_ * push)) for q, c_ in (('.L', .0), ('.R', .8))]
    s.shoulder('.R', .03 + .06 * reach + .10 * cock + .12 * heave - .16 * on, .20 * reach - .16 * cock + .42 * heave); s.shoulder('.L', .03 + .06 * cock, .20 * reach + .10 * cock)
    s.gaze(lerp(lerp(W0, G0[:3, 3] + [0, 0, .06], up(t, .06, .14)), W0, up(t, .42, .56)), lag=.05, freq=2.4, share=.82, nod=.02 * cock, dart_=.6)
    # the sword: from the guard's fist up across her, upright beside her head, back over the shoulder, and out
    S = s.p.P['uarm.R']; v0 = np.array([.12, -3.9, 5.2]); atS = lambda y: np.array([np.interp(y, t, S[:, i]) for i in range(3)]); pt = lambda y, d: (y, atS(y) + np.array(d)); P1 = atS(GO) + [.03, -.33, .40]
    path = spline(t, [(SLIP - .04, G0[:3, 3] + [.02, 0, -.006]), (SLIP, G0[:3, 3]), (.54, [-1.42, 10.43, 2.70]), pt(.68, [-.17, -.24, .19]), pt(.82, [-.25, -.02, .15]), pt(.96, [-.23, .10, .12]), pt(1.05, [-.22, .10, .13]), pt(1.14, [-.14, -.08, .30]), (GO, P1), (GO + .05, P1 + v0 * .05)]); f = np.maximum(0, t - GO)[:, None]; fly = P1 + v0 * f - np.array([0, 0, 4.905]) * f * f; grip = np.where((t < SLIP)[:, None], old[:, :3, 3], np.where((t <= GO)[:, None], path, fly))
    ax = spline(t, [(SLIP - .05, G0[:3, 0]), (SLIP, G0[:3, 0]), (.54, [-.02, -.08, 1]), (.68, [.02, .10, 1]), (.82, [.10, .70, .85]), (.96, [.14, 1.0, .46]), (1.05, [.14, 1.0, .46]), (1.14, [.08, .80, .75]), (GO, [.02, .30, 1]), (GO + .16, [.0, .02, 1]), (1.8, [.0, -.05, 1])]); fl = spline(t, [(SLIP - .05, G0[:3, 2]), (SLIP, G0[:3, 2]), (.62, [.5, -.85, .0]), (.96, [.1, -.5, 1.]), (GO, [.12, -1, .1]), (1.8, [.12, -1, 0])])
    M = mat4(frame_from(ax, fl), grip); M[t < SLIP] = old[t < SLIP]; X = M[:, :3, 0]; cW = ap(s.W @ rot('z', .5 * twist), [1, 0, 0]); lW = ap(s.W @ rot('z', .5 * twist), [0, 1, 0]); front = unit(cW - np.sum(cW * X, 1, keepdims=True) * X); cross = bump(t, -.04, .30, .42, .60)[:, None]
    for q, al, st, arrive, gone in (('.L', -.085, .06, .32, .60), ('.R', .058, .08, .34, GO)):
        g = SIDE[q]; shut = up(t, arrive - .06, arrive + .03); free = up(t, gone - .02, gone + (.10 if q == '.R' else .06)); on_rail(s, q, x=.21, hard=.6); o = s.offset(q, 'grip'); u, n = HAND['lady' + q]; A0 = arm_of(s, q)
        inward = -g * np.cross(X, front); Rg = basis(unit(front * .72 + inward * .62 + X * .05), unit(inward * .75 - front * .66)) @ basis(u, n).T; held = grip + X * al; pole = unit(lW * g * (.80 - .5 * cross) - np.array([0, 0, 1.1]) - cW * .25)
        if q == '.R': pole = unit(lerp(pole, unit(V([-.75, .55, -.75], F)), cock)); pole = unit(lerp(pole, unit(V([-.95, .10, -.55], F)), heave))
        R1 = s.wrist(q, held, Rg, V(o, F), pole, lim=38., rod=X); W1 = held - ap(R1, o); p0 = np.array([np.interp(gone, t, W1[:, i]) for i in range(3)]); S0 = s.p.P['uarm' + q]
        if q == '.R':
            d0 = p0 - atS(gone); W2 = S0 + flow_dir(t, [(gone, d0), (gone + .07, [.08, -.47, .20]), (gone + .15, [.16, -.47, -.04]), (gone + .26, [.22, -.38, -.27]), (gone + .40, [.20, -.33, -.34])], np.array([.4, -2.4, .3])); k = up(t, gone + .02, gone + .28); R2 = slerp(basis(V(unit([.10, -.88, .45]), F), V(unit([.1, -.42, -.9]), F)), basis(V(unit([.35, -.75, -.55]), F), V(unit([.10, .52, -.85]), F)), k) @ basis(u, n).T; pole2 = V([-.9, .35, -.45], F)
        else:
            rail = np.array([-1.40, RAIL_Y - .052, RAIL_Z + .010]); off = s.offset(q, 'palm'); R2 = basis(V([-.10, -.95, -.25], F), V([0, .2, -1.], F)) @ basis(u, n).T; wr = rail - ap(R2, off)[0]; W2 = flow_dir(t, [(gone, p0), (gone + .10, p0 * .5 + wr * .5 + [.04, -.06, .03]), (gone + .24, wr)], np.array([.3, -.4, -1.2])); pole2 = V([.80, .55, -.55], F)
        done = t > gone; s.p.ik('uarm' + q, 'farm' + q, 'hand' + q, np.where(done[:, None], W2, W1), unit(lerp(pole, pole2, up(t, gone - .02, gone + .12)))); s.p.world('hand' + q, np.where(done[:, None, None], slerp(R1, R2, free), R1)); swing(s, q, A0, arm_of(s, q), (up(t, st, arrive - .03), up(t, st + .02, arrive), up(t, st + .04, arrive))); lax = .20 if q == '.R' else .24 + .40 * up(t, gone + .16, gone + .28); w = up(t, st, arrive)
        s.curl(q, tuple((.6 * (1 - w) + .22 * w * (1 - shut) + b * shut) * (1 - free) + c_ * lax * free for b, c_ in ((1.2, .7), (1.4, 1.1), (.95, .9))), (.2 + .6 * shut) * (1 - free) + .12 * free); s.thumb(q, shut * (1 - free) + .10 * (1 - shut) + .12 * free); s.res[q] = np.where((t > arrive) & (t <= gone), np.linalg.norm(s.p.P['hand' + q] + ap(s.p.R['hand' + q], o) - held, axis=1), 0); forearm_turns(s, q)
    print('28: hands miss the grip by at most', {q: round(float(v.max()), 3) for q, v in s.res.items()})
    shout = bump(t, GO - .12, GO + .03, GO + .16, GO + .38); s.face((.44,), will=(.35 + .45 * up(t, .1, .5)) * (1 - .9 * shout) * (1 - .8 * up(t, GO + .1, GO + .4)), press=.12 * bump(t, .35, .65, 1.02, 1.12), shout=.78 * shout, fear=.40 * up(t, GO + .15, GO + .4), jaw_open=.04 * up(t, GO + .1, GO + .3), asym=.08); s.hand_in(T, 'lady'); T.court = s
    his = t < SLIP; T.prop('sword_g#2', M, his); T.prop('sword_g#3', M, ~his); T.event(GO, 'throw', P1, 1., prop='sword_g#3'); T.event(GO - .06, 'cry', s.p.P['head'][28], 1., who='lady'); T.event(.72, 'cloth', S[18], .5)
SHOTS = {3: s3, 8: s8, 15: s15, 16: s16, 25: s25, 28: s28}
