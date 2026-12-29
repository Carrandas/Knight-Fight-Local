"""The king below the beard: tunic, robe, ermine, boots, hands, crown. Cloth comes from brute_robe.py in the seated pose and is turned back to the rest pose, so that sitting gives exactly the simulated folds."""
import bpy, os
import numpy as np
import bl
from brute_bl import *
from common import ROOT
SK_BELT = 1.035
def back(V, W, M, sk):
    """Seated place -> rest place, with the same weights"""
    A = np.zeros((len(V), 4, 4))
    for i, b in enumerate(sk.names):
        if W[:, i].max() <= 0: continue
        T = M[i].copy(); T[:3, 3] = M[i][:3, 3] - M[i][:3, :3] @ sk.rest[b]; A += W[:, i][:, None, None] * T
    return np.linalg.solve(A[:, :3, :3], (V - A[:, :3, 3])[..., None])[..., 0]
def smooth(W, nu, nv, closed, it=12):
    G = W.reshape(nv, nu, -1)
    for _ in range(it): p = np.pad(G, ((1, 1), (0, 0), (0, 0)), 'edge'); q = np.roll(G, 1, 1) + np.roll(G, -1, 1) if closed else np.pad(G, ((0, 0), (1, 1), (0, 0)), 'edge')[:, :-2] + np.pad(G, ((0, 0), (1, 1), (0, 0)), 'edge')[:, 2:]; G = (2 * G + p[:-2] + p[2:] + q) / 6
    return G.reshape(nu * nv, -1)
def only(W, sk, bad): W = W.copy(); W[:, [i for i, b in enumerate(sk.names) if bad(b)]] = 0; s = W.sum(1, keepdims=True); W[s[:, 0] < 1e-6, sk.names.index('chest')] = 1; return W / W.sum(1, keepdims=True)
def weigh(o, W, sk):
    for i, b in enumerate(sk.names):
        w = np.round(W[:, i], 3)
        if w.max() < .004: continue
        g = o.vertex_groups.new(name=b)
        for q in np.unique(w):
            if q > .003: g.add(np.nonzero(w == q)[0].tolist(), float(q), 'REPLACE')
def cell(nu, nv, closed): return np.array([(i * nu + j, i * nu + (j + 1) % nu, (i + 1) * nu + (j + 1) % nu, (i + 1) * nu + j) for i in range(nv - 1) for j in range(nu if closed else nu - 1)])
def gridnormal(G, closed):
    du = (np.roll(G, -1, 1) - np.roll(G, 1, 1)) if closed else np.gradient(G, axis=1); n = np.cross(du, np.gradient(G, axis=0)); return n / np.maximum(1e-9, np.linalg.norm(n, axis=2, keepdims=True))
def lap(V):
    """The tunic over the knees: hangs in between the thighs and falls over the knees in folds (the simulated one lay there like a board)"""
    V = V.copy(); r0 = 48; nv, nu = V.shape[:2]; ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); rng = np.random.default_rng(4)
    for j in range(nu):
        C = V[r0:, j].copy(); w = float(ss(.33, .45, C[-1, 0]));
        if w <= 0: continue
        s = np.r_[0, np.cumsum(np.hypot(np.diff(C[:, 0]), np.diff(C[:, 2])))]; s2 = s * (1 + .50 * ss(0, .3, s)); edge = .455 + .012 * np.sin(j * .9); x0 = C[0, 0]; run = edge - x0; R_ = .055; arc = np.clip((s2 - run) / R_, 0, np.pi / 2); down = np.clip(s2 - run - R_ * np.pi / 2, 0, None); x = x0 + np.minimum(s2, run) + R_ * np.sin(arc); zt = np.interp(np.minimum(x, edge), np.maximum.accumulate(C[:, 0]) + np.arange(len(C)) * 1e-6, C[:, 2]); z = zt - R_ * (1 - np.cos(arc)) - down; y = C[:, 1]; k_ = ss(0, .14, s2)
        between = np.exp(-(y / .050) ** 2); side = ss(.15, .235, np.abs(y)); hang = arc / (np.pi / 2); f1 = np.sin(y * 78 + 1.2 + 5 * s2) * .55 + np.sin(y * 133 + 3 * s2) * .45
        z = z - k_ * (.078 * between + .040 * side) * (1 - .3 * hang) + k_ * (1 - hang) * .0150 * f1; x = x + hang * (.026 * f1 - .045 * between); C2 = np.stack([x, y * (1 - .05 * hang), z], 1); V[r0:, j] = C * (1 - w) + C2 * w
    G_ = V[r0 - 3:]
    for _ in range(2): Z = np.pad(np.concatenate([G_[:, -1:], G_, G_[:, :1]], 1), ((1, 1), (0, 0), (0, 0)), 'edge'); G_ = (2 * G_ + Z[:-2, 1:-1] + Z[2:, 1:-1] + Z[1:-1, :-2] + Z[1:-1, 2:]) / 6
    V[r0:] = G_[3:]; return V
def velvet(name, col, sheen, gold=None):
    m, g, out = mat(name); p = g.n('ShaderNodeBsdfPrincipled'); tc = g.n('ShaderNodeTexCoord'); n1 = g.n('ShaderNodeTexNoise', i_Scale=9., i_Detail=4.); n2 = g.n('ShaderNodeTexNoise', i_Scale=1400., i_Detail=2.); [g.l(tc.outputs['Object'], n.inputs[0]) for n in (n1, n2)]; f = g.m('MULTIPLY', g.m('SUBTRACT', n1.outputs[0], .38), 3., clamp=True); C = g.mix(f, (*[c * (.82 if gold else .6) for c in col], 1), (*[c * (1.18 if gold else 1.5) for c in col], 1)); rough = .75
    if gold: uv = g.n('ShaderNodeUVMap', uv_map='UVMap'); t = g.n('ShaderNodeTexImage', image=image(gold, True)); g.l(uv.outputs[0], t.inputs[0]); C = g.mix(t.outputs[0], C, (.62, .40, .13, 1)); g.l(t.outputs[0], p.inputs['Metallic']); rough = g.m('SUBTRACT', .75, g.m('MULTIPLY', t.outputs[0], .40)); sh = g.m('SUBTRACT', 1., t.outputs[0]); g.l(sh, p.inputs['Sheen Weight'])
    else: setk(p, 'Sheen Weight', 1.)
    g.val(rough, p.inputs['Roughness']); setk(p, 'Sheen Roughness', .32); setk(p, 'Sheen Tint', (*sheen, 1)); setk(p, 'Specular IOR Level', .2); g.l(C, p.inputs['Base Color']); b = g.n('ShaderNodeBump', i_Strength=.5, i_Distance=.0004); g.l(n2.outputs[0], b.inputs['Height']); g.l(b.outputs[0], p.inputs['Normal']); g.l(p.outputs[0], out.inputs[0]); return m
def goldmat():
    m, g, out = mat('king.gold'); p = g.n('ShaderNodeBsdfPrincipled'); tc = g.n('ShaderNodeTexCoord'); n = g.n('ShaderNodeTexNoise', i_Scale=55., i_Detail=6.); n2 = g.n('ShaderNodeTexNoise', i_Scale=260., i_Detail=3.); [g.l(tc.outputs['Object'], q.inputs[0]) for q in (n, n2)]; setk(p, 'Metallic', 1.); f = g.m('MULTIPLY', g.m('SUBTRACT', n.outputs[0], .42), 3.5, clamp=True); g.l(g.mix(f, (.50, .30, .095, 1), (.83, .56, .23, 1)), p.inputs['Base Color']); g.l(g.m('ADD', .20, g.m('MULTIPLY', n2.outputs[0], .28)), p.inputs['Roughness']); b = g.n('ShaderNodeBump', i_Strength=.6, i_Distance=.0006); g.l(n.outputs[0], b.inputs['Height']); g.l(b.outputs[0], p.inputs['Normal']); g.l(p.outputs[0], out.inputs[0]); return m
def embroidery(f, nu, nv, res=2048):
    """Gold scrolls on the chest of the tunic and a band around the collar, as a mask in the tunic's own grid (front in the middle)"""
    try:
        import numpy as _; I = np.zeros((res, res), np.float32); yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / res
        def stroke(P, w):
            for x, y in P:
                r = int(w * 3 * res) + 2; cx, cy = int(x * res), int(y * res); s = (slice(max(0, cy - r), min(res, cy + r)), slice(max(0, cx - r), min(res, cx + r))); d = np.hypot((xx[s] - x) * 1.9, yy[s] - y); I[s] = np.maximum(I[s], np.clip((w - d) / w * 2.5, 0, 1))
        for sd in (1, -1):
            stroke([(.5 + sd * .006, y) for y in np.linspace(.0, .235, 260)], .0028)
            for y0, r, tr in ((.10, .034, 1), (.145, .030, 1), (.185, .024, 1), (.222, .016, 1), (.115, .018, -1), (.165, .015, -1)):
                a = np.linspace(0, 4.3 * np.pi / 1.4, 220); rr = r * (1 - a / a[-1] * .86); cx = .5 + sd * (.012 + r * .62); stroke(np.stack([cx - sd * rr * .62 * np.cos(a), y0 - tr * rr * np.sin(a)], 1), .0024)
            stroke(np.stack([.5 + sd * np.linspace(.01, .085, 160), .10 - np.linspace(0, 1, 160) ** 1.7 * .055], 1), .0028)
        I[int(.004 * res):int(.03 * res)] = np.maximum(I[int(.004 * res):int(.03 * res)], (.55 + .45 * np.sin(xx[int(.004 * res):int(.03 * res)] * 900) * np.sin(yy[int(.004 * res):int(.03 * res)] * 700))); b0, b1 = int(.955 * res), int(.985 * res); I[b0:b1] = np.maximum(I[b0:b1], (.5 + .5 * np.sin(xx[b0:b1] * 700) * np.sin(yy[b0:b1] * 520)) ** .7); im = bpy.data.images.new('emb', res, res, is_data=True); px = np.ones((res, res, 4), 'f'); px[:, :, :3] = I[::-1, :, None]; im.pixels.foreach_set(px.ravel()); im.filepath_raw = f; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im); return f
    except Exception as e: print('Error embroidery', e); return None
def add(col, rig, sk, O):
    k = SCALE['king']; q = dict(np.load(CACHE + '/king_robe.npz')); M = q['M']; purple = velvet('king.purple', (.115, .017, .175), (.80, .50, 1.)); blue = velvet('king.blue', (.008, .026, .082), (.30, .44, .80), embroidery(TEX + '/king_gold.png', 0, 0)); gold = goldmat(); arms = ('uarm', 'farm', 'hand', 'fing', 'thum', 'pauld', 'rere', 'cout'); G = {}
    for n in ('tunic', 'robe', 'sleeve.L', 'sleeve.R'):
        nu, nv = q[n + '.n']; closed = n != 'robe'; W = q[n + '.w']; W = only(W, sk, (lambda b: b.startswith(arms) or b == 'head') if 'sleeve' not in n else (lambda b: not b.startswith(arms + ('clav',)))); W = smooth(W, nu, nv, closed); V = q[n + '.v'].astype(float); V = lap(V.reshape(nv, nu, 3)).reshape(-1, 3) if n == 'tunic' else V; R = back(V, W, M, sk); f = cell(nu, nv, closed); u = np.stack([np.stack([(f % nu) / nu if not closed else np.stack([f[:, 0] % nu, f[:, 0] % nu + 1, f[:, 0] % nu + 1, f[:, 0] % nu], 1) / nu, 1 - (f // nu) / (nv - 1)], -1)])[0]; o = O['k.' + n] = newmesh('king.' + n, R, f, col, blue if n == 'tunic' else purple, u); weigh(o, W, sk); bl.follow(o, rig); s = o.modifiers.new('fine', 'SUBSURF'); s.levels = s.render_levels = 1; t = o.modifiers.new('thick', 'SOLIDIFY'); t.thickness = .006; t.offset = -1; G[n] = (V.reshape(nv, nu, 3), W.reshape(nv, nu, -1), closed)
    # ermine: strips laid over the cloth
    parts = []; spine = q['M'][[sk.names.index(b) for b in ('pelvis', 'spine', 'chest', 'neck')], :3, 3]; arm_ = {s_: q['M'][[sk.names.index(b + s_) for b in ('uarm', 'farm', 'hand')], :3, 3] for s_ in ('.L', '.R')}
    def near_line(P, L):
        best, bd = None, None
        for a_, b_ in zip(L[:-1], L[1:]): t_ = np.clip(((P - a_) @ (b_ - a_)) / ((b_ - a_) @ (b_ - a_)), 0, 1)[..., None]; c_ = a_ + t_ * (b_ - a_); d_ = np.linalg.norm(P - c_, axis=-1, keepdims=True); best, bd = (c_, d_) if best is None else (np.where(d_ < bd, c_, best), np.minimum(bd, d_))
        return best
    inner = lambda P: near_line(P, spine)
    def strip(V, W, ax, a0, wid_, n, bulge, flip=1, closed=False):
        """Surface points within `width` from an edge along axis ax, resampled to n points across, lifted like a roll of fur"""
        V, W = (V, W) if ax == 1 else (V.swapaxes(0, 1), W.swapaxes(0, 1)); V, W = (V, W) if a0 == 0 else (V[:, ::-1], W[:, ::-1]); s = np.concatenate([np.zeros((len(V), 1)), np.cumsum(np.linalg.norm(np.diff(V, axis=1), axis=2), 1)], 1); t = np.linspace(-.0, 1, n); P = np.zeros((len(V), n, 3)); Q = np.zeros((len(V), n, W.shape[2]))
        for i in range(len(V)):
            width = wid_[i] if np.ndim(wid_) else wid_
            for c in range(3): P[i, :, c] = np.interp(t * width, s[i], V[i, :, c])
            for c in np.nonzero(W[i].max(0) > 0)[0]: Q[i, :, c] = np.interp(t * width, s[i], W[i, :, c])
        nrm = gridnormal(P, False) if not closed else gridnormal(P.swapaxes(0, 1), True).swapaxes(0, 1)
        for _ in range(3): nrm = (nrm + np.roll(nrm, 1, 0) + np.roll(nrm, -1, 0)) if closed else nrm; nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
        flip = np.sign((nrm * (P - inner(P))).sum())
        P = P + nrm * flip * (bulge * np.sin(np.clip(t, .0, 1) * np.pi) ** .45 + .002)[None, :, None]; parts.append((P, Q, closed, nrm * flip))
    def over(part):
        """The broad collar lies on the sleeves' shoulders too: points inside them are lifted out, evened, lifted again, and move with the sleeve there"""
        from mathutils.kdtree import KDTree
        def tree(V):
            t = KDTree(len(V)); [t.insert(p, i) for i, p in enumerate(V)]; t.balance()
            def look(X): r = [t.find(p) for p in X]; return np.array([a[1] for a in r]), np.array([a[2] for a in r])
            return look
        P, Q, closed, nr = part; SV, SN, SW = [], [], []
        for s_ in ('.L', '.R'): V, W, _ = G['sleeve' + s_]; N = gridnormal(V, True); N *= np.sign((N * (V - near_line(V, arm_[s_]))).sum()); SV.append(V[2:30].reshape(-1, 3)); SN.append(N[2:30].reshape(-1, 3)); SW.append(W[2:30].reshape(-1, W.shape[2]))
        SV, SN, SW = map(np.concatenate, (SV, SN, SW)); X = P.copy(); moved = np.zeros(P.shape[:2]); look = tree(SV)
        for it in range(5):
            i, d = look(X.reshape(-1, 3)); i = i.reshape(X.shape[:2]); h = ((X - SV[i]) * SN[i]).sum(2); near = (d.reshape(h.shape) < .11); push = np.where(near & (h < .020) & (h > -.09), .020 - h, 0); X = X + push[..., None] * SN[i]; moved = np.maximum(moved, np.clip(push / .02, 0, 1))
            if it < 4: Z = np.pad(X, ((1, 1), (1, 1), (0, 0)), 'edge'); S_ = (Z[:-2, 1:-1] + Z[2:, 1:-1] + Z[1:-1, :-2] + Z[1:-1, 2:]) / 4; e_ = np.ones(X.shape[:2]); e_[0] = e_[-1] = 0; e_[:, 0] = 0; X = X + (S_ - X) * .5 * e_[..., None]
        for _ in range(4): moved = np.pad(moved, 1, 'edge'); moved = (moved[:-2, 1:-1] + moved[2:, 1:-1] + moved[1:-1, :-2] + moved[1:-1, 2:] + 2 * moved[1:-1, 1:-1]) / 6
        Q = Q * (1 - .8 * moved[..., None]) + SW[i] * (.8 * moved[..., None]); N = gridnormal(X, False); N *= np.sign((N * nr).sum()); parts[-1] = (X, Q, closed, N)
    Vr, Wr, _ = G['robe']; c = Vr[40].mean(0); n = gridnormal(Vr, False); fl = np.sign(((Vr - Vr.mean(1, keepdims=True)) * n)[8:30].sum()); strip(Vr[4:], Wr[4:], 1, 0, .100 * k, 10, .016, fl); strip(Vr[4:], Wr[4:], 1, 1, .100 * k, 10, .016, -fl); ed_ = np.minimum(np.arange(Vr.shape[1]), np.arange(Vr.shape[1])[::-1]); strip(Vr, Wr, 0, 0, .245 * k * (.50 + .50 * np.clip((ed_ - 3) / 22, 0, 1) ** .8), 22, .020, -fl); over(parts[-1])
    for n in ('sleeve.L', 'sleeve.R'): inner = lambda P, L=arm_[n[-2:]]: near_line(P, L); V, W, _ = G[n]; nn = gridnormal(V, True); f2 = np.sign(((V - V.mean(1, keepdims=True)) * nn).sum()); strip(V, W, 0, 1, .07 * k, 9, .013, f2, True)
    vs, ws, fs, us, ns, o0 = [], [], [], [], [], 0
    for i, (P, Q, closed, nr) in enumerate(parts):
        a, b = P.shape[:2]; f = np.array([(x * b + y, ((x + 1) % a) * b + y, ((x + 1) % a) * b + y + 1, x * b + y + 1) for x in range(a if closed else a - 1) for y in range(b - 1)]); u = np.stack([np.stack([f[:, 0] // b, f[:, 0] // b + 1, f[:, 0] // b + 1, f[:, 0] // b], 1) / a * .98 + .01, (f % b) / (b - 1) * .17 + i * .195 + .01], -1); vs.append(P.reshape(-1, 3)); ws.append(Q.reshape(a * b, -1)); fs.append(f + o0); us.append(u); ns.append(nr.reshape(-1, 3)); o0 += a * b
    V, W, F, UV, NN = map(np.concatenate, (vs, ws, fs, us, ns)); W /= np.maximum(1e-9, W.sum(1, keepdims=True)); R = back(V, W, M, sk); fur = simple('king.fur', (.62, .57, .48), .9, .1); e = O['k.ermine'] = newmesh('king.ermine', R, F, col, fur, UV); weigh(e, W, sk); bl.follow(e, rig); e.add_rest_position_attribute = True; s = e.modifiers.new('thick', 'SOLIDIFY'); s.thickness = .004; s.offset = -1
    # fur: short hairs on the strips, black tails in between. Made in the rest pose, follows the ermine
    rng = np.random.default_rng(6); Fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 0]]); A = np.linalg.norm(Fn, axis=1); T = np.zeros((len(V), 3, 3)); 
    for i, b in enumerate(sk.names): T += W[:, i][:, None, None] * M[i][:3, :3]
    FW = W[F].mean(1)
    def hairs(f, L, lift, K, spread, r, name, mt, pt=None):
        """Ribbons (a mesh), every one with the weights of its own face of the strip: none can stay behind"""
        n = len(f); u, v = pt if pt is not None else rng.random((2, n)); w = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1); at = lambda X: np.einsum('ij,ijk->ik', w, X[F[f]]); p = at(V); nr = at(NN); nr /= np.linalg.norm(nr, axis=1)[:, None]; d = np.array([0, 0, -1.]) + rng.normal(0, spread, p.shape); d -= nr * (d * nr).sum(1)[:, None]; d /= np.linalg.norm(d, axis=1)[:, None]; t = np.linspace(0, 1, K)[None, :, None]; X = nr[:, None] * lift * (t - .45 * t * t) + d[:, None] * t * (.35 + .5 * t); X = X * (L * rng.uniform(.7, 1.2, n))[:, None, None]; sd = np.cross(d, nr) + nr * rng.normal(0, .5, n)[:, None]; sd /= np.linalg.norm(sd, axis=1)[:, None]; hw = r * (1 - t ** 2 * .85) * rng.uniform(.7, 1.3, n)[:, None, None]; X = np.stack([X - sd[:, None] * hw, X + sd[:, None] * hw], 2) + p[:, None, None]; fw = np.repeat(at(W), 2 * K, 0); fw /= fw.sum(1, keepdims=True); R_ = back(X.reshape(-1, 3), fw, M, sk); i = np.arange(n)[:, None] * 2 * K + np.arange(K - 1)[None] * 2; ff = np.stack([i, i + 1, i + 3, i + 2], -1).reshape(-1, 4); ob = O[name] = newmesh('king.' + name, R_, ff, col, mt); weigh(ob, fw, sk); bl.follow(ob, rig)
    def furmat(name, c, sheen): m, g, out = mat(name); p = g.n('ShaderNodeBsdfPrincipled'); ge = g.n('ShaderNodeNewGeometry'); f = ge.outputs['Random Per Island']; g.l(g.mix(f, (*[x * .78 for x in c], 1), (*[min(.95, x * 1.1) for x in c], 1)), p.inputs['Base Color']); setk(p, 'Roughness', .75); setk(p, 'Specular IOR Level', .15); setk(p, 'Sheen Weight', sheen); no = g.n('ShaderNodeVectorTransform') if False else None; g.l(p.outputs[0], out.inputs[0]); return m
    hairs(rng.choice(len(F), 26000, p=A / A.sum()), .019, 1.0, 3, .55, .00055, 'fur', furmat('king.furhair', (.80, .75, .66), .3)); sp = rng.choice(len(F), 400, p=A / A.sum()); keep = [sp[0]]; C = V[F].mean(1)
    for x in sp[1:]:
        if np.linalg.norm(C[keep] - C[x], axis=1).min() > .050: keep.append(x)
    q_ = 26; f = np.repeat(np.array(keep), q_); u0 = np.repeat(rng.uniform(.35, .65, (len(keep), 2)), q_, 0) + rng.normal(0, .13, (len(f), 2)); hairs(f, .030, 1.15, 3, .12, .0009, 'tails', furmat('king.tailhair', (.014, .011, .010), .0), np.clip(u0, 0, 1).T)
    # belt: a strip over the tunic at the waist
    Vt, Wt, _ = G['tunic']; zz = Vt[:, :, 2].mean(1); i0 = int(np.argmin(abs(zz - SK_BELT * k))); ring = slice(i0 - 1, i0 + 3); B0, BW0 = Vt[ring], Wt[ring]; c0 = B0.mean((0, 1)); nn = gridnormal(Vt, True)[ring]; nn = nn * np.sign(((B0 - c0) * nn).sum()); prof = np.array([[-.022, .001], [-.021, .0085], [-.016, .0100], [.016, .0100], [.021, .0085], [.022, .001]]); mid_, mw, mn = B0[1:3].mean(0), BW0[1:3].mean(0), nn.mean(0)
    for _ in range(4): mid_ = (np.roll(mid_, 1, 0) + 2 * mid_ + np.roll(mid_, -1, 0)) / 4; mn = (np.roll(mn, 1, 0) + 2 * mn + np.roll(mn, -1, 0)) / 4
    mn /= np.linalg.norm(mn, axis=1)[:, None]; P = np.stack([mid_ + np.array([0, 0, -a]) + mn * b for a, b in prof]); nb = P.shape[1]; BWt = np.tile(mw / mw.sum(1, keepdims=True), (len(prof), 1)); fb = cell(nb, len(prof), True); uu = np.stack([np.stack([fb[:, 0] % nb, fb[:, 0] % nb + 1, fb[:, 0] % nb + 1, fb[:, 0] % nb], 1) / nb, (fb // nb) / (len(prof) - 1.)], -1)
    lm, g, out = mat('king.beltleather'); p = g.n('ShaderNodeBsdfPrincipled'); uv = g.n('ShaderNodeUVMap', uv_map='UVMap'); sx = g.n('ShaderNodeSeparateXYZ'); g.l(uv.outputs[0], sx.inputs[0]); wv = g.m('SINE', g.m('MULTIPLY', sx.outputs[0], 2 * np.pi * 40.)); wy = g.m('SINE', g.m('MULTIPLY', sx.outputs[1], np.pi * 3.)); o_ = g.m('MULTIPLY', g.m('ADD', g.m('MULTIPLY', wv, wy), .25), 4., clamp=True); g.l(g.mix(o_, (.035, .018, .010, 1), (.60, .39, .13, 1)), p.inputs['Base Color']); g.l(o_, p.inputs['Metallic']); setk(p, 'Roughness', .38); bu = g.n('ShaderNodeBump', i_Strength=.8, i_Distance=.002); g.l(o_, bu.inputs['Height']); g.l(bu.outputs[0], p.inputs['Normal']); g.l(p.outputs[0], out.inputs[0]); o = O['k.belt'] = newmesh('king.belt', back(P.reshape(-1, 3), BWt, M, sk), fb, col, lm, uu); weigh(o, BWt, sk); bl.follow(o, rig)
    j = int(np.argmax(mid_[:, 0] - 4 * abs(mid_[:, 1] - mid_[:, 1].mean()))); c = mid_[j] + mn[j] * .013; n_ = mn[j]; e1 = np.cross([0, 0, 1.], n_); e1 /= np.linalg.norm(e1); e2 = np.cross(n_, e1); a = np.linspace(0, 2 * np.pi, 41)[:-1]; pr = np.array([[0, .008], [.55, .0085], [.68, .004], [.80, .008], [.92, .009], [1., .002], [1., -.012]]); BP = np.stack([c + (np.cos(a)[:, None] * e1 * .044 + np.sin(a)[:, None] * e2 * .032) * q0 + n_ * (h0 - .004) for q0, h0 in pr]); bw = np.tile(mw[j] / mw[j].sum(), (BP.size // 3, 1)); o = O['k.buckle'] = newmesh('king.buckle', back(BP.reshape(-1, 3), bw, M, sk), cell(40, len(pr), True), col, gold); weigh(o, bw, sk); bl.follow(o, rig)
    # hands and boots from the body itself
    B, BW, BF = q['body.rest'].astype(float), q['body.w'], q['body.f']; from brute_np import relax, vnormals
    ix = lambda names: [i for i, n in enumerate(sk.names) if n.startswith(names)]; hand = BW[:, ix(('hand', 'fing', 'thum'))].sum(1); low = B[:, 2] < .43 * k; allF = np.load(ROOT + '/assets/base/head_base.npz')['body.L'].reshape(-1, 4)
    def cutout(mask, name, m, grow=0., it=0):
        f = allF[mask[allF].all(1)]; u = np.unique(f); j = np.full(len(B), -1); j[u] = np.arange(len(u)); V = B[u]; f = j[f]; 
        if it: V = relax(V, f, it); V = V + vnormals(V, f) * grow
        o = O[name] = newmesh('king.' + name, V, f, col, m); w = BW[u] / np.maximum(1e-9, BW[u].sum(1, keepdims=True)); weigh(o, w, sk); bl.follow(o, rig); return o
    sm, g, out = mat('king.hand'); p = g.n('ShaderNodeBsdfPrincipled'); tc = g.n('ShaderNodeTexCoord'); n = g.n('ShaderNodeTexNoise', i_Scale=60., i_Detail=5.); vo = g.n('ShaderNodeTexVoronoi', i_Scale=900.); [g.l(tc.outputs['Object'], x.inputs[0]) for x in (n, vo)]; g.l(g.mix(g.m('MULTIPLY', g.m('SUBTRACT', n.outputs[0], .35), 2.5, clamp=True), (.58, .30, .22, 1), (.66, .42, .33, 1)), p.inputs['Base Color']); setk(p, 'Roughness', .5); setk(p, 'Subsurface Weight', 1.); setk(p, 'Subsurface Radius', (1., .32, .17)); setk(p, 'Subsurface Scale', .004); h = g.m('ADD', g.m('MULTIPLY', n.outputs[0], .0009), g.m('MULTIPLY', vo.outputs[0], .00012)); b = g.n('ShaderNodeBump', i_Strength=1., i_Distance=1.); g.l(h, b.inputs['Height']); g.l(b.outputs[0], p.inputs['Normal']); g.l(p.outputs[0], out.inputs[0]); cutout((hand > .02) | ((BW[:, ix(('farm',))].sum(1) > .5) & (B[:, 2] < .96 * k)), 'hands', sm)
    bm, g, out = mat('king.boot'); p = g.n('ShaderNodeBsdfPrincipled'); tc = g.n('ShaderNodeTexCoord'); n = g.n('ShaderNodeTexNoise', i_Scale=22., i_Detail=8., i_Distortion=1.); g.l(tc.outputs['Object'], n.inputs[0]); setk(p, 'Base Color', (.016, .013, .012, 1)); g.l(g.m('ADD', .30, g.m('MULTIPLY', n.outputs[0], .3)), p.inputs['Roughness']); b = g.n('ShaderNodeBump', i_Strength=.7, i_Distance=.004); g.l(n.outputs[0], b.inputs['Height']); g.l(b.outputs[0], p.inputs['Normal']); g.l(p.outputs[0], out.inputs[0]); cutout(low, 'boots', bm, .013, 22)
    crown(col, rig, sk, O, gold)
    r = 'fing1.L'; c = sk.rest[r] * .55 + sk.rest['fing2.L'] * .45
def crown(col, rig, sk, O, gold):
    k = SCALE['king']; S = dict(np.load(CACHE + '/king_shape.npz'))['skin.v']; V, F, FG, off = [], [], [], [0]; tilt = np.radians(7); cx = -.078
    a = np.linspace(0, 2 * np.pi, 257)[:-1]; ring = S[(S[:, 2] > .058) & (S[:, 2] < .092)]; ra = np.arctan2(ring[:, 1], ring[:, 0] - cx); rr = np.hypot(ring[:, 1], ring[:, 0] - cx); A = max(np.percentile(np.abs(ring[:, 0] - cx)[np.abs(np.cos(ra)) > .97], 95), .09) + .004; B = np.percentile(np.abs(ring[:, 1])[np.abs(np.sin(ra)) > .97], 95) + .0055
    def place(R, z): return np.stack([cx + A * R * np.cos(a), B * R * np.sin(a), z], -1)
    def put(v, f, lst): f = np.asarray(f) + off[0]; V.append(v.reshape(-1, 3)); lst.append(f); off[0] += v.size // 3
    P = 8; t = np.abs(((a / (2 * np.pi) * P + .5) % 1) - .5) * 2; H = .034 + .064 * (1 - t) ** 2.1 + .002; nv = 16; g = []
    for side in (1, 0): s = np.linspace(0, 1, nv) if side else np.linspace(1, 0, nv); g += [place(1 + .02 * side * 1. + .17 * (x * H / .1) ** 1.35 + (.012 * side if x * 1. == 0 else 0), x * H) for x in s]
    g.append(g[0]); g = np.stack(g); n = len(a); put(g, cell(n, len(g), True), F)
    def tube(z, R, r):
        c = place(R, np.zeros(n) + z); q = np.linspace(0, 2 * np.pi, 9)[:-1]; d = np.stack([np.cos(a), np.sin(a), 0 * a], 1); v = c[None] + r * (np.cos(q)[:, None, None] * d[None] + np.sin(q)[:, None, None] * np.array([0, 0, 1.])); put(np.concatenate([v, v[:1]]), cell(n, 9, True), F)
    tube(.0, 1.02, .0026); tube(.032, 1.045, .0020)
    def ball(c, r, lst, sq=1., d=None):
        u, w = np.meshgrid(np.linspace(0, np.pi, 11), np.linspace(0, 2 * np.pi, 17)[:-1], indexing='ij'); v = np.stack([np.cos(u), np.sin(u) * np.cos(w), np.sin(u) * np.sin(w)], -1); v[..., 0] *= sq
        if d is not None: e = np.cross([0, 0, 1.], d); v = v[..., :1] * d + v[..., 1:2] * e + v[..., 2:] * np.array([0, 0, 1.])
        put(c + v * r, cell(16, 11, True), lst)
    for i in range(P):
        q = 2 * np.pi * i / P; d = np.array([np.cos(q) * B, np.sin(q) * A, 0]); d /= np.linalg.norm(d); top = .100; R = 1.02 + .17 * (top / .1) ** 1.35; ball(np.array([cx + A * R * np.cos(q), B * R * np.sin(q), top + .005]), .0072, F); ball(np.array([cx + A * R * np.cos(q), B * R * np.sin(q), top + .0145]), .0026, F); at = lambda qq, z, R: np.array([cx + A * R * np.cos(qq), B * R * np.sin(qq), z]); ball(at(q, .017, 1.034), .0092, FG, .6, d); c = at(q, .017, 1.034); e = np.cross([0, 0, 1.], d); qq = np.linspace(0, 2 * np.pi, 25)[:-1]; pp = np.linspace(0, 2 * np.pi, 7)[:-1]; rg = c + .0102 * (np.cos(qq)[:, None] * e + np.sin(qq)[:, None] * np.array([0, 0, 1.])); rd = (rg - c) / .0102; v = rg[None] + .0014 * (np.cos(pp)[:, None, None] * rd[None] + np.sin(pp)[:, None, None] * d); put(np.concatenate([v, v[:1]]), cell(24, 7, True), F)
        ball(at(q, .050, 1.07), .0045, F, .5, d); q2 = q + np.pi / P; d2 = np.array([np.cos(q2) * B, np.sin(q2) * A, 0]); d2 /= np.linalg.norm(d2); ball(at(q2, .017, 1.03), .0034, F, .6, d2)
        for s in (-1, 1): ball(at(q + s * np.pi / P * .5, .017, 1.03), .0022, F, .6, d)
    v = np.concatenate(V); c, s = np.cos(tilt), np.sin(tilt); v = v - [cx, 0, 0]; v = np.stack([v[:, 0] * c - v[:, 2] * s, v[:, 1], v[:, 0] * s + v[:, 2] * c], 1) + [cx, 0, .0665]; v = (v + TO) * k; F, FG = np.concatenate(F), np.concatenate(FG); o = O['k.crown'] = newmesh('king.crown', v, F, col, gold); bl.rigid(o, rig, 'head'); u = np.unique(FG); j = np.full(len(v), -1); j[u] = np.arange(len(u)); gm, g, out = mat('king.gem'); p = g.n('ShaderNodeBsdfPrincipled'); setk(p, 'Base Color', (.006, .016, .17, 1)); setk(p, 'Roughness', .06); setk(p, 'Coat Weight', 1.); g.l(p.outputs[0], out.inputs[0]); o2 = O['k.gems'] = newmesh('king.gems', v[u], j[FG], col, gm); bl.rigid(o2, rig, 'head')
