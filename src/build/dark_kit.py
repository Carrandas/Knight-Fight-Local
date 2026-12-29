"""Makes plates, rivets, mail and materials for the Dark knight and the guard: numpy shapes, in the Dark knight's rest pose; the guard uses the same shapes scaled to his skeleton."""
import bpy, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/'); sys.path.insert(0, ROOT + '/src')
from common import *
import bl, skel
TEX = ROOT + '/work/dark/tex/'; D = skel.DARK.raw; lin = np.linspace
def sm(x, a=0., b=1.): return ease((np.asarray(x, float) - a) / (b - a))
_r = np.random.default_rng(77); _W = [(_r.normal(size=3), _r.random() * 6.28) for _ in range(9)]
def wob(P, wave=.13, seed=0): return sum(np.sin(P @ (unit(d) * 2 * np.pi / (wave * (.6 + .15 * i))) + p + seed * (i + 1.7)) * (.6 + .15 * i) for i, (d, p) in enumerate(_W)) / 4.2
class Kit:
    """Collects geometry for one mesh object. Bones: a name per vertex, or soft weights (names, W)."""
    def __init__(s, seed=1, scale=(1, 1, 1)): s.V, s.F, s.UV, s.M, s.E, s.B, s.S, s.T = [], [], [], [], [], [], [], []; s.n = 0; s.mats = []; s.rng = np.random.default_rng(seed); s.k = np.array(scale, float)
    def raw(s, V, F, UV, mat, edge, bone, tone=None):
        """V (n,3), F list/array of quads or triangles (-1 pads), UV per corner (f,4,2), edge (n,), bone name or (names, W)"""
        V = np.asarray(V, float); F = np.asarray(F, int); mi = s.mats.index(mat) if mat in s.mats else (s.mats.append(mat) or len(s.mats) - 1); s.V.append(V * s.k); s.F.append(np.where(F < 0, -1, F + s.n)); s.UV.append(UV); s.M.append(np.full(len(F), mi)); s.E.append(np.broadcast_to(edge, (len(V),)).astype(float)); s.B.append((bone, len(V))); s.T.append(np.full(len(V), s.rng.random() if tone is None else tone)); s.n += len(V)
    def grid(s, P, bone, mat='steel', about=None, th=.0028, wrap=False, ridge=(), wobble=.0011, dents=0, bead=(), beadmat=None, br=.0034, rivets=(), rr=.0048, weights=None, both=False, uvk=1., soft=None, edge=None, wear=1., uvcol=.5):
        """P (rows, columns, 3): the outer face of a plate. bead: sides with a rolled edge out of 'tblr' (t = row 0). rivets: [(u, v)] in 0..1 or ('t', count, inset m). both: also mirrored for the right side ('.L' -> '.R')."""
        P = np.array(P, float); about = P.reshape(-1, 3).mean(0) if about is None else np.asarray(about, float); rid = [P[:, int(round(r * (P.shape[1] - (0 if wrap else 1))))].copy() for r in ridge]
        def sup(Q, ax):                                       # a row close to each border keeps the shading of the face flat up to the rounded rim
            Q = np.moveaxis(Q, ax, 0); q = lambda a, b: a + (b - a) * np.minimum(.4, .0025 / np.maximum(1e-6, np.linalg.norm(b - a, axis=-1, keepdims=True))); Q = np.concatenate([Q[:1], q(Q[0], Q[1])[None], Q[1:-1], q(Q[-1], Q[-2])[None], Q[-1:]]); return np.moveaxis(Q, 0, ax)
        P = sup(P, 0); P = P if wrap else sup(P, 1); nu, nv = P.shape[:2]; Pc = np.concatenate([P, P[:, :1]], 1) if wrap else P
        def normals(P):
            q = np.concatenate([P[:, -1:], P, P[:, :1]], 1) if wrap else P; dv = np.gradient(q, axis=1); dv = dv[:, 1:-1] if wrap else dv; N = unit(np.cross(np.gradient(P, axis=0), dv)); sg = np.sign(np.sum(N * (P - about))); return N * (sg if sg else 1), sg
        N, sg = normals(P); seed = s.rng.random() * 50
        if wobble: P = P + N * (wob(P, seed=seed) * wobble)[..., None]
        for _ in range(dents):
            c = P[s.rng.integers(2, nu - 2), s.rng.integers(0, nv)]; r = .010 + s.rng.random() * .014; P = P - N * (r * .16 * (.4 + s.rng.random()) * np.exp(-np.sum((P - c) ** 2, -1) / (r * r)))[..., None]
        if wobble or dents: N, sg = normals(P)
        Pc = np.concatenate([P, P[:, :1]], 1) if wrap else P; su = np.concatenate([np.zeros((1, Pc.shape[1])), np.cumsum(np.linalg.norm(np.diff(Pc, axis=0), axis=-1), 0)]); sv = np.concatenate([np.zeros((nu, 1)), np.cumsum(np.linalg.norm(np.diff(Pc, axis=1), axis=-1), 1)], 1); e = np.minimum(su, su[-1:] - su)
        if not wrap: e = np.minimum(e, np.minimum(sv, sv[:, -1:] - sv))
        e = e[:, :nv]
        for R in rid: e = np.minimum(e, .0012 + np.min(np.linalg.norm(P[:, :, None] - R[None, None], axis=-1), 2) if len(R) < 80 else e)
        e = e / wear if edge is None else np.broadcast_to(edge, e.shape); uv = np.stack([sv[nu // 2][None].repeat(nu, 0), su[:, int(uvcol * (su.shape[1] - 1))][:, None].repeat(sv.shape[1], 1)], -1) * uvk; idx = np.arange(nu * nv).reshape(nu, nv); ic = np.concatenate([idx, idx[:, :1]], 1) if wrap else idx
        Q = np.stack([ic[:-1, :-1], ic[1:, :-1], ic[1:, 1:], ic[:-1, 1:]], -1).reshape(-1, 4); U = np.stack([uv[:-1, :-1], uv[1:, :-1], uv[1:, 1:], uv[:-1, 1:]], 2).reshape(-1, 4, 2)
        if sg < 0: Q, U = Q[:, ::-1], U[:, ::-1]
        Vs, Fs, Us, Es = [P.reshape(-1, 3)], [Q], [U], [e.ravel()]; n = nu * nv
        if th:                                                # rounded rim and the inside
            Pi = P - N * th; Vs.append(Pi.reshape(-1, 3)); Fs.append(Q[:, ::-1] + n); Us.append(U[:, ::-1]); Es.append(np.full(n, .02)); n *= 2
            if wrap: loops = [(idx[0], P[0] - P[1], 1), (idx[-1], P[-1] - P[-2], 1)]
            else: b = np.concatenate([idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]]); o = np.concatenate([(P[0] - P[1])[:-1], (P[:, -1] - P[:, -2])[:-1], (P[-1] - P[-2])[:0:-1], (P[:, 0] - P[:, 1])[:0:-1]]); loops = [(b, o, 1)]
            for b, o, _ in loops:
                m = len(b); pb, nb = P.reshape(-1, 3)[b], N.reshape(-1, 3)[b]; o = unit(o); R1 = pb + o * th * .42 - nb * th * .25; R2 = pb + o * th * .42 - nb * th * .75; Vs += [R1, R2]; Es.append(np.zeros(2 * m)); j = np.arange(m); jn = (j + 1) % m
                for a, c in ((b, n + j), (n + j, n + m + j), (n + m + j, b + nu * nv)): f = np.stack([a, c, c[jn], a[jn]], -1); Fs.append(f); Us.append(np.zeros((m, 4, 2)) + s.rng.random(2))
                n += 2 * m
        V, F, U, E = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Us) + s.rng.random(2) * 7, np.concatenate(Es)
        parts = [(V, F, U, mat, E, None)]
        for side in bead:
            k = {'t': (P[0], N[0]), 'b': (P[-1], N[-1]), 'l': (P[:, 0], N[:, 0]), 'r': (P[:, -1], N[:, -1])}[side]; parts.append((*tube_path(k[0] - k[1] * br * .12, br, wrap and side in 'tb', 8), beadmat or mat, np.full(len(k[0]) * 8 + (0 if wrap and side in 'tb' else 2), .0040), None))
        L = []
        for r in rivets:
            if isinstance(r[0], str):
                side, cnt, ins = r; a = sup_at(P, N, side, cnt, ins, wrap); L += a
            else: i, j = int(round(r[0] * (nu - 1))), int(round(r[1] * (nv - 1))); L.append((P[i, j], N[i, j]))
        for p, nn in L: parts.append((*dome(p, nn, rr), mat if mat in ('steel', 'grey') else 'bright', np.full(17, .006), None))
        for g in ((1, -1) if both else (1,)):
            for V, F, U, m, E, _ in parts:
                VV = V * [1, g, 1]; FF = F if g > 0 else np.where(F[:, ::-1] < 0, F[:, ::-1], F[:, ::-1]); UU = U if g > 0 else U[:, ::-1] + 3.3
                if g < 0 and (F < 0).any(): FF = np.stack([F[:, 2], F[:, 1], F[:, 0], F[:, 3]], -1)
                s.raw(VV, FF, UU, m, E, soft(VV) if soft else bone if g > 0 else bone.replace('.L', '.R'))
        return P, N
    def add(s, geo, bone, mat, edge=.02, both=False, soft=None):
        V, F, U = geo; V = np.asarray(V, float); F = np.asarray(F, int)
        for g in ((1, -1) if both else (1,)):
            FF = F if g > 0 else (np.stack([F[:, 2], F[:, 1], F[:, 0], F[:, 3]], -1) if (F < 0).any() and (F[:, 3] < 0).all() else np.where((F[:, 3:] < 0), F[:, [2, 1, 0, 3]], F[:, ::-1])); s.raw(V * [1, g, 1], FF, U + s.rng.random(2) * 5, mat, edge, soft(V * [1, g, 1]) if soft else bone if g > 0 else bone.replace('.L', '.R'))
    def build(s, name, col, rig=None, part=None, origin=(0, 0, 0)):
        V = np.concatenate(s.V) - np.asarray(origin) * s.k; F = np.concatenate(s.F); U = np.concatenate(s.UV); M = np.concatenate(s.M); E = np.concatenate(s.E); T = np.concatenate(s.T); m = bpy.data.meshes.new(name); cnt = (F >= 0).sum(1); start = np.concatenate([[0], np.cumsum(cnt)[:-1]]); keep = F >= 0
        m.vertices.add(len(V)); m.vertices.foreach_set('co', V.ravel()); m.loops.add(int(cnt.sum())); m.loops.foreach_set('vertex_index', F[keep]); m.polygons.add(len(F)); m.polygons.foreach_set('loop_start', start); m.polygons.foreach_set('material_index', M); m.update(calc_edges=True); uv = m.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv', U[keep].ravel()); m.shade_smooth()
        for n, d in (('edge', E), ('tone', T)): a = m.attributes.new(n, 'FLOAT', 'POINT'); a.data.foreach_set('value', d)
        a = m.attributes.new('rest', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', V.ravel()); bad = m.validate(); o = bpy.data.objects.new(name, m); col.objects.link(o); [m.materials.append(material(x)) for x in s.mats]
        if part: o['part'] = part
        if rig:
            G = {}; at = 0
            for b, n in s.B:
                if isinstance(b, str): G.setdefault(b, []).append((np.arange(at, at + n), None))
                else:
                    for j, q in enumerate(b[0]): w = b[1][:, j]; k = np.nonzero(w > .004)[0]; G.setdefault(q, []).append((k + at, w[k]))
                at += n
            for b, L in G.items():
                g = o.vertex_groups.new(name=b)
                for k, w in L:
                    if w is None: g.add(k.tolist(), 1, 'REPLACE')
                    else:
                        wq = np.round(w, 2)
                        for x in np.unique(wq): g.add(k[wq == x].tolist(), float(x), 'REPLACE')
            bl.follow(o, rig)
        print(f'  {name}: {len(F)} faces{" REPAIRED" if bad else ""}'); return o
def sup_at(P, N, side, cnt, ins, wrap):
    """Rivet places along a side, `ins` metres in from it"""
    Q, M = {'t': (P, N), 'b': (P[::-1], N[::-1]), 'l': (P.swapaxes(0, 1), N.swapaxes(0, 1)), 'r': (P.swapaxes(0, 1)[::-1], N.swapaxes(0, 1)[::-1])}[side]; out = []; c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q[0], axis=0), axis=-1))])
    for x in ((np.arange(cnt) + .5) / cnt if wrap else lin(.0, 1, cnt) * (1 - 2 * min(.2, ins / max(c[-1], 1e-6))) + min(.2, ins / max(c[-1], 1e-6))):
        j = int(np.argmin(abs(c - x * c[-1]))); col = Q[:, j]; d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(col, axis=0), axis=-1))]); q = np.array([np.interp(ins, d, col[:, a]) for a in range(3)]); out.append((q, M[int(np.argmin(abs(d - ins))), j]))
    return out
def basis(n):
    n = unit(n); u = unit(np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [1., 0, 0])); return u, np.cross(n, u), n
def dome(p, n, r, h=.55):
    u, v, n = basis(n); q = lin(0, 2 * np.pi, 8, endpoint=False); ring = np.cos(q)[:, None] * u + np.sin(q)[:, None] * v; V = np.concatenate([p + ring * r - n * r * .15, p + ring * r * .74 + n * r * h * .7, [p + n * r * h]]); j = np.arange(8); k = (j + 1) % 8
    F = np.concatenate([np.stack([j, k, 8 + k, 8 + j], -1), np.stack([8 + j, 8 + k, np.full(8, 16), np.full(8, -1)], -1)]); return V, F, np.zeros((16, 4, 2))
def tube_path(P, r, closed=False, n=8, up=None, flat=1.):
    """A round (or flat) rod along points; r a number or one per point"""
    P = np.asarray(P, float); m = len(P); T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else unit(np.gradient(P, axis=0)); u = np.zeros_like(P); a = unit(np.cross(T[0], [0, 0, 1.] if abs(T[0][2]) < .9 else [1., 0, 0])) if up is None else np.asarray(up, float)
    for i in range(m): a = unit(a - (a @ T[i]) * T[i]); u[i] = a
    w = np.cross(T, u); q = lin(0, 2 * np.pi, n, endpoint=False); r = np.broadcast_to(r, (m,))[:, None, None]; V = P[:, None] + (np.cos(q)[None, :, None] * u[:, None] + np.sin(q)[None, :, None] * w[:, None] * flat) * r; i = np.arange(m if closed else m - 1); idx = np.arange(m * n).reshape(m, n); A = idx[i]; B = idx[(i + 1) % m]; F = np.stack([A, np.roll(A, -1, 1), np.roll(B, -1, 1), B], -1).reshape(-1, 4); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=-1))]); L = np.append(L, L[-1] + .01); jj = np.arange(n); rr = float(np.mean(r)) * 6.28 / n
    U = np.stack([np.stack([np.broadcast_to(jj * rr, A.shape), np.broadcast_to(L[i][:, None], A.shape)], -1), np.stack([np.broadcast_to((jj + 1) * rr, A.shape), np.broadcast_to(L[i][:, None], A.shape)], -1), np.stack([np.broadcast_to((jj + 1) * rr, A.shape), np.broadcast_to(L[i + 1][:, None], A.shape)], -1), np.stack([np.broadcast_to(jj * rr, A.shape), np.broadcast_to(L[i + 1][:, None], A.shape)], -1)], 2).reshape(-1, 4, 2)
    V = V.reshape(-1, 3)
    if not closed: V = np.concatenate([V, P[:1], P[-1:]]); c = m * n; F = np.concatenate([F, np.stack([np.roll(idx[0], -1), idx[0], np.full(n, c), np.full(n, -1)], -1), np.stack([idx[-1], np.roll(idx[-1], -1), np.full(n, c + 1), np.full(n, -1)], -1)]); U = np.concatenate([U, np.zeros((2 * n, 4, 2))])
    return V, F, U
def lathe(prof, axis='x', n=32, at=(0, 0, 0)):
    """Turns a profile [(along, radius)] round an axis (or an own axis vector)"""
    p = np.array(prof, float); q = lin(0, 2 * np.pi, n, endpoint=False); d = np.array({'x': (1., 0, 0), 'z': (0, 0, 1.)}[axis]) if isinstance(axis, str) else unit(axis); u, v, d = basis(d); V = (np.asarray(at) + p[:, None, :1] * d + p[:, None, 1:] * (np.cos(q)[None, :, None] * u + np.sin(q)[None, :, None] * v)).reshape(-1, 3); m = len(p); idx = np.arange(m * n).reshape(m, n); A, B = idx[:-1], idx[1:]; F = np.stack([A, np.roll(A, -1, 1), np.roll(B, -1, 1), B], -1).reshape(-1, 4); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=-1))]); R = max(p[:, 1]) * 6.28 / n; j = np.arange(n); g = lambda jj, l: np.stack([np.broadcast_to(jj * R, A.shape), np.broadcast_to(l[:, None], A.shape)], -1)
    return V, F, np.stack([g(j, L[:-1]), g(j + 1, L[:-1]), g(j + 1, L[1:]), g(j, L[1:])], 2).reshape(-1, 4, 2)
# ---------- materials ----------
def _img(name, color=False):
    i = bpy.data.images.get(name + '.png') or bpy.data.images.load(TEX + name + '.png'); i.colorspace_settings.name = 'sRGB' if color else 'Non-Color'
    if not i.packed_file: i.pack()
    return i
class Nodes:
    def __init__(s, name):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.nt = s.m.node_tree; s.b = next(n for n in s.nt.nodes if n.type == 'BSDF_PRINCIPLED')
    def new(s, t, **k): n = s.nt.nodes.new('ShaderNode' + t); [setattr(n, a, b) for a, b in k.items()]; return n
    def link(s, a, b): s.nt.links.new(a, b)
    def put(s, sock, v):
        if hasattr(v, 'links'): s.link(v, sock)
        else: sock.default_value = (*v, 1) if isinstance(v, tuple) and len(v) == 3 and sock.type == 'RGBA' else v
    def math(s, op, a, b=0., c=0., clamp=False): n = s.new('Math', operation=op, use_clamp=clamp); [s.put(n.inputs[i], v) for i, v in enumerate((a, b, c))]; return n.outputs[0]
    def step(s, x, a, b): n = s.new('MapRange', interpolation_type='SMOOTHSTEP'); [s.put(n.inputs[i], v) for i, v in enumerate((x, a, b, 0., 1.))]; return n.outputs[0]
    def mix(s, k, a, b): n = s.new('Mix', data_type='RGBA'); s.put(n.inputs[0], k); s.put(n.inputs[6], a); s.put(n.inputs[7], b); return n.outputs[2]
    def attr(s, name): return s.new('Attribute', attribute_name=name).outputs[2]
    def tex(s, img, scale, turn=0.): uv = s.new('UVMap', uv_map='UVMap'); mp = s.new('Mapping'); mp.inputs[3].default_value = (scale, scale, scale) if np.isscalar(scale) else (*scale, 1); mp.inputs[2].default_value = (0, 0, turn); s.link(uv.outputs[0], mp.inputs[0]); t = s.new('TexImage', image=_img(img)); s.link(mp.outputs[0], t.inputs[0]); q = s.new('SeparateColor'); s.link(t.outputs[0], q.inputs[0]); return q.outputs, t.outputs[0]
    def bump(s, h, dist, strength=1.): n = s.new('Bump'); n.inputs['Strength'].default_value = strength; n.inputs['Distance'].default_value = dist; s.link(h, n.inputs['Height']); s.link(n.outputs[0], s.b.inputs['Normal']); return n
    def out(s, color, rough, metal): s.put(s.b.inputs['Base Color'], color); s.put(s.b.inputs['Roughness'], rough); s.put(s.b.inputs['Metallic'], metal)
def steel(name, dark, bright, rough, wear=1., scratch=.8, rust=.5, bump=.0011, scale=1.7, metal=1., hammer=1.):
    """Hammered black steel: shallow hammer marks and dents, edges worn bright here and there, scratches, cloudy polish, a little rust. (r scratches, g pits, b clouds in the texture)"""
    n = Nodes(name); (r, g, b), _ = n.tex('steel_d', scale); e = n.attr('edge'); (r2, g2, b2), _ = n.tex('steel_d', scale * 3.1, 1.1); pos = n.new('Attribute', attribute_name='rest').outputs[1]
    def noise(sc, detail=3., ro=.55, dist=0.): q = n.new('TexNoise'); n.link(pos, q.inputs['Vector']); [n.put(q.inputs[k], v) for k, v in (('Scale', sc), ('Detail', detail), ('Roughness', ro), ('Distortion', dist))]; return q.outputs[0]
    cloud = noise(4.6, 5., .62, .4); smear = noise(15., 6., .68, .8); some = n.step(noise(17., 4., .6), .40, .62); vo = n.new('TexVoronoi', feature='SMOOTH_F1'); n.link(pos, vo.inputs['Vector']); vo.inputs['Scale'].default_value = 47.; vo.inputs['Smoothness'].default_value = .55; marks = n.math('MULTIPLY', vo.outputs[0], n.math('MULTIPLY_ADD', cloud, .9, .1)); dent = n.step(noise(9., .6, .4), .66, .82)
    lim = n.math('ADD', n.math('MULTIPLY', b2, .0070 * wear), n.math('ADD', n.math('MULTIPLY', n.math('SUBTRACT', g, .45), .012 * wear), n.math('MULTIPLY', n.math('SUBTRACT', smear, .5), .014 * wear))); w = n.math('MULTIPLY', n.math('SUBTRACT', 1., n.step(n.math('SUBTRACT', e, lim), -.0045, .0045)), n.math('MULTIPLY_ADD', some, .68, .24)); s1 = n.math('MULTIPLY', n.math('MAXIMUM', r, n.math('MULTIPLY', r2, .55)), scratch); k = n.math('MAXIMUM', n.math('MULTIPLY', w, .85), s1, clamp=True)
    c = n.mix(n.step(cloud, .32, .70), tuple(x * .80 for x in dark), tuple(x * 2.0 for x in dark)); c = n.mix(n.math('MULTIPLY', n.step(b, .35, .8), .55), c, tuple(x * 1.9 for x in dark)); c = n.mix(k, c, bright); ru = n.math('MULTIPLY', n.math('MULTIPLY', n.step(b2, .45, .95), n.step(g, .62, .40)), rust); c = n.mix(ru, c, (.080, .043, .024)); t = n.attr('tone'); hs = n.new('HueSaturation'); n.put(hs.inputs['Value'], n.math('MULTIPLY_ADD', t, .35, .82)); n.link(c, hs.inputs['Color'])
    ro = n.math('MULTIPLY_ADD', b, .22, rough - .17); ro = n.math('MULTIPLY_ADD', n.step(cloud, .30, .70), .13, ro); ro = n.math('MULTIPLY_ADD', n.step(smear, .45, .72), .15, ro); ro = n.math('MULTIPLY_ADD', b2, .08, ro); ro = n.math('SUBTRACT', ro, n.math('MULTIPLY', k, .10)); ro = n.math('MULTIPLY_ADD', ru, .35, ro); n.out(hs.outputs[0], ro, n.math('SUBTRACT', metal, n.math('MULTIPLY', ru, .85), clamp=True))
    h = n.new('Bump'); h.inputs['Strength'].default_value = .75; h.inputs['Distance'].default_value = .0040 * hammer; n.link(n.math('SUBTRACT', marks, n.math('MULTIPLY', dent, .55)), h.inputs['Height']); q = n.bump(n.math('MULTIPLY_ADD', g2, .18, g), bump); n.link(h.outputs[0], q.inputs['Normal']); return n.m
def cloth(name, color, rough=.85, weave=900., bump=.0006, var=.35):
    n = Nodes(name); (r, g, b), _ = n.tex('steel_d', 1.3); uv = n.new('UVMap', uv_map='UVMap'); w = n.new('TexWave', wave_type='BANDS', bands_direction='X'); w.inputs['Scale'].default_value = weave / 6.28; w2 = n.new('TexWave', wave_type='BANDS', bands_direction='Y'); w2.inputs['Scale'].default_value = weave / 6.28; n.link(uv.outputs[0], w.inputs[0]); n.link(uv.outputs[0], w2.inputs[0]); h = n.math('MULTIPLY', w.outputs[1], w2.outputs[1]); c = n.mix(n.math('MULTIPLY', b, 1.), tuple(x * (1 - var) for x in color), tuple(min(1, x * (1 + var)) for x in color)); n.out(c, rough, 0.); n.b.inputs['Sheen Weight'].default_value = .25; n.b.inputs['Sheen Roughness'].default_value = .4; n.bump(h, bump); return n.m
def leather(name, color, rough=.55, wear=(.22, .13, .08)):
    n = Nodes(name); (r, g, b), _ = n.tex('steel_d', 2.6); (r2, g2, b2), _ = n.tex('steel_d', 9.); e = n.attr('edge'); k = n.math('MAXIMUM', n.math('MULTIPLY', n.math('SUBTRACT', 1., n.step(e, .000, .006)), .5), n.math('MULTIPLY', r, .5), clamp=True); c = n.mix(b, tuple(x * .55 for x in color), tuple(x * 1.45 for x in color)); n.out(n.mix(k, c, wear), n.math('MULTIPLY_ADD', b2, .3, rough - .15), 0.); n.bump(n.math('MULTIPLY_ADD', g2, .5, g), .0016); return n.m
def mailmat(name, dark, bright, rough=.38, pitch=.0088):
    n = Nodes(name); (h, t, m), _ = n.tex('mail_m', 1 / (8 * pitch)); _, nc = n.tex('mail_n', 1 / (8 * pitch)); nm = n.new('NormalMap', uv_map='UVMap'); nm.inputs[0].default_value = 1.; n.link(nc, nm.inputs[1]); n.link(nm.outputs[0], n.b.inputs['Normal']); (r, g, b), _ = n.tex('steel_d', 1.9); c = n.mix(n.math('MULTIPLY', t, t), dark, bright); c = n.mix(n.math('MULTIPLY', n.step(b, .5, .8), .5), c, (.07, .042, .026)); c = n.mix(n.step(h, .28, .78), n.mix(.75, c, (.004, .004, .004)), c); c = n.mix(m, (.002, .002, .002), c); n.out(c, n.math('MULTIPLY_ADD', t, .15, rough - .05), m); n.b.inputs['Specular IOR Level'].default_value = .2; return n.m
def painted(name, img, scale, base, chip, paint2=None, line=None, rough=.45):
    """Painted wood; with paint2 the texture's R is a second paint (the snake), G its drawing, B chips; else R chips, G height"""
    n = Nodes(name); (r, g, b), _ = n.tex(img, scale); (sr, sg, sb), _ = n.tex('steel_d', 2.1)
    if paint2: c = n.mix(n.math('MULTIPLY', sb, .7), base, tuple(x * 2.2 + .004 for x in base)); p = n.mix(n.math('MULTIPLY', g, .9), n.mix(sb, tuple(x * .7 for x in paint2), tuple(min(1, x * 1.25) for x in paint2)), line); c = n.mix(r, c, p); k = n.math('MAXIMUM', n.math('MULTIPLY', b, .45), n.math('MULTIPLY', sr, .5)); c = n.mix(k, c, chip); hh = n.math('SUBTRACT', n.math('MULTIPLY_ADD', r, .15, sg), n.math('MULTIPLY', b, .2))
    else: c = n.mix(b, tuple(x * .6 for x in base), tuple(x * 1.5 for x in base)); k = n.math('MAXIMUM', n.math('MULTIPLY', r, .7), n.math('MULTIPLY', sr, .35)); c = n.mix(k, c, chip); hh = n.math('MULTIPLY_ADD', sg, .4, g)
    n.out(c, n.math('MULTIPLY_ADD', sb, .3, rough), 0.); n.b.inputs['Specular IOR Level'].default_value = .28; n.bump(hh, .0012); return n.m
def splint(name):
    n = Nodes(name); (r, g, b), _ = n.tex('wood', (6., 1.5)); n.out(n.mix(b, (.48, .27, .12), (.80, .56, .32)), .7, 0.); n.bump(g, .0012); return n.m
MAT = {'steel': lambda: steel('dark.steel', (.0455, .0435, .0430), (.42, .395, .36), .43, 1., .72, .42), 'bright': lambda: steel('dark.bright', (.22, .21, .20), (.60, .57, .53), .40, 1., .8, .8), 'red': lambda: steel('dark.red', (.150, .0042, .0050), (.24, .20, .18), .46, .5, .45, .30, .0008, metal=.25, hammer=.3), 'inside': lambda: steel('dark.inside', (.012, .012, .012), (.05, .05, .05), .7, 0, .2, 1.),
       'mail': lambda: mailmat('dark.mail', (.040, .039, .038), (.23, .22, .21)), 'leather': lambda: leather('dark.leather', (.075, .035, .020)), 'glove': lambda: leather('dark.glove', (.0085, .0072, .0068), .55, (.040, .028, .020)), 'cloth': lambda: cloth('dark.cloth', (.016, .015, .016)),
       'brass': lambda: steel('dark.brass', (.30, .19, .07), (.62, .47, .24), .40, .8, .5, .6), 'grey': lambda: steel('guard.steel', (.075, .072, .070), (.50, .48, .455), .38, 1.05, 1., .4, hammer=.45), 'greybright': lambda: steel('guard.bright', (.30, .295, .29), (.65, .63, .60), .36, 1., .8, .3, hammer=.3), 'greymail': lambda: mailmat('guard.mail', (.055, .051, .047), (.27, .25, .23)), 'sash': lambda: cloth('guard.sash', (.075, .014, .125), .8, 1500., .0005, .25),
       'blackwood': lambda: painted('dark.wood', 'wood', (3., 1.), (.010, .0092, .009), (.30, .155, .07)), 'snake': lambda: painted('dark.shield', 'snake', (1., 1.), (.0105, .0105, .012), (.15, .12, .095), (.19, .0065, .006), (.010, .002, .002)), 'splint': lambda: splint('dark.splint'), 'blade': lambda: steel('dark.blade', (.30, .295, .285), (.86, .83, .78), .47, 1.5, .55, .25, .0006, 2.4, hammer=.25)}
def bristle(name, color, tip):
    n = Nodes(name); t = n.attr('tone'); e = n.attr('edge'); c = n.mix(t, tuple(x * .45 for x in color), color); c = n.mix(n.math('MULTIPLY', e, .6), c, tip); n.out(c, .5, 0.); n.b.inputs['Sheen Weight'].default_value = .2; return n.m
MAT['crest'] = lambda: bristle('dark.bristle', (.27, .004, .006), (.38, .010, .010)); MAT['plume'] = lambda: bristle('guard.plume', (.27, .225, .20), (.42, .37, .34))
_made = {}
VIEW = {'steel': (.030, .030, .034), 'bright': (.16, .155, .15), 'red': (.24, .012, .012), 'inside': (.008, .008, .008), 'mail': (.045, .045, .045), 'leather': (.09, .045, .025), 'glove': (.02, .018, .016), 'cloth': (.015, .015, .016), 'brass': (.30, .19, .07), 'grey': (.17, .175, .185), 'greybright': (.30, .30, .30), 'greymail': (.11, .105, .10), 'sash': (.10, .02, .17), 'blackwood': (.018, .017, .016), 'snake': (.03, .02, .02), 'splint': (.62, .40, .20), 'blade': (.22, .22, .23), 'crest': (.32, .008, .010), 'plume': (.28, .24, .21)}      # colours of the quick grey looks
def material(k):
    if k not in _made: _made[k] = MAT[k](); _made[k].diffuse_color = (*VIEW[k], 1); _made[k].roughness = .55; _made[k].metallic = 0.
    return _made[k]
