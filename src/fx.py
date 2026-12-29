"""Everything that flies, splashes and breaks (owner: fx): mud from hooves and feet, splinters of the lances, the splash of White's fall, drips, sparks.
Real shapes (assets/fx/lib.blend, made by src/build/fx_lib.py) on ballistic paths worked out in numpy: a pure function of time, so frames can be rendered in any order and pieces are the same after a cut.
All paths of a shot sit as attributes on one point mesh per swarm (rows x pieces); geometry nodes pick the two rows around the present (sub)frame and place instances there, so motion blur is right."""
import json, os, sys
import numpy as np
from common import *
import tracks, skel
G = 9.81; HIT = .42; LIB = None
try: from ground import height as _height
except Exception: _height = None
def surface(x, y):
    try: from ground import surface as f; return np.broadcast_to(np.asarray(f(np.asarray(x, float), np.asarray(y, float)), float), np.broadcast(x, y).shape)
    except Exception: return height(x, y)
def height(x, y):
    if _height is None: return np.zeros(np.broadcast(x, y).shape)
    try: return np.broadcast_to(np.nan_to_num(np.asarray(_height(np.asarray(x, float), np.asarray(y, float)), float)), np.broadcast(x, y).shape)
    except Exception: return np.zeros(np.broadcast(x, y).shape)
LIBDIR = os.path.dirname(os.path.abspath(__file__)) if os.path.exists(os.path.dirname(os.path.abspath(__file__)) + '/lib.json') else ROOT + '/assets/fx'
def lib():
    global LIB
    if LIB is None:
        with open(LIBDIR + '/lib.json') as f: LIB = json.load(f)
    return LIB
# ---------- swarms ----------
def qaxis(ax, a):
    """quaternions wxyz, axis (n,3), angle (...,n)"""
    a = np.asarray(a); a = a / a.dtype.type(2) if a.dtype == np.float32 else a.astype(float) / 2; ax = unit(ax).astype(a.dtype); return np.concatenate([np.cos(a)[..., None], np.sin(a)[..., None] * ax], -1)
def qmul(a, b):
    w, x, y, z = np.moveaxis(a, -1, 0); W, X, Y, Z = np.moveaxis(b, -1, 0); return np.stack([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W], -1)
def qmix(a, b, k):
    d = np.sum(a * b, -1, keepdims=True); q = a * (1 - k[..., None]) + np.where(d < 0, -b, b) * k[..., None]; return q / np.maximum(1e-9, np.linalg.norm(q, axis=-1, keepdims=True))
def qalong(d):
    """turns X into direction d (...,3)"""
    d = unit(d); w = 1 + d[..., 0]; q = np.stack([w, 0 * w, -d[..., 2], d[..., 1]], -1); return np.where(w[..., None] < 1e-6, np.array([0, 0, 0, 1.]), q / np.maximum(1e-9, np.linalg.norm(q, axis=-1, keepdims=True)))
def pick(r, kind, n): k = lib()[kind]; return np.array(k)[r.integers(0, len(k), n)]
class Swarm:
    """pieces with a birth, a start speed, air drag and a tumble. add(...) any number of times, then make(ctx)."""
    def __init__(s): s.parts = []
    def add(s, r, idx, size, t0, p0, v0, drag=3., spin=8., land='sink', far=None, along=False, rest=None, stretch=0.):
        """idx: shapes; size (n,) or (n,3); t0 (n,); p0, v0 (n,3); drag: seconds in which the air takes its speed; land: 'sink' (drops vanish in the mud), 'lie' (stays, half sunk), 'flat' (wood: lies on the mud)"""
        n = len(idx)
        if not n: return
        size = np.asarray(size, float); size = np.repeat(size[:, None], 3, 1) if size.ndim == 1 else size
        s.parts.append(dict(idx=np.asarray(idx), size=size, t0=np.broadcast_to(np.asarray(t0, float), (n,)).copy(), p0=np.broadcast_to(np.asarray(p0, float), (n, 3)).copy(), v0=np.broadcast_to(np.asarray(v0, float), (n, 3)).copy(), drag=np.broadcast_to(np.asarray(drag, float), (n,)).copy(), axis=unit(r.normal(size=(n, 3))), spin=np.broadcast_to(spin, (n,)) * r.uniform(.4, 1.5, n), q0=unit(r.normal(size=(n, 4))), land=np.full(n, ('sink', 'lie', 'flat').index(land)), along=np.full(n, along), stretch=np.broadcast_to(np.asarray(stretch, float), (n,)).copy(), yaw=r.uniform(-np.pi, np.pi, n), tilt=r.normal(0, .09, (n, 2)), rnd=r.random(n)))
    def data(s):
        if not s.parts: return None
        return {k: np.concatenate([p[k] for p in s.parts]) for k in s.parts[0]}
def flight(d, t):
    """position and speed at times t (F,) or (F,n), as if there were no ground"""
    a = np.maximum(0, (t if t.ndim > 1 else t[:, None]) - d['t0']); T = d['drag']; e = 1 - np.exp(-a / T); vt = np.stack([0 * T, 0 * T, -G * T], -1); p = d['p0'] + (d['v0'] - vt) * (T * e)[..., None] + vt * a[..., None]; v = vt + (d['v0'] - vt) * (1 - e)[..., None]; return p, v
def landing(d):
    """time of touching the ground (n,) and the place"""
    n = len(d['t0']); lo = np.maximum(.004, (d['v0'][:, 2] / G) * .8); hi = lo + 4.; z = height(d['p0'][:, 0], d['p0'][:, 1])
    for k in range(2):
        a, b = lo.copy(), hi.copy()
        for i in range(20): m = (a + b) / 2; up = flight(d, (d['t0'] + m)[None])[0][0, :, 2] > z; a = np.where(up, m, a); b = np.where(up, b, m)
        p = flight(d, (d['t0'] + b)[None])[0][0]; z = height(p[:, 0], p[:, 1])
        if _height is None: break
    p[:, 2] = z; return d['t0'] + b, p
def lying(d, p):
    """rest pose on the mud: position and turn"""
    wood = d['land'] == 2; q = qmul(qaxis(np.array([[0, 0, 1.]]), d['yaw']), qmul(qaxis(np.array([[0, 1., 0]]), d['tilt'][:, 0]), qaxis(np.array([[1., 0, 0]]), np.where(wood, d['tilt'][:, 1] * 9, 0)))); p = p.copy()
    p[:, 2] += np.where(wood, d['size'][:, 1:].max(1) * .30 + np.abs(d['tilt'][:, 0]) * d['size'][:, 0] * .22, d['size'][:, 2] * (.02 + .10 * d['rnd'])); return p, q
def solve(d, t, fade=None):
    """(rows,n,3) places, (rows,n,4) turns, (rows,n) size factor at physical times t"""
    tl, pl = landing(d); d = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in d.items()}; t, tl, pl = (np.asarray(x, np.float32) for x in (t, tl, pl)); F, n = len(t), len(d['t0']); p, v = flight(d, t); a = t[:, None] - d['t0']; q = qmul(qaxis(d['axis'], d['spin'] * np.maximum(0, a) * (1 - .3 * clamp(a))), np.broadcast_to(d['q0'], (F, n, 4))); al = d['along']
    if al.any(): q[:, al] = qmul(qalong(v[:, al]), qaxis(np.array([[1., 0, 0]]), np.broadcast_to(d['yaw'][al], (F, al.sum()))))
    stay = d['land'] > 0; rp, rq = lying(d, pl); down = (t[:, None] >= tl); k = clamp((t[:, None] - tl + .10) / .13)
    if stay.any(): q[:, stay] = qmix(q[:, stay], np.broadcast_to(rq[stay].astype(np.float32), (F, int(stay.sum()), 4)), ease(k[:, stay]).astype(np.float32))
    low = np.where(stay, rp[:, 2], -9.); p[..., :2] = np.where((stay & down)[..., None], rp[:, :2], p[..., :2]); p[..., 2] = np.where(stay & (down | (p[..., 2] < low)) & (a > 0), low, np.maximum(p[..., 2], pl[:, 2] - .35))
    if F > 1: fence(d, p)
    f = np.where(a > 0, 1., 1e-4); f = np.where(~stay & (t[:, None] > tl + .08), 1e-4, f); S = d['size'] * f[..., None]; flat = clamp((t[:, None] - tl) / .06)[..., None] * (d['land'] == 1)[:, None]; S = S * (1 + flat * (np.array([.22, .22, -.48]) + np.array([.25, .1, .2]) * (d['rnd'][:, None] - .5)))      # wet lumps slap down flat
    if d['stretch'].any(): sp = np.linalg.norm(v, axis=-1); S = S * np.stack([1 + d['stretch'] * sp, 1 / np.sqrt(1 + d['stretch'] * sp), 1 / np.sqrt(1 + d['stretch'] * sp)], -1)
    return p.astype(np.float32), q.astype(np.float32), S.astype(np.float32)
def visible(ctx, p, S, margin=1.1, step=1, rows=False):
    """pieces that are ever in the picture or near it (their shadows count a little), at every step-th row"""
    M, lens = camera(ctx['n']); M = M[::step]; one = len(p) == 1; M = M[:len(p)] if not one else M[::4]; z = -np.einsum('fnj,fj->fn', p, M[:, :3, 2]) if not one else -(p[0] @ M[:, :3, 2].T).T
    ax = lambda k: (np.einsum('fnj,fj->fn', p, M[:, :3, k]) if not one else (p[0] @ M[:, :3, k].T).T) - np.sum(M[:, :3, 3] * M[:, :3, k], 1)[:, None]
    z = z + np.sum(M[:, :3, 3] * M[:, :3, 2], 1)[:, None]; h = 18 / lens * margin; m = .3; big = S.max(-1); see = (np.abs(ax(0)) < z * h + m) & (np.abs(ax(1)) < z * h * .45 + m) & (z > -m)
    if rows: return see
    return (see & (big / np.maximum(.05, z) * lens / 36 * 1920 > .7)).any(0)
def tree(n, F):
    """geometry nodes: rows x n points -> n instances at the present frame"""
    import bpy
    g = bpy.data.node_groups.new('fx.swarm', 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); new, link = g.nodes.new, g.links.new; gi, go = new('NodeGroupInput'), new('NodeGroupOutput')
    def m(op, a, b=0., c=0.):
        x = new('ShaderNodeMath'); x.operation = op
        for i, q in enumerate((a, b, c)): link(q, x.inputs[i]) if hasattr(q, 'links') else setattr(x.inputs[i], 'default_value', q)
        return x.outputs[0]
    fr = m('MINIMUM', m('MAXIMUM', m('ADD', new('GeometryNodeInputSceneTime').outputs['Frame'], 1.), 0.), max(0, F - 1.0001)); i0 = m('FLOOR', fr); k = m('SUBTRACT', fr, i0); ix = new('GeometryNodeInputIndex').outputs[0]; a = m('MULTIPLY_ADD', i0, float(n), ix); b = m('ADD', a, float(n) if F > 1 else 0.)
    def at(name, typ, i):
        if name == 'position': src = new('GeometryNodeInputPosition').outputs[0]
        else: nd = new('GeometryNodeInputNamedAttribute'); nd.data_type = typ; nd.inputs['Name'].default_value = name; src = next(o for o in nd.outputs if o.enabled and o.name == 'Attribute')
        s = new('GeometryNodeSampleIndex'); s.data_type = typ; s.domain = 'POINT'; link(gi.outputs[0], s.inputs['Geometry']); link(src, next(q for q in s.inputs if q.enabled and q.name == 'Value')); link(i, s.inputs['Index']); return next(o for o in s.outputs if o.enabled)
    def mix(name, typ, kind):
        x = new('ShaderNodeMix'); x.data_type = kind; E = [q for q in x.inputs if q.enabled]; link(k, next(q for q in E if q.name.startswith('Factor'))); link(at(name, typ, a), next(q for q in E if q.name == 'A')); link(at(name, typ, b), next(q for q in E if q.name == 'B')); return next(o for o in x.outputs if o.enabled)
    pt = new('GeometryNodePoints'); pt.inputs['Count'].default_value = n; link(mix('position', 'FLOAT_VECTOR', 'VECTOR'), pt.inputs['Position']); ci = new('GeometryNodeCollectionInfo'); ci.inputs['Collection'].default_value = bpy.data.collections['fxlib']; ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True
    io = new('GeometryNodeInstanceOnPoints'); link(pt.outputs[0], io.inputs['Points']); link(ci.outputs[0], io.inputs['Instance']); io.inputs['Pick Instance'].default_value = True; link(at('i', 'INT', ix), io.inputs['Instance Index']); link(mix('q', 'QUATERNION', 'ROTATION'), io.inputs['Rotation']); link(mix('s', 'FLOAT_VECTOR', 'VECTOR'), io.inputs['Scale']);
    # only pieces that exist around this frame become objects (55,000 dead ones cost a second per frame). Asked for the whole frame, not the moment inside it, so that all steps of the motion blur have the same pieces
    f0 = m('FLOOR', m('ADD', fr, .5)); alive = 0.
    for d in (-1., 0., 1.):
        j = m('MULTIPLY_ADD', m('MINIMUM', m('MAXIMUM', m('ADD', f0, d), 0.), float(max(0, F - 1))), float(n), ix); L3 = new('ShaderNodeVectorMath'); L3.operation = 'LENGTH'; link(at('s', 'FLOAT_VECTOR', j), L3.inputs[0]); alive = m('MAXIMUM', alive, L3.outputs['Value'])
    link(m('GREATER_THAN', alive, 1e-5), io.inputs['Selection']); link(io.outputs[0], go.inputs[0]); return g
def library():
    import bpy
    if 'fxlib' not in bpy.data.collections:
        with bpy.data.libraries.load(LIBDIR + '/lib.blend') as (a, b): b.collections = ['fxlib']
def fence(d, p):
    """mud does not fly through the planks of the fence (y = 0, z .5 to 1.22): it bounces off a little and runs down"""
    y0 = d['p0'][:, 1]; sg = np.sign(y0); mud = (d['land'] < 2) & (np.abs(y0) > .1) & (np.abs(d['p0'][:, 0]) < 45); c = (p[..., 1] * sg < .05) & (p[..., 2] < 1.22) & (p[..., 2] > .5) & mud; first = np.where(c.any(0), c.argmax(0), 10 ** 6); before = np.take_along_axis(p[..., 1] * sg, np.maximum(0, np.minimum(first, len(p) - 1) - 1)[None], 0)[0]; first = np.where(before > 0, first, 10 ** 6); on = np.arange(len(p))[:, None] >= first; p[..., 1] = np.where(on & (p[..., 1] * sg < .05), sg * (.05 + np.minimum(.6, (.05 - p[..., 1] * sg) * .25)), p[..., 1])
def put_rows(ctx, name, P, F, mats, fm=None, smooth=True, show=None):
    """a mesh whose vertices are given for every row: P (rows,n,3); one row = still"""
    import bpy, bl
    n = P.shape[1]; m = bl.mesh(name, P[min(len(P) - 1, 1)], F, bl.coll('fx'), None, smooth); [m.data.materials.append(bpy.data.materials[q]) for q in mats]
    if fm is not None: m.data.polygons.foreach_set('material_index', np.asarray(fm, np.int32))
    if len(P) > 1:
        data = bpy.data.meshes.new(name + '.rows'); data.vertices.add(len(P) * n); data.vertices.foreach_set('co', P.astype(np.float32).ravel()); dob = bpy.data.objects.new(name + '.rows', data); bl.coll('fx').objects.link(dob); dob.hide_render = dob.hide_viewport = True; m.modifiers.new('rows', 'NODES').node_group = rows_tree(dob, len(P), n)
    ctx.setdefault('fx', {})[name] = n; return m
def rows_tree(dob, F, n):
    import bpy
    ng = bpy.data.node_groups.new('fx.rows', 'GeometryNodeTree'); ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); new, link = ng.nodes.new, ng.links.new; gi, go = new('NodeGroupInput'), new('NodeGroupOutput')
    def mt(op, a, b=0., c=0.):
        x = new('ShaderNodeMath'); x.operation = op
        for k, v in enumerate((a, b, c)): link(v, x.inputs[k]) if hasattr(v, 'links') else setattr(x.inputs[k], 'default_value', v)
        return x.outputs[0]
    fr = mt('MINIMUM', mt('MAXIMUM', mt('ADD', new('GeometryNodeInputSceneTime').outputs['Frame'], 1.), 0.), F - 1.0001); i0 = mt('FLOOR', fr); ix = new('GeometryNodeInputIndex').outputs[0]; oi = new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = dob; mx = new('ShaderNodeMix'); mx.data_type = 'VECTOR'; E = [x for x in mx.inputs if x.enabled]; link(mt('SUBTRACT', fr, i0), next(x for x in E if x.name.startswith('Factor')))
    for nm, off in (('A', 0.), ('B', float(n))): s = new('GeometryNodeSampleIndex'); s.data_type = 'FLOAT_VECTOR'; link(oi.outputs['Geometry'], s.inputs['Geometry']); link(new('GeometryNodeInputPosition').outputs[0], next(x for x in s.inputs if x.enabled and x.name == 'Value')); link(mt('ADD', mt('MULTIPLY_ADD', i0, float(n), ix), off), s.inputs['Index']); link(next(o for o in s.outputs if o.enabled), next(x for x in E if x.name == nm))
    sp = new('GeometryNodeSetPosition'); link(gi.outputs[0], sp.inputs['Geometry']); link(next(o for o in mx.outputs if o.enabled), sp.inputs['Position']); link(sp.outputs[0], go.inputs[0]); return ng
def put(ctx, name, P, Q, S, idx, cull=True):
    """pieces as an object. P (rows,n,3); one row = lies still"""
    import bpy, bl
    if cull and P.shape[1]: ok = visible(ctx, P, S); P, Q, S, idx = P[:, ok], Q[:, ok], S[:, ok], idx[ok]
    F, n = P.shape[:2]
    if not n: return
    if F > 3: q = visible(ctx, P, S, 1.25, rows=True); q[1:-1] |= q[2:] | q[:-2]; S = np.maximum(S, 1e-7) * np.where(q, 1, 1e-4)[..., None]      # only while in the picture; never exactly 0: a matrix without size crashes the card in motion blur
    library()
    Q = Q.copy()
    for i in range(1, F): Q[i] *= np.where(np.sum(Q[i] * Q[i - 1], -1, keepdims=True) < 0, -1, 1)
    m = bpy.data.meshes.new(name); m.vertices.add(F * n); m.vertices.foreach_set('co', P.ravel()); m.attributes.new('q', 'QUATERNION', 'POINT').data.foreach_set('value', Q.astype(np.float32).ravel()); m.attributes.new('s', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', S.ravel()); m.attributes.new('i', 'INT', 'POINT').data.foreach_set('value', np.tile(idx, F).astype(np.int32)); m.update()
    o = bpy.data.objects.new(name, m); bl.coll('fx').objects.link(o); o.modifiers.new('fx', 'NODES').node_group = tree(n, F); ctx.setdefault('fx', {})[name] = n; return o
def tame(ctx, d, p, live):
    """no lump sails past the lens or hangs alone against trees and sky: pieces that would be large in the picture, or lumps that rise high, stay away"""
    M, lens = camera(ctx['n']); M = M[::2][:len(p)]; z = -np.einsum('fnj,fj->fn', p - M[:, None, :3, 3], M[:, :3, 2]); L = d['size'].max(1); up = p[..., 2] - height(d['p0'][:, 0], d['p0'][:, 1]); lump = np.isin(d['idx'], lib()['clod'] + lib()['crumb']) & (L > .02); big = (z > 0) & (L * lens / 36 / np.maximum(.05, z) > {10: .028, 24: .026}.get(ctx['n'], .013)) & (up > .10); high = (up > 1.45) & (L > .028); return ~((big | high) & live & lump).any(0)
def fly(ctx, name, sw, clock, cull=True):
    d = sw.data()
    if d is None: return
    if cull:                                                                # first a cheap look at every second row: what never comes into the picture is left out
        t = clock[::2]; a = np.maximum(0, t[:, None] - d['t0']); T = d['drag']; e = T * (1 - np.exp(-a / T)); p = np.stack([d['p0'][:, i] + d['v0'][:, i] * e for i in (0, 1)] + [d['p0'][:, 2] + (d['v0'][:, 2] + G * T) * e - G * T * a], -1); stay = d['land'] > 0; live = (a > 0) & (stay | (p[..., 2] > -.12)); p[..., 2] = np.maximum(p[..., 2], 0); ok = visible(ctx, p, (d['size'].max(1) * live)[..., None], step=2) & tame(ctx, d, p, live); d = {k: v[ok] for k, v in d.items()}
    if len(d['idx']): put(ctx, name, *solve(d, clock), d['idx'], False)
# ---------- mud ----------
def sizes(r, n, a, b, p=2.): return a + (b - a) * r.random(n) ** p
def heavy(r, n, a, b, p=1.7): return np.minimum(b, a * (1 - r.random(n) * .985) ** (-1 / p))      # sizes as in nature: few large, many small
def jets(sw, r, t, p, V, clods=0, crumbs=0, drops=0, mist=0, strands=0, ropes=0, films=0, straw=0, big=.11, loose=.09, late=.04, lo=.18, near=.03, w=None, slow=1.):
    """mud and water leave in fingers: along each of the directions V (J,3) a string of pieces, the first ones fastest, with a lump, threads and fine spray. p: (3,) or (J,3); t: number or (J,)"""
    J = len(V); p = np.broadcast_to(np.asarray(p, float), (J, 3)); t = np.broadcast_to(np.asarray(t, float), (J,)) + r.uniform(0, late, J); w = r.random(J) ** 2.2 + .06 if w is None else w; w = w / w.sum(); speed = np.linalg.norm(V, axis=1)
    def go(kind, n, size, drag, spin, land='sink', along=False, stretch=0., lo=lo, loose=loose, bias=.75):
        n = int(r.poisson(n)) if n < 60 else int(n)
        if n < 1: return
        j = r.choice(J, n, p=w); f = lo + (1.04 - lo) * r.random(n) ** bias; L = size(n); sw.add(r, pick(r, kind, n), L, t[j] + r.uniform(0, .022, n) + .03 * (1 - f) * r.random(n), p[j] + r.normal(size=(n, 3)) * [near, near, .004], V[j] * f[:, None] + r.normal(size=(n, 3)) * (loose * speed[j] + .12)[:, None], drag(L if L.ndim == 1 else L[:, 0]) * slow, spin, land, along=along, stretch=stretch)
    go('clod', clods, lambda n: heavy(r, n, .024, big, 1.35), lambda L: 1.2 + L * 60, 11, 'lie', bias=.6); go('crumb', crumbs, lambda n: heavy(r, n, .008, .034, 1.7), lambda L: .45 + L * 60, 17, 'lie'); go('drop', drops, lambda n: heavy(r, n, .006, .032, 1.7), lambda L: .24 + L * 50, 7, along=True, stretch=.06); go('mist', mist, lambda n: heavy(r, n, .003, .010, 2.2), lambda L: .13 + L * 45, 5, loose=loose * 1.9)
    go('strand', strands * .45, lambda n: np.stack([heavy(r, n, .05, .22, 1.8), *[r.uniform(.07, .15, n)] * 2], -1), lambda L: .9 + 0 * L, 4, along=True, bias=.5); go('rope', ropes * .7, lambda n: np.stack([heavy(r, n, .08, .36, 1.8), *[r.uniform(.08, .17, n)] * 2], -1), lambda L: 2. + 0 * L, 5, bias=.6); go('film', films, lambda n: np.repeat(heavy(r, n, .025, .10, 2.)[:, None], 3, 1), lambda L: .7 + 0 * L, 6); go('straw', straw, lambda n: np.stack([r.uniform(.05, .2, n), *[np.full(n, .11)] * 2], -1), lambda L: .35 + 0 * L, 8, 'flat')
def fan(r, J, back, side, b, s, u, pw=1.): x = r.random(J) ** pw; return back * (b[0] + (b[1] - b[0]) * r.random(J))[:, None] + side * (r.normal(size=J) * s)[:, None] + np.array([0, 0, 1.]) * (u[0] + (u[1] - u[0]) * x)[:, None]
class Sheets:
    """walls of water (crown = ring, fan = one side): they open, rise, tear and fall back"""
    def __init__(s): s.q = []
    def add(s, r, t, p, wide, high, d=(0, 0, 0), kind='crown', yaw=None, r0=.05, slow=1.): s.q.append((t, np.asarray(p, float), wide, high, np.asarray(d, float), kind, r.uniform(-3.1, 3.1) if yaw is None else yaw, r0, int(r.integers(0, 3)), slow))
    def make(s, ctx, name, clock):
        if not s.q: return
        P, Q, S, I = [], [], [], []
        for t, p, wide, high, d, kind, yaw, r0, v, sl in s.q:
            a = clock - t; b = np.maximum(0, a); T = .16 * sl; e = T * (1 - np.exp(-b / T)); R = r0 + wide * e; life = max(.10, 1.75 * high / G); H = high * b - G / 2 * b * b * .92; H = np.maximum(H, .02); st = np.where(a <= 0, -1, np.where(a < life * .34, 0, np.where(a < life * .66, 1, -1))); pp = p + d * e[:, None] * 1.5 - [0, 0, .012]
            for k in range(2): on = np.where(st == k, 1., 1e-4); P.append(pp); Q.append(np.tile([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], (len(a), 1))); S.append(np.stack([R, R, H], -1) * on[:, None]); I.append(lib()[f'{kind}{k}'][v])
        put(ctx, name, np.stack(P, 1).astype(np.float32), np.stack(Q, 1).astype(np.float32), np.stack(S, 1).astype(np.float32), np.array(I))
def pits(ctx, L):
    """prints of the hooves with a wet floor and a raised, shining rim. L: list of (t, place, yaw, radius, depth)"""
    if not L: return
    r = np.random.default_rng([17, ctx['n']]); t, p, yaw, R, D = [np.array(x, float) for x in zip(*L)]; clock = ctx['fxclock']; e = .11; q = surface(p[:, 0], p[:, 1]); wet = q - height(p[:, 0], p[:, 1]); ok = wet < .022; gx = np.clip((surface(p[:, 0] + e, p[:, 1]) - surface(p[:, 0] - e, p[:, 1])) / 2 / e, -.3, .3); gy = np.clip((surface(p[:, 0], p[:, 1] + e) - surface(p[:, 0], p[:, 1] - e)) / 2 / e, -.3, .3); mid = (surface(p[:, 0] + e, p[:, 1]) + surface(p[:, 0] - e, p[:, 1]) + surface(p[:, 0], p[:, 1] + e) + surface(p[:, 0], p[:, 1] - e)) / 4; P = np.stack([p[:, 0], p[:, 1], np.maximum(q, mid) + .001], -1)
    z = np.array([[0, 0, 1.]]); Q = qmul(qaxis(np.stack([-gy, gx, 0 * gx], -1) + [1e-9, 0, 0], np.hypot(gx, gy)), qaxis(z, yaw)); k = clamp((clock[:, None] - t) / .07); S = np.stack([R * r.uniform(.9, 1.15, len(t)), R * r.uniform(.9, 1.1, len(t)), D], -1) * np.where(k > 0, .35 + .65 * k, 1e-4)[..., None]; I = pick(r, 'pit', len(t)); F = len(clock); put(ctx, 'fx.pits', np.tile(P[ok], (F, 1, 1)).astype(np.float32), np.tile(Q[ok], (F, 1, 1)).astype(np.float32), S[:, ok].astype(np.float32), I[ok])
def touches(M, names, bones, t, rise=.08):
    """moments at which feet touch and leave the ground, from the motion itself: list of (bone, t down, t up or None, position down, position up, downward speed, begun before the shot)"""
    out = []; sub = 6; tt = np.linspace(t[0], t[-1], (len(t) - 1) * sub + 1)
    for b in bones:
        p = M[:, names.index(b), :3, 3].astype(float); z = np.interp(tt, t, p[:, 2]); q = np.stack([np.interp(tt, t, p[:, i]) for i in range(3)], -1); low = np.percentile(z, 2) if np.ptp(z) > .05 else z.min(); base = min(low, .17); on = z < base + min(rise, .4 * np.ptp(z) if np.ptp(z) > .03 else rise); e = np.diff(on.astype(int)); down = list(np.nonzero(e > 0)[0] + 1); up = list(np.nonzero(e < 0)[0] + 1)
        if on[0]: down = [0] + down
        skip = set()
        for i in down:
            if i in skip: continue
            u = next((j for j in up if j > i), None)
            while u is not None:                                                # a short hop of less than .1 s is the same step
                j = next((j for j in down if j > u), None)
                if j is None or j - u > sub * 2.4: break
                skip.add(j); u = next((k for k in up if k > j), None)
            vz = (z[i] - z[max(0, i - 2)]) / max(1e-6, tt[i] - tt[max(0, i - 2)]) if i else 0; out.append((b, tt[i], tt[u] if u else None, q[i], q[u] if u else None, -vz, i == 0))
    return sorted(out, key=lambda x: x[1])
def crown(sw, sh, r, t, p, n, k=1., d=None, sheet=True, up=1.):
    """a foot slaps into the mud. n: amount, k: strength (1 = hoof of a galloping horse), d: speed at which the ring is pushed to one side"""
    d = np.zeros(3) if d is None else np.asarray(d, float); wet = float(np.clip((surface(p[0], p[1]) - height(p[0], p[1])) / .02, 0, 1)); J = 16 + int(10 * k); a = r.uniform(0, 2 * np.pi, J); e = np.stack([np.cos(a), np.sin(a), 0 * a], -1); s = r.uniform(.35, 1., J)[:, None]; V = e * s * 3.1 * k ** .5 + d * r.uniform(.3, 1.3, J)[:, None] + np.array([0, 0, 1.]) * r.uniform(.8, max(1., 3.4 * up), J)[:, None] * k ** .5 * (.8 + .35 * wet)
    jets(sw, r, t, p + e * .06 + [0, 0, .008], V, clods=16 * n * (1 - .6 * wet), crumbs=170 * n * (1 - .6 * wet), drops=420 * n * (.7 + .8 * wet), mist=520 * n * (.6 + wet), strands=26 * n * (.6 + wet), ropes=7 * n, films=16 * n * (.4 + wet), big=.07, loose=.10, late=.02)
    if sheet and k > .25: sh.add(r, t, p, (2.6 + 2.2 * wet) * k ** .5, (1.1 + 1.3 * wet) * up * k ** .5 * r.uniform(.85, 1.15), d * .6)
def tear(sw, sh, r, t, p, fwd, side, n, k=1., sp=8., hoof=None, high=1., hind=True, chase=0.):
    """a hoof pushes off: mud thrown backward in a fan, and torn up with the hoof so that it flies along behind the horse, up to the rider's height"""
    wet = float(np.clip((surface(p[0], p[1]) - height(p[0], p[1])) / .02, 0, 1)); q = min(1., .35 + .65 * k)
    jets(sw, r, t - .01, p + [0, 0, .01], fan(r, 26, -fwd, side, (.4, 5.6 * q), .8, (.7, 4.0 * q), 1.3), clods=120 * n, crumbs=640 * n, drops=520 * n * (1 + wet), mist=360 * n * (1 + wet), strands=34 * n, ropes=26 * n, films=8 * n * (1 + wet), straw=2 * n, big=.075, late=.05, lo=.25)
    jets(sw, r, t, p + [0, 0, .04], fan(r, 20, fwd, side, (.0, .62 * sp), .8, (1.3, 5.1 * q * high), 1.1), clods=(130 if hind else 45) * n, crumbs=420 * n, drops=380 * n * (1 + .5 * wet), mist=260 * n, strands=22 * n, ropes=22 * n, straw=2 * n, big=.09 if hind else .06, late=.08, lo=.42, slow=1.6)
    if chase and hind: m = 1.1 * n * chase; jets(sw, r, t + .01, p + [0, 0, .05], fan(r, 26, fwd, side, (.30 * sp, .95 * sp), .8, (1.6, 5.4 * q), 1.), clods=110 * m, crumbs=560 * m, drops=800 * m, mist=600 * m, strands=50 * m, ropes=30 * m, films=6 * m, straw=2 * m, big=.08, late=.10, lo=.58, slow=2., loose=.07)      # torn up with the hoof: low behind the horse
    if k > .4: sh.add(r, t - .015, p, 4.4 * q, (1.3 + 1.3 * wet) * q, -fwd * 1.1, 'fan', float(np.arctan2(-fwd[1], -fwd[0])) + r.normal() * .25)
    if hoof is not None:                                                    # what sticks to the hoof comes off while the leg swings up and forward
        m = int(170 * n); T = t + r.uniform(.01, .20, m); hp, hv = hoof(T); L = heavy(r, m, .010, .05, 1.5); sw.add(r, np.where(r.random(m) < .5, pick(r, 'crumb', m), pick(r, 'clod', m)), L, T, hp + r.normal(size=(m, 3)) * .03, hv * [1, 1, .55] * r.uniform(.10, .45, m)[:, None] + r.normal(size=(m, 3)) * .7 + [0, 0, .7], 1.2 + L * 60, 14, land='lie')
        m = int(190 * n); T = t + r.uniform(.01, .24, m); hp, hv = hoof(T); L = heavy(r, m, .0035, .015, 1.8); sw.add(r, pick(r, 'drop', m), L, T, hp + r.normal(size=(m, 3)) * .03, hv * [1, 1, .55] * r.uniform(.1, .45, m)[:, None] + r.normal(size=(m, 3)) * .6, .25 + L * 50, 8, along=True, stretch=.12)
def slow(T):
    """physical time of the mud: follows how fast the horses really move (slow motion after the hits)"""
    if T.n not in (13, 23): return T.t.copy()
    v = []
    for h in ('whiteHorse', 'darkHorse'):
        if 'a/' + h in T.d: x = T.d['a/' + h][:, 0, 0, 3].astype(float); v.append(np.abs(np.gradient(x, T.t)))
    v = np.mean(v, 0); k = np.clip(v / np.median(v[1:6]), .19, 1.) if len(v) else np.ones(T.F); dt = 1 / FPS; c = np.concatenate([[0], np.cumsum((k[1:] + k[:-1]) / 2 * dt)]); return T.t[0] + c
def hooves(ctx, T, clock):
    sw, sh, holes = Swarm(), Sheets(), []; cam, lens = camera(T.n)
    for h, mass in (('whiteHorse', 1.), ('darkHorse', 1.3)):
        if 'a/' + h not in T.d or not T.d['v/' + h].any(): continue
        M = T.d['a/' + h]; names = skel.ACTORS[h].names; body = M[:, 0, :3, 3].astype(float); vel = np.gradient(body, clock, axis=0); bones = ['f_hoof.L', 'f_hoof.R', 'r_hoof.L', 'r_hoof.R']; ev = touches(M, names, bones, T.t); sm = lambda t: np.interp(t, T.t, clock)
        near = np.linalg.norm(body[:, :2] - cam[:len(body), :2, 3], axis=1).min(); lod = 1. if near < 9 else .75 if near < 16 else .4 if near < 32 else .2
        if near > 60: continue
        v0 = vel[1:4].mean(0); sp0 = np.linalg.norm(v0[:2])
        def path(b):
            p = M[:, names.index(b), :3, 3].astype(float); vv = np.gradient(p, clock, axis=0); return lambda t: (np.stack([np.interp(t, clock, p[:, i]) for i in range(3)], -1), np.stack([np.interp(t, clock, vv[:, i]) for i in range(3)], -1))
        todo = []
        for j, (b, t1, t2, p1, p2, vz, first) in enumerate(ev):
            a, c = sm(t1), sm(t2) if t2 else None; todo.append((b, None if first else a, c, p1, p2, vz, 0., j))
        if sp0 > 2.5:                                                       # the strides before the shot began: its first frame already has mud in the air
            per = {}
            for b in bones:
                q = [sm(e[1]) for e in ev if e[0] == b and not e[6]]; per[b] = np.median(np.diff(q)) if len(q) > 1 else None
            P = np.median([x for x in per.values() if x]) if any(per.values()) else 4.2 / sp0; P = float(np.clip(P, .3, .75))
            for x in list(todo):
                b, a, c, p1, p2, vz, _, j = x; m = c if a is None else a
                if m is None or m >= clock[0] + P: continue
                for k in (1, 2, 3):
                    if m - k * P > clock[0] - 1.5: todo.append((b, None if a is None else a - k * P, None if c is None else c - k * P, p1 - v0 * [1, 1, 0] * P * k, None if p2 is None else p2 - v0 * [1, 1, 0] * P * k, vz, k * P, j + 100 * k))
        guess = sum(lod * mass * np.clip(np.linalg.norm((v0 if x[6] else vel[int(np.clip(np.searchsorted(clock, x[1] if x[1] is not None else x[2] if x[2] is not None else 0), 0, T.F - 1))])[:2]) / 8, .05, 1.2) for x in todo); lod *= min(1., (9. if near > 16 else 18. if T.n in (10, 11, 20) else 14.) / max(1e-6, guess))      # never more than about 45 000 pieces
        for b, a, c, p1, p2, vz, shift, j in todo:
            r = np.random.default_rng([T.n, len(h), bones.index(b), j]); i = int(np.clip(np.searchsorted(clock, a if a is not None else c if c is not None else 0), 0, T.F - 1)); v = v0 if shift else vel[i]; sp = np.linalg.norm(v[:2]); k = float(np.clip(sp / 8., .02, 1.2)); fwd = v * [1, 1, 0] / max(.2, sp); side = np.array([-fwd[1], fwd[0], 0]); toe = fwd * .05; start = T.n == 9; n = lod * mass * (.08 + .92 * k); hind = b[0] == 'r'; yaw = float(np.arctan2(fwd[1], fwd[0]))
            if start and sp > .6: k = max(k, .6); n = lod * 1.5
            if near < 20 and p1 is not None and sp > .4: q = p1 + toe * .6; holes.append((a if a is not None else -9., q, yaw + r.normal() * .12, .098 * mass ** .3 * r.uniform(.95, 1.1), .11 * (.5 + .5 * k)))
            if a is not None and (vz > .25 or shift): q = p1 + toe; q[2] = surface(q[0], q[1]); crown(sw, sh, r, a, q, n * .8, max(.05, k) * mass ** .5, fwd * 1.6 * k)
            if c is not None and p2 is not None and sp > .4:
                q = p2 + toe * .5; q[2] = surface(q[0], q[1]); f = path(b); g = (lambda t, f=f, s=shift, v=v0: (f(t + s)[0] - v * [1, 1, 0] * s, f(t + s)[1])); tear(sw, sh, r, c, q, fwd, side, n * (1.15 if hind else .7), k * mass ** .5, max(2., sp), g, 1.1 if T.n in (10, 11, 20, 12) else 1., hind, {10: .8, 11: 1.2, 20: 1.7, 12: .5, 14: .3, 9: .4, 22: .8, 13: .35, 23: .35}.get(T.n, 0.))
    fly(ctx, 'fx.hooves', sw, clock); sh.make(ctx, 'fx.sheets', clock); pits(ctx, holes)
def feet(ctx, T, clock):
    """steps, heels, hands, knees and landings of the knights on foot"""
    sw, sh = Swarm(), Sheets(); cam, lens = camera(T.n)
    for h, mass in (('white', 1.), ('dark', 1.35)):
        if 'a/' + h not in T.d or not T.d['v/' + h].any(): continue
        M = T.d['a/' + h]; names = skel.ACTORS[h].names
        if M[:, 0, 2, 3].min() > 1.35: continue                              # stays in the saddle
        for j, (b, t1, t2, p1, p2, vz, first) in enumerate(touches(M, names, ['foot.L', 'foot.R', 'hand.L', 'hand.R', 'shin.L', 'shin.R'], T.t, rise=.04)):
            r = np.random.default_rng([T.n, 5, len(h), j]); foot = b[0] == 'f'; limit = .2 if foot else .16
            if p1[2] - height(p1[0], p1[1]) > limit or (T.n == 24 and h == 'white' and t1 < .95): continue
            i = int(np.clip(np.searchsorted(T.t, t1), 1, T.F - 2)); x = M[i, names.index(b), :3, 0] * [1, 1, 0]; vb = (M[i, 0, :3, 3] - M[i - 1, 0, :3, 3]).astype(float) * FPS * [1, 1, 0]
            if not first and vz > .3 and T.d['v/' + h][i]:
                k = float(np.clip(vz / 2.4, .15, 2.)) * mass; q = p1 + (.08 if foot else 0) * x; q[2] = surface(q[0], q[1])
                crown(sw, sh, r, t1, q, (.6 if foot else .45) * min(2., .5 + k), min(1.1, .32 + .55 * k), vb * .5, up=.55 if h == 'dark' and T.n == 26 else .85)
            if t2 and foot: q = p2 + .1 * x; q[2] = surface(q[0], q[1]); vf = unit(x) if np.linalg.norm(x) > .1 else np.array([1., 0, 0]); jets(sw, r, t2, q, fan(r, 7, vf, np.array([-vf[1], vf[0], 0]), (-.5, 1.4), .35, (.5, 1.9)), clods=5 * mass, crumbs=26 * mass, drops=34 * mass, mist=30, strands=3, big=.035, late=.10)
    for m_, e_ in enumerate(T.events):                                      # the jump from the saddle: 130 kg on two boots
        if e_['kind'] == 'land' and e_.get('actor') == 'dark' and e_['strength'] > 1:
            r = np.random.default_rng([T.n, 6, m_]); q = np.array(e_['pos'], float) + [.04, 0, 0]; q[2] = surface(q[0], q[1]); J = 70; a = r.uniform(0, 6.28, J); e = np.stack([np.cos(a), np.sin(a), 0 * a], -1); f = r.random(J) ** 1.3; jets(sw, r, e_['t'], q + e * .13 + [0, 0, .01], e * (1.6 + 3.8 * r.random(J))[:, None] + np.array([0, 0, 1.]) * (.7 + 2.3 * f)[:, None], clods=120, crumbs=700, drops=1100, mist=420, strands=90, ropes=60, films=40, straw=10, big=.075, late=.025, loose=.08); sh.add(r, e_['t'], q, 3.4, 2.1, (0, 0, 0), 'crown', None, .12); sh.add(r, e_['t'] + .012, q, 2.4, 2.6, (0, 0, 0), 'crown', None, .10)      # low and wide: a crown of mud around the boots, up to the knee
    fly(ctx, 'fx.feet', sw, clock); sh.make(ctx, 'fx.feet.sheets', clock)
# ---------- the lances ----------
# The lance bows a hand's breadth, cracks behind the head on the shield, and breaks from there backwards at two more places. Every piece (assets/fx/lances.blend, src/build/fx_lib.py) sits where it was in the shaft until its own moment comes, then it flies
SLOW = .19                                                                   # speed of the picture right after the blow (as in anim/charge.py)
CRACK, FRONT = .0075, 36.                                                    # real seconds that the shaft bends before it cracks at the iron head; speed at which the break runs back along it: head off, then 1.0 m, then .65 m, then the stub is left
def other(n, ctx):
    """the motion of another shot, for pieces that go on after a cut"""
    if n == ctx['n']: return ctx['T']
    a = sys.argv[sys.argv.index('--anim') + 1] if '--anim' in sys.argv else 'cache/anim'; return tracks.load(n, a) or tracks.load(n)
KEYS13 = [(HIT, SLOW), (1.25, SLOW), (2.0, .31), (9., .31)]                    # shot 13: film second -> speed of the picture. The blow is slow; before the men pass each other it runs up again
_t = np.linspace(-1, 4, 5001); _r = np.cumsum(np.where(_t <= HIT, 1., np.interp(_t, *zip(*KEYS13)))) * (_t[1] - _t[0]); _r = _r - np.interp(HIT, _t, _r) + HIT
def real(n, t):
    """real seconds since the start of a hit shot at its film second t (23: src/anim/pace.py, the same clock as horses and men)"""
    if n == 23: from anim import pace; return pace.real(t)
    return np.interp(np.asarray(t, float), _t, _r)
def since(t, n):
    """real seconds since the blow, in shot n (13 or 23)"""
    return real(n, t) - HIT
def fast(u):
    """The clock of the pieces: at the blow the same as the men's, then it runs ahead, so that wood does not hang in the air in slow motion: it is on its way down within a second"""
    u = np.asarray(u, float); return u + .30 * ease((u - .05) / .24)
def parts():
    global INFO
    if INFO is None:
        with open(LIBDIR + '/lances.json') as f: INFO = json.load(f)
    return INFO
INFO = None
def bring(names):
    """meshes from lances.blend; their paint is the one that is already loaded with the lance"""
    import bpy
    names = sorted({n for n in names if 'fx.' + n not in bpy.data.objects}); old = set(bpy.data.materials)
    if names:
        with bpy.data.libraries.load(LIBDIR + '/lances.blend') as (a, b): b.objects = [n for n in names if n in a.objects]
        for o in b.objects: o.name = 'fx.' + o.name
        for m in set(bpy.data.materials) - old:
            q = bpy.data.materials.get(m.name[:-4]) if m.name[-4:-3] == '.' else None
            if q: m.user_remap(q)
def still(o):
    """takes the movement of an object away, before it gets a new one"""
    ad = o.animation_data
    if ad and ad.action: bag = ad.action.layers[0].strips[0].channelbag(ad.action_slot); [bag.fcurves.remove(c) for c in list(bag.fcurves) if c.data_path in ('location', 'rotation_quaternion')]
def reshow(ctx, o, vis):
    """a new visibility for an object that already has one"""
    ad = o.animation_data
    if ad and ad.action:
        bag = ad.action.layers[0].strips[0].channelbag(ad.action_slot); [bag.fcurves.remove(c) for c in list(bag.fcurves) if c.data_path in ('hide_render', 'hide_viewport')]
    o.hide_render = o.hide_viewport = False; ctx['show']([o], vis, ctx['frames'])
def carrier(T, c):
    """the lance of c for every row: whole first, then the stub in the hand"""
    M = T.d['p/lance_' + c].astype(float).copy()
    if 'p/stub_' + c in T.d: q = since(T.t, T.n) > 0; M[q] = T.d['p/stub_' + c].astype(float)[q]
    return M
JOINT = dict(e=2.40, m=1.40, n=.76)                                          # where a piece is still held: it flies when the break gets there; it takes the place of the painted core when the break reaches its front end
FROM = dict(e=9., m=2.42, n=1.40)
def release(x): return CRACK + np.maximum(0, 2.42 - np.asarray(x, float)) / FRONT
def bow(u): u = np.asarray(u, float); return .115 * ease(u / .010) * (1 - ease((u - .020) / .030))
def shaft(M, x, A):
    """pose of the place x on the bowed shaft; M (rows,4,4) lance, A (rows,) height of the bow"""
    a = np.pi / 2.9; A = np.asarray(A, float); y = A * np.sin(a * x) if x > 0 else 0 * A; th = A * a * np.cos(a * max(x, 0)); return mat4(M[:, :3, :3] @ rot('y', -th), M[:, :3, 3] + M[:, :3, 0] * x + M[:, :3, 2] * y[:, None])
def balls(T):
    """the riders, their horses' necks and heads and the shields as balls, for every row: nothing flies through them"""
    C, R = [], []
    for a, L in (('white', dict(head=.17, chest=.22, pelvis=.2, **{'uarm.L': .1, 'uarm.R': .1, 'farm.L': .1, 'farm.R': .1})), ('dark', dict(head=.2, chest=.24, pelvis=.2, **{'uarm.L': .1, 'uarm.R': .1, 'farm.L': .1, 'farm.R': .1}))):
        if 'a/' + a in T.d: N = skel.ACTORS[a].names; [(C.append(T.d['a/' + a][:, N.index(b), :3, 3]), R.append(r)) for b, r in L.items() if b in N]
    for a in ('whiteHorse', 'darkHorse'):
        if 'a/' + a in T.d: N = skel.ACTORS[a].names; [(C.append(T.d['a/' + a][:, i, :3, 3]), R.append(.24 if 'neck' in b else .16)) for i, b in enumerate(N) if b.startswith(('neck', 'head', 'poll'))]
    for s in 'wd':
        if 'p/shield_' + s in T.d: M = T.d['p/shield_' + s]; [(C.append((M @ np.array([.03, 0, z, 1.]))[:, :3]), R.append(.2)) for z in (.15, -.12)]
    return np.stack(C, 1).astype(float), np.array(R)
def free(q, u):
    """centre (rows,3) and turn (rows,3,3) in the air, u = seconds since the piece came loose"""
    a = np.maximum(0, np.asarray(u, float)); A = q['air']; e = A * (1 - np.exp(-a / A)); vt = np.array([0, 0, -G * A]); return q['p0'] + (q['v0'] - vt) * e[..., None] + vt * a[..., None], rot(unit(q['w']), np.linalg.norm(q['w']) * a) @ q['R0']
def seen_balls(T, n):
    """heads, chests and necks as discs in the picture: (rows, discs, 3): across, up (in picture widths), distance; their radius; how bad it is to cover them"""
    M, lens = camera(n); C, R, W = [], [], []
    for a, L in (('white', dict(head=(.19, 1.6), chest=(.24, .7))), ('dark', dict(head=(.22, 1.6), chest=(.26, .7)))):
        if 'a/' + a in T.d: N = skel.ACTORS[a].names; [(C.append(T.d['a/' + a][:, N.index(b), :3, 3]), R.append(r), W.append(w)) for b, (r, w) in L.items()]
    for a in ('whiteHorse', 'darkHorse'):
        if 'a/' + a in T.d: N = skel.ACTORS[a].names; [(C.append(T.d['a/' + a][:, i, :3, 3]), R.append(.26 if 'head' in b else .2), W.append(1.2 if 'head' in b else .5)) for i, b in enumerate(N) if b.startswith(('neck', 'head', 'poll'))]
    q = project(M, lens, np.stack(C, 1).astype(float)); return q, np.array(R) * lens / 36 / np.maximum(.3, q[..., 2]), np.array(W)
def project(M, lens, p):
    """points (rows, n, 3) in the picture: across, up (0 = middle, .5 = edge at the side, .215 = edge above), distance"""
    d = p - M[:, None, :3, 3]; x, y, z = (np.einsum('fnj,fj->fn', d, M[:, :3, i]) for i in range(3)); z = -z; k = lens / 36 / np.maximum(.05, z); return np.stack([x * k, y * k, np.where(z > .05, z, -1.)], -1)
def lengths(ctx, hit):
    """every piece of the shaft in one hit: name, place, speed, turn at its moment. Of many throws the one is taken that leaves the faces free, keeps clear of bodies, fence and lens and does not come down where White lies"""
    if ('len', hit) in ctx: return ctx['len', hit]
    n = 13 if hit == 1 else 23; T = other(n, ctx); u = since(T.t, T.n); r = np.random.default_rng([91, hit]); C_, R_ = balls(T); rows = np.nonzero(u > 0)[0][::3]; cam, lens = camera(n); out = []; D_, r_, w_ = seen_balls(T, n); D_, r_ = D_[rows], r_[rows]; Mc = cam[rows]; look_ = -Mc[len(rows) // 3][:3, 2]; tt = np.linspace(.03, 1.9, 48)
    for c in ('w', 'd') if hit == 1 else ('d',):
        B = carrier(T, c); s = 1. if c == 'w' else -1.; names = [x for x, v in parts().items() if v['c'] == c and x[2:] != 'stub' and x[2] != 'k']
        for name in names:
            I = parts()[name]; x = I['x']; big = 's' != name[2]; t0 = float(release(JOINT[name[2]])); j = int(np.searchsorted(u, t0)); k = (t0 - u[j - 1]) / (u[j] - u[j - 1]); M0 = shaft(mat4(slerp(B[j - 1:j, :3, :3], B[j:j + 1, :3, :3], np.array([k])), (B[j - 1:j] + (B[j:j + 1] - B[j - 1:j]) * k)[:, :3, 3]), x, bow(np.array([t0])))[0]; R0 = M0[:3, :3]; ax = R0[:, 0]; p0 = M0[:3, 3]; K = 500
            if big:
                S_ = np.where(r.random(K) < .5, 1., -1.); up = r.uniform(*{'e': (3.0, 7.5), 'm': (1.6, 4.8), 'n': (-2.2, 1.6)}[name[2]], K); out_ = S_ * r.uniform(1.0, 5.5, K); al = r.uniform(*{'e': (-5., 5.), 'm': (-5., 5.), 'n': (-3., 4.)}[name[2]], K); V = np.stack([al * s, out_, up], -1); air = np.full(K, 3.2 if name[2] == 'e' else 2.2); turn = r.uniform(*((13, 24) if name[2] == 'e' else (9, 17)), K); prefer = 0 * up
            V = V * (1.12 if hit == 2 else 1.); O = np.cross(ax, r.normal(size=(K, 3))); O = unit(unit(O) + r.normal(size=(K, 3)) * .22) * turn[:, None]
            def fall_(a): A = air[:, None]; e = A * (1 - np.exp(-np.maximum(0, a) / A)); vt = np.stack([0 * air, 0 * air, -G * air], -1)[:, None]; return p0 + (V[:, None] - vt) * e[..., None] + vt * np.maximum(0, a)[None, :, None]
            a = fast(u[rows]) - t0; P = fall_(a); on = np.where(a > 0, 1., 0.) * (P[..., 2] > .1); o_ = unit(O); th = np.linalg.norm(O, axis=1)[:, None] * np.maximum(0, a); dv = ax * np.cos(th)[..., None] + np.cross(o_, ax)[:, None] * np.sin(th)[..., None] + (o_ * (o_ @ ax)[:, None])[:, None] * (1 - np.cos(th))[..., None]; g = np.linspace(-.5, .5, 5 if big else 3); q = P[:, :, None] + dv[:, :, None] * (g * I['L'])[:, None]
            far = np.linalg.norm(q[:, :, :, None] - C_[rows][None, :, None], axis=-1) - R_ - .05; bad = ((np.maximum(0, -far).max(2) * (a > .012)[None, :, None]).max(2) * on).sum(1) * 7
            Q = q.transpose(1, 0, 2, 3).reshape(len(rows), -1, 3); J = project(Mc, lens, Q); jj = J[:, :, None, :2] - D_[:, None, :, :2]; cover = (np.linalg.norm(jj, axis=-1) < r_[:, None]) & (J[:, :, None, 2] < D_[:, None, :, 2] + .15); cover = (cover * w_).max(2).reshape(len(rows), K, -1).max(2).T; bad += (cover * on * (a > .024)).sum(1) * (1.6 if big else .55)      # lies across a face
            z = J[..., 2].reshape(len(rows), K, -1).min(2).T; bad += ((z < 2.9) * on).sum(1) * (2. if big else 3.)
            f = fall_(tt); low = f[..., 2] < .12; m = np.where(low.any(1), low.argmax(1), len(tt) - 1); L_ = f[np.arange(K), m]; bad += 5. * ((np.abs(L_[:, 0] + .25) < 1.75) & (np.abs(L_[:, 1] + 2.65) < .95)) + 5. * (np.abs(L_[:, 1]) < .4) + 9. * (np.hypot(L_[:, 0] + 1.9, L_[:, 1] + 4.6) < 1.7) + (hit == 2) * (4. * (L_[:, 1] < -2.9) * (np.abs(L_[:, 0]) < 4.) + 3. * (tt[m] > .92)) + 2. * ((np.abs(L_[:, 0] - 4.4) < .9) & (np.abs(L_[:, 1] + 1.4) < .8)); w_f = ((np.abs(f[..., 1]) < .12) & (f[..., 2] < 1.3) & ~low).any(1); bad += 3. * w_f
            if big:
                X_ = J[..., 2 * 0:2].reshape(len(rows), K, -1, 2)[:, :, 2]; off = (np.abs(X_[..., 0]) > .5) | (np.abs(X_[..., 1]) > .215); bad += (off.T * (a < .10)).sum(1) * .5 + ((~off).T * (a > .42) * (P[..., 2] > 1.5)).sum(1) * 1.2 + 1.4 * (1 - np.abs(o_ @ look_)) + sum(np.maximum(0, .8 - np.linalg.norm(V - o['v0'], axis=1) / 5) * 2. for o in out if o['big'])
            m = int(bad.argmin()); q = dict(name=name, c=c, L=I['L'], big=big, bow=bow(u), t0=t0, p0=p0, v0=V[m], w=O[m], air=float(air[m]), R0=R0, x=x, chain=B, thick=.024 if big else .012); lo, hi = .02, 4.
            for _ in range(24): mm = (lo + hi) / 2; pm = free(q, np.array([mm]))[0][0]; lo, hi = (mm, hi) if pm[2] > float(height(pm[0], pm[1])) + (.13 if big else .06) else (lo, mm)
            q['tl'] = hi; q['yaw'] = r.uniform(-3, 3); q['bad'] = float(bad[m]); out.append(q)
    ctx['len', hit] = out; return out
def path(q, u, rows=None):
    """matrices of a long piece at real times u since the blow: part of the lance, then free, then flat on the mud"""
    a = np.atleast_1d(np.asarray(u, float)) - q['t0']; tl = q['tl']; P, R = free(q, np.minimum(a, tl)); P1, R1 = free(q, np.array([tl])); v1 = (free(q, np.array([tl + .01]))[0][0] - P1[0]) / .01
    if a.max() > tl:                                                        # one end hits first, it slaps down, skids a hand's breadth and lies
        s = np.maximum(0, a - tl); P[:, :2] += v1[:2] * (.07 * (1 - np.exp(-s / .07)))[:, None]; d = R1[0][:, 0] * [1, 1, 0]; d = d if np.linalg.norm(d) > .25 else np.array([np.cos(q['yaw']), np.sin(q['yaw']), 0]); d = unit(d); end = lambda g: height(P[-1, 0] + d[0] * g, P[-1, 1] + d[1] * g); z0, z1 = float(end(-q['L'] * .35)), float(end(q['L'] * .35)); d = unit(d + [0, 0, (z1 - z0) / (q['L'] * .7)]); flat = frame_from(d, R1[0][:, 2] if abs(R1[0][:, 2] @ d) < .95 else [0, 0, 1.]); k = ease(s / .13); R = np.where((a > tl)[:, None, None], slerp(np.broadcast_to(R1[0], R.shape), np.broadcast_to(flat, R.shape), k), R); rest = max((z0 + z1) / 2, float(height(P[-1, 0], P[-1, 1]))) + q['thick'] * .8; hop = .05 * np.sin(np.pi * clamp((s - .1) / .16)) * (s > .1); P[:, 2] = np.where(a > tl, P1[0, 2] + (rest - P1[0, 2]) * clamp(s / .10) ** 1.6 + hop, P[:, 2])
    low = height(P[:, 0], P[:, 1]) + np.abs(R[:, 2, 0]) * q['L'] * .47 + .012; P[:, 2] = np.where(a > 0, np.maximum(P[:, 2], np.minimum(low, P[:, 2] + .4)), P[:, 2])
    if rows is not None and (a < 0).any():
        M = shaft(q['chain'][rows], q['x'], q['bow'][rows]); P = np.where((a < 0)[:, None], M[:, :3, 3], P); R = np.where((a < 0)[:, None, None], M[:, :3, :3], R)
    return mat4(R, P)
def needles(ctx, hit):
    """the burst: splinters of 5 to 40 cm, painted shell, chips, and a puff of slivers that is gone after a few frames: (swarm data, moment at which each vanishes). Small ones start fastest and the air stops them first"""
    r = np.random.default_rng([78, hit]); sw = Swarm(); n_ = 13 if hit == 1 else 23; T = other(n_, ctx); u = since(T.t, T.n); end = []; Z = np.array([0, 0, 1.]); more_ = 1. if hit == 1 else 1.75
    for c in ('w', 'd') if hit == 1 else ('d',):
        more = more_ * (.6 if c == 'd' and hit == 1 else 1.); last = .92 if c == 'd' else .80; B = carrier(T, c); j = int(np.searchsorted(u, 0)); ax = B[j, :3, 0]; e1 = unit(np.cross(Z, ax)); e2 = np.cross(ax, e1)
        def burst(n, x, speed, up, pw=1.):
            """places along the shaft x, moments, and speeds: they fan out from the shield in a wide cone, to all sides and back along the shaft"""
            t0 = release(x) + r.uniform(0, .003, n); p = np.stack([np.interp(t0, u, B[:, i, 3]) + np.interp(t0, u, B[:, i, 0]) * x for i in range(3)], -1); a = r.uniform(0, 2 * np.pi, n); e = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2; f = r.uniform(-1.05, .85, n); d_ = unit(e * np.sqrt(np.maximum(.12, 1 - f * f))[:, None] + ax * f[:, None]); return t0, p + e * .015, d_ * ((speed[0] + (speed[1] - speed[0]) * r.random(n) ** pw) * (.75 + .25 * clamp((x - .7) / 1.4)))[:, None] + Z * r.uniform(*up, n)[:, None]
        along = lambda n: np.array([2.44, 1.41, .80])[(q_ := r.random(n), (q_ > .52).astype(int) + (q_ > last))[1]] + r.normal(0, .05, n)      # three bursts, one after the other: where the head breaks off on the shield, and at the two breaks behind it
        def put_(kind, size, t0, p, v, drag, spin, gone=None, line=.35):
            n = len(t0); sw.add(r, kind, size, t0, p, v, drag, spin, 'flat'); end.append(np.full(n, 99.) if gone is None else np.where(r.random(n) < .07, 99., t0 + gone)); sw.parts[-1]['q0'] = np.broadcast_to(quat(frame_from(unit(ax + r.normal(size=(n, 3)) * line), [0, 0, 1.])), (n, 4)).copy()      # they come out of the shaft, so at first they point along it
        paint = lambda n, raw: np.where(r.random(n) < (.62 if c == 'w' else .46), pick(r, 'needle_' + c, n), pick(r, raw, n))
        n = int(560 * more); t0, p, v = burst(n, along(n), (10., 32.), (-1.5, 2.5)); ln = .02 + .075 * r.random(n) ** 1.6; th = np.clip(ln / r.uniform(8, 15, n), .0038, .0072); put_(paint(n, 'needle'), np.stack([ln, th, th * r.uniform(.5, .9, n)], -1), t0, p, v, .07 + 1.6 * ln * r.uniform(.5, 1.4, n), r.uniform(12, 60, n), .05 + .19 * r.random(n) ** 1.3)      # thin as matches: the air stops them, after a moment they are gone
        n = int(80 * more); t0, p, v = burst(n, along(n), (7., 24.), (-3., 2.)); stay_ = r.random(n) < .4; v = np.where(stay_[:, None], v * [.5, .5, 0] + [0, 0, -1.] * r.uniform(1., 3.5, n)[:, None], v); ln = .09 + .21 * r.random(n) ** 1.6; th = np.clip(ln / r.uniform(12, 19, n), .0075, .0165); put_(paint(n, 'splinter'), np.stack([ln, th, th * r.uniform(.5, .9, n)], -1), t0, p, v, .30 + 1.8 * ln, r.uniform(10, 45, n)); end[-1] = np.where(stay_, 99., t0 + r.uniform(.10, .34, n))
        n = int(34 * more); t0, p, v = burst(n, along(n), (7., 18.), (-1.5, 3.)); put_(np.where(r.random(n) < .7, pick(r, 'flake_' + c, n), pick(r, 'chip', n)), heavy(r, n, .010, .034, 1.8), t0, p, v, r.uniform(.08, .2, n), r.uniform(15, 60, n), .06 + .19 * r.random(n))
        n = int(330 * more); t0, p, v = burst(n, np.concatenate([along(n - 150), r.uniform(2.42, 2.6, 150)]), (6., 22.), (-1., 2.)); ln = heavy(r, n, .006, .03, 1.7); put_(pick(r, 'sliver', n), np.stack([ln, *[r.uniform(.0014, .003, n)] * 2], -1), t0, p, v, r.uniform(.025, .07, n), r.uniform(10, 60, n), .016 + .08 * r.random(n) ** 1.7); end[-1] = np.minimum(end[-1], t0 + .12)
    d = sw.data(); end = np.concatenate(end); cam, lens = camera(n_); P = flight(d, fast(u[u > 0]))[0]; J = project(cam[u > 0], lens, P); app = d['size'].max(1) * lens / 36 / np.maximum(.05, J[..., 2]); hot = ((J[..., 2] > 0) & (J[..., 2] < 6) & ((app > .075) | (J[..., 2] < 2.2)) & (P[..., 2] > 0)).any(0) & (end > 9); return {k: v[~hot] for k, v in d.items()}, end[~hot]      # nothing large sails past the lens
def lances(ctx, T):
    import bpy, bl
    n = T.n; col = bl.coll('fx'); stubs = [k for k in ctx['props'] if k.startswith('stub_')]; library()
    bring([k[5] + '_stub' for k in stubs])
    for k in stubs: m = bpy.data.objects.get(f'fx.{k[5]}_stub'); o = ctx['props'][k]; o.data = m.data if m and o.type == 'MESH' else o.data      # the broken end in the hand: the same tear as the pieces
    for hit, first in ((1, 13), (2, 23)):
        if n < first or n in (15, 16, 17, 18, 21, 25, 28): continue
        L = lengths(ctx, hit); d, end = needles(ctx, hit); fly_ = n == first or (n == 24 and hit == 2); bring([q['name'] for q in L]); u = since(T.t, n) if n == first else float(since(shot(23)['frames'] / FPS, 23)) + T.t if fly_ else np.array([30.]); K = np.ones(len(end), bool)
        if n == first:
            broke = u > 0
            for c in sorted({q['c'] for q in L}):
                M = carrier(T, c)
                for k, vis in (('lance_' + c, ~broke), ('stub_' + c, broke)):
                    if k in ctx['props']: o = ctx['props'][k]; still(o); ctx['move'](o, shaft(M, 0., bow(u) * (u > 0)), ctx['frames']); reshow(ctx, o, vis)
                for k, I in parts().items():                                    # the shaft that the break has not reached yet
                    if I['c'] == c and k[2] == 'k': bring([k]); o = bpy.data.objects['fx.' + k]; col.objects.link(o); ctx['move'](o, shaft(M, I['x'], bow(u)), ctx['frames']); ctx['show']([o], broke & (u < release(2.42 if I['x'] > 1.4 else 1.40)), ctx['frames'])
        for i, q in enumerate(L):
            M = path(q, fast(u), np.arange(T.F) if n == first else None)
            if n > 23 and abs(M[-1, 0, 3] + .35) < 1.25 and abs(M[-1, 1, 3] + 2.6) < .5: continue                      # nothing lies under the fallen White or where he kneels
            o = bpy.data.objects[f"fx.{q['name']}"]; o = o.copy() if o.users_collection else o; col.objects.link(o)
            if len(M) > 1: ctx['move'](o, M, ctx['frames']); (ctx['show']([o], broke & (u >= (release(FROM[q['name'][2]]) if q['name'][2] != 'e' else 0)), ctx['frames']) if n == first else None)
            else: bl_place(o, M[0])
        if n > 23: K = clear(d)
        if not fly_: K &= (end > 9) & (d['rnd'] < (.6 if hit == 1 else .8))
        elif n != first: K &= end > 9
        d = {k: v[K] for k, v in d.items()}; end = end[K]
        if not len(end): continue
        P, Q, S = solve(d, fast(u)); S = S * np.maximum(1e-4, clamp((end - fast(u)[:, None]) / .020 + 1))[..., None].astype(np.float32) if fly_ else S; o = put(ctx, f"fx.{'lance' if fly_ else 'litter'}{hit}", P, Q, S, d['idx']); ctx['fx'][f'fx.long{hit}'] = len(L)
        if o and n == first: ctx['show']([o], u >= 0, ctx['frames'])
def bl_place(o, M):
    from mathutils import Matrix
    o.matrix_world = Matrix(M.tolist())
def clear(d):
    """nothing under the fallen White, no chip right before the lens of 24"""
    p = landing(d)[1]; return ~((np.abs(p[:, 0] + .35) < 1.25) & (np.abs(p[:, 1] + 2.6) < .62)) & (np.hypot(p[:, 0] + 2.3, p[:, 1] + 5.2) > 2.1)
# ---------- White falls ----------
def slam(ctx):
    """moment and body line of the fall in shot 24"""
    T = other(24, ctx); M = T.d['a/white']; N = skel.WHITE.names; z = M[:, N.index('pelvis'), 2, 3]; g = z[-6:].min(); i = int(np.argmax(z < g + .07)); i = max(2, i); e = [x for x in T.events if x['kind'] == 'fall']; t = e[0]['t'] if e else T.t[i]; i = int(np.clip(np.searchsorted(T.t, t), 2, T.F - 1)); a, b = M[i, N.index('head'), :3, 3].astype(float), M[i, N.index('pelvis'), :3, 3].astype(float); return float(t), a, b
def strikes(T, t0):
    """what of White strikes the mud after his back: (time, place, strength), from the events of the fall and from the motion itself"""
    out = [(float(e['t']), np.array(e['pos'], float), float(e.get('strength', 1.))) for e in T.events if e['kind'] == 'land' and e.get('actor') == 'white']; M = T.d['a/white'].astype(float); N = skel.WHITE.names
    for b, h, w in (('hand.L', .14, .30), ('hand.R', .14, .30), ('farm.L', .16, .35), ('farm.R', .16, .35), ('foot.L', .18, .55), ('foot.R', .18, .55), ('shin.L', .20, .5), ('shin.R', .20, .5), ('pelvis', .30, 1.), ('head', .28, .5)):
        if b not in N: continue
        p = M[:, N.index(b), :3, 3]; z = p[:, 2] - height(p[:, 0], p[:, 1]); vz = np.gradient(z, T.t); armed = True
        for i in range(1, T.F - 1):
            if z[i] > h + .10: armed = True
            if armed and z[i] < h and vz[i - 1] < -.8:
                armed = False
                if T.t[i] > t0 - .05 and all(abs(T.t[i] - q[0]) > .10 or np.linalg.norm((p[i] - q[1])[:2]) > .4 for q in out): out.append((float(T.t[i]), p[i].copy(), float(min(1.3, w * -vz[i - 1] / 2.2))))
    return sorted(out, key=lambda x: x[0])
def cells(r, shape, n, m):
    """smooth noise -1..1 on a grid of the given shape, with n x m cells"""
    G_ = r.uniform(-1, 1, (n + 2, m + 2)); x, y = np.linspace(0, n, shape[0]), np.linspace(0, m, shape[1]); i, j = np.minimum(x.astype(int), n), np.minimum(y.astype(int), m); a, b = ease(x - i)[:, None], ease(y - j)[None]
    return (G_[np.ix_(i, j)] * (1 - a) + G_[np.ix_(i + 1, j)] * a) * (1 - b) + (G_[np.ix_(i, j + 1)] * (1 - a) + G_[np.ix_(i + 1, j + 1)] * a) * b
def slab(P, th):
    """a sheet P (rows, n, m, 3) with thickness th (n, m): both faces and the rim, as (rows, 2nm, 3)"""
    a, b = np.gradient(P, axis=1), np.gradient(P, axis=2); N_ = unit(np.cross(a, b)); return np.concatenate([(P + N_ * th[..., None]).reshape(len(P), -1, 3), (P - N_ * th[..., None]).reshape(len(P), -1, 3)], 1)
def slab_faces(keep):
    """faces of slab() for the cells (n-1, m-1) that are kept, with a rim along every tear"""
    n, m = keep.shape[0] + 1, keep.shape[1] + 1; o = n * m; at = lambda i, j: i * m + j; i, j = np.nonzero(keep); F = [np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], 1), np.stack([at(i, j + 1), at(i + 1, j + 1), at(i + 1, j), at(i, j)], 1) + o]; K = np.pad(keep, 1)
    for di, dj, p, q in ((-1, 0, (0, 0), (0, 1)), (1, 0, (1, 1), (1, 0)), (0, -1, (1, 0), (0, 0)), (0, 1, (0, 1), (1, 1))): e = ~K[i + 1 + di, j + 1 + dj]; a, b = at(i[e] + p[0], j[e] + p[1]), at(i[e] + q[0], j[e] + q[1]); F.append(np.stack([a, b, b + o, a + o], 1))
    return np.concatenate(F)
def mudsheet(r, clock, t0, base, out, along, high, wide, drift, nf=150, nh=26):
    """A thick, torn sheet of mud that is squeezed out along a line, rises, folds over outward and falls back in lumps: every point flies by itself from the moment it leaves the ground. base: f (0..1) -> (n,3); returns (rows, points, 3), faces, and the speeds of its torn upper edge (f, V)"""
    f, h = np.linspace(0, 1, nf), np.linspace(0, 1, nh); lump = cells(r, (nf, nh), 26, 6); q = .80 + .20 * cells(r, (nf, 1), 4, 1)[:, 0] + .17 * cells(r, (nf, 1), 11, 1)[:, 0] + .15 * cells(r, (nf, 1), 29, 1)[:, 0]; q = np.clip(q, .35, 1.08) * np.clip(np.sin(np.pi * np.clip(f * 1.04 - .02, 0, 1)), 0, 1) ** .35
    up = high * q[:, None] * h ** .85 * (1 + .16 * cells(r, (nf, nh), 9, 3) + .13 * cells(r, (nf, nh), 31, 8)); go = wide * (.25 + .75 * h ** 1.3) * (.8 + .45 * cells(r, (nf, 1), 5, 1)) * (.55 + .45 * q[:, None]) + .30 * wide * h * cells(r, (nf, nh), 24, 6); sl = .55 * cells(r, (nf, nh), 6, 2) * h
    a = np.maximum(0, clock[:, None, None] - t0 - .04 * (1 - h) - .035 * f[:, None]); B = base(f); P = B[None, :, None] + (go[..., None] * out + sl[..., None] * along + drift * h[:, None]) * (.55 * (1 - np.exp(-a / .55)))[..., None]; g = surface(P[..., 0], P[..., 1]); T_ = .25; z = (up + G * T_) * T_ * (1 - np.exp(-a / T_)) - G * T_ * a;      # the air brakes the thin sheet
    P[..., 2] = np.maximum(g + z, g - .004 + .016 * np.maximum(0, lump)) - .05 * (a <= 0)
    th = (.009 + .017 * np.maximum(0, lump) + .010 * h ** 4) * (1 + .6 * cells(r, (nf, nh), 44, 12)); hole = .62 * cells(r, (nf - 1, nh - 1), 19, 5) + .55 * cells(r, (nf - 1, nh - 1), 41, 11) + .40 * cells(r, (nf - 1, nh - 1), 75, 14) + .34 * (h[1:] - .5); return slab(P, th), [slab_faces(hole < x) for x in (.34, .12, -.06, -.22, -.34)], (f, go[:, -1:] * out + sl[:, -1:] * along + drift + np.array([0, 0, 1.]) * up[:, -1:])
def plough(r, clock, line, go, dist, speed, nf=90, nh=20):
    """The wave of mud that his shoulder and side push ahead of them: grows with the way he has slid, leans forward while he is fast, crumbles and stays. line: f -> (rows, n, 3) the leading edge of the body"""
    f, x = np.linspace(0, 1, nf), np.linspace(0, 1, nh); L = line(f); k = ease(dist / .35)[:, None, None]; v = clamp(speed / 2.5)[:, None, None]; edge = np.clip(np.sin(np.pi * f), 0, 1)[:, None] ** .6; big = (.75 + .35 * cells(r, (nf, 1), 6, 1) + .30 * cells(r, (nf, 1), 15, 1)); N1, N2 = cells(r, (nf, 260), 13, 60), cells(r, (nf, 260), 30, 130); roll = np.clip((x * 34 + dist[:, None] * 95).astype(int), 0, 258)
    n1, n2 = N1[:, roll].transpose(1, 0, 2), N2[:, roll].transpose(1, 0, 2); prof = (x ** .6 * (1 - x) ** .45 * 1.75)[None, None]; H = (.150 + .075 * v) * k * edge * big * prof * (1 + .45 * n1 + .28 * n2); w = (-.12 + (.30 + .07 * v) * x + .09 * v * prof) * (.55 + .45 * k) * (.6 + .4 * edge) * (1 + .12 * n1); P = L[:, :, None] + go * w[..., None]; P[..., 2] = surface(P[..., 0], P[..., 1]) + H - .012 - .05 * (k <= 0); return P.reshape(len(P), -1, 3)
def slap(sw, r, t, p, s, d=0.):
    """a limb strikes the wet mud: a few unequal tongues of lumps, crumbs and heavy drops, low"""
    J = 9; a = r.uniform(0, 6.28, J); e = np.stack([np.cos(a), np.sin(a), 0 * a], -1); jets(sw, r, t, p + e * .07, e * (.7 + 2.6 * s ** .5 * r.random(J) ** 1.4)[:, None] + d + np.array([0, 0, 1.]) * r.uniform(.5, .9 + 1.6 * s ** .5, J)[:, None], clods=34 * s, crumbs=130 * s, drops=110 * s, mist=50 * s, big=.07, late=.02, loose=.20, near=.05)
def splash(ctx, T):
    """110 kg of man and steel in wet mud. Far from the lens a thick torn sheet stands up, folds over and drops back; on our side lumps are thrown low; his shoulder ploughs a wave ahead of him while he slides. Everything follows the motion of 24 (event `fall` of White = the slam)"""
    t0, a, b = slam(ctx); S_ = other(24, ctx); W = S_.d['a/white'].astype(float); N = skel.WHITE.names; i0 = int(np.clip(np.searchsorted(S_.t, t0), 1, S_.F - 2)); u = unit((b - a) * [1, 1, 0]); side = np.array([-u[1], u[0], 0]); cam = camera(24)[0][i0]; far = side * np.sign(side @ (a - cam[:3, 3])); g = lambda p: np.concatenate([p[:, :2], surface(p[:, 0], p[:, 1])[:, None]], 1); A = a - u * .75; L = np.linalg.norm((b - a)[:2]) + 1.4; r = np.random.default_rng(2424); sw = Swarm(); up_ = np.array([0, 0, 1.])
    k = W[:, N.index('chest'), :3, 3]; go = (k[-1] - k[i0]) * [1, 1, 0]; way = np.linalg.norm(go); go = go / max(.05, way); drift = go * min(1., way)
    def tongues(J, e, v, up, late, x0=.17):
        """J unequal directions along one side (e) of the body: place, speed, moment"""
        f = np.sort(r.random(J)); q = r.random(J) ** 1.3; return g(A + u * (f * L)[:, None] + e * r.uniform(x0 - .05, x0 + .06, J)[:, None]) + [0, 0, .01], e * (v[0] + (v[1] - v[0]) * q)[:, None] + u * r.normal(0, .6, J)[:, None] + drift * .5 + up_ * (up[0] + (up[1] - up[0]) * r.random(J))[:, None], t0 + .03 * f + late * r.random(J)
    V1, F1, (ff, Ve) = mudsheet(r, S_.t, t0 - .01, lambda f: g(A + u * (f * L)[:, None] + far * .13), far, u, 6.9, 2.0, drift * .25)
    V2, F2, (ff, Vn) = mudsheet(r, S_.t, t0, lambda f: g(A + u * (f * L)[:, None] - far * .16), -far, u, 3.6, 2.6, drift * .8, 130, 18)
    j = r.integers(0, len(ff), 34); jets(sw, r, t0 + .01 + .03 * ff[j], g(A + u * (ff[j] * L)[:, None] + far * .15), Ve[j] * [1.1, 1.1, .74] * r.uniform(.8, 1.3, 34)[:, None], clods=230, crumbs=620, drops=380, mist=170, ropes=16, straw=10, big=.085, loose=.13, late=.03, near=.04, lo=.45)      # what tears off the edge of the sheet and thins out
    P, V, D = tongues(13, -far, (1.0, 4.8), (.9, 3.1), .03); jets(sw, r, D, P, V, clods=270, crumbs=760, drops=330, mist=130, ropes=12, straw=12, big=.10, loose=.20, late=.03, near=.06)
    P, V, D = tongues(9, far, (.2, 1.3), (1.8, 3.3), .04, .05); V = V + go * r.uniform(.6, 2.2, 9)[:, None]; jets(sw, r, D, P, V, clods=70, crumbs=260, drops=120, mist=40, big=.05, loose=.18, late=.03, near=.07, lo=.4)      # comes down on him
    for e, m in ((u, .5), (-u, .8)): J = 5; q = g(np.repeat((A if m > .5 else A + u * L)[None], J, 0) + side * r.normal(0, .14, J)[:, None]); jets(sw, r, t0 + .02 * r.random(J), q, e * r.uniform(1., 4., J)[:, None] + side * r.normal(0, .9, J)[:, None] + up_ * r.uniform(.6, 2.2, J)[:, None], clods=40 * m, crumbs=150 * m, drops=90 * m, mist=30, big=.08, loose=.2)
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(k[:, :2], axis=0), axis=1))]); dist = np.maximum(0, dist - np.interp(t0, S_.t, dist)); sp = np.gradient(dist, S_.t); hd, hp = W[:, N.index('head'), :3, 3], W[:, N.index('pelvis'), :3, 3]
    def front(f): c = np.cos(np.pi * (f - .5))[None, :, None]; ub = unit((hp - hd) * [1, 1, 0]); return (hd - ub * .16)[:, None] + (hp - hd + ub * .30)[:, None] * f[None, :, None] + go * (.13 + .13 * c)
    wave = None
    if way > .12:                                                           # he slides on: the wave ahead of him, and lumps that roll and spill off its crest
        wave = plough(r, S_.t, front, go, dist, sp); I_ = np.nonzero(sp * (S_.t > t0) > .5)[0]; n_ = int(min(26, 3 * len(I_)))
        if n_: i = r.choice(I_, n_, p=sp[I_] / sp[I_].sum()); f = r.random(n_); q = np.stack([front(np.array([x]))[y, 0] for x, y in zip(f, i)]) + go * .13; q = g(q) + [0, 0, .09]; jets(sw, r, S_.t[i] - .02, q, go * (sp[i] * r.uniform(.8, 1.5, n_) + r.uniform(.2, 1.2, n_))[:, None] + np.array([-go[1], go[0], 0]) * r.normal(0, .5, n_)[:, None] + up_ * r.uniform(.3, 1.5, n_)[:, None], clods=150, crumbs=520, drops=170, mist=60, straw=10, big=.085, loose=.20, late=.04, near=.06, lo=.4)
    for e_ in S_.events:                                                    # his lance slaps down flat
        if e_['kind'] == 'land' and str(e_.get('prop', '')).startswith('lance_w'):
            Ml = S_.d['p/' + e_['prop']][min(S_.F - 1, int(np.searchsorted(S_.t, e_['t'])))].astype(float)
            for x in np.linspace(-.2, 2.8, 7): slap(sw, r, e_['t'] + r.uniform(0, .02), g((Ml[:3, 3] + Ml[:3, 0] * x)[None])[0], .16)
    for t, p, s in strikes(S_, t0):                                         # shoulder, hips, heels, arms strike before and after
        if abs(t - t0) < .02: continue
        s = min(1.4, s); i = int(np.clip(np.searchsorted(S_.t, t), 1, S_.F - 1)); slap(sw, r, t, np.array([p[0], p[1], float(surface(p[0], p[1])) + .01]), s, drift * .5 * float(clamp(sp[i] / 2)))
    Z_ = W[-1]; pa, pb = Z_[N.index('head'), :3, 3], Z_[N.index('pelvis'), :3, 3]; ub = unit((pb - pa) * [1, 1, 0]); sb = np.array([-ub[1], ub[0], 0]); Ab = pa - ub * .16; Lb = np.linalg.norm((pb - pa)[:2]) + .42      # the bank of mud lies where he comes to rest
    def rim(n, f=None, q=.28):
        """points and outward directions around the body's outline"""
        f = r.random(n) if f is None else f; per = 2 * Lb + 2 * np.pi * q; s = f * per; x = np.where(s < Lb, s, np.where(s < Lb + np.pi * q, Lb, np.where(s < 2 * Lb + np.pi * q, 2 * Lb + np.pi * q - s, 0))); an = np.where(s < Lb, -np.pi / 2, np.where(s < Lb + np.pi * q, -np.pi / 2 + (s - Lb) / q, np.where(s < 2 * Lb + np.pi * q, np.pi / 2, np.pi / 2 + (s - 2 * Lb - np.pi * q) / q))); e = np.cos(an)[:, None] * ub + np.sin(an)[:, None] * sb; return Ab * [1, 1, 0] + ub * x[:, None] + e * q, e
    slide = np.linalg.norm(k[:, :2] - k[-1, :2], axis=1); rest = float(S_.t[min(S_.F - 1, int(np.nonzero(slide > .10)[0].max()) + 1)]) if (slide > .10).any() else t0; tb = max(t0, rest - .12); on = T.n == 24; library(); wf = slab_grid(90, 20)
    V3 = F3 = None; late = [q for q in strikes(S_, t0) if q[0] > t0 + .25 and q[2] > .5]
    if late:                                                                # hips and legs come down after the shoulders: a second, lower sheet behind them
        t3 = late[0][0]; i3 = int(np.clip(np.searchsorted(S_.t, t3), 1, S_.F - 2)); a3 = W[i3, N.index('chest'), :3, 3]; b3 = (W[i3, N.index('foot.L'), :3, 3] + W[i3, N.index('foot.R'), :3, 3]) / 2; u3 = unit((b3 - a3) * [1, 1, 0]); f3 = np.array([-u3[1], u3[0], 0]); f3 = f3 * np.sign(f3 @ far); L3 = np.linalg.norm((b3 - a3)[:2]) + .25; V3, F3, (g3, W3) = mudsheet(r, S_.t, t3 - .01, lambda f: g(a3 + u3 * (f * L3)[:, None] + f3 * .16), f3, u3, 4.0, 2.0, 0 * drift, 120, 20)
        j = r.integers(0, len(g3), 16); jets(sw, r, t3 + .03 * g3[j], g(a3 + u3 * (g3[j] * L3)[:, None] + f3 * .16), W3[j] * r.uniform(.9, 1.3, 16)[:, None], clods=70, crumbs=240, drops=160, mist=60, big=.07, loose=.15, late=.03, near=.05, lo=.4)
    for name, V, F, t_ in (('fx.sheet.far', V1, F1, t0), ('fx.sheet.near', V2, F2, t0), ('fx.sheet.legs', V3, F3, late[0][0] if late else 0)):
        if V is None: continue
        ages = [-9., .10, .17, .25, .34, 99.]                                # it tears while it flies: the same sheet with ever more holes, until only lumps are left
        for i, F_ in enumerate(F):
            if on: o_ = put_rows(ctx, f'{name}{i}', V.astype(np.float32), F_, ['fx.mud']); ctx['show']([o_], (T.t - t_ >= ages[i]) & (T.t - t_ < ages[i + 1]), ctx['frames'])
            elif i == len(F) - 1: put_rows(ctx, name, V[-1:].astype(np.float32), F_, ['fx.mud'])
    if wave is not None: put_rows(ctx, 'fx.plough', (wave if on else wave[-1:]).astype(np.float32), wf, ['fx.mud'])
    if on: fly(ctx, 'fx.slam', sw, T.t); bank(ctx, rim, g, T.t - tb); return
    d = sw.data(); k = (d['land'] > 0); d = {q: v[k] for q, v in d.items()}; k = clear(d); P, Q, S = solve(d, np.array([30.])); put(ctx, 'fx.slam.rest', P[:, k], Q[:, k], np.minimum(S[:, k], .055), d['idx'][k]); bank(ctx, rim, g, np.array([9.]))
def slab_grid(n, m): i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing='ij'); i, j = i.ravel(), j.ravel(); return np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], 1)
def bank(ctx, rim, g, s):
    """mud pushed up around the body: creeps outward and up, then sinks back a little and stays"""
    import bpy; r = np.random.default_rng(5); na, nr = 420, 18; f = np.arange(na) / na; h = np.linspace(-1, 1, nr); w = lambda ks, a: sum(np.sin(2 * np.pi * (f * k + r.random())) * a / k ** .3 for k in ks); top = np.clip(.026 + w((2, 3, 5, 9, 14), .017), 0., .075); wide = .11 + w((2, 3, 5, 9), .024); wv = r.normal(size=(26, 2)); wv = wv / np.linalg.norm(wv, axis=1, keepdims=True) * np.geomspace(24, 190, 26)[:, None]; ph = r.uniform(0, 6.28, 26); am = (.0095 if len(s) > 1 else .0042) * (24 / np.geomspace(24, 190, 26)) ** .55; rough = lambda q: np.abs(np.sin(q[..., :2] @ wv.T + ph) @ am + .004) * 1.5 - .004; k = np.where(s < 0, 0, (1 - np.exp(-np.maximum(0, s) / .10)) * (1 + .35 * np.exp(-np.maximum(0, s - .1) / .25))); p0, e = rim(na, f, .30); rows = []
    for x in k: q = p0 + e * (h[:, None, None] * wide[:, None] + .10 * x * (1 - f[:, None] * 0)); z = np.exp(-(h * 1.7) ** 2)[:, None] * top * x + rough(q) * np.exp(-(h * 1.5) ** 2)[:, None] * x - .012 - .05 * (h[:, None] ** 8) - .06 * (x == 0); q = q.reshape(-1, 3); q[:, 2] = surface(q[:, 0], q[:, 1]) + z.ravel(); rows.append(q)
    i, j = np.meshgrid(np.arange(nr - 1), np.arange(na), indexing='ij'); F = np.stack([i * na + j, i * na + (j + 1) % na, (i + 1) * na + (j + 1) % na, (i + 1) * na + j], -1).reshape(-1, 4); library(); put_rows(ctx, 'fx.bank', np.array(rows, np.float32), F, ['fx.mud'])
def drips(ctx, T):
    """mud and water runs off White's armour while he gets up: threads that let go at the lowest edges, each with its drops"""
    if 'a/white' not in T.d: return
    amount = {26: 0, 27: 1., 29: .5, 30: .22}.get(T.n, 0)
    if not amount: return
    M = T.d['a/white'].astype(float); N = skel.WHITE.names; r = np.random.default_rng([27, T.n]); sw = Swarm(); rest = skel.WHITE.rest
    spots = [('farm.L', (-.05, 0, -.01), 2.), ('farm.R', (-.05, 0, -.01), 2.2), ('hand.L', (.02, 0, -.09), 1.2), ('hand.R', (.02, 0, -.09), 1.4), ('tasset.L', (.12, .06, -.20), 1.7), ('tasset.L', (.02, .14, -.19), 1.4), ('tasset.R', (.12, -.06, -.20), 1.9), ('tasset.R', (.0, -.14, -.19), 1.6), ('fauld', (-.13, .05, -.08), 1.2), ('fauld', (-.13, -.07, -.08), 1.2), ('uarm.L', (-.03, .03, -.10), .8), ('uarm.R', (-.03, -.03, -.10), .8), ('shin.L', (.07, 0, -.05), .7), ('shin.R', (.07, 0, -.05), .7), ('head', (.10, 0, -.04), .6), ('chest', (-.12, .1, -.05), .8)]; spots = [q for q in spots if q[0] in N]; chest = M[:, N.index('chest'), 2, 3]
    def at(b, o, t): m = np.stack([np.interp(t, T.t, M[:, N.index(b), i, 3] + M[:, N.index(b), i, :3] @ np.array(o)) for i in range(3)], -1); return m
    for b, o, w in spots:
        m = int(r.poisson(w * 19 * amount * (T.t[-1] / 2.4))); t = r.uniform(-.35, T.t[-1], m); t = t[np.interp(np.maximum(0, t), T.t, chest) > .5]
        for q in t:
            p = at(b, o, np.array([max(0, q)]))[0]; v = (at(b, o, np.array([max(0, q) + .02]))[0] - at(b, o, np.array([max(0, q) - .02]))[0]) / .04; p += r.normal(size=3) * [.035, .035, .008]; k = r.integers(2, 6); s = np.sort(r.uniform(.005, .09, k)); L = heavy(r, k, .008, .020, 2.)
            sw.add(r, pick(r, 'drop', k), np.stack([L * 1.5, L, L], -1), q + s, p + v * s[:, None], v * .75 + r.normal(size=(k, 3)) * .03, 3., 2, along=True, stretch=.12)
            if r.random() < .6: ln = r.uniform(.05, .22); sw.add(r, pick(r, 'strand' if r.random() < .6 else 'rope', 1), np.array([[ln, .11, .11]]) * [1, *[r.uniform(.7, 1.3)] * 2], q, p - [0, 0, ln / 2], v * .8 + [0, 0, -.35], 4., 0, along=True)
            if r.random() < .22: sw.add(r, pick(r, 'clod', 1), r.uniform(.014, .04, 1), q, p, v * .8, 6., 5, land='lie')
    fly(ctx, 'fx.drips', sw, T.t)
# ---------- sparks ----------
def clash(T):
    """moment and place where the blades meet in shot 30, and their directions"""
    e = [x for x in T.events if x['kind'] == 'clang']; t = e[0]['t'] if e else 1.95; i = int(np.clip(np.searchsorted(T.t, t), 0, T.F - 1)); S = [T.d[k][i].astype(float) for k in sorted(T.d) if k.startswith('p/sword') and T.d['v/' + k[2:]][i] and np.linalg.norm(T.d[k][i][:3, 3] - [0, -2.5, 1.2]) < 4]; d = [k for k in sorted(T.d) if k.startswith('p/sword_d')]
    if len(S) < 2: return t, np.array(e[0]['pos'] if e else [1.1, -2.4, 2.]), np.array([.6, 0, .8]), np.array([-.6, 0, .8])
    A, B = S[0], S[1]; x = np.linspace(.1, 1.05, 60); P, Q = A[:3, 3] + A[:3, 0] * x[:, None], B[:3, 3] + B[:3, 0] * x[:, None]; D = np.linalg.norm(P[:, None] - Q[None], axis=-1); k, l = np.unravel_index(D.argmin(), D.shape); c = (P[k] + Q[l]) / 2
    if e and np.linalg.norm(np.array(e[0]['pos']) - c) < .5: c = np.array(e[0]['pos'])
    return t, c, A[:3, 0], B[:3, 0]
def sparks(ctx, T):
    """steel on steel: a short spit of a few dozen fine sparks out of the crossing, down and toward us and a few along the blades; bright for one frame, gone after three"""
    t0, c, a, b = clash(T); r = np.random.default_rng(3031); n = 58; F = T.F; k = r.random(n); out = unit(np.array([.25, -.55, -.45]) + r.normal(size=(n, 3)) * .42); d = np.where((k < .13)[:, None], a, np.where((k < .26)[:, None], b, out)); sp = 2.2 + 8.5 * r.random(n) ** 1.5; v = d * sp[:, None] + r.normal(size=(n, 3)) * (.25 + .10 * sp)[:, None]; tb = t0 - .010 + r.uniform(0, .012, n); life = r.uniform(.030, .118, n) * (1 - .3 * (sp > 7)); D = r.uniform(.10, .30, n)
    N = [(T.d['a/' + h].astype(float), skel.ACTORS[h].names) for h in ('white', 'dark') if 'a/' + h in T.d]; balls = [(m[:, nm.index(x), :3, 3], R) for m, nm in N for x, R in (('chest', .19), ('pelvis', .18), ('head', .15), ('uarm.L', .09), ('uarm.R', .09), ('thigh.L', .10), ('thigh.R', .10))]
    P, V = np.empty((F, n, 3)), np.empty((F, n, 3)); sub = 8; p, w = np.tile(c, (n, 1)) + r.normal(size=(n, 3)) * .008, v.copy(); dt = 1 / FPS / sub; tt = T.t[0]; g = height(p[:, 0], p[:, 1])
    for f in range(F):                                                      # small steps from the first row: the same for every frame, whatever is rendered
        P[f], V[f] = p, w
        for s in range(sub):
            on = (tt + dt > tb)[:, None]; w = np.where(on, w + (np.array([0, 0, -G]) - w / D[:, None]) * dt, w); p = np.where(on, p + w * dt, p); hit = p[:, 2] < g + .004; w[hit] *= [.5, .5, -.4]; p[hit, 2] = g[hit] + .004; tt += dt
            for C_, R in balls:
                e = p - C_[f]; L = np.linalg.norm(e, axis=1); u = e / np.maximum(1e-6, L)[:, None]; vn = np.sum(w * u, 1); q = (L < R) & (vn < 0); w[q] -= (1.5 * vn[q])[:, None] * u[q]; w[q] *= .7; p[q] = C_[f] + u[q] * R
    a_ = T.t[:, None] - tb; k = np.where((a_ >= 0) & (a_ < life), (1 - np.clip(a_ / life, 0, 1)) ** .5, 0); s = np.linalg.norm(V, axis=-1); th = r.uniform(.0009, .0016, n); S = np.stack([(.006 + .0075 * s) * k, th * k, th * k], -1) + 1e-6; heat = np.clip((r.random(n) * 1.7).astype(int), 0, 2); o = put(ctx, 'fx.sparks', P.astype(np.float32), qalong(V).astype(np.float32), S.astype(np.float32), np.array(lib()['spark'])[heat], cull=False); ctx['show']([o], T.t > t0 - .002, ctx['frames'])
# ---------- all ----------
def add(ctx):
    import time; T, n = ctx['T'], ctx['n']; bad = []; t0 = time.time()
    def safely(f, *a):
        if 'FX_STRICT' in os.environ: return f(*a)
        try: f(*a)
        except Exception as e: bad.append(f'{f.__name__}: {e!r}')
    ctx['fxclock'] = slow(T)
    if n in (6, 9, 10, 11, 12, 13, 14, 16, 20, 22, 23, 24, 26): safely(hooves, ctx, T, slow(T))
    if n >= 13: safely(lances, ctx, T)
    if n >= 24 and n not in (25, 28): safely(splash, ctx, T); safely(feet, ctx, T, T.t); safely(drips, ctx, T)
    if n == 30: safely(sparks, ctx, T)
    if 'FX_TIME' in os.environ: import bpy; bpy.context.view_layer.update(); print('  fx time', round(time.time() - t0, 2))
    print('  fx pieces:', ctx.get('fx'), *(['WARNING', *bad] if bad else []), flush=True)
