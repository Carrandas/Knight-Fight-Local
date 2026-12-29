"""Makes a lit shot quick without changing the picture (called by assemble.main, not for grey looks):
- figures and props that never come near the picture are left out;
- motion blur only for what really moves on the screen;
- hair far away gets fewer, thicker strands."""
import bpy, numpy as np
PIECES = True       # join tiny mud pieces to one mesh: 5.1 against 8.7 s per frame in shot 13, same picture (mean difference 0.7 of 255, measured 28 December on the same arena.blend)
from common import *
def view(ctx, width):
    M, lens = camera(ctx['n']); cam = ctx['cam']
    if cam.animation_data is None: M = np.broadcast_to(np.array(cam.matrix_world), M.shape); lens = cam.data.lens
    W = np.linalg.inv(M); f = lens / 36 * width; return W, f, width / 2, width * 822 / 1920 / 2
def project(P, V):
    """P (F, k, 3) -> screen x, y in pixels from the middle, and depth"""
    W, f, _, _ = V; q = np.einsum('fij,fkj->fki', W[:, :3, :3], P) + W[:, None, :3, 3]; d = -q[..., 2]; s = np.maximum(d, .05); return q[..., 0] / s * f, q[..., 1] / s * f, d
def judge(P, r, V):
    """(near the picture at all?, fastest movement in pixels per frame, pixels per metre at the nearest visible moment). r: size around the points in metres"""
    W, f, hx, hy = V; x, y, d = project(P, V); m = (r + 3.) * f / np.maximum(d, .3); on = (d > -r) & (abs(x) < hx + m) & (abs(y) < hy + m)         # 3 m extra: shadows and mirror images in puddles
    if not on.any(): return False, 0., 0.
    near = (d > .1) & (abs(x) < hx + r * f / np.maximum(d, .3)) & (abs(y) < hy + r * f / np.maximum(d, .3)); v = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0)); w = near[1:] & near[:-1]; return True, float(v[w].max()) if w.any() else 0., float((f / np.maximum(d, .3))[near].max()) if near.any() else f / max(.3, float(d[on].min()))
def own(P, V):
    """(fastest movement of its own in pixels per frame, farthest it ever gets from where it was in the middle of the shot): seen by a camera that does not move during the step. The camera's movement blurs everything by itself, so only this decides about motion blur of the object"""
    W, f, hx, hy = V; n = len(W); f = np.broadcast_to(np.asarray(f, float).reshape(-1), (n,))[:, None]; x, y, d = project(P, (W, f, hx, hy)); near = (d > .1) & (abs(x) < hx * 1.4 + 40) & (abs(y) < hy * 1.8 + 40)
    def step(A, B, W_, f_, on): x0, y0, _ = project(A, (W_, f_, hx, hy)); x1, y1, _ = project(B, (W_, f_, hx, hy)); w = np.hypot(x1 - x0, y1 - y0)[on]; return float(w.max()) if w.size else 0.
    return step(P[:-1], P[1:], W[:-1], f[:-1], near[1:] & near[:-1]), step(P, np.broadcast_to(P[n // 2], P.shape), W, f, near)
def once(jobs):
    """[(object, modifier name)]: works out these modifiers once and for all, so that they do not run again in every step of every frame. Only for modifiers that depend neither on time nor on pose, stand first or only take away"""
    jobs = [(o, k) for o, k in jobs if not o.data.shape_keys]; was = []
    if not jobs: return []
    for o, k in jobs: was.append((o.hide_viewport, [(m.name, m.show_viewport) for m in o.modifiers])); o.hide_viewport = False; [setattr(m, 'show_viewport', m.name == k) for m in o.modifiers]
    dg = bpy.context.evaluated_depsgraph_get(); dg.update(); new = [bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg) for o, k in jobs]
    for (o, k), (h, q), me in zip(jobs, was, new):
        old = o.data; o.data = me; me.name = old.name; o.modifiers.remove(o.modifiers[k]); o.hide_viewport = h; [setattr(o.modifiers[n], 'show_viewport', v) for n, v in q if n != k]
        if not old.users: bpy.data.meshes.remove(old)
    return [o.name for o, _ in jobs]
def small_pieces(ctx, V, limit=5.):
    """Mud, dust and splinters are thousands of objects, and each object costs time in every frame, however small. Pieces that never get bigger than `limit` pixels are joined to one simple mesh; the bigger ones stay as they are"""
    lib = bpy.data.collections.get('fxlib'); said = []
    if not lib: return said
    for o in [o for o in bpy.data.objects if o.name.startswith('fx.') and o.type == 'MESH' and o.modifiers and o.modifiers[0].type == 'NODES' and o.modifiers[0].node_group and o.modifiers[0].node_group.name.startswith('fx.swarm')]:
        me = o.data; g = o.modifiers[0].node_group; io = next((n for n in g.nodes if n.bl_idname == 'GeometryNodeInstanceOnPoints'), None); F = len(ctx['T'].t); n = len(me.vertices) // F
        if not io or len(me.vertices) != n * F or n < 300 or o.data.users > 1: continue
        P = np.empty(n * F * 3, np.float32); me.vertices.foreach_get('co', P); P = P.reshape(F, n, 3); Z = np.empty(n * F * 3, np.float32); me.attributes['s'].data.foreach_get('vector', Z); Z = Z.reshape(F, n, 3).max(2)
        W, f, hx, hy = V; f = np.broadcast_to(np.asarray(f, float).reshape(-1), (F,))[:, None]; x, y, d = project(P, (W, f, hx, hy)); px = Z * f / np.maximum(d, .15); sm = px.max(0) < limit
        if sm.sum() < 300: continue
        a = me.attributes.new('small', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.tile(sm.astype(np.float32), F)); few = bpy.data.collections.get('fxlib_small')
        if not few:
            few = bpy.data.collections.new('fxlib_small')
            for q in sorted(lib.objects, key=lambda q: q.name):
                c = q.copy(); c.name = q.name + '.few'; few.objects.link(c); k = len(q.data.polygons)
                if k > 60: m = c.modifiers.new('few', 'DECIMATE'); m.ratio = 40 / sum(max(1, p.loop_total - 2) for p in q.data.polygons)
        N, L = g.nodes, g.links; src = {i.name: [l.from_socket for l in i.links] for i in io.inputs}; j = N.new('GeometryNodeInstanceOnPoints'); j.inputs['Pick Instance'].default_value = True
        for k, v in src.items():
            if v and k not in ('Instance', 'Selection'): L.new(v[0], j.inputs[k])
        ci = N.new('GeometryNodeCollectionInfo'); ci.inputs['Collection'].default_value = few; ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True; L.new(ci.outputs[0], j.inputs['Instance'])
        na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = 'small'; at = N.new('GeometryNodeSampleIndex'); at.data_type = 'FLOAT'; at.domain = 'POINT'; L.new(next(q for q in N if q.type == 'GROUP_INPUT').outputs[0], at.inputs['Geometry']); L.new(next(q for q in na.outputs if q.enabled and q.name == 'Attribute'), next(q for q in at.inputs if q.enabled and q.name == 'Value')); L.new(N.new('GeometryNodeInputIndex').outputs[0], at.inputs['Index']); val = next(q for q in at.outputs if q.enabled)
        alive = src['Selection'][0]
        for node, big in ((io, True), (j, False)):
            c = N.new('ShaderNodeMath'); c.operation = 'LESS_THAN' if big else 'GREATER_THAN'; L.new(val, c.inputs[0]); c.inputs[1].default_value = .5; m = N.new('ShaderNodeMath'); m.operation = 'MULTIPLY'; L.new(c.outputs[0], m.inputs[0]); L.new(alive, m.inputs[1]); L.new(m.outputs[0], node.inputs['Selection'])
        out = [l.to_socket for l in io.outputs[0].links]; r = N.new('GeometryNodeRealizeInstances'); L.new(j.outputs[0], r.inputs[0]); jo = N.new('GeometryNodeJoinGeometry'); L.new(io.outputs[0], jo.inputs[0]); L.new(r.outputs[0], jo.inputs[0]); [L.new(jo.outputs[0], q) for q in out]; said.append(f'{o.name}: {int(sm.sum())} of {n} joined')
    return said
def freeze(objs, ctx):
    """People far away who hardly move (less than two pixels in the whole shot): their finished shape becomes a still object"""
    done = []; dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        if o.hide_render or o.hide_viewport or o.type not in ('MESH', 'CURVES') or not o.modifiers or any(c.data_path.startswith('hide_') for l in (o.animation_data.action.layers if o.animation_data and o.animation_data.action else ()) for t in l.strips for g in t.channelbags for c in g.fcurves): continue
        e = o.evaluated_get(dg)
        try: new = bpy.data.meshes.new_from_object(e, preserve_all_data_layers=True, depsgraph=dg) if o.type == 'MESH' else e.data.copy()
        except Exception as x: print('  freeze:', o.name, x); continue
        done.append((o, new, e.matrix_world.copy()))
    for o, new, M in done: o.modifiers.clear(); o.data = new; o.animation_data_clear(); o.parent = None; o.matrix_world = M; o.cycles.use_motion_blur = False
def thin(o, keep):
    """Fewer strands (keep 0..1), thicker by about the same measure. Taken out of the data itself, before any modifier has to move them (all hair programs work with attributes that go with their strand)"""
    if not o.modifiers or not o.modifiers[0].node_group or not any(k in o.modifiers[0].node_group.name for k in ('onbones', 'onskin')) and not o.name.startswith(('fur.', 'hair.')): return thin_after(o, keep)
    d = o.data; n = len(d.curves); r = np.random.default_rng(n).random(n); gone = np.nonzero(r > keep)[0]; d.remove_curves(indices=gone.tolist())
    a = d.attributes.get('radius')
    if a: v = np.empty(len(a.data), np.float32); a.data.foreach_get('value', v); a.data.foreach_set('value', v * keep ** -.6)
def thin_after(o, keep):
    """The same as thin, as a last modifier: for strands that belong to a mesh by their number (plumes, crests, the hair under the helmet)"""
    keep = round(float(keep), 2); tag = f'thin{keep:.2f}'; g = bpy.data.node_groups.get(tag)
    if not g:
        g = bpy.data.node_groups.new(tag, 'GeometryNodeTree'); I = g.interface; I.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); I.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); N = g.nodes.new; L = g.links.new
        a, b = N('NodeGroupInput'), N('NodeGroupOutput'); k = N('ShaderNodeValue'); k.outputs[0].default_value = keep; r = N('FunctionNodeRandomValue'); r.data_type = 'FLOAT'; c = N('FunctionNodeCompare'); c.data_type = 'FLOAT'; c.operation = 'GREATER_THAN'; d = N('GeometryNodeDeleteGeometry'); d.domain = 'CURVE'; ra = N('GeometryNodeInputRadius'); p = N('ShaderNodeMath'); p.operation = 'POWER'; p.inputs[1].default_value = -.6; m = N('ShaderNodeMath'); m.operation = 'MULTIPLY'; s = N('GeometryNodeSetCurveRadius')
        out = next(q for q in r.outputs if q.enabled and q.type == 'VALUE'); L(out, c.inputs[0]); L(k.outputs[0], c.inputs[1]); L(a.outputs[0], d.inputs['Geometry']); L(c.outputs[0], d.inputs['Selection']); L(k.outputs[0], p.inputs[0]); L(ra.outputs[0], m.inputs[0]); L(p.outputs[0], m.inputs[1]); L(d.outputs[0], s.inputs[0]); L(m.outputs[0], s.inputs['Radius']); L(s.outputs[0], b.inputs[0])
    m = o.modifiers.new('thin', 'NODES'); m.node_group = g
def thin_mesh(o, keep):
    """The ladies' hair is a mesh of edges (one chain per hair) that bones move and a second object draws. A first modifier takes away whole chains, so that nothing after it has to handle them"""
    m = o.data; E = np.empty(len(m.edges) * 2, np.int32); m.edges.foreach_get('vertices', E); E = E.reshape(-1, 2); n = len(m.vertices); joined = np.zeros(n, bool); joined[E.max(1)[np.abs(E[:, 0] - E[:, 1]) == 1]] = True; chain = np.cumsum(~joined) - 1
    r = np.random.default_rng(n).random(chain[-1] + 1); a = m.attributes.new('far_gone', 'FLOAT', 'POINT'); a.data.foreach_set('value', (r[chain] > keep).astype(np.float32)); q = m.attributes.get('r')
    if q: v = np.empty(n, np.float32); q.data.foreach_get('value', v); q.data.foreach_set('value', v * keep ** -.6)
    g = bpy.data.node_groups.get('thin_mesh')
    if not g:
        g = bpy.data.node_groups.new('thin_mesh', 'GeometryNodeTree'); I = g.interface; I.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); I.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); N, L = g.nodes.new, g.links.new; i, u, d, c, w = N('NodeGroupInput'), N('NodeGroupOutput'), N('GeometryNodeDeleteGeometry'), N('GeometryNodeInputNamedAttribute'), N('FunctionNodeCompare'); d.domain = 'POINT'; c.data_type = 'FLOAT'; c.inputs['Name'].default_value = 'far_gone'; w.data_type = 'FLOAT'; w.operation = 'GREATER_THAN'; w.inputs[1].default_value = .5
        L(next(x for x in c.outputs if x.enabled and x.name == 'Attribute'), w.inputs[0]); L(i.outputs[0], d.inputs['Geometry']); L(w.outputs[0], d.inputs['Selection']); L(d.outputs[0], u.inputs[0])
    o.modifiers.new('thin_mesh', 'NODES').node_group = g; o.modifiers.move(len(o.modifiers) - 1, 0)
def leave_out(objs):
    for o in objs:
        if o.animation_data and o.animation_data.action:
            for l in o.animation_data.action.layers:
                for s in l.strips:
                    for b in s.channelbags:
                        for c in [c for c in b.fcurves if c.data_path in ('hide_render', 'hide_viewport')]: b.fcurves.remove(c)
        o.hide_render = o.hide_viewport = True
        if o.type in ('MESH', 'CURVES') and o.data.users == 1 or o.get('gone'):              # also out of memory: an empty mesh in its place
            old = o.data; o['gone'] = 1; o.data = bpy.data.meshes.new('gone') if o.type == 'MESH' else bpy.data.hair_curves.new('gone')
            if not old.users: (bpy.data.meshes if o.type == 'MESH' else bpy.data.hair_curves).remove(old)
def add(ctx, width=960, spp=16):
    import skel
    T, V = ctx['T'], view(ctx, width); said = []; C = bpy.data.collections; every = list(bpy.data.objects); under = {}; cold = []
    for o in every:
        if o.parent: under.setdefault(o.parent, []).append(o)
    def below(o): return [x for c in under.get(o, ()) for x in (c, *below(c))]
    def members(name): return [o for o in every if any(c.name.split('.')[0] in (name, name + '_head', name + '_hair') for c in o.users_collection) or (o.name.endswith('.' + name) and o.users_collection and o.users_collection[0].name in ('soft', 'ribbon', 'cloth'))]
    def treat(name, objs, P, r):
        on, v, ppm = judge(P, r, V); 
        if not on: leave_out(objs); said.append('-' + name); return
        k9 = width / 960; v, far = own(P, V); still = v < 1. * k9; small = ppm < 130 * k9; people = 'Horse' not in name and name in ctx['rigs']
        if people and small and far < 2. * k9 and T.d['v/' + name].all(): cold.append(name)
        for o in objs:
            if o.type in ('MESH', 'CURVES', 'CURVE') and still: o.cycles.use_motion_blur = False
            if o.type == 'MESH' and ppm < 420:
                if o.name.endswith('.locks') and len(o.data.vertices) > 200000: k = min(1., (ppm / 700) ** 1.3 + .05); thin_mesh(o, k); said.append(f'{o.name}*{k:.2f}')
                if small and people:                                          # smaller than 130 pixels per metre: no smoother mesh, no thickness of cloth
                    for m in o.modifiers:
                        if m.type in ('SUBSURF', 'SOLIDIFY'): m.show_render = m.show_viewport = False
            if o.type == 'CURVES' and len(o.data.points) > 20000:
                keep = min(1., (ppm / 900) ** 1.3 + .06)
                if keep < .8: thin(o, keep); said.append(f'{o.name}*{keep:.2f}')
        if small and people: tiny = [o for o in objs if any(k in o.name for k in ('lashes', 'stubble', 'teeth', 'tongue', 'cornea'))]; leave_out(tiny)
        if still: said.append('still ' + name)
    for name, rig in ctx['rigs'].items(): M = T.d['a/' + name]; vis = T.d['v/' + name]; treat(name, members(name), M[:, :, :3, 3] if vis.any() else M[:, :, :3, 3] + 1e6, 1.2 if 'Horse' in name else .5)
    for name, root in ctx['props'].items():
        M = T.d['p/' + name]; L = (2.9, 1.3, 0., -.4) if 'lance' in name else (1.05, .4, -.13); P = np.stack([M[:, :3, 3] + M[:, :3, 0] * k for k in L], 1); treat(name, [root, *below(root)], P if T.d['v/' + name].any() else P + 1e6, .5)
    moving = set(ctx['rigs']) | {'fxlib', 'fx', 'soft', 'ribbon', 'cloth'}
    for o in every:                                                            # what never moves needs no motion blur of its own
        try:
            if o.type in ('MESH', 'CURVES') and not o.modifiers and not o.animation_data and o.parent is None and o.users_collection and o.users_collection[0].name.split('.')[0] not in moving: o.cycles.use_motion_blur = False
            if o.name.endswith(('_dust', '_mist')) and o.users_collection and o.users_collection[0].name == 'fxlib': o.cycles.use_motion_blur = False
        except ReferenceError: pass
    if not ctx['look']:
        try: said += small_pieces(ctx, V) if PIECES else []
        except Exception as x: print('  quick: pieces not joined', repr(x), flush=True)
        jobs = [(o, m.name) for o in bpy.data.objects if o.type == 'MESH' and o.data.users == 1 and not o.hide_render for m in o.modifiers if m.name == 'thin_mesh' or m.type == 'MASK' and m.name == 'under']; said += ['once:' + x for x in once(jobs)]
        if cold: S = ctx['scene']; S.frame_set(int(T.F // 2 - 1)); [freeze(members(k), ctx) for k in cold]; said.append('frozen: ' + ' '.join(cold))
    if ctx.get('purge', True): bpy.ops.outliner.orphans_purge(do_recursive=True)
    print('  quick:', ' '.join(said), flush=True)
def prefetch(at):
    """at(q): slow numpy function of the frame number. Returns get(q), which works out the following frame on another thread while this one is rendered."""
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(1); ahead = {}
    def get(q, step=1):
        r = ahead.pop(q, None); r = r.result() if r else ex.submit(at, q).result(); ahead.clear(); ahead[q + step] = ex.submit(at, q + step); return r
    return get

def bare(ctx, width=640):
    """For grey looks: no trees, straw, clods, loose hairs; figures out of sight are left out"""
    leave_out([o for o in bpy.data.objects if o.type == 'CURVES' or any(c.name.split('.')[0] in ('trees', 'castle', 'tents') for c in o.users_collection) or (o.users_collection and o.users_collection[0].name == 'ground' and not o.name.startswith('mud')) or o.name in ('clods', 'straw', 'grass')])
    if not ctx.get('own_camera'): add(ctx, width)
