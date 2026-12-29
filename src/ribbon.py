"""The loose silk ribbon of shots 1 and 3: a strip whose points court.py stored in the track (T.d['r/ribbon'], rows x N x across x 3; T.d['r/shown'])."""
import bpy
import numpy as np
from common import *
import bl
def silk():
    m = bpy.data.materials.get('ribbon.silk')
    if m: return m
    m = bl.material('ribbon.silk', (.62, .085, .20), .42, 0., Sheen_Weight=.35, Sheen_Roughness=.35, Specular_IOR_Level=.45, Anisotropic=.6); nt = m.node_tree; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); uv = nt.nodes.new('ShaderNodeUVMap'); w = nt.nodes.new('ShaderNodeTexNoise'); mp = nt.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (3, 60, 1); w.inputs['Scale'].default_value = 5; w.inputs['Detail'].default_value = 3
    nt.links.new(uv.outputs[0], mp.inputs[0]); nt.links.new(mp.outputs[0], w.inputs['Vector']); bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = .12; bp.inputs['Distance'].default_value = .002; nt.links.new(w.outputs[0], bp.inputs['Height']); nt.links.new(bp.outputs[0], b.inputs['Normal'])
    tr = nt.nodes.new('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value = (.75, .10, .24, 1); mx = nt.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = .22; o = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); nt.links.new(b.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs[0]); return m
def satin():
    """The same pink as White's bow, but seen from half a metre: smooth satin with a soft long shine across the folds, fine creases, a hardly visible weave"""
    m = bl.material('tiedbow.satin', (.50, .072, .150), .43, 0., Sheen_Weight=.25, Sheen_Roughness=.3, Specular_IOR_Level=.48, Anisotropic=.55); nt = m.node_tree; N, L = nt.nodes.new, nt.links.new; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); a = N('ShaderNodeAttribute'); a.attribute_name = 'rest'
    def noise(scale, detail, stretch): mp = N('ShaderNodeMapping'); mp.inputs['Scale'].default_value = stretch; w = N('ShaderNodeTexNoise'); w.inputs['Scale'].default_value = scale; w.inputs['Detail'].default_value = detail; L(a.outputs['Vector'], mp.inputs[0]); L(mp.outputs[0], w.inputs['Vector']); return w.outputs[0]
    n1, n2 = noise(55, 2.5, (1, 1, .45)), noise(1500, 1, (1, 1, 1)); last = None
    for h, dist, k in ((n1, .0016, .55), (n2, .00006, .35)): bp = N('ShaderNodeBump'); bp.inputs['Strength'].default_value = k; bp.inputs['Distance'].default_value = dist; L(h, bp.inputs['Height']); (L(last, bp.inputs['Normal']) if last else None); last = bp.outputs[0]
    L(last, b.inputs['Normal']); tr = N('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value = (.70, .07, .19, 1); mx = N('ShaderNodeMixShader'); mx.inputs[0].default_value = .14; o = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); L(b.outputs[0], mx.inputs[1]); L(tr.outputs[0], mx.inputs[2]); L(mx.outputs[0], o.inputs[0]); return m
def shapes(ctx, o, X):
    """One shape per moment, faded in and out in straight lines: exact at every frame, and motion blur works"""
    o.shape_key_add(name='Basis'); fr = ctx['frames']
    for k in range(1, len(X)): s = o.shape_key_add(name=f'k{k}'); s.data.foreach_set('co', X[k].ravel()); f = fr[k - 1:k + 2]; v = np.zeros(len(f)); v[1] = 1; ctx['curves'](o.data.shape_keys, f'key_blocks["k{k}"].value', v, f)
def tied(ctx):
    """The bow of shot 3, tied and drawn tight in the picture (princess.bow_mesh): points per moment in T.d['m/bow/v'], triangles in 'm/bow/T'. Same silk as the bow White wears in the rest of the film"""
    d = ctx['T'].d; X = d['m/bow/v'].astype(float); T = d['m/bow/T']; n = len(T); Q = []                # pairs of triangles back to squares, for an even subdivision
    done = np.zeros(n, bool)
    for k, (a, b, c) in enumerate(T):
        if done[k]: continue
        e = next((j for j in by_ac(T).get((int(a), int(c)), []) if not done[j] and j != k), None)                      # (a, b, c) and (a, c, d)
        if e is None: Q.append((int(a), int(b), int(c))); done[k] = True
        else: Q.append((int(a), int(b), int(c), int(T[e, 2]))); done[k] = done[e] = True
    mt = satin(); o = bl.mesh('tiedbow', X[0].reshape(-1, 3), Q, bl.coll('ribbon'), mt); me = o.data; r = (X[0] - X[0].mean(0)).astype('f')
    for name, kind, val in (('rest', 'FLOAT_VECTOR', r), ('ao', 'FLOAT', np.ones(len(r), 'f')), ('mudw', 'FLOAT', np.zeros(len(r), 'f')), ('along', 'FLOAT', np.zeros(len(r), 'f'))): me.attributes.new(name, kind, 'POINT').data.foreach_set('vector' if kind == 'FLOAT_VECTOR' else 'value', val.ravel())
    shapes(ctx, o, X); m = o.modifiers.new('fine', 'SUBSURF'); m.levels = m.render_levels = 2; s = o.modifiers.new('thick', 'SOLIDIFY'); s.thickness = .0007; print('  tied bow', len(r), 'points', len(Q), 'faces')
_AC = {}
def by_ac(T):
    if not _AC: [_AC.setdefault((int(a), int(b)), []).append(k) for k, (a, b, c) in enumerate(T)]
    return _AC
def add(ctx):
    d = ctx['T'].d
    if 'm/bow/v' in d: tied(ctx)
    if 'r/ribbon' not in d or not d['r/shown'].any(): return
    X = d['r/ribbon'].astype(float); F, N, W, _ = X.shape; idx = lambda i, j: i * W + j; faces = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)) for i in range(N - 1) for j in range(W - 1)]
    o = bl.mesh('ribbon', X[0].reshape(-1, 3), faces, bl.coll('ribbon'), silk()); uv = o.data.uv_layers.new(name='uv'); vi = np.array([l.vertex_index for l in o.data.loops]); uv.data.foreach_set('uv', np.stack([vi // W / (N - 1), vi % W / (W - 1)], 1).ravel())
    o.shape_key_add(name='Basis'); fr = ctx['frames']
    for k in range(1, F):                                                       # one shape per moment, faded in and out in straight lines: exact at every frame, and motion blur works
        s = o.shape_key_add(name=f'k{k}'); s.data.foreach_set('co', X[k].ravel()); f = fr[k - 1:k + 2]; v = np.zeros(len(f)); v[1] = 1; ctx['curves'](o.data.shape_keys, f'key_blocks["k{k}"].value', v, f)
    m = o.modifiers.new('fine', 'SUBSURF'); m.levels = m.render_levels = 2; s = o.modifiers.new('thick', 'SOLIDIFY'); s.thickness = .0008; ctx['show']([o], d['r/shown'].astype(bool), fr)
