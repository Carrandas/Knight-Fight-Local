"""Blender side: actors (flat skeleton + meshes), stand-ins, materials. Import inside Blender after sys.path has src/."""
import bpy, os
import numpy as np
from mathutils import Matrix, Vector
from common import *
import skel
def coll(name, parent=None):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name); p = parent or bpy.context.scene.collection
    if c.name not in p.children and c is not p: p.children.link(c)
    return c
def armature(sk, col, name=None):
    """The flat skeleton: every bone on its own (no parents), rest axes = character axes. Object '<actor>.rig'."""
    a = bpy.data.armatures.new(name or sk.name + '.rig'); o = bpy.data.objects.new(name or sk.name + '.rig', a); col.objects.link(o); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode='EDIT')
    for b in sk.names: e = a.edit_bones.new(b); e.head = sk.raw[b]; e.tail = sk.raw[b] + np.array([0, .06, 0]); e.roll = 0
    bpy.ops.object.mode_set(mode='OBJECT'); a.display_type = 'STICK'; return o
def mesh(name, verts, faces, col=None, mat=None, smooth=True):
    m = bpy.data.meshes.new(name); m.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces]); m.update(); o = bpy.data.objects.new(name, m)
    if smooth: m.shade_smooth()
    if mat: m.materials.append(mat)
    (col or bpy.context.scene.collection).objects.link(o); return o
def rigid(o, rig, bone):
    """The whole mesh follows one bone and stays stiff (armour, saddle, helmet)"""
    o.vertex_groups.clear(); o.vertex_groups.new(name=bone).add(range(len(o.data.vertices)), 1, 'REPLACE'); return follow(o, rig)
def follow(o, rig):
    for m in [m for m in o.modifiers if m.type == 'ARMATURE']: o.modifiers.remove(m)
    m = o.modifiers.new('rig', 'ARMATURE'); m.object = rig; o.parent = rig; o.matrix_parent_inverse = Matrix(); o.matrix_basis = Matrix()      # vertices are in character space; an old parent's offset must not stay
    if len(o.modifiers) > 1: o.modifiers.move(len(o.modifiers) - 1, 0)          # skeleton first, subdivision after it
    return o
def soft(o, rig, sk, bones=None, power=6., reach=.12):
    """Soft skinning by distance to the bones' segments, for cloth, mail and skin. Good enough under armour."""
    child = {}
    for b in sk.main:
        if sk.parent[b]: child.setdefault(sk.parent[b], []).append(b)
    v = np.array([x.co for x in o.data.vertices]); names = bones or [b for b in sk.main if b != 'visor']; W = np.zeros((len(v), len(names)))
    for i, b in enumerate(names):
        a = sk.raw[b]; ends = [sk.raw[c] for c in child.get(b, []) if c != 'visor'] or [a + (a - sk.raw[sk.parent[b]]) * .8 if b != 'head' else a + np.array([.02, 0, .2])]
        d = np.min([np.linalg.norm(v - (a + np.clip(((v - a) @ (e - a)) / max(1e-9, (e - a) @ (e - a)), 0, 1)[:, None] * (e - a)), axis=1) for e in ends], 0); W[:, i] = 1 / (d + .01) ** power
        s = 1 if b.endswith('.L') else -1 if b.endswith('.R') else 0
        if s: W[:, i] *= (v[:, 1] * s > -.012)
    W /= W.sum(1, keepdims=True); W[W < .03] = 0; W /= W.sum(1, keepdims=True); o.vertex_groups.clear()
    for i, b in enumerate(names):
        g = o.vertex_groups.new(name=b); 
        for j in np.nonzero(W[:, i])[0]: g.add([int(j)], float(W[j, i]), 'REPLACE')
    return follow(o, rig)
def material(name, color=(.5, .5, .5), rough=.5, metal=0., **more):
    """Plain Principled material; more: any socket name with _ for space, e.g. Coat_Weight=.5"""
    m = bpy.data.materials.get(name)
    if m: return m
    m = bpy.data.materials.new(name); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value = (*color, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal
    for k, v in more.items(): b.inputs[k.replace('_', ' ')].default_value = v
    m.diffuse_color = (*color, 1); return m
def tube(a, b, r1, r2, n=12):
    a, b = np.array(a, float), np.array(b, float); d = unit(b - a); u = unit(np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0])); w = np.cross(d, u); q = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = np.cos(q)[:, None] * u + np.sin(q)[:, None] * w
    V = np.concatenate([a + ring * r1, b + ring * r2, [a - d * r1 * .5, b + d * r2 * .5]]); F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [((i + 1) % n, i, 2 * n) for i in range(n)] + [(n + i, n + (i + 1) % n, 2 * n + 1) for i in range(n)]; return V, F
def load(kind, name, col):
    """Appends the collection `name` from assets/<kind>/<name>.blend; False when it does not exist yet"""
    f = f'{ROOT}/assets/{kind}/{name}.blend'
    if not os.path.exists(f): return False
    with bpy.data.libraries.load(f) as (src, dst): dst.collections = [name] if name in src.collections else src.collections[:1]
    c = dst.collections[0]; col.children.link(c); return c
def save(kind, name):
    """Saves this file as assets/<kind>/<name>.blend (must hold a collection `name`), written under another name first"""
    os.makedirs(f'{ROOT}/assets/{kind}', exist_ok=True); f = f'{ROOT}/assets/{kind}/{name}.blend'; bpy.ops.wm.save_as_mainfile(filepath=f[:-6] + '.new.blend', compress=True); os.replace(f[:-6] + '.new.blend', f); print('SAVED', f)
# ---------- stand-ins ----------
LOOK = {'white': (.75, .76, .78), 'dark': (.03, .03, .035), 'guard': (.3, .31, .33), 'lady': (.25, .42, .75), 'king': (.2, .06, .3), 'queen': (.3, .03, .08), 'whiteHorse': (.75, .72, .66), 'darkHorse': (.03, .025, .022)}
def standin(name, col):
    sk = skel.ACTORS[name]; rig = armature(sk, col); m = material('standin.' + name, LOOK[name], .35, .9 if name in ('white', 'dark', 'guard') else 0)
    if 'Horse' in name:
        with bpy.data.libraries.load(ROOT + '/assets/base/horse_base.blend') as (f, t): t.objects = ['horse']
        o = t.objects[0]; col.objects.link(o); o.name = name + '.body'; o.data.materials.clear(); o.data.materials.append(m); o.data.attributes.remove(o.data.attributes['material_index']) if 'material_index' in o.data.attributes else None
        k = sk.raw['head'] / skel._horse('x').rest['head'] if 0 else (1.0, 1.05, 1.0) if name == 'whiteHorse' else (1.05, 1.22, 1.06); A = np.array([[0, -1, 0, -.2], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]); o.shape_key_clear(); o.data.transform(Matrix(np.diag([*k, 1]) @ A)); o.matrix_world = Matrix(); o.animation_data_clear()
        for g in o.vertex_groups: g.name = g.name.replace('DEF-', '')
        for q in list(o.modifiers): o.modifiers.remove(q)
        follow(o, rig); return
    R = {'pelvis': .15, 'spine': .15, 'chest': .17, 'neck': .06, 'uarm': .055, 'farm': .045, 'hand': .04, 'thigh': .085, 'shin': .06, 'foot': .05, 'clav': .06}; ch = {'pelvis': 'spine', 'spine': 'chest', 'chest': 'neck', 'neck': 'head', 'uarm': 'farm', 'farm': 'hand', 'hand': 'fing1', 'thigh': 'shin', 'shin': 'foot', 'foot': 'toe', 'clav': 'uarm'}
    for b in sk.main:
        n, s = (b[:-2], b[-2:]) if b[-2:] in ('.L', '.R') else (b, '')
        if n in ch: c = ch[n] + (s if n not in ('pelvis', 'spine', 'chest', 'neck') else ''); V, F = tube(sk.raw[b], sk.raw[c], R[n], R[n] * .85); V[:, 1] = V[:, 1] if s or n == 'neck' else V[:, 1] * 1.25
        elif n == 'head': V, F = tube(sk.raw['head'], sk.raw['head'] + [.01, 0, .2], .09, .08)
        elif n == 'visor': V, F = tube(sk.raw['head'] + [.07, 0, .09], sk.raw['head'] + [.12, 0, .08], .06, .03)
        else: continue
        rigid(mesh(f'{name}.{b}', V, F, col, m), rig, b)
PROPS = {'lance_w': (3.3, (.85, .83, .76)), 'lance_d': (3.3, (.03, .03, .03)), 'stub_w': (1.2, (.85, .83, .76)), 'stub_d': (1.2, (.03, .03, .03)), 'sword_g': (1.18, (.7, .7, .72)), 'sword_d': (1.22, (.5, .5, .52)), 'shield_w': (0, (.8, .78, .7)), 'shield_d': (0, (.03, .03, .035))}
def standin_prop(name, col):
    """Props look along +X from the grip (origin). Shields: origin at the grip, face along +X, top along +Z."""
    kind = name.split('#')[0]; L, c = PROPS.get(kind, (.3, (.6, .5, .3))); m = material('standin.' + kind, c, .4, .8 if 'sword' in kind else 0)
    if 'shield' in kind: V = np.array([[.06, y, z] for y, z in [(-.24, .3), (.24, .3), (.24, -.1), (0, -.5), (-.24, -.1)]] + [[.08, y, z] for y, z in [(-.24, .3), (.24, .3), (.24, -.1), (0, -.5), (-.24, -.1)]]); F = [(0, 1, 2, 3, 4), (9, 8, 7, 6, 5)] + [(i, (i + 1) % 5, 5 + (i + 1) % 5, 5 + i) for i in range(5)]; o = mesh(name, V, F, col, m, False)
    elif 'sword' in kind: V, F = tube((-.13, 0, 0), (L - .13, 0, 0), .022, .012, 6); o = mesh(name, V, F, col, m); V, F = tube((.10, -.11, 0), (.10, .11, 0), .012, .012, 6); g = mesh(name + '.guard', V, F, col, m); g.parent = o
    else: V, F = tube((-.40, 0, 0), (L - .40, 0, 0), .028, .017, 8); o = mesh(name, V, F, col, m); V, F = tube((.12, 0, 0), (.3, 0, 0), .11, .035, 12); g = mesh(name + '.cone', V, F, col, m); g.parent = o
    return o
