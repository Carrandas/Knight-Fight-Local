"""Once: takes skeleton, gaits and mesh out of assets/base/horse_base.blend in our axes (X forward, Z up, saddle over x = 0). blender -b --factory-startup --python src/build/horse_base.py"""
import bpy, json, sys, os
import numpy as np
from mathutils import Matrix
GAIT = sys.argv[sys.argv.index('--') + 1] if '--' in sys.argv else ''       # one gait per run, so that they can run side by side; without: the skeleton file
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/')
with bpy.data.libraries.load(ROOT + '/assets/base/horse_base.blend') as (f, t): t.objects = ['horse.rig']; t.actions = ['horse.' + GAIT] if GAIT else []      # the skeleton only: the meshes make every step slow
for o in t.objects: bpy.context.collection.objects.link(o)
rig = bpy.data.objects['horse.rig']; rig.location = (0, 0, 0); S = bpy.context.scene; S.render.fps = 24
A = np.array([[0, -1, 0, -.2], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]); Ai = np.linalg.inv(A)                 # model axes -> ours, saddle over x = 0
B = [b for b in rig.data.bones if b.use_deform]; short = lambda n: n.replace('DEF-', '').replace('ORG-', ''); have = {short(b.name) for b in B}
def parent(b):
    p = b.parent
    while p and (short(p.name) not in have or short(p.name) == short(b.name)): p = p.parent
    return short(p.name) if p else None
par = {short(b.name): parent(b) for b in B}; fix = {'spine.001': None, 'spine.002': 'spine.001', 'pelvis.L': 'spine.001', 'pelvis.R': 'spine.001', 'thigh.L': 'spine.001', 'thigh.R': 'spine.001', 'shoulder.L': 'spine.006', 'shoulder.R': 'spine.006', 'upper_arm.L': 'shoulder.L', 'upper_arm.R': 'shoulder.R', 'breast.L': 'spine.006', 'breast.R': 'spine.006', 'chest': 'spine.005', 'skull': 'head', 'skull.L': 'head', 'skull.R': 'head', 'jaw': 'head', 'tail.001': 'spine.001'}
for k in par:
    if k in fix: par[k] = fix[k]
    elif par[k] is None: par[k] = 'head' if k.startswith(('eye', 'ear', 'nose')) else 'spine.001'
    if k.startswith('mane_base'): par[k] = {'01': 'neck.004', '02': 'neck.003', '03': 'neck.002', '04': 'neck.001', '05': 'spine.006', '06': 'head'}[k[-2:]]
order = []; 
while len(order) < len(par):
    before = len(order)
    for k, p in par.items():
        if k not in order and (p is None or p in order): order.append(k)
    assert len(order) > before, ('bones without a way to the root', [(k, par[k]) for k in par if k not in order])
pt = lambda v: (A @ np.array([*v, 1]))[:3]; bone = {short(b.name): b for b in B}
if not GAIT: json.dump({'bones': [[k, par[k], pt(bone[k].head_local).round(5).tolist()] for k in order], 'tails': {k: pt(bone[k].tail_local).round(5).tolist() for k in order}}, open(ROOT + '/assets/base/horse_skel.json', 'w'))
print('OK bones', len(order), [(k, par[k]) for k in order if k.startswith(('neck', 'thigh', 'shoulder', 'tail.001', 'forefoot'))])
# gaits: world matrices relative to the rest pose, in our axes, 64 moments of one stride
if rig.animation_data:
    for tr in rig.animation_data.nla_tracks: tr.mute = True
else: rig.animation_data_create()
out = {'names': np.array(order)}; rest = {k: np.array(bone[k].matrix_local) for k in order}
for a in t.actions:
    rig.animation_data.action = a; rig.animation_data.action_slot = a.slots[0]; n = a.frame_range[1]; M = np.zeros((64, len(order), 4, 4))
    for i in range(64):
        f = n * i / 64; S.frame_set(int(f), subframe=f - int(f))
        for j, k in enumerate(order):
            W = np.array(rig.pose.bones[bone[k].name].matrix); D = A @ W @ np.linalg.inv(rest[k]) @ Ai; R = D[:3, :3]; u, _, v = np.linalg.svd(R); M[i, j, :3, :3] = u @ v; M[i, j, :3, 3] = (D @ np.array([*pt(bone[k].head_local), 1]))[:3]; M[i, j, 3, 3] = 1
    out[a.name.split('.')[1]] = M.astype(np.float32); print('OK', a.name, 'frames', n)
if GAIT: np.savez_compressed(ROOT + f'/assets/base/gait_{GAIT}.npz', **out)
