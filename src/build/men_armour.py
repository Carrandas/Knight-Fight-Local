"""Points and normals of an actor's armour above the waist, for the hair to lie on: cache/men/<who>_armour.npz
  blender -b --factory-startup --python src/build/men_armour.py -- white"""
import bpy, sys, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); who = sys.argv[-1]; bpy.ops.wm.open_mainfile(filepath=f'{ROOT}/assets/actors/{who}.blend'); D = {}; dg = bpy.context.evaluated_depsgraph_get()
for o in bpy.data.objects:
    if o.name not in (who + '.armour', who + '.mail', who + '.robe'): continue          # not the helmet, plume, bow or mud
    me = o.evaluated_get(dg).to_mesh(); v = np.empty(len(me.vertices) * 3, 'f'); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); n = np.empty(len(v) * 3, 'f'); me.vertex_normals.foreach_get('vector', n)
    if len(v) and v[:, 2].max() > 1.35: m = v[:, 2] > 1.2; D.setdefault('body', []).append(np.c_[v[m], n.reshape(-1, 3)[m]]); print('OK', o.name, m.sum())
os.makedirs(ROOT + '/cache/men', exist_ok=True); f = f'{ROOT}/cache/men/{who}_armour'; np.savez(f + '.new.npz', **{k: np.concatenate(x) for k, x in D.items()}); os.replace(f + '.new.npz', f + '.npz')
