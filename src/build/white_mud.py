"""The mud on the White knight after his fall: where it sits (one field per point, the same for every shot), and a coat with real thickness that lies on the plates.
Field `mudw`: below .43 clean steel with specks, a short thin edge, above .56 mud, 1 thick. Object attribute `mud` 0 (clean) .. 1 lets it grow.
  blender -b assets/actors/white.blend --python src/build/white_mud.py -- white      (or: assets/props/shield_w.blend ... -- shield_w)   lays it on the finished file; white.py calls lay() itself"""
import bpy, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from common import *
from white_kit import smooth, lerp
import bl, white_mat, white_kit as kit
def noise(P, seed=0):
    """Gradient noise, about -1 .. 1"""
    r = np.random.default_rng(seed); perm = r.permutation(256); G = unit(r.normal(size=(256, 3))); i = np.floor(P).astype(int); f = P - i; u = f * f * f * (f * (f * 6 - 15) + 10); s = 0.
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1): h = perm[(perm[(perm[(i[:, 0] + dx) & 255] + i[:, 1] + dy) & 255] + i[:, 2] + dz) & 255]; w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2]); s = s + w * ((f - [dx, dy, dz]) * G[h]).sum(1)
    return s * 1.6
def fbm(P, scale, octaves=4, seed=0, rough=.55): return sum(noise(P * np.asarray(scale) * 2 ** k + 31.7 * k, seed + k) * rough ** k for k in range(octaves))
#          y,     z,    half sizes, how much: thrown and smeared on the front (y < 0 = his right, the side he fell on)
SPLASH = [(-.085, 1.315, .045, .085, .66), (.115, 1.20, .026, .040, .46), (-.12, 1.00, .045, .050, .52), (-.12, .71, .040, .075, .50), (.12, .66, .035, .060, .46), (-.100, 1.695, .042, .060, .74)]
def where(V, N):
    """How much mud, from the rest place and direction: caked on back, hip, seat, backs of the legs, elbows, gauntlets, right shoulder and right side of the helmet; the front has smears and splashes"""
    x, y, z = V.T; back = smooth(-.10, .65, -N[:, 0]); right = smooth(.25, .80, -N[:, 1]) * (y < .02); body = np.abs(y) < np.where(z > 1.3, .19, .27)
    rear = np.interp(z, [0, .20, .45, .55, .80, .88, 1.06, 1.15, 1.25, 1.45, 1.55, 1.62, 1.75, 1.95], [.98, .90, .80, .62, .74, .84, .80, .48, .52, .56, .26, .20, .20, .08]); front = np.interp(z, [0, .06, .12, .30, .44, .52, .60, .75, .95, 1.2, 1.9], [.98, .92, .74, .50, .54, .54, .20, .10, .08, .05, .04]); side = np.interp(z, [0, .12, .45, .60, .85, 1.0, 1.15, 1.35, 1.6, 1.9], [.98, .84, .62, .44, .46, .42, .18, .12, .06, .04])
    w = lerp(front, rear, back); w = np.maximum(w, lerp(w, side, right))
    f = smooth(-.15, .25, N[:, 0]) * body
    for sy, sz, ry, rz, k in SPLASH: w = w + k * np.exp(-(((y - sy) + .35 * (z - sz)) / ry) ** 2 - ((z - sz) / rz) ** 2) * f
    arm = ~body & (z > .74); a = np.interp(z, [.80, .93, 1.02, 1.10, 1.16, 1.21, 1.27, 1.34, 1.56], [.82, .76, .42, .22, .58, .62, .16, .06, .05]) + np.where(y < 0, .03, -.05) + .10 * (back - .4); return np.where(arm, a, w)
def field(V, w):
    """Large connected areas, long soft edges, runs that hang down from them"""
    run = fbm(V, (36, 36, 2.4), 2, 40); return np.clip(w - .02 + .42 * fbm(V, 4.6, 3, 7, .45) + .24 * run * smooth(.20, .50, w) + .05 * fbm(V, 34., 2, 21), 0, 1.3)
def setattr_(m, name, x, kind='FLOAT'): a = m.attributes.get(name) or m.attributes.new(name, kind, 'POINT'); a.data.foreach_set('vector' if kind == 'FLOAT_VECTOR' else 'value', np.asarray(x, np.float32).ravel())
def read(o):
    m = o.data; k = len(m.vertices); V, N, a = np.empty(k * 3, np.float32), np.empty(k * 3, np.float32), np.ones(k, np.float32); m.vertices.foreach_get('co', V); m.vertex_normals.foreach_get('vector', N)
    if 'ao' in m.attributes: m.attributes['ao'].data.foreach_get('value', a)
    return V.reshape(-1, 3).astype(float), N.reshape(-1, 3).astype(float), a.astype(float)
def split(F, *X):
    """Every square into four; X: values per point"""
    n = len(X[0]); E = np.sort(np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2), 1); U, inv = np.unique(E, axis=0, return_inverse=True); e = n + inv.reshape(-1, 4); c = n + len(U) + np.arange(len(F)); Q = np.concatenate([np.stack([F[:, i], e[:, i], c, e[:, i - 1]], -1) for i in range(4)]); return Q, *[np.concatenate([x, x[U].mean(1), x[F].mean(1)]) for x in X]
def coat(name, objs, mats, col, rig, soil, high=.0115, cut=.36):
    """The mud itself: the plates' own faces lifted by the thickness of the mud, thin at its edge, with lumps and runs"""
    PV, PF, PA, PR, PW, base, bones = [], [], [], [], [], 0, sorted({g.name for o in objs for g in o.vertex_groups})
    for o in objs:
        m = o.data; V, N, ao = read(o); w = np.empty(len(V), np.float32); m.attributes['mudw'].data.foreach_get('value', w); F = np.empty(len(m.loops), np.int32); m.loops.foreach_get('vertex_index', F); F = F.reshape(-1, 4); mi = np.empty(len(F), np.int32); m.polygons.foreach_get('material_index', mi); ok = np.isin(mi, [i for i, q in enumerate(m.materials) if q.name in mats]) & (w[F].max(1) > cut) & (ao[F].max(1) > .30); F = F[ok]; ids, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 4); W = np.zeros((len(ids), len(bones)), np.float32); nm = {g.index: bones.index(g.name) for g in o.vertex_groups}
        for i, j in enumerate(ids if bones else ()):
            for g in m.vertices[int(j)].groups: W[i, nm[g.group]] = g.weight
        F, V, N, ao, W = split(F, V[ids], N[ids], ao[ids], W); PV.append(V); PF.append(F + base); PA.append(ao); PR.append(unit(N)); PW.append(W); base += len(V)
    V, F, ao, N, W = np.concatenate(PV), np.concatenate(PF), np.concatenate(PA), np.concatenate(PR), np.concatenate(PW); q = field(V, WHERE(V, N)); E = np.sort(np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2), 1); U, n = np.unique(E, axis=0, return_counts=True); rim = np.zeros(len(V), bool); rim[U[n == 1]] = True
    lump = fbm(V, 25., 3, 60, .48); fine = fbm(V, (75, 75, 40), 2, 70); smear = fbm(V, (38, 38, 7), 2, 80); foot = smooth(.10, .20, V[:, 2]) * .5 + .5; h = smooth(.47, .62, q) * .0026 + high * foot * smooth(.52, .98, q) * (.62 + .60 * lump + .30 * smear + .20 * fine); h = np.maximum(h, .0009 * smooth(.47, .54, q)) * smooth(.30, .75, ao) - .0014 * smooth(.50, .44, q); h[rim] = -.0010
    keep = (q[F].max(1) > .43); F = F[keep]; ids, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 4); P = (V + N * h[:, None])[ids]; m = bpy.data.meshes.new(name); m.from_pydata(P.tolist(), [], F.tolist()); o = bpy.data.objects.new(name, m); col.objects.link(o); m.materials.append(soil); m.shade_smooth(); setattr_(m, 'rest', V[ids], 'FLOAT_VECTOR'); setattr_(m, 'mudw', q[ids]); setattr_(m, 'ao', ao[ids]); W = W[ids].round(2)
    for j, b in enumerate(bones):
        g = o.vertex_groups.new(name=b); [g.add(np.nonzero(W[:, j] == v)[0].tolist(), float(v), 'REPLACE') for v in np.unique(W[:, j]) if v > .005]
    if rig: bl.follow(o, rig); o.modifiers[0].use_deform_preserve_volume = True
    o['mud'] = 0.; kit.only_muddy(o, .03); print(f'  {name}: {len(F)} faces, {(q > .5).mean():.2f} of the chosen points', flush=True); return o
def remat(objs, make):
    """New materials under the old names"""
    was = {o: [m.name for m in o.data.materials] for o in objs}; new = {m.name: m for m in make().values()}
    for o, L in was.items():
        for i, k in enumerate(L):
            if k in new: o.data.materials[i] = new[k]
            else: print('  NO MATERIAL', o.name, k)
WHERE = where
def shield(V, N): z = V[:, 2]; return .20 + .44 * smooth(.02, -.42, z) + .22 * smooth(.12, .24, np.abs(V[:, 1])) + .10 * smooth(0, -.24, V[:, 1])
def lay(col, rig, mats):
    """On the finished knight"""
    global WHERE; WHERE = where; O = bpy.data.objects
    for k in ('white.mudcoat', 'white.mudlumps'):
        if k in O: bpy.data.objects.remove(O[k])
    for o in [o for o in col.all_objects if o.type == 'MESH' and 'mudw' in o.data.attributes]:
        V, N, _ = read(o); w = where(V, N)
        if o.name in ('white.bow', 'white.bowtails'): w = .40 + .10 * smooth(1.36, 1.12, V[:, 2]) + .45 * fbm(V, 26., 3, 90)
        if o.name in ('white.mail', 'white.voider', 'white.helmetmail'): w = np.minimum(w, .55)
        setattr_(o.data, 'mudw', np.clip(w, 0, .8) if 'bow' in o.name else field(V, w))
    kit.lumps(col, rig, bl.follow, {'white.armour': O['white.armour']}, mats, {'white.armour': (240, 20)}, 0); coat('white.mudcoat', [O[k] for k in ('white.armour', 'white.helmet', 'white.visor')], ('white.steel', 'white.enamel', 'white.belt', 'white.glove'), col, rig, mats['coat'])
def lay_shield(o, col, soil):
    global WHERE; WHERE = shield; V, N, _ = read(o); setattr_(o.data, 'mudw', field(V, shield(V, N)))
    if 'shield_w.mudcoat' in bpy.data.objects: bpy.data.objects.remove(bpy.data.objects['shield_w.mudcoat'])
    c = coat('shield_w.mudcoat', [o], ('w.shieldface', 'w.backwood', 'w.petal'), col, None, soil, .006); c.parent = o
def main():
    todo = sys.argv[sys.argv.index('--') + 1]; save = '--test' not in sys.argv; col = bpy.data.collections[todo]
    if todo == 'white':
        rig = next(o for o in col.all_objects if o.type == 'ARMATURE'); mats = {}; make = lambda: mats.update(white_mat.all_()) or mats
        if 'white.mudlumps' in bpy.data.objects: bpy.data.objects.remove(bpy.data.objects['white.mudlumps'])
        if 'white.mudcoat' in bpy.data.objects: bpy.data.objects.remove(bpy.data.objects['white.mudcoat'])
        remat([o for o in col.all_objects if o.type in ('MESH', 'CURVES') and len(o.data.materials)], make); lay(col, rig, mats)
    else:
        import white_props; o = bpy.data.objects['shield_w']; remat([o], white_props.mats); lay_shield(o, col, white_mat.coat())
    [bpy.data.materials.remove(m) for m in list(bpy.data.materials) if not m.users]; [bpy.data.meshes.remove(m) for m in list(bpy.data.meshes) if not m.users]
    if save: bl.save('actors' if todo == 'white' else 'props', todo)
    else: bpy.ops.wm.save_as_mainfile(filepath=f'{ROOT}/work/mud/{todo}.blend', compress=True); print('SAVED test')
if __name__ == '__main__':
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); os._exit(1)
