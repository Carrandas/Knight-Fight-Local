"""The king's clothes: cloth simulation in Blender. A standing body sits down while tunic, robe and sleeves fall over it. Result (seated space = character space with the pelvis at its rest place) -> cache/brute/king_robe.npz"""
import bpy, sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
from mathutils import Matrix
import bl, skel, tracks
from common import *
SK = skel.KING; k = 1.80 / 1.684; N = 78; SIT = 46
def seated():
    M = tracks.load(15).d['a/king'][1]; p = skel.Pose(SK, 1); R = np.swapaxes(M[0, :3, :3], 0, 1); p.root(SK.rest['pelvis'], np.eye(3)[None])
    for b in SK.main[1:]: p.world(b, (R @ M[SK.names.index(b), :3, :3])[None])
    return p
def main():
    t0 = time.time(); bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; S.frame_start, S.frame_end = 1, N; S.render.fps = 24; col = bl.coll('king'); rig = bl.armature(SK, col); q = np.load(ROOT + '/assets/base/head_base.npz'); v = q['body.v']; P = np.stack([-v[:, 1], v[:, 0] + 2.264, v[:, 2]], 1) * k * [1, 1.05, 1]; F = q['body.L'].reshape(-1, 4)
    belly = np.exp(-((P[:, 2] / k - 1.08) / .12) ** 2) * np.clip(P[:, 0] / .10 + .3, 0, 1) * (np.abs(P[:, 1]) < .2); P[:, 0] += .055 * belly; P[:, 1] *= 1 + .10 * np.exp(-((P[:, 2] / k - 1.08) / .15) ** 2) * (np.abs(P[:, 1]) < .22)
    keep = P[:, 2] < 1.50 * k; F = F[keep[F].all(1)]
    # posed skeleton
    fr = np.arange(1, N + 1); w = np.clip((fr - 8) / (SIT - 8), 0, 1); w = w * w * (3 - 2 * w); a = skel.Pose(SK, N); s = seated(); b = skel.Pose(SK, N); b.root(SK.rest['pelvis'], np.eye(3)[None]); [b.world(n, np.broadcast_to(s.R[n], (N, 3, 3))) for n in SK.main[1:]]; a.blend(b, w); M = a.matrices(); import assemble; assemble.animate(rig, SK, M, fr.astype(float))
    body = bl.mesh('body', P, F, col); bl.soft(body, rig, SK, power=5.); W = np.zeros((len(P), len(SK.names)))
    for i, x in enumerate(body.data.vertices):
        for g in x.groups: W[i, SK.names.index(body.vertex_groups[g.group].name)] = g.weight
    arm = W[:, [SK.names.index(n + s) for n in ('uarm', 'farm', 'hand', 'fing1', 'fing2', 'fing3', 'thumb1', 'thumb2') for s in ('.L', '.R')]].sum(1); hands = W[:, [i for i, n in enumerate(SK.names) if n[:4] in ('hand', 'fing', 'thum')]].sum(1)
    def coll(name, faces, thick):
        c = bl.coll(name); used = np.unique(faces); ix = np.full(len(P), -1); ix[used] = np.arange(len(used)); o = bl.mesh(name + '.o', P[used], ix[faces], c); [o.vertex_groups.new(name=n) for n in SK.names]
        for j in range(len(SK.names)):
            for i in np.nonzero(W[used, j] > .01)[0]: o.vertex_groups[SK.names[j]].add([int(i)], float(W[used[i], j]), 'REPLACE')
        bl.follow(o, rig); o.modifiers.new('c', 'COLLISION'); o.collision.thickness_outer = thick; o.collision.cloth_friction = 12; return c
    noarm = coll('noarm', F[(arm[F] < .5).all(1)], .012); full = coll('armsonly', F[(arm[F] > .35).all(1) & (hands[F] < .9).all(1)], .010); body.hide_viewport = True
    f = bl.mesh('floor', [(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)], [(0, 1, 2, 3)], noarm); full.objects.link(f); f.modifiers.new('c', 'COLLISION'); assemble.curves(f, 'location', np.stack([0 * w, 0 * w, -.05 + (.983 - .575 + .05) * w], 1), fr.astype(float))
    seat = SK.rest['pelvis'][2] - .20
    def cloth(name, V, FF, pin, coll, mass=.35, bend=2.5, uv=None):
        o = bl.mesh(name, V, FF, col); d = ((V[:, None, ::1] - P[None, ::7]) ** 2).sum(2) if len(V) < 0 else None
        from mathutils.kdtree import KDTree; kd = KDTree(len(P)); [kd.insert(p, i) for i, p in enumerate(P)]; kd.balance(); G = np.zeros((len(V), len(SK.names)))
        for i, p in enumerate(V):
            near = kd.find_n(p, 12); ww = np.array([1 / (n[2] + .02) ** 2 for n in near]); G[i] = (W[[n[1] for n in near]] * ww[:, None]).sum(0) / ww.sum()
        [o.vertex_groups.new(name=n) for n in SK.names]
        for j in range(len(SK.names)):
            for i in np.nonzero(G[:, j] > .01)[0]: o.vertex_groups[SK.names[j]].add([int(i)], float(G[i, j]), 'REPLACE')
        g = o.vertex_groups.new(name='pin'); [g.add([int(i)], float(pin[i]), 'REPLACE') for i in np.nonzero(pin > 0)[0]]; bl.follow(o, rig); m = o.modifiers.new('cloth', 'CLOTH'); c = m.settings; c.quality = 7; c.mass = mass; c.tension_stiffness = c.compression_stiffness = 25; c.shear_stiffness = 12; c.bending_stiffness = bend; c.tension_damping = c.compression_damping = 10; c.air_damping = 2; c.vertex_group_mass = 'pin'; c.pin_stiffness = 1; cs = m.collision_settings; cs.collection = coll; cs.distance_min = .008; cs.collision_quality = 3; cs.use_self_collision = False; m.point_cache.frame_start = 1; m.point_cache.frame_end = N; return o, G
    def grid(nu, nv, closed=False): return [(i * nu + j, i * nu + (j + 1) % nu, (i + 1) * nu + (j + 1) % nu, (i + 1) * nu + j) for i in range(nv - 1) for j in range(nu if closed else nu - 1)]
    # rings: height (k = 1), half width, front, back
    def surface(prof, th, zs): z, hw, fr_, bk = np.array(prof, float).T; i = lambda q: np.interp(-zs, -z, q); H, Fr, B = i(hw), i(fr_), i(bk); c, s = np.cos(th), np.sin(th); e = .85; X = np.where(c > 0, Fr[:, None] * np.abs(c)[None] ** e, -B[:, None] * np.abs(c)[None] ** e); Y = H[:, None] * (np.sign(s) * np.abs(s) ** e)[None]; return np.stack([X - .008, Y, np.repeat(zs[:, None], len(th), 1)], 2) * k
    out = {}; objs = []
    # tunic: closed tube from the neck to below the knee
    nu, zs = 110, np.concatenate([np.linspace(1.445, 1.36, 8), np.linspace(1.345, .46, 74)]); th = np.linspace(-np.pi, np.pi, nu, endpoint=False); V = surface([(1.445, .072, .062, .075), (1.415, .12, .085, .10), (1.37, .185, .115, .125), (1.25, .185, .150, .130), (1.08, .180, .185, .125), (.95, .195, .165, .14), (.80, .23, .19, .17), (.46, .28, .25, .22)], th, zs)
    pin = np.zeros((len(zs), nu)); pin[:7] = 1; pin[7] = .6; pin[(zs > 1.0) & (zs < 1.03)] = .85; o, g = cloth('tunic', V.reshape(-1, 3), grid(nu, len(zs), True), pin.ravel(), noarm, .3, 1.5); out['tunic'] = (o, g, nu, len(zs))
    # robe: open in front
    nu, zs = 150, np.concatenate([np.linspace(1.455, 1.37, 9), np.linspace(1.355, .13, 88)]); th = np.linspace(np.radians(24), np.radians(336), nu); V = surface([(1.455, .085, .085, .088), (1.42, .14, .11, .12), (1.375, .205, .15, .15), (1.25, .215, .19, .16), (1.0, .23, .215, .17), (.80, .30, .25, .23), (.13, .46, .36, .40)], th, zs); fold = np.sin(th * 13 + .6) * .5 + np.sin(th * 21 + 2) * .3; lower = np.clip((1.2 - zs) / 1.0, 0, 1); V += (fold[None, :, None] * lower[:, None, None] * .030) * np.stack([np.cos(th), np.sin(th), 0 * th], 1)[None]
    pin = np.zeros((len(zs), nu)); pin[:9] = 1; pin[9] = .7; o, g = cloth('robe', V.reshape(-1, 3), grid(nu, len(zs)), pin.ravel(), noarm, .45, 3.); out['robe'] = (o, g, nu, len(zs))
    for sd, n in ((1, '.L'), (-1, '.R')):
        A, B, C = [SK.rest[x + n] for x in ('uarm', 'farm', 'hand')]; nu, nv = 64, 52; t = np.linspace(-.16, .955, nv); l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B); q = t * (l1 + l2); ax = np.where((q < l1)[:, None], A + (B - A) * (q / l1)[:, None], B + (C - B) * ((q - l1) / l2)[:, None]); d = np.gradient(ax, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; u = np.cross(d, [0, 1., 0]); u /= np.linalg.norm(u, axis=1)[:, None]; vv = np.cross(d, u); th = np.linspace(0, 2 * np.pi, nu, endpoint=False); r = np.interp(t, [-.16, 0, .3, .6, .955], [.075, .092, .088, .100, .125]) * k; r = r[:, None] * (1 + .05 * np.sin(th * 7 + 1)[None] * np.clip(t, 0, 1)[:, None]); V = ax[:, None] + r[..., None] * (np.cos(th)[None, :, None] * u[:, None] + np.sin(th)[None, :, None] * vv[:, None]); pin = np.zeros((nv, nu)); pin[:7] = 1; pin[7] = .6; o, g = cloth('sleeve' + n, V.reshape(-1, 3), grid(nu, nv, True), pin.ravel(), full, .4, 3.); out['sleeve' + n] = (o, g, nu, nv)
    for x in out.values(): x[0].modifiers['cloth'].point_cache.use_disk_cache = False
    print('ready', round(time.time() - t0, 1), flush=True)
    for f_ in range(1, N + 1): S.frame_set(f_); (print('frame', f_, round(time.time() - t0, 1), flush=True) if f_ % 13 == 0 else None)
    dg = bpy.context.evaluated_depsgraph_get(); D = {'M': M[-1]}
    for n, (o, g, nu, nv) in out.items(): e = o.evaluated_get(dg); m = e.to_mesh(); x = np.empty(len(m.vertices) * 3, 'f'); m.vertices.foreach_get('co', x); D[n + '.v'] = x.reshape(-1, 3); D[n + '.w'] = g; D[n + '.n'] = np.array([nu, nv])
    body.hide_viewport = False; bpy.context.view_layer.update(); m = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); x = np.empty(len(m.vertices) * 3, 'f'); m.vertices.foreach_get('co', x); D |= {'body.v': x.reshape(-1, 3), 'body.w': W, 'body.f': F, 'body.rest': P}; np.savez_compressed(ROOT + '/cache/brute/king_robe.npz', **D); print('OK robe', round(time.time() - t0, 1), flush=True)
main()
