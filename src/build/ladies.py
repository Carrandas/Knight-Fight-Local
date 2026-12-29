"""Princess (lady) and queen: assets/actors/lady.blend, queen.blend.
  blender -b --factory-startup --python src/build/ladies.py -- lady [--out assets|<file.blend>] [--view f,q,s,full,hand --spp 48 --size 800 --keys smile=.6,look_l=.3] [--fast]"""
import bpy, sys, os, time
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
from mathutils import Matrix, Vector
from common import *
import skel, bl
import lady_body as lb
from lady_body import *
from lady_face import *
from lady_parts import *
Z0 = EYE[2]
PRINCESS = dict(lb.PRINCESS, skin=(.440, .264, .180), blush=(.420, .125, .092), shade=(.215, .098, .076), lip=(.395, .138, .114), freckle=.55, frecksize=470., freckcolor=(.74, .56, .46), rough=(.33, .52), oil=.12, mottle=1., sss=.0013, mouthin=(.36, .085, .07), labels=lb.FIRST, gap=.945, taper=.10, iris=(.105, .150, .088), iris_in=(.200, .165, .060), iris_ring=(.006, .010, .008), pupil=.45, white=(.47, .44, .41), wet=1.2, teeth=(.70, .64, .54), pores=1., uneven=.55, teethdown=.0032, slim=(.86, .80, .74, .78, .80, .84, .88), browcolor=((.140, .090, .050), (.062, .039, .022)), browthin=.55, browpaint=.34, lash=((.010, .007, .006), (.006, .004, .003)), hair=((.89, .575, .230), (.40, .200, .065)), hairtip=(.92, .680, .335),
    brow=[(.0122, .0150), (.0225, .0174), (.034, .0196), (.046, .0204), (.0585, .0158)], browwidth=.0050, brown=640, mole=(.0505, -.0545, .0003))
QUEEN = dict(lb.QUEEN, skin=(.52, .315, .225), blush=(.48, .175, .135), shade=(.33, .17, .13), lip=(.36, .11, .10), freckle=.18, rough=(.42, .56), iris=(.20, .29, .28), iris_in=(.26, .28, .20), iris_ring=(.05, .08, .09), teeth=(.70, .63, .52), pores=.7, uneven=.45, browcolor=((.12, .092, .068), (.06, .046, .034)), brown=520, lash=((.018, .012, .010), (.010, .007, .005)), hair=((.33, .245, .160), (.135, .092, .056)),
    brow=[(.0125, .0165), (.024, .0210), (.036, .0245), (.047, .0235), (.0600, .0150)], browwidth=.0030, mole=(-.0215, -.0660, .0012), wrinkle=True)
class Build:
    def __init__(s, who, fast=False):
        s.who, s.fast = who, fast; s.P = PRINCESS if who == 'lady' else QUEEN; s.sk = skel.LADY if who == 'lady' else skel.QUEEN; bpy.ops.wm.read_factory_settings(use_empty=True); s.col = bl.coll(who); s.rig = bl.armature(s.sk, s.col); s.rng = np.random.default_rng(11 if who == 'lady' else 12)
        s.V, F, s.G, s.names, s.M = lb.figure(skel.LADY, s.P); s.Fq = s.G.F; s.off = s.sk.rest['head'] - skel.LADY.rest['head']      # the queen is a little shorter: same body, moved at the end
        s.P['crease'] = s.P.get('crease', .0011); s.face = Face(s.V, s.G, s.P); s.labels(); s.N = s.face.N; t = time.time(); s.keyV = {k: s.face.key(k) for k in KEYS if k not in ('look_l', 'look_r')}; print('keys %.1f s' % (time.time() - t))
    def labels(s):
        """Which points belong to the inside of the mouth and to the lower jaw: read once from the first face shape, where the tests in Face were tuned; the points keep their numbers when the face is reshaped"""
        if 'labels' in s.P: f = Face(lb.figure(skel.LADY, s.P['labels'])[0], s.G, s.P['labels']); print('labels', f.inside.sum(), s.face.inside.sum()); s.face.inside, s.face.jaw, s.face.lowlip = f.inside, f.jaw, f.lowlip
    def w(s, b): return s.M[:, s.names.index(b)]
    def headkeys(s, o, P0, D=None):
        """Lets loose parts (brows) follow the skin's shape keys"""
        near = np.nonzero(s.V[:, 0] > .03)[0]; near = near[(s.V[near, 2] > Z0 - .13) & (s.V[near, 2] < Z0 + .08)]; out = {}; from mathutils.kdtree import KDTree
        t = KDTree(len(near)); [t.insert(s.V[i], int(i)) for i in near]; t.balance(); q = [t.find_n(p, 3) for p in P0]; I = np.array([[x[1] for x in r] for r in q]); w = 1 / (np.array([[x[2] for x in r] for r in q]) + 2e-4) ** 2; w /= w.sum(1, keepdims=True)
        return {k: ((v - s.V)[I] * w[..., None]).sum(1) for k, v in s.keyV.items()}
    def skin(s, keep):
        """The visible skin: keep = per point mask"""
        V, F, P, f = s.V, s.Fq, s.P, s.face; x, y, z = V.T; ay = np.abs(y); m = f.m; fr = sst(.028, .075, x)
        lips_u = np.interp(ay, [0, .0045, .012, .020, f.yc + .0005], [m['liptop'][2] - .0012, m['liptop'][2] + .0002, m['liptop'][2] - .0024, m['corner'][2] + .0042, m['corner'][2]]); lips_l = np.interp(ay, [0, .009, .017, f.yc + .0005], [m['lipbot'][2] + .0006, m['lipbot'][2] + .0018, m['corner'][2] - .0060, m['corner'][2] - .0002]); lips = sst(.0016, -.0012, z - lips_u) * sst(-.0018, .0012, z - lips_l) * fr * (ay < f.yc + .001) * (x > f.lipx - .011); ins = f.inside * sst(-.006, -.009, x - f.lipx)
        g = lambda c, sg: gauss(np.stack([x, ay, z], 1), np.array([.1, 0, Z0]) + [0, c[0], c[1]], (9 if len(sg) == 2 else sg[2], sg[0], sg[1])) * fr
        bl_ = .68 if s.who == 'lady' else 1.; blush = bl_ * (.62 * g((.046, -.040), (.021, .018)) + .62 * g((0, -.036), (.012, .012)) + .25 * g((.014, -.044), (.006, .007))) + .28 * g((0, -.103), (.016, .012)) + .25 * g((0, -.022), (.012, .02)) + .20 * g((.0342, .0125), (.018, .005)) + .15 * g((.048, -.055), (.020, .022)) + .42 * sst(.066, .078, ay) * sst(.040, .015, x) * sst(-.045, -.02, x) * sst(.05, .02, np.abs(z - Z0 + .02)) + .30 * sst(1.42, 1.36, z) * (z > 1.2) * .6
        from lady_wear import hairline, HC; dv = V - HC; scalp = sst(-.07, .08, np.arcsin(dv[:, 2] / np.linalg.norm(dv, axis=1)) - hairline(np.arctan2(dv[:, 1], dv[:, 0]))) * (z > Z0 - .09) * (np.linalg.norm(dv, axis=1) < .16); hands = (z < .93) & (ay > .25); kn = sum(s.w(b + e) * (1 - s.w(b + e)) * 4 for b in ('fing2', 'fing3', 'fing1') for e in ('.L', '.R')); tip = sum(s.w(b + e) for b in ('fing3', 'thumb2') for e in ('.L', '.R')); blush = blush + hands * (.10 + .3 * np.clip(kn, 0, 1) + .22 * tip)
        a, e, r, d = f.E[1].ang(np.stack([x, ay, z], 1)); lidn = sst(.0235, .0165, r) * (x > .09); shade = lidn * (.62 * sst(.60, .15, np.abs(e - f.E[1].E(a, 'up') - .1)) + .22 * sst(.5, .1, np.abs(e - f.E[1].E(a, 'lo') + .1))) + .40 * g((.022, -.012), (.013, .008)) + .30 * g((.016, .004), (.006, .010)); nos = g((.0085, -.0475), (.0055, .0035)) * (s.N[:, 2] < -.1); shade += .8 * nos + .4 * f.inside
        margin = lidn * np.maximum(sst(.07, 0, np.abs(e - f.E[1].E(a, 'up'))), sst(.07, 0, np.abs(e - f.E[1].E(a, 'lo')))) * (r < .0150); wet = np.clip(margin + .35 * lips + ins, 0, 1); oil = .8 * g((0, -.02), (.012, .03)) + .6 * g((0, .05), (.035, .02)) + .5 * g((.045, -.028), (.016, .012)) + .4 * g((0, -.10), (.012, .010)); mole = s.P['mole']; mo = sst(mole[2] * 1.6, mole[2] * .6, np.hypot(y - mole[0], z - Z0 - mole[1])) * fr
        freck = np.clip(g((.028, -.035), (.026, .014)) + g((0, -.02), (.02, .015)) + .15, 0, 1); nail = np.zeros(len(V))
        for e_, g_ in (('.L', 1.), ('.R', -1.)):                             # nails: an oval on the back of every finger tip
            ax = unit(s.sk.rest['fing3' + e_] - s.sk.rest['fing1' + e_]); lat = unit(np.cross(ax, [0, g_, 0])); T3 = np.nonzero(s.w('fing3' + e_) > .5)[0]
            if len(T3) < 40: continue
            u_ = V[T3] @ lat; c_ = np.quantile(u_, [.12, .38, .62, .88])
            for _ in range(20): own = np.abs(u_[:, None] - c_[None]).argmin(1); c_ = np.array([u_[own == q].mean() if (own == q).any() else c_[q] for q in range(4)])
            for S_ in [T3[own == q] for q in range(4)] + [np.nonzero(s.w('thumb2' + e_) > .5)[0]]:
                if len(S_) < 8: continue
                P_ = V[S_]; m_ = P_.mean(0); d_ = np.linalg.svd(P_ - m_, full_matrices=False)[2][0]; d_ = d_ * np.sign(d_ @ ax); al = (P_ - m_) @ d_; dor = np.array([0, g_, 0]) if len(S_) and S_[0] in T3 else unit(np.array([.55, g_ * .75, .35])); dor = unit(dor - d_ * (dor @ d_)); si = np.cross(d_, dor); q_ = ((al - al.max() + .0062) / .0062) ** 2 + (((P_ - m_) @ si) / .0050) ** 2; bk = s.N[S_] @ dor > .10; nail[S_] = np.maximum(nail[S_], sst(1.6, .8, q_) * bk); shade[S_] = np.maximum(shade[S_], .45 * np.exp(-((q_ - 1.9) / .5) ** 2) * bk)
        wet = np.maximum(wet, .7 * nail)
        at = dict(rest=V, lips=lips * (1 - ins), blush=np.clip(blush, 0, 1), shade=np.clip(shade, 0, 1), inside=ins, wet=wet, oil=np.clip(oil, 0, 1), freckle=freck, mole=mo, nail=nail, browskin=np.clip(1.5 * scalp + sum(g((yy_, zz_), (.0060, .0032)) for yy_, zz_ in s.P['brow'][:-1]) + .5 * g(s.P['brow'][-1], (.006, .0024)), 0, 1), line=np.clip(.95 * lidn * (sst(.085, .01, np.abs(e - f.E[1].E(a, 'up') - .035)) * (e > 0) * sst(-1.0, -.4, a) + .45 * sst(.06, .0, np.abs(e - f.E[1].E(a, 'lo') + .03)) * (e < 0)) * (r < .0165) + .38 * lidn * (e > 0) * np.exp(-((e - f.E[1].E(a, 'up') - .40) / .07) ** 2) * np.cos(np.clip(a, -1.5, 1.5)) * f.creased + .85 * nos + .30 * g((f.yc + .001, m['corner'][2] - Z0), (.0022, .0018)), 0, 1))
        kf = keep[F].all(1); used = np.unique(F[kf]); new = np.full(len(V), -1); new[used] = np.arange(len(used)); o = obj(s.who + '.skin', V[used] + s.off, new[F[kf]], s.col, skin_material(s.who + '.skin', s.P), attrs={k: v[used] for k, v in at.items()}); keys(o, {k: v[used] + s.off for k, v in s.keyV.items()}); q = o.modifiers.new('fine', 'SUBSURF'); q.levels = 0; q.render_levels = 1; setw(o, s.rig, s.names, s.M[used]); return o
    def eyes(s):
        mats = eye_materials(s.P)
        for g in (1, -1):
            sd = '.L' if g > 0 else '.R'; C = s.face.E[g].C + s.off
            for i, (V, F, r) in enumerate(eyeball(g)): o = obj(s.who + ('.eye' if i == 0 else '.cornea') + sd, V + C, F, s.col, mats[i], attrs={'polar': np.stack([r, V[:, 1] / .0063, V[:, 2] / .0063], 1)}); keys(o, {k: gaze(V, k) + C for k in ('look_l', 'look_r', 'look_u', 'look_d')}); one(o, s.rig, 'head')
            # tear line: a thin wet bead on the lower lid
            E = s.face.E[g]; a = np.linspace(-.95, 1.05, 40); r = (RE + .00035); f = lambda e: np.stack([r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a) * g, r * np.sin(e)], 1) + E.C; T, Ft = tube(f(E.E(a, 'lo') + .012), .00042 * np.sin(np.linspace(.15, np.pi - .15, 40)) ** .5, 8); o = obj(s.who + '.tear' + sd, T + s.off, Ft, s.col, mats[2]); T2, _ = tube(f(E.E(a, 'lo') + .040) + [.0002, 0, 0], .00125 * np.sin(np.linspace(.10, np.pi - .10, 40)) ** .6, 8); keys(o, {k: s.lidmove(T, k, g) + s.off for k in s.keyV} | {'tears': T2 + s.off}); one(o, s.rig, 'head')
            if s.who == 'lady':          # the flesh in the corners of the eye: without it one looks past the eyeball into the head
                for side, (yy, back, rad) in enumerate(((.0208, .0040, (.0036, .0034, .0024)), (.0478, .0050, (.0036, .0036, .0030)))): c = front(s.V, yy, Z0 + (-.0012 if side == 0 else .0006), .005) * [1, g, 1] - [back, 0, 0]; v, f_ = ball(np.zeros(3), 1., 14, 20); v = v * rad + c; o = obj(s.who + '.caruncle' + str(side) + sd, v + s.off, f_, s.col, mats[3], attrs=dict(rest=v)); one(o, s.rig, 'head')
        rng = s.rng; S, D = [], {k: [] for k in s.keyV}
        for q, which, g, a, e in lashes(s.face, rng):
            S.append(q); C = s.face.E[g].C
            for k, v in s.lashturn(which, g, a, e).items(): d = q - C; d = d * [1, g, 1]; aa = np.arctan2(d[:, :1, 1], d[:, :1, 0]); c0, s0 = np.cos(aa), np.sin(aa); u = d[..., 0] * c0 + d[..., 1] * s0; t = -d[..., 0] * s0 + d[..., 1] * c0; z = d[..., 2]; cv, sv = np.cos(v)[:, None], np.sin(v)[:, None]; u2, z2 = u * cv - z * sv, u * sv + z * cv; D[k].append((np.stack([(u2 * c0 - t * s0) , (u2 * s0 + t * c0) * g, z2], -1) + C).reshape(-1, 3))
        o, V = strands(s.who + '.lashes', [q + s.off for q in S], .000075, s.col, hair_material(s.who + '.lash', *s.P['lash'], rough=.35)); keys(o, {k: np.concatenate(v) + s.off for k, v in D.items()}); one(o, s.rig, 'head')
        B = brows(s.face, rng, s.P, s.P.get('brown', 480)); S = [b[0] for b in B]; o, V = strands(s.who + '.brows', [q + s.off for q in S], .000044, s.col, hair_material(s.who + '.brow', *s.P['browcolor'], root=.0, rough=.4)); R = np.concatenate([np.repeat(q[:, :1], q.shape[1], 1).reshape(-1, 3) for q in S]); d = s.headkeys(o, R[::5]); keys(o, {k: V + np.repeat(v, 5, 0) for k, v in d.items()}); one(o, s.rig, 'head')
    def lidmove(s, T, k, g):
        d = s.headkeys(None, T)[k] if k in ('jaw_open', 'press', 'gasp') else None
        if d is not None: return T
        E = s.face.E[g]; a = np.arctan2((T[:, 1] - E.C[1]) * g, T[:, 0] - E.C[0]); de = s.lidangle(k, g, a, 'lo'); q = T - E.C; h = np.hypot(q[:, 0], q[:, 1]); r = np.linalg.norm(q, axis=1); e = np.arcsin(q[:, 2] / r) + de; return np.stack([q[:, 0] / h * r * np.cos(e), q[:, 1] / h * r * np.cos(e), r * np.sin(e)], 1) + E.C
    def lidangle(s, k, g, a, which):
        """How far the lid's edge turns with a shape key, read from the deformed skin itself"""
        E = s.face.E[g]; key = (k, g)
        if key not in s.__dict__.setdefault('_la', {}): a0, e0, r0, d0 = E.ang(s.V); a1, e1, r1, d1 = E.ang(s.keyV[k]); ok = (r0 < .0172) & (d0[:, 0] > .001); s._la[key] = (a0[ok], e0[ok], (e1 - e0)[ok])
        A, e, de = s._la[key]; edge = E.E(a, which); w = np.exp(-((A[None] - a[:, None]) / .08) ** 2 - ((e[None] - edge[:, None]) / .07) ** 2) + 1e-9; return (w * de[None]).sum(1) / w.sum(1)
    def lashturn(s, which, g, a, e): return {k: s.lidangle(k, g, a, which) for k in s.keyV}
    def mouth(s):
        T = teeth(s.face); V, F, gum, up, k = [], [], [], [], 0
        for v, f, t, u in T: V.append(v); F.append(np.array(f) + k); k += len(v); gum.append(np.full(len(v), 1. - t)); up.append(np.full(len(v), float(u)))
        V, F, gum, up = np.concatenate(V), np.concatenate(F), np.concatenate(gum), np.concatenate(up); o = obj(s.who + '.teeth', V + s.off, F, s.col, tooth_material(s.P), attrs=dict(rest=V, gum=gum)); J = V.copy(); lo = up < .5; J[lo] = roty(V[lo], s.face.hinge, .25) + [-.003, 0, 0]; keys(o, {'jaw_open': J + s.off}); one(o, s.rig, 'head')
        # tongue: a soft dark-red mound
        c = np.array([s.face.m['mouth'][0] - .038, 0, s.face.zm - (.0085 if s.who == 'lady' else .012)]); v, f = ball(np.zeros(3), 1., 16, 24); v = v * ([.027, .019, .0095] if s.who == 'lady' else [.024, .018, .008]); v[:, 2] -= .15 * (v[:, 1] ** 2) * 20 * .1; m = bl.material('tongue', (.42, .12, .11), .35, Subsurface_Weight=.5, Subsurface_Scale=.004); o = obj(s.who + '.tongue', v + c + s.off, f, s.col, m); keys(o, {'jaw_open': roty(v + c, s.face.hinge, .17 if s.who == 'lady' else .22) + s.off}); one(o, s.rig, 'head')
def studio(b, args):
    """Own check pictures: like the reference's studio or like the film's sun"""
    import cardqueue; S = bpy.context.scene; S.render.engine = 'CYCLES'; P = bpy.context.preferences.addons['cycles'].preferences; P.compute_device_type = 'OPTIX'; P.get_devices(); [setattr(d, 'use', d.type == 'OPTIX') for d in P.devices]; C = S.cycles; C.device = 'GPU'; C.samples = int(args.get('spp', 48)); C.use_denoising = True; C.denoiser = 'OPTIX'; C.max_bounces = 8; C.transparent_max_bounces = 16; C.sample_clamp_indirect = 6; S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'; S.render.image_settings.file_format = 'PNG'
    w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); sun = args.get('light') == 'sun'; bg.inputs[0].default_value = (.45, .62, 1, 1) if sun else (.50, .51, .53, 1); bg.inputs[1].default_value = .55 if sun else .75
    def lamp(p, at, e, size, c=(1, 1, 1)): l = bpy.data.lights.new('l', 'AREA'); l.energy = e; l.size = size; l.color = c; o = bpy.data.objects.new('l', l); S.collection.objects.link(o); o.matrix_world = Matrix.Translation(p) @ (Vector(p) - Vector(at)).to_track_quat('Z', 'Y').to_matrix().to_4x4()
    if sun: l = bpy.data.lights.new('sun', 'SUN'); l.energy = 4.2; l.angle = .009; l.color = (1, .93, .82); o = bpy.data.objects.new('sun', l); S.collection.objects.link(o); o.matrix_world = Vector((.6, .5, .75)).to_track_quat('Z', 'Y').to_matrix().to_4x4()
    else: lamp((1.7, 1.3, 2.7), (.05, 0, 1.55), 42, 1.1); lamp((1.6, -1.6, 1.7), (.05, 0, 1.5), 9, 1.6); lamp((-1.6, -1.0, 2.6), (0, 0, 1.6), 24, .8)
    cd = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cd); S.collection.objects.link(co); S.camera = co; cd.sensor_fit = 'HORIZONTAL'
    for k in args.get('keys', '').split(','):
        if '=' not in k: continue
        k, v = k.split('=')
        for o in b.col.all_objects:
            sk = getattr(o.data, 'shape_keys', None)
            if sk and k in sk.key_blocks: sk.key_blocks[k].value = float(v)
    for t in args.get('turn', '').split(','):                                # turn=head:z:20
        if ':' in t: bn, ax, deg = t.split(':'); pb = b.rig.pose.bones[bn]; pb.rotation_mode = 'QUATERNION'; pb.rotation_quaternion = (Matrix(rot(ax, np.radians(float(deg))))).to_quaternion()
    HT = Matrix()
    if b.who == 'queen':
        import lady_queen; seat = lady_queen.Seat(b.sk); q = lady_queen.seat_pose(b.sk); HT = Matrix(seat.T['head'].tolist())
        for bn in b.sk.main: pb = b.rig.pose.bones[bn]; pb.rotation_mode = 'QUATERNION'; pb.location = q.P[bn][0] - b.sk.rest[bn]; pb.rotation_quaternion = Matrix(q.R[bn][0].tolist()).to_quaternion()
        for bn, (x1, x2, k, j) in b.sk.helpers.items(): pass
    z = Z0 + b.off[2]; W = 800 / (4313 if b.who == 'lady' else 4050); zc = z - .0172 if b.who == 'lady' else z + .015; sz = int(args.get('size', 800)); VIEW = {'lap': ((2.2, 1.0, 1.6), (.2, 0, .75), 1.0, 1.), 'f': ((1.5, 0, zc), (.1, 0, zc), W, 1.375), 'q': ((1.1, .92, zc), (.05, 0, zc), W, 1.375), 'q2': ((1.1, -.92, zc), (.05, 0, zc), W, 1.375), 's': ((.03, 1.4, zc), (.0, 0, zc), W * 1.3, 1.375), 'eye': ((.9, .15, z), (.12, .034, z), .055, .7), 'mouth': ((.9, .1, z - .06), (.12, 0, z - .06), .09, .8), 'bust': ((2.6, .7, z - .1), (0, 0, z - .17), .62, 1.1), 'full': ((6, .5, 1.1), (0, 0, .88), 1.25, 1.55), 'back': ((-6, .8, 1.3), (0, 0, .88), 1.25, 1.55), 'bback': ((-2.6, .9, z - .05), (0, 0, z - .25), .75, 1.1), 'side': ((.8, 6, 1.1), (0, 0, .88), 1.25, 1.55), 'hand': ((1.2, 1.3, .95), (.07, .32, .83), .30, 1.)}
    cardqueue.acquire()
    for v in args['view'].split(','):
        p, l, wd, asp = VIEW[v]; h_ = v in ('f', 'q', 'q2', 's', 'eye', 'mouth', 'bust', 'bback'); p, l = (HT @ Vector(p), HT @ Vector(l)) if h_ else (Vector(p), Vector(l)); l = l - Vector((0, 0, .20)) if not h_ and b.who == 'queen' else l; d = p - l; cd.sensor_width = 36; cd.lens = 36 * d.length / wd; co.matrix_world = Matrix.Translation(p) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4(); S.render.resolution_x = sz; S.render.resolution_y = int(sz * asp); S.render.filepath = f"{ROOT}/work/ladies/r/{args.get('tag', b.who)}_{v}.png"; t = time.time(); bpy.ops.render.render(write_still=True); print('VIEW %s %.1f s' % (v, time.time() - t), flush=True)
def main():
    a = sys.argv[sys.argv.index('--') + 1:]; who = a[0]; args = {a[i][2:]: a[i + 1] if i + 1 < len(a) and not a[i + 1].startswith('--') else '1' for i in range(1, len(a)) if a[i].startswith('--')}; t = time.time(); b = Build(who, 'fast' in args)
    import lady_wear; lady_wear.dress(b, args); print('BUILT %s %.1f s' % (who, time.time() - t), {o.name: len(o.data.polygons) or len(o.data.edges) for o in b.col.all_objects if o.type == 'MESH'}, flush=True)
    if 'out' in args: bl.save('actors', who if args['out'] == '1' else args['out'])
    if 'work' in args: bpy.ops.wm.save_as_mainfile(filepath=f"{ROOT}/work/ladies/r2/{args['work']}.blend", compress=False)
    if 'film' in args: import lady_look; lady_look.film(who, b.col, args)
    if 'view' in args: studio(b, args)
if __name__ == '__main__':
    try: main()
    except Exception: import traceback; traceback.print_exc(); print('FAILED', flush=True); os._exit(1)
