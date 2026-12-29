"""The guard in the royal box: grey plate, one eye slit, small grey plume, purple sash (assets/actors/guard.blend). Same shapes as the Dark knight, scaled to his skeleton.
blender -b --factory-startup --python src/build/guard.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dark_shapes
from dark_shapes import *
from dark import under
KS = skel.GUARD.raw['uarm.L'] / D['uarm.L']                        # both skeletons are the same one, stretched
def gorget(K, mat):
    th = np.radians(lin(-180, 180, 121))[:-1]; c = np.cos(th); v = np.exp(-np.abs(th) / .30)
    K.grid(between_rows(1.722 - .012 * c, 1.0 * (1.722 - .012 * c), th, 2, lambda z, t: torso(z, t)) if 0 else between_rows(1.640 - .030 * v + .01 * (c < 0), 1.712 - .014 * c, th, 11, lambda z, t: torso(z, t, .0115 + .006 * np.exp(-np.abs(t) / .10))), 'chest', mat, (0, 0, 1.68), th=.0032, wrap=True, bead='b', br=.0036, ridge=[60 / 120], rivets=[('b', 14, .012)])
    def neck(z, t): u = (z - 1.68) / .10; a = .130 - .012 * u; return np.stack([.004 + np.where(np.cos(t) > 0, .122 + .016 * np.exp(-np.abs(t) / .12), .110) * np.cos(t) * (1 - .06 * u), a * np.sin(t), z], -1)
    K.grid(between_rows(1.682 - .022 * v - .004 * c, 1.758 - .016 * c, th, 11, neck), 'gorget', mat, (0, 0, 1.72), th=.0032, wrap=True, bead='tb', br=.0036, ridge=[60 / 120], rivets=[('b', 10, .012)])
def fauld(K, mat):
    """Flaring skirt of plate with a square opening in front and behind"""
    th = np.unique(np.round(np.concatenate([np.radians(lin(-180, 180, 145))[:-1], [-.02, .02]]), 5)); f = np.minimum(np.abs(th), np.pi - np.abs(th)); f = np.where(np.abs(th) < np.pi / 2, f, f * 1.); low = 1.105 - .125 * sm(f, .40, .52) + .012 * np.abs(np.sin(th)); u = lin(0, 1, 24)[:, None]; z = 1.252 + (low - 1.252) * u; T = np.broadcast_to(th, z.shape); q = HIP(np.minimum(z, 1.235)) + np.array([1, 1, -1, 0, 0.]) * (.004 + .004 * u)[..., None]; x, y = section(q, T); x = x + .010 * np.exp(-np.abs(T) / .10); K.grid(np.stack([x, y, z], -1), 'fauld', mat, (.02, 0, 1.15), th=.0035, wrap=True, bead='tb', br=.0038, dents=8, wobble=.0015, ridge=[np.argmin(abs(th)) / len(th)], rivets=[('b', 34, .014)])
    tb = np.radians(lin(-180, 180, 121))[:-1]; K.grid(between_rows(1.242 - .018 * np.exp(-np.abs(tb) / .25), 1.272 - .018 * np.exp(-np.abs(tb) / .25), tb, 5, lambda z, t: torso(z, t, .013)), 'fauld', mat, (0, 0, 1.25), th=.003, wrap=True, bead='tb', br=.0028, rivets=[(.5, k) for k in lin(0, 1, 13)[:-1]], ridge=[.5])
def sash(K):
    th = np.radians(lin(-180, 180, 181))[:-1]; w = lin(-1, 1, 41)[:, None]; T = np.broadcast_to(th, (41, 180)); s = np.sin(T); zc = 1.470 - .205 * s - .02 * np.cos(T) * 0; W = .062 + .020 * np.cos(T) ** 2 + .012 * np.maximum(0, -s); z = zc + w * W; pl = (.0045 * np.sin(w * 11 + 1.2 * np.sin(T * 2)) + .0028 * np.sin(w * 21 + 3 * np.sin(T + 1)) + .002 * np.sin(w * 6 + T * 5)) * (1 - .3 * w ** 2); P = torso(np.minimum(z, 1.70), T, .0270 + pl - .008 * np.abs(w) ** 6); P[..., 2] = z - .5 * np.maximum(0, z - 1.70); K.grid(P, 'chest', 'sash', (0, 0, 1.46), th=.0022, wrap=True, wobble=.002, edge=.02)
def plume(K, top, seed=6):
    r = np.random.default_rng(seed); Vs = []; E = []; T = []
    for f in range(30):
        a = r.random() * 2 * np.pi; sp = .08 + .62 * np.sqrt(r.random()); L = .085 + .055 * r.random(); d = unit(np.array([np.cos(a) * sp, np.sin(a) * sp, 1.])); o = np.array([np.cos(a), np.sin(a), -.35]); u = lin(0, 1, 9); C = top + d * (L * u)[:, None] + o * (.045 * sp * u ** 2.2)[:, None]; side = unit(np.cross(d, r.normal(size=3))); nb = 130; k = r.random(nb) * .92 + .08; b0 = np.stack([np.interp(k, u, C[:, j]) for j in range(3)], 1); g = np.where(np.arange(nb) % 2, 1, -1); ln = (.010 + .020 * np.sin(np.pi * k ** .8)) * (.7 + .6 * r.random(nb)); e = b0 + side * (g * ln * .75)[:, None] + d * (ln * .9)[:, None] + r.normal(size=(nb, 3)) * .003; m = (b0 + e) / 2 + d * (ln * .12)[:, None]; tone = r.random()
        for A, B, w0, w1 in ((b0, m, .0007, .0006), (m, e, .0006, .00016)):
            q = unit(np.cross(B - A, r.normal(size=(nb, 3)))); q2 = np.cross(unit(B - A), q)
            for h in range(3): c, s = np.cos(h * 2.094), np.sin(h * 2.094); c2, s2 = np.cos(h * 2.094 + 2.094), np.sin(h * 2.094 + 2.094); Vs.append(np.stack([A + (q * c + q2 * s) * w0, A + (q * c2 + q2 * s2) * w0, B + (q * c2 + q2 * s2) * w1, B + (q * c + q2 * s) * w1], 1).reshape(-1, 3)); E.append(np.repeat(k, 4)); T.append(np.full(nb * 4, tone * .7 + .3 * r.random()))
        V, F, U = tube_path(C, np.interp(u, [0, 1], [.0012, .0004]), False, 4); K.raw(V, F, U, 'plume', .3, 'head')
    V = np.concatenate(Vs); K.raw(V, np.arange(len(V)).reshape(-1, 4), np.zeros((len(V) // 4, 4, 2)), 'plume', np.concatenate(E), 'head'); K.T[-1] = np.concatenate(T); K.add(lathe([(-.004, .016), (.004, .015), (.010, .009), (.022, .0075), (.030, .0095), (.031, .001)], 'z', 20, top - [0, 0, .014]), 'head', 'greybright', .004)
def actor():
    bpy.ops.wm.read_factory_settings(use_empty=True); col = bl.coll('guard'); rig = bl.armature(skel.GUARD, col); A, M, U, H, V, C, S = [Kit(i + 21, KS) for i in range(7)]; g = 'grey'
    cuirass(A, g, g, low=False); gorget(A, g); fauld(A, g); sash(S); pauldron(A, g, g, False, False, ((.03, .66, 'pauld.L', 150), (.60, .82, 'rerebrace.L', 96), (.76, .97, 'rerebrace.L', 92), (.91, 1.12, 'rerebrace.L', 88)), 0.); vambrace(A, g); couter(A, g); hand(A, g); cuisse(A, g); poleyn(A, g, g, .92); greave(A, g, False); sabaton(A, g); ankle(A, g)
    mail_collar(M, 'greymail', .8); sleeve(M, 'greymail'); voider(M, 'greymail'); skirt(M, 'greymail', .74, .74, .74, .022); under(U); dark_shapes.POINT[0] = 1.; mid, n = helmet(H, V, g, 'greybright', False); plume(C, dome_shape(np.array(1.), np.array(0.)) + [0, 0, .004])
    dark_shapes.thumbs_('guard', col, rig, g, KS); A.build('guard.armour', col, rig); M.build('guard.mail', col, rig); U.build('guard.under', col, rig); S.build('guard.sash', col, rig); H.build('guard.helmet', col, rig); V.build('guard.visor', col, rig); C.build('guard.plume', col, rig); bl.save(*(('../work/armour', 'guard_new') if '--test' in sys.argv else ('actors', 'guard')))
if __name__ == '__main__': actor()
