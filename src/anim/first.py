"""First rough version of every shot: the previz positions on the real skeletons. Only a starting point: the animators replace it shot by shot.
  python src/anim/first.py [shots]      writes cache/anim/<shot>.npz"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from skel import *
from tracks import Tracks
G = {}
def gait(name, sk, phase, root):
    """Horse from the sampled loops. phase (F,): strides; root (F,4,4): horse on the ground, X forward"""
    if name not in G: q = np.load(f'{ROOT}/assets/base/gait_{name}.npz'); G[name] = (list(q['names']), q[name].astype(float))
    names, M = G[name]; base = _rest(); f = (np.asarray(phase) % 1) * 64; i = f.astype(int) % 64; k = f - f.astype(int); L = {}
    p = Pose(sk, len(f))
    for b in sk.main:
        j = names.index(b); A, B = M[:, j, :3, :3][i], M[:, j, :3, :3][(i + 1) % 64]; p.R[b] = slerp(A, B, k)
    pel = M[:, names.index(sk.main[0]), :3, 3]; at = (pel[i] * (1 - k)[:, None] + pel[(i + 1) % 64] * k[:, None]) * (sk.rest[sk.main[0]] / np.where(base == 0, 1, base)); W = root[:, :3, :3]
    for b in sk.main: pa = sk.parent[b]; L[b] = W @ p.R[b] if pa is None else np.swapaxes(p.R[pa], -1, -2) @ p.R[b]
    p.L = L; p.at = root[:, :3, 3] + (W @ at[..., None])[..., 0]; return p.fk()
def _rest(): return WHITEHORSE.rest[WHITEHORSE.main[0]] / np.array([1, 1.05, 1])
def fill(ms):
    """None (absent) -> nearest present matrix; and where it is present"""
    ok = [i for i, m in enumerate(ms) if m is not None]
    if not ok: return None, None
    return np.array([ms[min(ok, key=lambda j: abs(j - i))] for i in range(len(ms))]), np.array([m is not None for m in ms])
def nice(m): m = m.copy(); m[:, :3, :3] /= np.linalg.norm(m[:, :3, :3], axis=1)[:, None, :]; return m
def man(n, name, sk):
    g = lambda k: fill(staged(n, f'{name}.{k}')); H, vis = g('hips')
    if H is None: return None, None
    p = Pose(sk, len(H)); To = nice(g('torso')[0]); H = nice(H); p.root(H[:, :3, 3] + (H[:, :3, :3] @ np.array([-.0, 0, .05])), slerp(H[:, :3, :3], To[:, :3, :3], np.full(len(H), .25)))
    p.world('spine', slerp(H[:, :3, :3], To[:, :3, :3], np.full(len(H), .6))); p.world('chest', To[:, :3, :3]); p.world('head', nice(g('head')[0])[:, :3, :3])
    for s, q in (('.R', 'R'), ('.L', 'L')):
        fo = nice(g('fore' + q)[0]); up = nice(g('arm' + q)[0]); wrist = fo[:, :3, 3] - fo[:, :3, 2] * .24; el = fo[:, :3, 3] - (up[:, :3, 3] + fo[:, :3, 3] - fo[:, :3, 2] * .29) / 2 + up[:, :3, 0] * -.02
        p.ik('uarm' + s, 'farm' + s, 'hand' + s, wrist, el); sh = nice(g('shin' + q)[0]); foot = sh[:, :3, 3] - sh[:, :3, 2] * .42; foot[:, 2] = np.maximum(foot[:, 2], .1); th = nice(g('leg' + q)[0]); p.ik('thigh' + s, 'shin' + s, 'foot' + s, foot, th[:, :3, 0]); p.world('foot' + s, slerp(H[:, :3, :3], sh[:, :3, :3], np.full(len(H), .4)))
    return p, vis
def lady(n):
    B, vis = fill(staged(n, 'lady.body'))
    if B is None: return None, None
    p = Pose(LADY, len(B)); g = lambda k: nice(fill(staged(n, 'lady.' + k))[0]); Gd = g_ = nice(fill(staged(n, 'lady'))[0]); B = nice(B); p.root(Gd[:, :3, 3] + [0, 0, .93], slerp(Gd[:, :3, :3], B[:, :3, :3], np.full(len(B), .4))); p.world('chest', B[:, :3, :3]); p.world('head', g('head')[:, :3, :3])
    for s, q in (('.R', 'R'), ('.L', 'L')): h = g('hand' + q); fo = g('fore' + q); p.ik('uarm' + s, 'farm' + s, 'hand' + s, h[:, :3, 3] + fo[:, :3, 2] * .06, fo[:, :3, 3] - (g('arm' + q)[:, :3, 3] + h[:, :3, 3]) / 2 + [0, 0, -.05])
    return p, vis
def seated(n, name, sk):
    G_, vis = fill(staged(n, name)); G_ = nice(G_); p = Pose(sk, len(G_)); p.root(G_[:, :3, 3] + [0, 0, .06], G_[:, :3, :3]); f = G_[:, :3, 0]; l = G_[:, :3, 1]
    for s, q in (('.R', -1), ('.L', 1)): p.ik('thigh' + s, 'shin' + s, 'foot' + s, G_[:, :3, 3] + f * .5 + l * .14 * q - [0, 0, .42], f); p.ik('uarm' + s, 'farm' + s, 'hand' + s, G_[:, :3, 3] + f * .36 + l * .27 * q + [0, 0, .24], l * q - f)
    return p, vis
def shot_first(n, T=None):
    save = T is None; T = T or Tracks(n)
    for h, sk, off in (('whiteHorse', WHITEHORSE, 0), ('darkHorse', DARKHORSE, .4)):
        M, vis = fill(staged(n, h)); body, _ = fill(staged(n, h + '.body'))
        if M is None: continue
        M = nice(M); v = np.linalg.norm(np.diff(M[:, :3, 3], axis=0, prepend=2 * M[:1, :3, 3] - M[1:2, :3, 3]), axis=1); sp = np.median(v) * FPS; d = np.cumsum(v)
        if sp > 5: p = gait('gallop', sk, d / 4.2 + off, M)
        elif sp > .3: p = gait('walk', sk, d / 1.7 + off, M)
        else: p = Pose(sk, len(M)); p.root(M[:, :3, 3] + (M[:, :3, :3] @ sk.rest[sk.main[0]]), M[:, :3, :3])
        T.actor(h, p, vis)
    for name, sk in (('white', WHITE), ('dark', DARK), ('guard', GUARD)):
        p, vis = man(n, name, sk)
        if p is not None: T.actor(name, p, vis)
    for name, sk in (('king', KING), ('queen', QUEEN)): T.actor(name, *seated(n, name, sk))
    T.actor('lady', *lady(n)); PR = {'white.lance': 'lance_w', 'white.stub': 'stub_w', 'dark.lance': 'lance_d', 'dark.stub': 'stub_d', 'white.sword': 'sword_g', 'dark.sword': 'sword_d', 'guard.sword': 'sword_g#2', 'white.shield': 'shield_w', 'dark.shield': 'shield_d', 'flying': 'sword_g#3', 'stubW': 'stub_w#2', 'stubD': 'stub_d#2', 'lanceW': 'lance_w#2'}
    for k, prop in PR.items():
        M, vis = fill(staged(n, k))
        if M is not None: T.prop(prop, nice(M), vis)
    T.par('white', 'mud', 1. if n > 24 else 0.)
    for a, q in (('whiteHorse', 'hiltW'), ('darkHorse', 'hiltD')): T.par(a, 'show_hilt', 1. if any(m is not None for m in staged(n, q)) else 0.)
    T.par('white', 'show_helmet', 0. if n in (1, 2, 3, 4, 5) else 1.); T.par('white', 'show_bow', 0. if n < 3 else 1.); T.par('dark', 'show_helmet', 0. if n < 5 else 1.); return T.save() if save else T
if __name__ == '__main__':
    for n in ([int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else range(1, 31)): shot_first(n)
