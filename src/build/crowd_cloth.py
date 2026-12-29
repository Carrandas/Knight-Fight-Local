"""Folds in the clothes of the people near the camera: cache/crowd_cloth/<shot>.npy (+ .npz: who), used by src/crowd.py. About a minute per shot with many near people. Again after a change of the people, their movement or the camera (without it a person simply wears the plain clothes).
  python src/build/crowd_cloth.py 2,8 [--out folder]      --check: only says whether somebody near has no folds (the camera was changed)      (hang.dll: src/build/crowd_cloth.cmd)
Every garment is a little too wide and hangs with its own weight on the moving, smooth garment; what is too much falls into folds: at the elbow, under a raised arm, above the belt."""
import sys, os, time, ctypes as ct, argparse
sys.path.insert(0, os.environ.get('CROWD_DEV') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
import scipy.sparse as sp
import crowd, common as c
from common import unit, ROOT
dll = ct.CDLL(ROOT + '/cache/crowd_cloth/hang.dll'); WARM = 14; TM = [0., 0.]
def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); return unit(np.stack([np.bincount(f.ravel(), np.repeat(n[:, j], 3), len(v)) for j in range(3)], -1) + 1e-12)
def topology(pt):
    f = pt['f']; n = pt['n']; e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); opp = np.concatenate([f[:, 2], f[:, 0], f[:, 1]]); key = np.sort(e, 1); q, j = np.unique(key, axis=0, return_inverse=True); j = j.ravel(); o = np.argsort(j, kind='stable'); js = j[o]; two = np.nonzero(js[1:] == js[:-1])[0]; bend = np.stack([opp[o[two]], opp[o[two + 1]]], -1); bend = bend[bend[:, 0] != bend[:, 1]]
    return q, bend, None
def smooth(x, W, k): 
    for _ in range(k): x = x + .55 * (W @ x - x); x = x - .53 * (W @ x - x)
    return x
def levels(pt):
    """Neighbour matrices of every step of refinement: smoothing on the coarse one first is quick and reaches far"""
    n = len(pt['sel']); f = pt['f']; W = []; F_ = [f]
    for q in reversed(pt['mids']): k = len(F_[-1]) // 4; F_.append(np.stack([F_[-1][:k, 0], F_[-1][k:2 * k, 1], F_[-1][2 * k:3 * k, 2]], -1))
    for g in reversed(F_): e = np.unique(np.sort(np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1), axis=0); m = g.max() + 1; w = sp.coo_matrix((np.ones(len(e) * 2, 'f4'), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (m, m)).tocsr(); W.append((sp.diags((1 / np.asarray(w.sum(1)).ravel().clip(1)).astype('f4')) @ w).tocsr())
    return W
def calm(x, pt, W):
    """The smooth garment: without the lumps of the simple clothes"""
    x = smooth(x.astype('f4'), W[0], 6)
    for q, w in zip(pt['mids'], W[1:]): x = smooth(np.concatenate([x, (x[q[:, 0]] + x[q[:, 1]]) * .5]), w, 2)
    return x
def person(P, i, part, A, lv, C, dt):
    """C: posed coarse cloth points (sel) of the part, moments x points x 3 -> folds in tenths of a millimetre"""
    t_p = time.time(); pt = crowd.pattern(A, lv)
    if not len(pt['sel']): return None
    g = np.random.default_rng(900 + 2 * i + part); f, kd, n = pt['f'], pt['kind'], pt['n']; e, bend, _ = topology(pt); W = levels(pt); J = A['J']
    v0 = crowd.finer(A['v'][pt['sel']], pt).astype(float); v = calm(A['v'][pt['sel']], pt, W).astype(float); X_ = [crowd.finer(q, pt) for q in C]; An, Nn = np.empty((len(C), n, 3), 'f4'), np.empty((len(C), n, 3), 'f4')
    for q, x in enumerate(X_): y = calm(C[q], pt, W); An[q] = y; Nn[q] = normals(y, f)
    # how much too wide: along the arm or down the body, and around it
    ay = np.abs(v[:, 1]); wa = np.zeros((len(A['v']), crowd.NB)); np.put_along_axis(wa, A['k'].astype(int), A['w'].astype(float), 1); arm = crowd.finer(wa[pt['sel']][:, [7, 8, 9, 14, 15, 16]].sum(1), pt); fore = crowd.finer(wa[pt['sel']][:, [8, 9, 15, 16]].sum(1), pt); tw = J[1, 2]; loose = g.uniform(.75, 1.35); ax = np.where((v[:, 1] > 0)[:, None], unit(J[9] - J[7]), unit(J[16] - J[14])); ax = unit(ax * arm[:, None] + np.array([0, 0, 1.]) * (1 - arm[:, None]))
    hood = (kd == 3) & (P.n == 2)          # hoods and their capes hang loose round neck and shoulders
    belt = np.exp(-((v[:, 2] - tw - .04) / .07) ** 2); ph = g.random(9) * 6.28; low = 1 + .55 * np.sin(v[:, 0] * 21 + ph[0]) * np.sin(v[:, 2] * 17 + ph[1]) + .45 * np.sin(v[:, 1] * 26 + ph[2] + 5 * v[:, 2])
    along = np.select([kd == 0, kd == 1, kd == 2], [.07 + .15 * belt + arm * (.09 + .06 * fore), .03, .10], .03); around = np.select([kd == 0, kd == 1, kd == 2], [.22 * (1 - arm) + .11 * arm, .20, .26], .06); along = np.where(hood, .20, along); around = np.where(hood, .24, around); d = unit(v[e[:, 1]] - v[e[:, 0]]); k2 = (d * ax[e[:, 0]]).sum(1) ** 2; m = lambda q: (q[e[:, 0]] + q[e[:, 1]]) / 2
    L = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1); grow = 1 + loose * m(low) * (m(along) * k2 + m(around) * (1 - k2)); bg = np.linalg.norm(v[bend[:, 1]] - v[bend[:, 0]], axis=1) * (1 + .5 * loose * (along + around)[bend[:, 0]])
    w = np.ones(n); w[(kd == 0) & (v[:, 2] < tw - .015) & (arm < .3)] = 0; w[(kd == 1) & (v[:, 2] > tw - .06)] = 0; w[(kd == 2) & (v[:, 2] > J[3, 2] + .03)] = 0
    if part: w[v[:, 2] > J[4, 2] + (.055 if P.n == 2 else .02)] = 0; fr = v[:, 0] > np.percentile(v[:, 0], 88); w[fr] = 0
    back = np.select([kd == 0, kd == 1, kd == 2], [.013 + .004 * arm, .02, .002], .006); out = np.select([kd == 0, kd == 1, kd == 2], [.034 - .010 * arm, .06, .035], .03); side = np.full(n, .035); out = np.where(hood, .060, out); cuff = np.minimum(np.linalg.norm(v - J[9], axis=1), np.linalg.norm(v - J[16], axis=1)); lim = np.clip(cuff / .12, .25, 1.); out *= lim; side *= lim
    over = np.nonzero(np.isin(A['a'], (crowd.THIRD, crowd.LEATHER)) & (A['v'][:, 2] > .6) & ~np.isin(np.arange(len(A['v'])), pt['patch']))[0] if part == 0 else []
    if len(over): dd = cKDTree(A['v'][over]).query(v0)[0]; q = (kd < 2) & (dd < .032); out[q] = np.minimum(out[q], -.006 + 1.2 * np.maximum(0, dd[q] - .020))          # nothing comes through a cape, vest or belt
    s_ = g.permutation(len(e)); t_ = g.permutation(len(bend)); X = np.empty_like(An); X[0] = An[0] + Nn[0] * (g.normal(size=(n, 1)) * .0015 * w[:, None]); stiff = g.choice([.07, .14, .26]) * (1.5 if lv == 1 else 1.)
    a = [np.ascontiguousarray(q, t) for q, t in ((An, 'f4'), (Nn, 'f4'), (e[s_], 'i4'), ((L * grow)[s_], 'f4'), (np.full(len(e), .8), 'f4'), (bend[t_], 'i4'), (bg[t_], 'f4'), (np.full(len(bend), stiff), 'f4'), (w, 'f4'), (back, 'f4'), (out, 'f4'), (side, 'f4'))]; p = [ct.c_void_p(q.ctypes.data) for q in a]; fl = ct.c_float
    t_s = time.time(); TM[0] += t_s - t_p; dll.hang(n, len(C), 7, 4, len(e), len(bend), p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], fl(dt), fl(9.81), fl(5.), fl(.35), ct.c_void_p(X.ctypes.data)); assert np.isfinite(X).all()
    t_h = time.time(); TM[1] += t_h - t_s; D = np.stack([X[q] - X_[q] for q in range(WARM, len(C))]); return n, np.clip(D * 1e4, -32000, 32000).astype('i2'), X_[WARM + 2].mean(0)
if __name__ == '__main__':
    q = argparse.ArgumentParser(); q.add_argument('shots'); q.add_argument('--out', default=ROOT + '/cache/crowd_cloth'); q.add_argument('--check', action='store_true'); q.add_argument('--fine', type=int, default=18); a = q.parse_args(); os.makedirs(a.out, exist_ok=True); lib = crowd.Library()
    for n in [int(x) for x in a.shots.split(',')]:
        t0 = time.time(); P = crowd.People(n, lib); L, d = crowd.lods(P, n); I = np.nonzero(L == 0)[0]
        if a.check: w = {i for i, p in crowd.hung(n)[0] if p == 0}; print(f'shot {n}: {len(I)} near, {len(set(I.tolist()) - w)} of them without folds'); continue
        if not len(I): print('shot', n, 'nobody near'); continue
        F = c.frames(n); sk = crowd.Skin(P, I, L, folds=False); T = (np.arange(-WARM, F)) / 24; t1 = time.time(); dt = 1 / 24; order = np.argsort(P.nearest[I]); lv = np.ones(len(I), int); lv[order[:a.fine]] = 2; jobs = []
        for j, i in enumerate(I):
            n0 = sk.span[j][0]
            for part, key in ((0, f'b{P.body[i]}.0'), (1, f'h{P.head[i]}.0')):
                A = lib[key]; pt = crowd.pattern(A, int(lv[j]))
                if len(pt['sel']): jobs.append((int(i), part, A, int(lv[j]), n0 + pt['sel']))
                n0 += len(A['v'])
        at = np.cumsum([0] + [len(q[4]) for q in jobs]); every = np.concatenate([q[4] for q in jobs]); sk.only(every); O = np.empty((len(T), len(every), 3), 'f4')          # only the cloth: little memory
        for q, t in enumerate(T): O[q] = sk.at(t)
        jobs = [(*q[:4], O[:, at[k]:at[k + 1]]) for k, q in enumerate(jobs)]; t1 = time.time()
        def go(q): i, part, A, l, C = q; r = person(P, i, part, A, l, C, dt); return None if r is None else (i, part, l, *r)
        with ThreadPoolExecutor(4) as ex: R = [r for r in ex.map(go, jobs) if r]
        D = np.concatenate([r[4] for r in R], 1); o = np.cumsum([0] + [r[3] for r in R])[:-1]; f = f'{a.out}/{n:02d}'; np.save(f + '.new.npy', D); np.savez(f + '.new.npz', who=np.array([(r[0], r[1], r[2], k, r[3]) for r, k in zip(R, o)]), probe=np.array([r[5] for r in R]), bake=crowd.BAKE); os.replace(f + '.new.npy', f + '.npy'); os.replace(f + '.new.npz', f + '.npz'); print(f'shot {n}: {len(I)} people, {D.shape[1] / 1e6:.2f} M points, {D.nbytes / 1e6:.0f} MB, folds {np.abs(D).mean() / 10:.1f} mm, {time.time() - t0:.0f} s (posing {t1 - t0:.0f}, all threads: preparing {TM[0]:.0f}, hanging {TM[1]:.0f})', flush=True)
