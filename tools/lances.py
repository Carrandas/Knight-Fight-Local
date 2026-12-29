"""Do the lances aim?  python tools/lances.py [11,12,13,20,21,22,23] [--anim cache/anim] [--short]
Per shot frame, for both men: how far the line of the lance passes from the middle of the other man's shield (metres; side: + = to the lancer's left, up: + = above), the distance still to go,
where the line crosses the fence (y = 0; it must lie between the grip and the shield), how high it is there above the fence, and the smallest gap between the shaft and his own horse's neck, head and mane (centre line minus generous radii; > 0 = clear, down to -0.05 it brushes the mane).
--slit: prints the way of White's eye slit in shot 21 as src/cams.py (SLIT) wants it; put it there again when his ride in 21 changes."""
import argparse, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/src', R + '/src/anim']
import numpy as np, tracks; from common import *; from skel import *; from charge import Rider, TIP, FACE, HIT
p = argparse.ArgumentParser(); p.add_argument('shots', nargs='?', default='11,12,13,20,21,22,23'); p.add_argument('--anim', default='cache/anim'); p.add_argument('--short', action='store_true'); p.add_argument('--slit', action='store_true'); q = p.parse_args()
FENCE = 1.32; LEVEL = .04                                                      # (11, 20) a lance counts as level from the frame after which it never again points more than this (radians) away from the line to the shield
def one(n):
    T = tracks.load(n, q.anim); t = T.t; bad = {}
    if T is None: print('no motion for', n); return
    for w, o in (('white', 'dark'), ('dark', 'white')):
        if f'p/lance_{w[0]}' not in T.d or f'p/shield_{o[0]}' not in T.d: continue
        L = T.d[f'p/lance_{w[0]}'].astype(float); S = T.d[f'p/shield_{o[0]}'].astype(float); G, d = L[:, :3, 3], unit(L[:, :3, 0]); C = (S @ np.array([FACE, 0, 0, 1.]))[:, :3]; D = C - G; along = np.sum(D * d, -1); miss = G + d * along[:, None] - C
        ok = np.arange(T.F) >= 0; ok &= T.d.get(f'v/lance_{w[0]}', np.ones(T.F)) > .5; ok &= (t < HIT) if n in (13, 23) else True; ang = np.arccos(np.clip(along / np.linalg.norm(D, axis=1), -1, 1)); j = np.nonzero(ang > LEVEL)[0]; first = (j[-1] + 1 if len(j) else 0) if n in (11, 20) else 0
        k = -G[:, 1] / np.where(np.abs(d[:, 1]) < 1e-6, 1e-6, d[:, 1]); zf = G[:, 2] + k * d[:, 2] - FENCE; cross = (k > 0) & (k < along)
        H = T.d[f'a/{w}Horse'].astype(float); N = ACTORS[w + 'Horse'].names; gap = np.full(T.F, 9.)
        for b, r in Rider.NECK.items():
            P = H[:, N.index(b), :3, 3]; x = np.clip(np.sum((P - G) * d, -1), .1, TIP); gap = np.minimum(gap, np.linalg.norm(G + d * x[:, None] - P, axis=1) - r * (1.1 if w == 'dark' else 1) - (.05 if 'mane' in b else 0) * 0 - .03)
        m = np.linalg.norm(miss, axis=1); I = [i for i in range(max(1, first), T.F - 1) if ok[i]]
        if not I: print(f'shot {n} {w}: never level'); continue
        print(f'shot {n} {w}: level frames {I[0] - 1}-{I[-1] - 1}; line passes the shield centre by mean {m[I].mean():.2f} max {m[I].max():.2f} m, last frame {m[I[-1]]:.2f}; crosses the fence before him: {"every frame" if cross[I].all() else "NOT in " + str([i - 1 for i in I if not cross[i]])}; least height over the fence {zf[I].min():.2f}; least gap to the horse {gap[I].min():.2f} (frame {I[int(gap[I].argmin())] - 1})')
        if not q.short: print('   frame: miss(side up) m, to go m, yaw deg, over fence, horse gap\n' + '\n'.join('   ' + ' | '.join(f'{i - 1:2d}: {m[i]:.2f} ({miss[i, 1] * (1 if w == "white" else -1):+.2f} {miss[i, 2]:+.2f}) {along[i] - TIP:5.1f} {np.degrees(np.arctan2(abs(d[i, 1]), abs(d[i, 0]))):4.1f} {zf[i]:.2f} {gap[i]:+.2f}{"" if cross[i] else " NO CROSS"}' for i in I[a:a + 3]) for a in range(0, len(I), 3)))
def slit():
    from charge import gauss
    T = tracks.load(21, q.anim); M = T.d['a/white'][:, ACTORS['white'].names.index('head')].astype(float); x = (M @ np.array([.11, 0, .085, 1.]))[:, :3]; print('SLIT = np.array(' + str([[round(float(v), 3) for v in r] for r in .26 * gauss(x, 5.) + .74 * gauss(x, .6)]) + ')')
if __name__ == '__main__': slit() if q.slit else [one(int(n)) for n in q.shots.split(',')]
