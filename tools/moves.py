"""Finds stiff movement by numbers, all shots in a few seconds:  python tools/moves.py [shots] [--anim cache/anim]
For every person near the picture: JUMP = a joint whose speed changes in one frame far more than usual (screen pixels at 960 wide), STILL = head, chest and hands together stand still for half a second or more. A hit, a landing or a thud is allowed to jump: judge by eye."""
import sys, os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/src', R + '/src/anim']; os.chdir(R)
import numpy as np
from common import *
import skel, tracks
a = sys.argv[1:]; anim = a[a.index('--anim') + 1] if '--anim' in a else 'cache/anim'; ns = [int(x) for x in a[0].split(',')] if a and a[0][0].isdigit() else range(1, 31)
J = ('head', 'chest', 'pelvis', 'hand.L', 'hand.R', 'foot.L', 'foot.R')
for n in ns:
    T = tracks.load(n, anim)
    if T is None: continue
    M, lens = camera(n); W = np.linalg.inv(M); f = lens / 36 * 960; out = []
    for who in ('white', 'dark', 'lady', 'king', 'queen', 'guard'):
        if 'a/' + who not in T.d or not T.d['v/' + who].any(): continue
        sk = skel.ACTORS[who]; P = T.d['a/' + who].astype(float)[..., :3, 3][:, [sk.names.index(j) for j in J]]; q = np.einsum('fij,fkj->fki', W[:, :3, :3], P) + W[:, None, :3, 3]; d = -q[..., 2]; x, y = q[..., 0] / np.maximum(d, .1) * f, q[..., 1] / np.maximum(d, .1) * f; ppm = f / np.maximum(d, .1); on = (d > .2) & (abs(x) < 520) & (abs(y) < 240)
        if not on[:, :3].any() or np.median(ppm[on]) < 35: continue
        root = P[:, 2:3] if who in ('white', 'dark') and T.poses.get(who + 'Horse') is not None and n not in (24, 26, 27, 29, 30) else 0 * P[:, 2:3]      # riders: seen from their own hips
        v = np.linalg.norm(np.diff(P - root, axis=0), axis=2) * ppm[1:]; acc = np.abs(np.diff(v, axis=0)); jumps = []
        for k, j in enumerate(J):
            m = np.median(acc[:, k]) + .4; i = np.nonzero((acc[:, k] > np.maximum(7 * m, 4.)) & on[1:-1, k])[0]; jumps += [f'{j}@{i_}({acc[i_, k]:.0f}px)' for i_ in i[np.argsort(-acc[i, k])][:2]]
        slow = (v[:, [0, 1, 3, 4]].max(1) < .22); run = best = at = 0
        for i, s in enumerate(slow): run = run + 1 if s else 0; best, at = (run, i) if run > best else (best, at)
        if jumps or best >= 12: out.append(f"  {who}: " + ('JUMP ' + ' '.join(jumps) if jumps else '') + (f'  STILL {best} frames until {at}' if best >= 12 else ''))
    print(f'{n:2d}', 'ok' if not out else '\n' + '\n'.join(out))
