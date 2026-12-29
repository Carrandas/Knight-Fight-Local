"""Checks the motion of all shots without the graphics card, about 10 s:  python tools/check.py [shots] [--anim cache/anim]
Counts swords and lances per shot, hoof and foot sliding and sinking, hand-to-grip distances, and the rule book of FILM.md."""
import sys, os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/src', R + '/src/anim']; os.chdir(R)
import numpy as np
from common import *
import skel, tracks
a = sys.argv[1:]; anim = a[a.index('--anim') + 1] if '--anim' in a else 'cache/anim'; ns = [int(x) for x in a[0].split(',')] if a and a[0][0].isdigit() else range(1, 31)
try: import ground; H = ground.height
except Exception: H = lambda x, y: np.zeros_like(np.asarray(x, float))
def slide(P, low, up):
    """Metres per second along the ground while down (90th percentile), share of time down, lowest height"""
    h = P[:, 2] - H(P[:, 0], P[:, 1]); v = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) * FPS; down = (h[1:] < low + up) & (h[:-1] < low + up) & (abs(np.diff(P[:, 2])) * FPS < .35); return (np.percentile(v[down], 90) if down.any() else 0), down.mean(), h.min() - low
for n in ns:
    T = tracks.load(n, anim); out = []
    if T is None: print(n, 'no motion'); continue
    vis = lambda k: T.d['v/' + k][1:-1]; props = [k[2:] for k in T.d if k[0] == 'p']; line = lambda kind: [f"{k}:{int(vis(k).sum())}" for k in props if k.split('#')[0] in kind and vis(k).any()]
    out.append('swords ' + ' '.join(line(('sword_g', 'sword_d'))) + ' | lances ' + ' '.join(line(('lance_w', 'lance_d', 'stub_w', 'stub_d'))) + f' | {len(T.events)} events')
    for kind in ('sword_g', 'lance_w', 'lance_d'):
        c = sum((vis(k).astype(int) for k in props if k.split('#')[0] == kind), np.zeros(T.F - 2, int)); 
        if kind == 'sword_g' and c.max(initial=0) > 1: out.append(f'  !! {c.max()} plain swords at once')
    for h in ('whiteHorse', 'darkHorse'):
        if 'a/' + h not in T.d or not vis(h).any(): continue
        sk = skel.ACTORS[h]; M = T.d['a/' + h].astype(float); r = []
        for b in ('f_hoof.L', 'f_hoof.R', 'r_hoof.L', 'r_hoof.R'): s = slide(M[:, sk.names.index(b), :3, 3], sk.rest[b][2], .03); r.append(f'{s[0]:.1f}m/s,{s[2] * 100:+.0f}cm')
        out.append(f'  {h} hooves slide,lowest: ' + '  '.join(r))
    for m, right, left in (('white', ('lance_w', 'stub_w', 'sword_g'), 'shield_w'), ('dark', ('lance_d', 'stub_d', 'sword_d', 'helmet_d'), 'shield_d'), ('guard', ('sword_g#2',), None), ('lady', ('sword_g#3',), None)):
        if 'a/' + m not in T.d or not vis(m).any(): continue
        sk = skel.ACTORS[m]; M = T.d['a/' + m].astype(float); i = sk.names.index('hand.R'); g = M[:, i, :3, 3] + (M[:, i, :3, :3] @ ((sk.rest['fing1.R'] - sk.rest['hand.R']) * .9)); r = []
        for q in right:
            if 'p/' + q in T.d and vis(q).any(): d = np.linalg.norm(T.d['p/' + q][:, :3, 3] - g, axis=1)[1:-1][vis(q)]; r.append(f'{q} {np.median(d) * 100:.0f}/{d.max() * 100:.0f}cm')
        feet = [slide(M[:, sk.names.index('foot' + s), :3, 3], sk.rest['foot.R'][2], .03) for s in ('.L', '.R')]
        out.append(f'  {m}: hand to grip (median/worst) ' + (' '.join(r) or '-') + '  feet ' + '  '.join(f'{s[0]:.2f}m/s,{s[2] * 100:+.0f}cm' for s in feet if s[1] > .2))
    print(f'{n:2d} ' + '\n'.join(out))
