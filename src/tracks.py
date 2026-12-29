"""The motion of one shot: what every animator hands in and what the picture, the effects and the sound read. Stored in cache/anim/<shot>.npz
  T = Tracks(n); T.actor('white', pose); T.prop('sword_g', matrices, visible); T.par('white', 'mud', values); T.event(t, 'hoof', pos, strength, actor='whiteHorse', leg='f_hoof.L'); T.save()
Rows are moments as in common.times(n): row i is shot frame i - 1; one row before and one after the shot."""
import json, os
import numpy as np
from common import *
class Tracks:
    def __init__(s, n): s.n = n; s.t = times(n); s.F = len(s.t); s.d = {}; s.events = []; s.poses = {}
    def actor(s, name, pose, visible=True):
        """pose: a skel.Pose, or (F, bones, 4, 4) in the order of skel.ACTORS[name].names"""
        if not isinstance(pose, np.ndarray): s.poses[name] = pose            # later authors read it: T.poses['whiteHorse']
        m = pose if isinstance(pose, np.ndarray) else pose.matrices(); assert m.shape[0] == s.F and np.isfinite(m).all(), (name, m.shape); s.d['a/' + name] = m.astype(np.float32); s.d['v/' + name] = np.broadcast_to(visible, (s.F,)).copy()
    def prop(s, name, m, visible=True):
        """name: a prop from assets/props, or 'prop#2' for a second one of the same kind. m: (F,4,4) world matrices of its grip/origin, +X toward the point"""
        m = np.broadcast_to(np.asarray(m, float), (s.F, 4, 4)); assert np.isfinite(m).all(), name; s.d['p/' + name] = m.astype(np.float32); s.d['v/' + name] = np.broadcast_to(visible, (s.F,)).copy()
    def par(s, actor, name, v):
        """A number per moment for an actor or prop: 'mud' 0..1 (material), 'show_<part>' 0/1 (objects with custom property part = <part>: helmet, bow, hilt), 'sk_<shape key>' 0..1 for faces"""
        s.d[f'n/{actor}/{name}'] = np.broadcast_to(np.asarray(v, np.float32), (s.F,)).copy()
    def event(s, t, kind, pos=(0, 0, 0), strength=1., **more): s.events.append(dict(t=round(float(t), 4), kind=kind, pos=[round(float(x), 3) for x in pos], strength=round(float(strength), 3), **more))
    def update(s, other):
        """Takes over actors and props from another author's part of the same shot"""
        s.d.update(other.d); s.poses.update(other.poses); s.events += other.events; return s
    def save(s, folder='cache/anim'):
        os.makedirs(f'{ROOT}/{folder}', exist_ok=True); f = f'{ROOT}/{folder}/{s.n:02d}'; np.savez_compressed(f + '.new.npz', **s.d); os.replace(f + '.new.npz', f + '.npz')
        with open(f + '.events.json', 'w') as h: json.dump(sorted(s.events, key=lambda e: e['t']), h)
        print('saved shot', s.n, sorted(k for k in s.d if k[0] in 'ap'), len(s.events), 'events')
def load(n, folder='cache/anim'):
    f = f'{ROOT}/{folder}/{n:02d}'
    if not os.path.exists(f + '.npz'): return None
    T = Tracks(n); q = np.load(f + '.npz'); T.d = {k: q[k] for k in q.files}
    if os.path.exists(f + '.events.json'): T.events = json.load(open(f + '.events.json'))
    return T
