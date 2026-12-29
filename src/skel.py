"""Skeletons and poses as plain numbers. In the rest pose every bone's axes are the character's own axes (X forward, Y left, Z up), so a bone's rotation is simply how far it has turned from the rest pose.
Pose.R[bone] and Pose.P[bone] are WORLD rotation and WORLD position of the bone's joint, for all rows (moments) at once: shapes (F,3,3) and (F,3)."""
import json, os
import numpy as np
from common import *

def _human(k=1., w=1., arm=1.):
    """k: scale of the 1.684 m body mesh; w: extra width of shoulders and hips"""
    q = {'pelvis': (None, (0, 0, .92)), 'spine': ('pelvis', (-.005, 0, 1.02)), 'chest': ('spine', (-.01, 0, 1.15)), 'neck': ('chest', (-.015, 0, 1.40)), 'head': ('neck', (.01, 0, 1.485)), 'visor': ('head', (.02, 0, 1.585))}
    side = {'clav': ('chest', (.0, .03, 1.365)), 'uarm': ('clav', (-.005, .175, 1.355)), 'farm': ('uarm', (-.005, .285, 1.09)), 'hand': ('farm', (.05, .372, .885)), 'fing1': ('hand', (.085, .41, .80)), 'fing2': ('fing1', (.10, .42, .762)), 'fing3': ('fing2', (.107, .424, .738)), 'thumb1': ('hand', (.075, .372, .855)), 'thumb2': ('thumb1', (.115, .375, .82)),
            'thigh': ('pelvis', (0, .095, .875)), 'shin': ('thigh', (-.008, .13, .475)), 'foot': ('shin', (-.055, .172, .085)), 'toe': ('foot', (.045, .195, .025))}
    out = {n: (p, np.array(h) * k * [1, w, 1]) for n, (p, h) in q.items()}
    for s, g in (('.L', 1), ('.R', -1)):
        for n, (p, h) in side.items(): out[n + s] = ((p + s if p in side else p), np.array(h) * k * [1, w * g, 1])
    return out
# helper bones for armour: they stand between two real bones, so that plates slide over each other instead of bending. (first, second, share of the second, joint)
HELP = {'gorget': ('chest', 'head', .4, 'neck'), 'fauld': ('pelvis', 'spine', .5, 'spine')}
for _s in '.L', '.R': HELP |= {'pauld' + _s: ('chest', 'uarm' + _s, .55, 'uarm' + _s), 'rerebrace' + _s: ('chest', 'uarm' + _s, .8, 'uarm' + _s), 'couter' + _s: ('uarm' + _s, 'farm' + _s, .5, 'farm' + _s), 'tasset' + _s: ('pelvis', 'thigh' + _s, .6, 'thigh' + _s), 'poleyn' + _s: ('thigh' + _s, 'shin' + _s, .5, 'shin' + _s), 'sabaton' + _s: ('foot' + _s, 'toe' + _s, .5, 'toe' + _s)}
class Skel:
    def __init__(s, name, bones, helpers=None):
        s.name = name; s.parent = {n: p for n, (p, h) in bones.items()}; s.rest = {n: np.array(h, float) for n, (p, h) in bones.items()}; s.main = list(bones); s.helpers = helpers or {}
        for n, (a, b, k, j) in s.helpers.items(): s.rest[n] = s.rest[j].copy()
        s.names = s.main + list(s.helpers); s.raw = {b: v.copy() for b, v in s.rest.items()}; s.size = {}          # raw: the rest pose in which all assets are modelled; size: constant scale of a bone in the picture (assemble.animate)
    def fit(s, head=1., shoulder=0., leg=1., chest=1., thigh=1.03, arm=1.):
        """Proportions of a finished figure, without touching its assets: `rest` (what all motion uses) changes, the meshes stay in `raw` and every bone carries a constant scale. head: size of head and helmet; shoulder: metres further out on each side; leg: longer thighs and shins; chest: wider trunk."""
        r = {b: v.copy() for b, v in s.raw.items()}; up = 0.
        for g in '.L', '.R':
            a, b, c = (s.raw[x + g] for x in ('thigh', 'shin', 'foot')); up = (a - c)[2] * (leg - 1)
            for x in ('shin', 'poleyn'): r[x + g] = a + (b - a) * [1, 1, leg] + [0, 0, up]
            r['thigh' + g][2] += up; r['tasset' + g][2] += up; q = r['shin' + g] + (c - b) * [1, 1, leg] - c
            for x in ('foot', 'toe', 'sabaton'): r[x + g] += q
            for x in s.names:
                if x.endswith(g) and x[:-2] in ('uarm', 'farm', 'hand', 'fing1', 'fing2', 'fing3', 'thumb1', 'thumb2', 'pauld', 'rerebrace', 'couter'): r[x] += [0, shoulder if g == '.L' else -shoulder, up]
            r['clav' + g] = r['clav' + g] * [1, chest, 1] + [0, 0, up]; s.size['thigh' + g] = (thigh, thigh, leg); s.size['shin' + g] = ((1 + thigh) / 2 + .01,) * 2 + (leg,); s.size['poleyn' + g] = ((1 + thigh) / 2 + .01,) * 2 + ((1 + leg) / 2,); s.size |= {x + g: (arm,) * 3 for x in ('uarm', 'rerebrace', 'pauld')} | {'tasset' + g: (thigh, thigh, 1.)}
        for x in ('pelvis', 'spine', 'chest', 'neck', 'head', 'gorget', 'fauld'): r[x][2] += up
        r['visor'] = r['head'] + (s.raw['visor'] - s.raw['head']) * head; s.size |= {'head': (head,) * 3, 'visor': (head,) * 3, 'chest': (1 + (chest - 1) * .5, chest, 1.), 'spine': (1., 1 + (chest - 1) * .7, 1.), 'fauld': (1., 1 + (chest - 1) * .5, 1.)}; s.rest = r; return s
    def off(s, b): return s.rest[b] - s.rest[s.parent[b]]
    def length(s, a, b): return float(np.linalg.norm(s.rest[b] - s.rest[a]))
class Pose:
    """p = Pose(WHITE, rows); p.root(pos, R); p.turn('chest', rot('y', .2)); p.ik('uarm.R', 'farm.R', 'hand.R', target, pole); ..."""
    def __init__(s, sk, F): s.sk, s.F = sk, F; s.L = {b: np.broadcast_to(np.eye(3), (F, 3, 3)).copy() for b in sk.main}; s.at = np.broadcast_to(sk.rest[sk.main[0]], (F, 3)).copy(); s.R, s.P = {}, {}; s.fk()
    def fk(s):
        for b in s.sk.main:
            p = s.sk.parent[b]
            if p is None: s.R[b], s.P[b] = s.L[b], s.at
            else: s.R[b] = s.R[p] @ s.L[b]; s.P[b] = s.P[p] + s.R[p] @ s.sk.off(b)
        return s
    def root(s, pos, R=None):
        """Places the pelvis (or first bone): world position (F,3), world rotation (F,3,3)"""
        s.at = np.broadcast_to(np.asarray(pos, float), (s.F, 3)).copy()
        if R is not None: s.L[s.sk.main[0]] = np.broadcast_to(R, (s.F, 3, 3)).copy()
        return s.fk()
    def turn(s, bone, R):
        """Sets a bone's rotation relative to its parent (0 = as in the rest pose)"""
        s.L[bone] = np.broadcast_to(R, (s.F, 3, 3)).copy(); return s.fk()
    def add(s, bone, R): s.L[bone] = s.L[bone] @ R; return s.fk()
    def world(s, bone, R):
        """Sets a bone's WORLD rotation"""
        p = s.sk.parent[bone]; s.L[bone] = np.broadcast_to(R, (s.F, 3, 3)).copy() if p is None else np.swapaxes(s.R[p], -1, -2) @ R; return s.fk()
    def point(s, bone, local): return s.P[bone] + s.R[bone] @ (np.asarray(local, float))
    def ik(s, a, b, c, target, pole, w=1.):
        """Two-bone reach: turns a (shoulder/hip) and b (elbow/knee) so that joint c comes to target (F,3). pole: world direction in which the elbow or knee points. w 0..1 blends from the present pose. The limb never over-stretches; returns how far the target is out of reach."""
        t = np.broadcast_to(np.asarray(target, float), (s.F, 3)); pole = np.broadcast_to(np.asarray(pole, float), (s.F, 3)); A = s.P[a]; l1, l2 = s.sk.length(a, b), s.sk.length(b, c); d = t - A; n = np.linalg.norm(d, axis=-1); m = np.clip(n, abs(l1 - l2) + .01, (l1 + l2) * .9985); u = unit(d)
        q = unit(pole - np.sum(pole * u, -1, keepdims=True) * u); x = (l1 * l1 - l2 * l2 + m * m) / (2 * m); h = np.sqrt(np.maximum(0, l1 * l1 - x * x)); K = A + u * x[:, None] + q * h[:, None]; E = A + u * m[:, None]; pa = s.sk.parent[a]
        r1, r2 = s.sk.off(b), s.sk.off(c); bend = np.cross(r1, r2)                                      # rest bending axis, from the slight bend of the rest pose
        def basis(d1, d2, n0): e = unit(d1); f = np.cross(d1, d2); f = np.where(np.linalg.norm(f, axis=-1, keepdims=True) < 1e-6, n0, f); f = unit(f - np.sum(f * e, -1, keepdims=True) * e); return np.stack([e, f, np.cross(e, f)], -1)
        axis = unit(np.cross(K - A, E - K) + 1e-9 * np.cross(u, q)); 
        if np.linalg.norm(bend) < 1e-6: bend = np.array([0, 1., 0])
        Ra = basis(K - A, E - K, axis) @ np.swapaxes(basis(r1, r2, bend), -1, -2); Rb = basis(E - K, K - A, axis) if False else None
        eb = unit(E - K); fb = np.stack([eb, axis, np.cross(eb, axis)], -1); er = unit(r2); br = unit(bend); br = unit(br - np.dot(br, er) * er); fr = np.stack([er, br, np.cross(er, br)], -1); Rb = fb @ fr.T
        if np.ndim(w) or w < 1: Ra, Rb = slerp(s.R[a], Ra, w), slerp(s.R[b], Rb, w)
        s.L[a] = np.swapaxes(s.R[pa], -1, -2) @ Ra; s.L[b] = np.swapaxes(Ra, -1, -2) @ Rb; s.fk(); return n - m
    def copy(s): q = Pose(s.sk, s.F); q.L = {b: v.copy() for b, v in s.L.items()}; q.at = s.at.copy(); return q.fk()
    def blend(s, other, w):
        """Toward another pose, w (F,) or number"""
        w = np.broadcast_to(w, (s.F,)); s.at = s.at + (other.at - s.at) * w[:, None]
        for b in s.sk.main: s.L[b] = slerp(s.L[b], other.L[b], w)
        return s.fk()
    def matrices(s):
        """(F, bones, 4, 4) world matrices in the order of sk.names, helpers included"""
        for n, (a, b, k, j) in s.sk.helpers.items(): s.R[n] = slerp(s.R[a], s.R[b], np.full(s.F, k)); s.P[n] = s.P[j]
        return np.stack([mat4(s.R[b], s.P[b]) for b in s.sk.names], 1)
WHITE = Skel('white', _human(1.86 / 1.684), HELP).fit(head=.85, shoulder=.052, leg=1.05, chest=1.20, thigh=1.12, arm=1.07); DARK = Skel('dark', _human(2.0 / 1.684, 1.2), HELP).fit(head=.86, shoulder=.012, leg=1.05, chest=1.05); GUARD = Skel('guard', _human(1.88 / 1.684, 1.03), HELP).fit(head=.89, shoulder=.02, leg=1.03, chest=1.08)
LADY = Skel('lady', _human(1.70 / 1.684, .82), HELP); KING = Skel('king', _human(1.80 / 1.684, 1.05), HELP); QUEEN = Skel('queen', _human(1.68 / 1.684, .85), HELP)
def _horse(name, k=(1, 1, 1)):
    with open(ROOT + '/assets/base/horse_skel.json') as f: q = json.load(f)
    return Skel(name, {b: (p, np.array(h) * k) for b, p, h in q['bones']})
if os.path.exists(ROOT + '/assets/base/horse_skel.json'): WHITEHORSE = _horse('whiteHorse', (1.0, 1.05, 1.0)); DARKHORSE = _horse('darkHorse', (1.05, 1.22, 1.06))
ACTORS = {k.name: k for k in [v for v in list(globals().values()) if isinstance(v, Skel)]}
