"""Heads of the White and the Dark knight and the king: numbers here (scipy), then Blender puts them together.
  python src/build/men.py white|dark|king [--res 4096] [--only shape|hair|bl] [--still f,q,s,n] [--set smile=1,cut=1]"""
import argparse, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from men_shape import *
import men_paint as mp, men_hair as mh, men_mane as mm
from scipy.spatial import cKDTree
CACHE = os.environ.get('MEN_CACHE') or ROOT + '/cache/men'; TEX = os.environ.get('MEN_TEX') or ROOT + '/assets/actors/tex'          # a trial version may live elsewhere; BLENDER = r'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
IR = .54
SCALE = dict(white=1.86 / 1.684, dark=2.0 / 1.684, king=1.80 / 1.684); TO = np.array([.122, 0, 1.574])          # head space -> character space
def eyes(b, K):
    """Ball with iris, wet cornea, tear line; keys for the look"""
    q = {}; na, nr = 48, 40; th = np.concatenate([np.linspace(0, .50, 14), np.linspace(.53, 1.3, 14), np.linspace(1.4, np.pi, nr - 28)]); a = np.linspace(0, 2 * np.pi, na, endpoint=False); T, A = np.meshgrid(th, a, indexing='ij'); f = []; fuv = []
    for i in range(nr - 1):
        for j in range(na): k = (j + 1) % na; f.append((i * na + j, i * na + k, (i + 1) * na + k, (i + 1) * na + j)); u0, u1 = j / na, (j + 1) / na; v0, v1 = th[i] / np.pi, th[i + 1] / np.pi; fuv.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
    dirs = np.stack([np.cos(T), np.sin(T) * np.cos(A), np.sin(T) * np.sin(A)], -1); r = np.full(T.shape, ER); X = dirs * r[..., None]; iris = T < IR; rho = T / IR; X[iris] = np.stack([ER * np.cos(IR) - .0005 - .0004 * (1 - rho ** 2), ER * np.sin(IR) * rho * np.cos(A), ER * np.sin(IR) * rho * np.sin(A)], -1)[iris]; bul = np.where(T < .60, .0011 * np.clip(1 - (T / .60) ** 2, 0, 1) ** 1.3, 0) + .00010; Co = dirs * (ER + bul)[..., None]; keep = np.array(f)[np.repeat(th[:-1], na) < 1.45]
    def rot(X, ax, an): c, s = np.cos(an), np.sin(an); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) if ax == 'z' else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]); return X @ R.T
    L = np.radians(35); turn = dict(look_l=('z', L), look_r=('z', -L), look_u=('y', -L * .8), look_d=('y', L * .8))
    for n, V, F in (('ball', X, np.array(f)), ('cornea', Co, keep)):
        V = V.reshape(-1, 3); q[n + '.v'] = np.concatenate([V + [0, s * EYE, 0] for s in (1, -1)]); q[n + '.f'] = np.concatenate([F, F + len(V)]); q[n + '.uv'] = np.tile(np.array(fuv)[:len(F)], (2, 1, 1)); q[n + '.c'] = np.concatenate([np.tile([0, s * EYE, 0], (len(V), 1)) for s in (1, -1)]); q[n + '.r'] = np.tile(np.linalg.norm(V, axis=1), 2)
        for k, (ax, an) in turn.items(): q[f'{n}.k.{k}'] = np.tile(rot(V, ax, an) - V, (2, 1))
    return q
def iris(who, out, res=1024):
    from PIL import Image
    rng = np.random.default_rng(3); u = np.linspace(0, 1, res, endpoint=False)[None]; v = np.linspace(0, 1, res)[:, None]; th = v * np.pi; rho = th / IR; col, col2, pup = dict(white=((.130, .190, .250), (.230, .270, .280), .29), dark=((.030, .016, .008), (.075, .040, .018), .30), king=((.075, .038, .018), (.16, .09, .045), .32))[who]
    fib = sum(np.sin(2 * np.pi * (u * k + rng.random()) + 3 * np.sin(rho * rng.uniform(2, 7) + rng.random() * 6)) * rng.uniform(.4, 1) for k in rng.integers(18, 130, 26)) / 5; fib = np.clip(.5 + .5 * fib, 0, 1); C = np.array(col)[None, None] * (.55 + .7 * fib[..., None]) + (np.array(col2) - col)[None, None] * (np.exp(-((rho - pup - .17) / .15) ** 2) * (.35 + .8 * fib))[..., None]; C = C * (1 - .85 * sst(.80, 1.0, rho))[..., None]; C = C * sst(pup - .03, pup + .03, rho)[..., None]
    veins = sum(np.exp(-(((u - rng.random() + .5 + .012 * np.sin(rho * rng.uniform(3, 8)) + .5) % 1 - .5) / rng.uniform(.0008, .0022)) ** 2) * sst(1.4 + rng.random(), 3.2, rho) * rng.uniform(.3, 1) for _ in range(46)); vv = np.clip(veins, 0, 1)[..., None] * dict(white=.35, dark=.95, king=.7)[who]; S = np.array(dict(white=(.315, .250, .228), dark=(.40, .32, .25), king=(.46, .39, .35))[who])[None, None] * (1 - sst(1.6, 3.4, rho) * .22)[..., None] * np.ones((res, res, 1)); S = S * (1 - vv * np.array([.12, .72, .68])); w = sst(.93, 1.09, rho)[..., None]; I = np.clip(C * (1 - w) + S * w, 0, 1); I = np.where(I < .0031308, I * 12.92, 1.055 * I ** (1 / 2.4) - .055); Image.fromarray((I[::-1] * 255).astype(np.uint8)).save(f'{out}/{who}_eye.png')
def tear(b, W2, K2):
    """Thin wet edge along the lower lid, moves with the skin"""
    V, F, Ks, S = [], [], {k: [] for k in K2}, cKDTree(W2)
    for sd, (C, Uq, Lq) in b.lid.items():
        a = np.linspace(-.92, 1.36, 40); e = np.interp(a, *Lq) + .015; r = ER + .0005; p = C + r * np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a) * sd, np.sin(e)], 1); i = S.query(p + (p - C) * .10)[1]; t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; n = (p - C) / r; m = np.cross(t, n); q = np.linspace(0, 2 * np.pi, 7)[:-1]; rad = .00042 * np.sin(np.linspace(.12, np.pi - .12, 40)) ** .5; o = sum(map(len, V)); V.append((p[:, None] + rad[:, None, None] * (np.cos(q)[None, :, None] * n[:, None] + np.sin(q)[None, :, None] * m[:, None])).reshape(-1, 3))
        F += [(o + x * 6 + y, o + x * 6 + (y + 1) % 6, o + (x + 1) * 6 + (y + 1) % 6, o + (x + 1) * 6 + y) for x in range(39) for y in range(6)]; [Ks[k].append(np.repeat(K2[k][i], 6, 0)) for k in K2]
    return np.concatenate(V), np.array(F), {k: np.concatenate(v) for k, v in Ks.items()}
def teeth(who, mz):
    """Two arcs of teeth with gums: vertices, faces, colours, 1 = belongs to the lower jaw"""
    rng = np.random.default_rng(8); V, F, C, J = [], [], [], []; bad = who == 'dark'; W = [8.2, 6.6, 7.4, 6.8, 6.6, 9, 9]; n = 9; u = np.linspace(-np.pi / 2, np.pi / 2, n); v = np.linspace(-np.pi, np.pi, 13)[:-1]; cx, hw, dp = .0165, .0235, .036; z0 = mz - .0012
    for low in (0, 1):
        for sd in (1, -1):
            s = 0.
            for i, w in enumerate(W):
                w = w * (.70 if low and i < 2 else .9) / 1000; m = s + w / 2; s += w + (.0005 if bad else .00008); a = m / .031; c0 = np.array([cx - dp * (1 - np.cos(a)) - .0022 * low, sd * hw * np.sin(a) * (.95 if low else 1), 0]); tn = np.array([-dp * np.sin(a), sd * hw * np.cos(a), 0]); tn /= np.linalg.norm(tn); out = np.array([tn[1], -tn[0], 0]) * sd; h = (.0098 if i != 2 else .0106) * (.88 if low else 1)
                if bad: h *= rng.uniform(.72, 1.06); tl = rng.normal(0, .13, 2); c0 = c0 + out * rng.normal(0, .0009)
                else: tl = rng.normal(0, .015, 2)
                if bad and (low, sd, i) in ((0, 1, 1), (1, -1, 2)): continue
                U_, V_ = np.meshgrid(u, v, indexing='ij'); pw = lambda x, e: np.sign(x) * np.abs(x) ** e; X = pw(np.cos(U_), .55) * pw(np.cos(V_), .6); Y = pw(np.cos(U_), .55) * pw(np.sin(V_), .6); Z = pw(np.sin(U_), .62); t = (Z + 1) / 2; wid = w / 2 * (1.0 - .22 * (1 - t) ** 1.2) ; thick = (.0018 + .0022 * (1 - t)) if i < 3 else .0036; sgn = 1 if low else -1; Zc = z0 + (.0006 if low else -.0010) - sgn * 0 + (Z - 1) * h / 2 * sgn * 1.; P = c0 + tn * (Y * wid + (t - 1) * tl[0] * h)[..., None] + out * (X * thick + (t - 1) * tl[1] * h * .5)[..., None]; P[..., 2] = Zc + (0 if low else 0); o = sum(map(len, V)); V.append(P.reshape(-1, 3)); nv = len(v)
                F += [(o + x * nv + y, o + x * nv + (y + 1) % nv, o + (x + 1) * nv + (y + 1) % nv, o + (x + 1) * nv + y) for x in range(n - 1) for y in range(nv)]; base = np.array((.52, .36, .15) if bad else (.62, .55, .43)) * rng.uniform(.65 if bad else .93, 1.1); tt = t.reshape(-1)[:, None]; c = base * (.55 + .45 * tt ** .5 if bad else .82 + .18 * tt); c = c * (np.where(rng.random((len(c), 1)) < .1, .6, 1) if bad else 1); C.append(np.clip(c, 0, 1)); J.append(np.full(P.size // 3, low, float))
        a = np.linspace(-1.45, 1.45, 60); q = np.linspace(0, 2 * np.pi, 11)[:-1]; sgn = 1 if low else -1; Q = np.stack([cx - dp * (1 - np.cos(a)) - .0022 * low - .0004, hw * np.sin(a) * (.95 if low else 1), z0 - sgn * (.0118 + .0012 * np.abs(np.cos(a * 11)))], 1); t = np.gradient(Q, axis=0); t[:, 2] = 0; t /= np.linalg.norm(t, axis=1)[:, None]; o_ = np.stack([t[:, 1], -t[:, 0], 0 * a], 1); P = Q[:, None] + np.cos(q)[None, :, None] * .0040 * o_[:, None] + np.sin(q)[None, :, None] * np.array([0, 0, .0052]); o = sum(map(len, V)); V.append(P.reshape(-1, 3)); F += [(o + x * 10 + y, o + x * 10 + (y + 1) % 10, o + (x + 1) * 10 + (y + 1) % 10, o + (x + 1) * 10 + y) for x in range(59) for y in range(10)]; C.append(np.tile((.36, .10, .085) if not bad else (.30, .075, .06), (600, 1))); J.append(np.full(600, low, float))
    return np.concatenate(V), np.array(F), np.concatenate(C), np.concatenate(J)
def body(sk):
    """Neck, chest and shoulders with armour thickness, so that long hair lies on them"""
    q = np.load(ROOT + '/assets/base/head_base.npz'); v = q['body.v']; P = np.stack([-(v[:, 1] + .122), v[:, 0] + 2.264, v[:, 2] - 1.574], 1); F = q['body.L'].reshape(-1, 4); m = (P[:, 2] > -.42) & (P[:, 2] < -.10) & (np.abs(P[:, 1]) < .28); N = normals(P, F); return cKDTree(P[m]), P[m], N[m]
def build(who, res, only=''):
    t0 = time.time(); b = base(); b.fs2 = np.tile(b.fs, 4); b.P2 = b.S @ b.P; keys(b, b.P, who); b.lid0 = b.lid; W = warp(b.P, who); K = keys(b, W, who); W = W + b.rest; K = keys(b, W, who); W2 = b.S @ W; K2 = {k: b.S @ v for k, v in K.items()}; os.makedirs(CACHE, exist_ok=True); os.makedirs(TEX, exist_ok=True); D = {}
    sk = mh.Skin(b, W2); H = mp.folds(b, b.P2, who, 1.25, 2.0, .9); W3 = W2 + sk.N * H[:, None]; sk = mh.Skin(b, W3); print(f'  shape {time.time() - t0:.1f} s', flush=True)
    if only in ('', 'shape', 'paint'):
        s2 = lambda n: b.S @ n; D |= {'skin.v': W3, 'skin.f': b.F2, 'skin.uv': b.UV2, 'skin.w': headweights(b.P2), **{'skin.k.' + k: v for k, v in K2.items()}}; D |= eyes(b, K); v, f, kk = tear(b, W3, K2); D |= {'tear.v': v, 'tear.f': f, **{'tear.k.' + k: x for k, x in kk.items()}}
        mzw = warp(np.array([[.02, 0, -.0712]]), who)[0]; v, f, c, j = teeth(who, mzw[2]); c0 = np.array([-.078, 0, -.018]); an = np.radians(17) * j; d = v - c0; v2 = np.stack([d[:, 0] * np.cos(an) + d[:, 2] * np.sin(an), d[:, 1], -d[:, 0] * np.sin(an) + d[:, 2] * np.cos(an)], 1) + c0; D |= {'teeth.v': v, 'teeth.f': f, 'teeth.col': c, 'teeth.k.jaw_open': v2 - v}
        np.savez(f'{CACHE}/{who}_shape.npz', **D); np.savez(f'{CACHE}/{who}_lid.npz', x=0)
    if only in ('', 'paint'): mp.paint(b, b.P2, who, res, TEX); iris(who, TEX); print(f'  paint {time.time() - t0:.1f} s', flush=True)
    if only in ('', 'hair'):
        D = {}; tr = [(sk.tree, W3[sk.ti], sk.N[sk.ti], 0.)]; bt = body(sk); tr2 = tr + [(*bt, dict(white=.004, king=.02, dark=.03)[who])]; ar = f'{CACHE}/{who}_armour.npz'
        if who == 'white' and not os.path.exists(ar): subprocess.run([BLENDER, '-b', '--factory-startup', '--python', ROOT + '/src/build/men_armour.py', '--', who], capture_output=True)
        if os.path.exists(ar): a = np.load(ar)['body'][::3].astype(float); a = a[(np.abs(a[:, 1]) < .30)]; p = a[:, :3] / SCALE[who] - TO; tr2 = tr2 + [(cKDTree(p), p, a[:, 3:], .003)]          # hair lies on the real armour
        def put(n, X, uv, rad, tip): D[n + '.x'] = X; D[n + '.uv'] = uv; D[n + '.r'] = np.array([rad, tip])
        put('brows', *mh.brows(sk, who, dict(white=5600, dark=1700, king=900)[who]), dict(white=.000068, dark=.000065, king=.000055)[who], .3); put('lashes', *mh.lashes(sk, b, who), .000056, .15)
        down = lambda P: np.stack([.0 * P[:, 0] - .25, .25 * np.sign(P[:, 1]), -1 + 0 * P[:, 0]], 1)
        if who == 'white': put('stubble', *mh.short(sk.sample(mp.stubblezone, 15000, 5), down, lambda P: .0019 + 0 * P[:, 0], .42, .5, 3, jitter=.45), .000074, .5); D |= {'hair.' + k: v for k, v in mm.mane(sk, [tr[0], mm.Shell(p)]).items()}
        if who == 'dark': put('stubble', *mh.short(sk.sample(mp.beardzone, 15000, 5), down, lambda P: .0021 + 0 * P[:, 0], .75, .5, 3), .000042, .5); put('scalp', *mh.short(sk.sample(lambda P: mp.scalpzone(P, 'dark'), 7000, 6), down, lambda P: .0011 + 0 * P[:, 0], .8, .4, 3), .000036, .6)
        if who == 'king': X, uv, j = mh.king_beard(sk, tr); put('beard', X, uv, .000055, .4); X, uv, j = mh.king_hair(sk, tr); put('hair', X, uv, .000052, .4)
        np.savez(f'{CACHE}/{who}_hair.npz', **D); print(f'  hair {time.time() - t0:.1f} s', {k: v.shape for k, v in D.items() if k.endswith('.x')}, flush=True)
def blender(who, a):
    """Saves the head, then makes stills. Blender 5.3 now and then crashes while saving many hairs, so try again."""
    def run(*x):
        for k in range(5):
            r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python', ROOT + '/src/build/men_bl.py', '--', who, *x], capture_output=True, text=True, errors='replace'); t = r.stdout + r.stderr
            if 'ACCESS_VIOLATION' not in t: break
            print('  crashed, again', flush=True)
        print('\n'.join(x for x in t.splitlines() if any(w in x for w in ('Error', 'error', 'File "', 'SAVED', 'OK', 'line ', 'WARN')) and 'HIP' not in x and 'Deprec' not in x), flush=True)
    if not a.nosave: run()
    if a.still: run('--nosave', '--still', a.still, *(['--set', a.set] if a.set else []), '--size', str(a.size), '--light', a.light, *(['--no', a.no] if a.no else []))
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('who'); p.add_argument('--res', type=int, default=2048); p.add_argument('--only', default=''); p.add_argument('--still', default=''); p.add_argument('--set', default=''); p.add_argument('--nosave', action='store_true'); p.add_argument('--size', type=int, default=800); p.add_argument('--light', default='studio'); p.add_argument('--no', default=''); a = p.parse_args()
    if set(a.who.split(',')) - {'white'}: sys.exit('Only white is made here; dark and king: python src/build/brute.py dark|king')
    for w in a.who.split(','):
        if a.only != 'bl': build(w, a.res, a.only)
        blender(w, a)
