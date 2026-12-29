"""Numbers and pictures for the arena, made without Blender: python src/build/arena_data.py [ground] [tex] [field] [cirrus]
-> assets/ground_height.npz (grid of the mud, read by src/ground.py), assets/arena/*.png (wood, mud detail)"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, scipy.fft as sf
from scipy import ndimage as ndi
from PIL import Image
from common import ROOT
OUT = os.environ.get('ARENA_OUT', ROOT + '/assets/arena'); HF = os.environ.get('ARENA_OUT', ROOT + '/assets'); os.makedirs(OUT, exist_ok=True)
D = .0125; X = np.arange(-48, 48 + D / 2, D); Y = np.arange(-10.2, 10.2 + D / 2, D)
def band(shape, d, lam, seed, w=.45, stretch=1.):
    """Random field with waves of about lam metres, mean 0, spread 1. stretch > 1 makes it longer along the second axis. Tileable."""
    full, shape = shape, tuple(sf.next_fast_len(k, real=True) for k in shape); r = np.random.default_rng(seed).standard_normal(shape, np.float32); F = sf.rfft2(r, workers=4); fy = sf.fftfreq(shape[0], d)[:, None]; fx = sf.rfftfreq(shape[1], d)[None] * stretch
    f = np.sqrt(fx * fx + fy * fy) * lam; F *= np.exp(-(np.log(np.maximum(f, 1e-6)) / w) ** 2); q = sf.irfft2(F, shape, workers=4); return (q / q.std()).astype(np.float32)[:full[0], :full[1]]
def sm(a, b, x): k = np.clip((x - a) / (b - a), 0, 1); return k * k * (3 - 2 * k)
def ground():
    t = time.time(); S = (len(Y), len(X)); n = lambda lam, seed, w=.45, st=1.: band(S, D, lam, seed, w, st); y = Y[:, None]; x = X[None]; ay = abs(y); rng = np.random.default_rng(7)
    lane = np.exp(-((ay - 1.25) / .95) ** 4); mid = np.exp(-(y / .32) ** 2); edge = sm(9.0, 9.9, ay + .35 * n(1.2, 1)); fight = np.exp(-((x - 1) / 4.5) ** 4 - ((y + 2.6) / 1.6) ** 4)
    churn = np.clip(sm(-.6, 1.3, n(2.2, 2, .5, 1.4)) * .8 + lane * .5, .12, 1) * (1 - .8 * edge) * (1 - .35 * fight)
    pool = sm(.35, 1.5, n(2.0, 3, .55, 1.7) + .35 * n(.7, 4) - .5 * fight - 2 * edge - .8 * mid + .15 * lane)
    h = .010 * n(3.5, 5) + .008 * n(1.1, 6) + .006 * n(.42, 8) - .012 * lane + .022 * mid + .02 * edge - .042 * pool
    for side, yc, dep in ((-1, 5.1, .03), (-1, 6.55, .03), (1, 5.4, .026), (1, 6.85, .026), (-1, 3.6, .018), (1, 3.3, .018)):       # cart ruts
        c = side * yc + .22 * np.interp(X, np.linspace(-48, 48, 25), rng.standard_normal(25)) + .03 * np.interp(X, np.linspace(-48, 48, 200), rng.standard_normal(200)); c = ndi.gaussian_filter1d(c, 40); g = (y - c[None]) / .055; k = sm(-.9, .5, n(3., 60 + int(yc * 10))) ; h += (-dep * np.exp(-g ** 4) + dep * .5 * np.exp(-((abs(g) - 1.9) / .7) ** 2)) * k
    a, b, c = n(.21, 9, .4), n(.115, 10, .4), n(.06, 11, .4); lump = .0105 * np.tanh(1.5 * a) + .0095 * np.tanh(1.9 * b - .3) * (1 + .4 * a) + .0050 * np.tanh(2. * c - .3); big = np.maximum(0, n(.34, 12, .35) - 1.0); h += (lump + .017 * big) * churn
    print('  fields', round(time.time() - t, 1)); smooth = ndi.gaussian_filter(h, 9)
    R = 14; gy, gx = np.mgrid[-R:R + 1, -R:R + 1] * D                                                   # hoof prints: a horseshoe-shaped hole with a raised rim
    def stamp(px, py, ang, size, dep):
        i, j = int(round((py - Y[0]) / D)), int(round((px - X[0]) / D))
        if not (R < i < S[0] - R - 1 and R < j < S[1] - R - 1): return
        ca, sa = np.cos(ang), np.sin(ang); u = (gx * ca + gy * sa) / size; v = (-gx * sa + gy * ca) / (size * .9); r = np.sqrt(u * u + v * v) * (1 + .18 * np.maximum(0, -u)); m = 1 - sm(.88, 1.12, r); frog = sm(.62, .3, np.sqrt(((u + .25) / 1.1) ** 2 + (v / .62) ** 2)); rim = np.exp(-((r - 1.32) / .2) ** 2) * (1 + .5 * u)
        s = np.s_[i - R:i + R + 1, j - R:j + R + 1]; p = h[s]; base = smooth[i, j] + u * size * .10 * -1; p[:] = p * (1 - m) + (base - dep + frog * dep * .38) * m + rim * dep * .36
    for side in (-1, 1):
        k = 5200; px = rng.uniform(-46, 46, k); py = side * np.clip(rng.normal(1.15, .42, k), .45, 2.6)
        for q in range(k): stamp(px[q], py[q], (0 if side < 0 else np.pi) + rng.normal(0, .25), rng.uniform(.058, .072), rng.uniform(.022, .042))
    k = 4200; cx = rng.uniform(-46, 46, 260); cy = rng.uniform(-8.6, 8.6, 260); w = rng.integers(0, 260, k)
    for q in range(k): stamp(cx[w[q]] + rng.normal(0, 1.1), cy[w[q]] + rng.normal(0, .5), rng.uniform(0, 6.283), rng.uniform(.055, .07), rng.uniform(.016, .032))
    for q in range(700): stamp(rng.uniform(-38, 38), rng.normal(9.1, .35), rng.choice([0, np.pi]) + rng.normal(0, .3), rng.uniform(.058, .07), rng.uniform(.012, .024))
    h = ndi.gaussian_filter(h, .6); near = ay < 9; h -= h[np.broadcast_to(near, S)].mean(); h = np.clip(h, -.062, .058 + .03 * edge); lev = -.0225 + .003 * n(14., 13)
    wet = np.clip(ndi.gaussian_filter((h < lev).astype(np.float32), 9) * 2.2 + sm(.012, -.02, h) * .55 + .16 * n(1.6, 14), 0, 1)
    print('  water', round(float((h < lev)[np.broadcast_to(near, S)].mean()), 3), 'relief 1..99 %', np.round(np.percentile(h[np.broadcast_to(near, S)], (1, 5, 50, 95, 99)), 3), 'fight', np.round(np.percentile(h[(Y > -4) & (Y < -1.5)][:, (X > -4) & (X < 6)], (1, 50, 99)), 3))
    np.savez(OUT + '/ground_base.npz', h=(h * 10000).round().astype(np.int16), churn=(churn * 255).astype(np.uint8), edge=(np.broadcast_to(edge, S) * 255).astype(np.uint8)); print('ground', round(time.time() - t, 1), 's')
def field():
    """Water, wetness, colour and fine relief of the finished field, from the shape that ground() made. The motion of the film stands on that shape: inside |y| < 3.2 the height moves at most 9 mm.
    -> assets/ground_height.npz (height, water level on a grid of 0.2 m), assets/arena/field_a.png (depth, wet, hollow .. crest with shade), field_b.png (dry, grass, fresh), field_h.png (relief finer than the mesh, plus fresh hoof prints; only for light)"""
    t = time.time(); q = np.load(OUT + '/ground_base.npz'); h0 = q['h'].astype(np.float32) * 1e-4; edge = q['edge'] / np.float32(255); S = h0.shape; n = lambda lam, seed, w=.45, st=1.: band(S, D, lam, seed, w, st); y = Y[:, None].astype(np.float32); x = X[None].astype(np.float32); ay = abs(y); rng = np.random.default_rng(77)
    out = sm(3.3, 4.3, ay); lane = np.exp(-((ay - 1.15) / .85) ** 4); fight = np.exp(-((x - 1) / 5.) ** 4 - ((y + 2.6) / 1.3) ** 4); big = n(17., 50, .5, 1.5)
    rough = sm(-.5, .9, n(3.2, 62, .5, 2.2) + .4 * big + .5 * sm(6.5, 4., ay)) * (1 - .55 * sm(6., 9., ay)) * (1 - .5 * np.exp(-((x - 1) / 7.) ** 4 - ((y + 5.) / 3.) ** 4))
    d = np.clip(.0050 * n(.24, 51, .4, 6.) + .0042 * np.tanh(1.6 * n(.13, 52, .4)), -.009, .009) * (.35 + .65 * lane) * (1 - .6 * fight) * (1 - out); lump = h0 - ndi.gaussian_filter(h0, 12)
    d += out * (-.80 * ndi.gaussian_filter(h0, 18) * (1 - edge) + .010 * n(1.3, 53, .5, 5.) + .010 * n(5., 54, .5, 2.) + rough * (.35 * lump + .024 * np.maximum(0, n(.26, 55, .32) - .75) + .013 * np.tanh(1.8 * n(.10, 61, .4))) - lump * (1 - rough) * (.05 + .35 * sm(6., 9., ay)))
    for i, (xa, xb, ya, yb) in enumerate(((-46, 20, -8.2, -4.2), (-10, 46, -4.6, -8.4), (-46, 10, 8.2, 4.3), (0, 46, 4.4, 8.0))):                  # carts that crossed the field at a slant
        for w in (-.72, .72):
            c = np.interp(X, (xa, (xa + xb) / 2, xb), (ya, (ya + yb) / 2 + .5 * np.sin(i), yb)) + .10 * np.sin(X * .9 + i) + w; g = (y - ndi.gaussian_filter1d(c, 200)[None]) / .065; k = sm(-.8, .6, n(3.5, 80 + 2 * i + (w > 0))) * sm(xa, xa + 3, x) * sm(xb, xb - 3, x) * out; d += (-.026 * np.exp(-g ** 4) + .014 * np.exp(-((abs(g) - 1.8) / .7) ** 2)) * k
    d = d.astype(np.float32); d = np.where(ay < 3.25, np.clip(d, -.009, .009), d); h = h0 + d; a = n(1.2, 56, .5, 6.); s = a + .65 * n(.60, 57, .45, 6.) + .85 * big + .60 * lane + .35 * fight - 1.5 * edge
    lev = (-.066 + .015 * lane * (1 - fight) + sm(1.0, 2.7, s) * (.046 - .022 * lane * (1 - fight) + .014 * out)).astype(np.float32); L = (lev[::16, ::16] * 10000).round().astype(np.int16)                       # water stands only in long narrow places
    lev = ndi.map_coordinates(L.astype(np.float32) * 1e-4, np.meshgrid(np.arange(S[0]) / 16, np.arange(S[1]) / 16, indexing='ij'), order=1, mode='nearest').astype(np.float32); dep = lev - h; w = (dep > 0).astype(np.float32); near = np.broadcast_to(ay < 9, S)
    lab, m = ndi.label(w); ar = np.bincount(lab.ravel())[1:] * D * D; print('  water', round(float(w[near].mean()), 4), 'lane', round(float(w[np.broadcast_to(lane > .5, S)].mean()), 4), 'puddles over 100 cm2', int((ar > .01).sum()), 'over 0.25 m2', int((ar > .25).sum()), 'biggest', np.sort(ar)[-6:].round(2), 'change in the lanes', abs(d[np.broadcast_to(ay < 3.2, S)]).max())
    det = np.zeros(S, np.float32); fr = np.zeros(S, np.float32); R = 14; gy, gx = np.mgrid[-R:R + 1, -R:R + 1] * D                                    # fresh hoof prints: only light and wetness, the shape stays
    def stamp(px, py, ang, size, dp):
        i, j = int(round((py - Y[0]) / D)), int(round((px - X[0]) / D))
        if not (R < i < S[0] - R - 1 and R < j < S[1] - R - 1): return
        ca, sa = np.cos(ang), np.sin(ang); u = (gx * ca + gy * sa) / size; v = (-gx * sa + gy * ca) / (size * .9); r = np.sqrt(u * u + v * v) * (1 + .18 * np.maximum(0, -u)); k = 1 - sm(.80, 1.15, r); rim = np.exp(-((r - 1.32) / .22) ** 2) * (1 + .5 * u); z = np.s_[i - R:i + R + 1, j - R:j + R + 1]; det[z] = det[z] * (1 - k) - dp * k + rim * dp * .5; fr[z] = np.maximum(fr[z], np.exp(-(r / 1.45) ** 6))
    def trail(ya, yb, x0, x1, step, sg, k):
        px = x0
        while px < x1:
            for u, v in ((0, .10), (.32, -.12), (.9, .13), (1.25, -.09)): stamp(px + u * step + rng.normal(0, .04), np.interp(px, (x0, x1), (ya, yb)) + v + .12 * np.sin(px * .4 + k) + rng.normal(0, .03), (0 if sg > 0 else np.pi) + rng.normal(0, .12), rng.uniform(.060, .070), rng.uniform(.018, .034))
            px += step * 2.1 * rng.uniform(.9, 1.1)
    for k in range(5): trail(-1.05 + rng.normal(0, .22), -1.05 + rng.normal(0, .22), -46, 46, 1.25, 1, k); trail(1.05 + rng.normal(0, .22), 1.05 + rng.normal(0, .22), -46, 46, 1.25, -1, k + 9)
    for k, (ya, yb) in enumerate(((-2.6, -6.5), (-7.6, -3.6), (-4.4, -5.2), (2.8, 6.8), (7.5, 4.), (4.6, 3.9), (-8.6, -7.9), (8.5, 8.))): trail(ya, yb, -45, 45, .80, 1 if k % 2 else -1, k)
    full = h + det * .7; a, b = ndi.gaussian_filter(full, 5), ndi.gaussian_filter(full, 16); cav = np.clip(.5 + (full - a) * 24 + (full - b) * 17, 0, 1); sh = np.zeros(S, np.float32); ux, uy = .8, .6            # toward the sun of the film (grade.turn_sun)
    for k in range(1, 15): sh = np.maximum(sh, np.roll(full, (-int(round(uy * k)), -int(round(ux * k))), (0, 1)) - full - k * D * .36)
    sh = ndi.gaussian_filter(sm(0, .012, sh), .8) * (w < .5); rel = (full - ndi.gaussian_filter(full, 2.5)); box = sm(-8.05, -7.7, x) * sm(9.05, 8.7, x) * sm(-6.25, -5.9, y) * sm(1.25, .9, y); hf = (rel * 1.5 + ndi.gaussian_filter(full - b, 1.5) * .35) * (1 - box) + det * box
    nw = np.clip(ndi.gaussian_filter(w, 8) * 1.7 + ndi.gaussian_filter(w, 26) * 1.3, 0, 1); wet = np.clip(.14 + nw * .70 + .24 * lane + .15 * big + .13 * n(.9, 58, .6, 5.) + fr * .22 + .20 * np.exp(-((x - 1) / 7.) ** 4 - ((y + 4.) / 3.6) ** 4) + .25 * sm(-.012, -.03, h) - .10 * out, 0, 1); dry = np.clip(.40 + .15 * n(1.9, 31, .6, 2.5) + .10 * n(.5, 32, .5, 1.5) - .16 * big + .10 * out - .18 * lane + 8 * b - nw * .5 - fr * .25 - .10 * np.exp(-((x - 1) / 7.) ** 4 - ((y + 4.) / 3.6) ** 4), 0, 1)
    grass = np.clip(np.maximum(edge, .75 * sm(6.0, 9.2, ay + .9 * n(1.6, 59, .6, 2.) + .7 * n(.4, 60)) * (1 - .6 * nw)), 0, 1); print('  hf', np.percentile(hf, (.1, 1, 50, 99, 99.9)).round(4), 'shade', float(sh[near].mean()), 'wet', float(wet[near].mean()), 'dry', float(dry[near].mean()))
    img('field_a', *(c[::-1] for c in ((dep + .045) / .06, wet, cav * (1 - .38 * sh)))); half = lambda c: ndi.uniform_filter(c, 2)[::-1][::2, ::2]; img('field_b', half(dry), half(grass), half(fr)); Image.fromarray((np.clip(.5 + hf[::-1] / .12, 0, 1) * 65535).astype(np.uint16)).save(OUT + '/field_h.png')
    np.savez(HF + '/ground_height.new.npz', x0=X[0], y0=Y[0], d=D, h=(h * 10000).round().astype(np.int16), level=L); os.replace(HF + '/ground_height.new.npz', HF + '/ground_height.npz'); print('field', round(time.time() - t, 1), 's')
def cirrus(W=4096, H=1024):
    """High thin cloud, drawn on a flat layer far above the field: assets/arena/cirrus.npy (rows from the horizon up, columns as in the sky picture)"""
    N = 2048; d = 1. / 256; t = band((N, N), d, .55, 41, .7, 4.) * .55 + band((N, N), d, .13, 42, .6, 5.) * .35 + band((N, N), d, .035, 43, .5, 3.) * .22; big = band((N, N), d, 2.2, 44, .5, 1.3); v = (np.arange(H) + .5) / H * np.pi / 2; u = ((np.arange(W) + .5) / W - .5) * 2 * np.pi; r = (1. / (np.sin(v) + .09))[:, None]; x = r * np.cos(u)[None] * np.cos(v)[:, None]; y = r * np.sin(u)[None] * np.cos(v)[:, None]; ca, sa = np.cos(.5), np.sin(.5)
    p = [((-x * sa + y * ca) / d) % N, ((x * ca + y * sa) / d) % N]; a = sm(-.35, 2.1, ndi.map_coordinates(t, p, order=1, mode='wrap') + .75 * ndi.map_coordinates(big, p, order=1, mode='wrap')); a = a * sm(.0, .16, v)[:, None]; np.save(OUT + '/cirrus.npy', (a * .62).astype(np.float16)); print('cirrus', a.mean())
def veils(raw, out, W=8192, H=2048):
    """Round 3: the clouds of arena_clouds.cu hung in the sky like cotton balls. Spread wide and thin: faint veils. python: import arena_data; arena_data.veils('clouds.raw', 'clouds_soft.raw'); then arena_sky.py with clouds_soft.raw"""
    q = np.fromfile(raw, np.float32).reshape(H, W, 4)[::4, ::4]; soft = lambda s: ndi.gaussian_filter(q, (s * .45, s * 1.6, 0), mode=('nearest', 'wrap', 'nearest')); b = .5 * soft(9) + .5 * soft(26); a = np.clip(b[..., 3:] * .55, 0, .32); a = a / (1 + a); ndi.zoom(np.concatenate([b[..., :3] / np.maximum(b[..., 3:], 1e-4) * a, a], -1).astype(np.float32), (4, 4, 1), order=1).astype(np.float32).tofile(out)
def img(name, *ch): Image.fromarray(np.stack([(np.clip(c, 0, 1) * 255 + .5).astype(np.uint8) for c in ch], -1)).save(f'{OUT}/{name}.png')
def tex():
    N = 2048; S = (N, N); d = 2. / N; n = lambda lam, seed, w=.45, st=1.: band(S, d, lam, seed, w, st)             # mud, 2 m, R height G colour B grit
    h = .30 * np.tanh(1.5 * n(.055, 1)) + .24 * np.tanh(1.7 * n(.026, 2) - .3) + .15 * np.tanh(1.5 * n(.012, 3)) + .07 * n(.005, 4); q = n(.016, 5, .35); peb = np.maximum(0, q - 2.1) * 1.2; grit = np.maximum(0, n(.004, 6, .3) - 1.7); h = h + peb * .8 + grit * .12; h = (h - h.min()) / (h.max() - h.min()); col = .5 + .16 * n(.3, 7) + .13 * n(.06, 8) + .10 * n(.012, 9); img('mud', h, col, np.clip(peb + grit * .5, 0, 1))
    H, W = 1024, 2048; S = (H, W); d = 1. / H; m = lambda lam, seed, st, w=.45: band(S, d, lam, seed, w, st)         # wood, 2 m along x 1 m, fibres along the length: R tone G height B dark cracks
    v = np.arange(H)[:, None] * d; warp = .035 * m(.35, 11, 5) + .008 * m(.08, 12, 6); ring = .5 + .5 * np.sin((v + warp) * 2 * np.pi * 34); fib = m(.016, 13, 45); fine = m(.0045, 14, 70); stain = m(.3, 15, 2.5); crack = sm(2.1, 2.7, m(.013, 16, 45, .35) + .45 * m(.25, 17, 3)); knots = np.zeros(S, np.float32); r = np.random.default_rng(5); yy, xx = np.mgrid[0:H, 0:W] * d
    for i in range(7): a, b = r.random() * 1, r.random() * 2; dx = (xx - b + 1) % 2 - 1; dy = (yy - a + .5) % 1 - .5; knots = np.maximum(knots, np.exp(-((dx / .03) ** 2 + (dy / .016) ** 2)))
    tone = .52 + .07 * (ring - .5) + .085 * fib + .065 * fine + .085 * stain + .05 * m(.05, 18, 9) - .33 * knots - .45 * crack; hh = .62 + .07 * (ring - .5) + .07 * fib + .06 * fine - .5 * crack - .12 * knots; img('wood', tone, hh, crack)
if __name__ == '__main__':
    w = sys.argv[1:] or ['tex', 'field', 'cirrus']          # not 'ground': the motion of the film is built on the shape in assets/arena/ground_base.npz, and this code no longer gives exactly that shape
    if 'ground' in w: ground()
    if 'tex' in w: tex()
    if 'field' in w: field()
    if 'cirrus' in w: cirrus()
