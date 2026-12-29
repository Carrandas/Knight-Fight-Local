"""Seamless textures for blackened steel, mail, painted wood and the snake shield (numpy + PIL, outside Blender): python src/build/dark_tex.py -> work/dark/tex/*.png"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/'); D = ROOT + '/work/dark/tex'; os.makedirs(D, exist_ok=True); rng = np.random.default_rng(5)
def noise(n, beta, lo=1, hi=1e9, seed=0):
    """Tileable noise with spectrum 1/f^beta between lo and hi waves per tile, 0..1"""
    r = np.random.default_rng(seed); f = np.hypot(*np.meshgrid(np.fft.fftfreq(n) * n, np.fft.rfftfreq(n) * n, indexing='ij')); a = np.where((f >= lo) & (f <= hi), 1 / np.maximum(f, 1) ** beta, 0); q = np.fft.irfft2(a * np.exp(2j * np.pi * r.random(a.shape)), (n, n)); q = (q - q.mean()) / q.std(); return np.clip(q / 5 + .5, 0, 1)
def lines(n, count, length, width, ink, seed, curve=.15, prefer=None):
    """Scratches, drawn twice as large and wrapped round the edges"""
    r = np.random.default_rng(seed); s = 2; im = Image.new('L', (n * s, n * s)); d = ImageDraw.Draw(im)
    for i in range(count):
        a = r.random() * 2 * np.pi if prefer is None or r.random() < .4 else prefer + r.normal() * .35; L = length * (.25 + r.exponential(.7)) * s; p = r.random(2) * n * s; k = r.normal() * curve / L; m = max(3, int(L / 12)); q = [p]
        for j in range(m): a += k * L / m * 6; q.append(q[-1] + L / m * np.array([np.cos(a), np.sin(a)]))
        q = np.array(q); w = max(1, int(round(width * s * (.6 + r.random()))))
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                e = q + [ox * n * s, oy * n * s]
                if (e.max(0) < 0).any() or (e.min(0) > n * s).any(): continue
                c = int(ink * (.3 + .7 * r.random())); h = max(1, m // 3); d.line([tuple(x) for x in e[:h + 1]], fill=c // 2, width=max(1, w - 1)); d.line([tuple(x) for x in e[h:-h]], fill=c, width=w); d.line([tuple(x) for x in e[-h - 1:]], fill=c // 2, width=max(1, w - 1))
    return np.asarray(im.resize((n, n), Image.BOX), float) / 255
def save(name, *ch): Image.fromarray((np.clip(np.stack(ch, -1), 0, 1) * 255 + .5).astype(np.uint8)).save(f'{D}/{name}.png'); print(name, len(ch))
def steel(n=2048):
    """R bright scratches and rubbed spots, G height (dents, pits, scratches), B smudges and dirt"""
    fine = lines(n, 2600, 60, .6, 150, 1); mid = lines(n, 420, 120, 1.0, 230, 2); deep = lines(n, 60, 150, 1.8, 255, 3, .3)
    grain = noise(n, .35, 60, 1000, 1); spots = np.clip((noise(n, .85, 30, 900, 2) - .72) * 8, 0, 1) * np.clip((noise(n, 1.6, 2, 40, 7) - .42) * 6, 0, 1); big = noise(n, 2.0, 2, 200, 3)
    pits = np.clip((noise(n, .7, 40, 600, 4) - .74) * 8, 0, 1) * np.clip((noise(n, 1.6, 2, 30, 8) - .5) * 5, 0, 1); dents = noise(n, 2.2, 5, 40, 5); y, x = np.mgrid[:n, :n]; hit = np.zeros((n, n)); r = np.random.default_rng(9)
    for i in range(130): c = r.random(2) * n; s = 6 + r.exponential(12); dx = (x - c[0] + n / 2) % n - n / 2; dy = (y - c[1] + n / 2) % n - n / 2; hit = np.maximum(hit, np.exp(-(dx * dx + dy * dy) / (2 * s * s)) * (.3 + .7 * r.random())) if s < 60 else hit
    R = np.clip(fine * .55 + mid * .8 + deep + spots * .38, 0, 1); G = .55 + (dents - .5) * .55 - hit * .30 - deep * .10 - mid * .05 - pits * .10 + (grain - .5) * .035; B = np.clip(big * .7 + noise(n, 1.2, 8, 600, 6) * .45 - .1, 0, 1); save('steel_d', R, G, B)
def mail(n=1024, cols=8, seed=3):
    """Rings of riveted mail, 4 in 1: cols pitches across the tile, rows half a pitch apart. mail_n: normals, mail_m: R height, G tone per ring, B wire mask"""
    p = n / cols; q = p * .56; rows = int(round(n / q / 2)) * 2; q = n / rows; r = np.random.default_rng(seed); H = np.full((n, n), -1.); T = np.zeros((n, n)); y, x = np.mgrid[:n, :n].astype(float); w = .125 * p
    for i in range(rows):
        for j in range(cols):
            cx = (j + (i % 2) * .5) * p + r.normal() * p * .03; cy = i * q + r.normal() * p * .025; g = 1 if i % 2 else -1; a, b = p * (.555 + r.normal() * .012), p * (.50 + r.normal() * .012); dx = (x - cx + n / 2) % n - n / 2; dy = (y - cy + n / 2) % n - n / 2; near = (abs(dx) < p) & (abs(dy) < p); dx, dy = dx[near], dy[near]; ang = r.normal() * .09; dx, dy = dx * np.cos(ang) - dy * np.sin(ang), dx * np.sin(ang) + dy * np.cos(ang)
            e = np.hypot(dx / a, dy / b); d = abs(e - 1) * (a + b) / 2; flat = np.clip(1 - (d / w) ** 2, 0, 1); h = np.sqrt(flat) * w * .9 + w * 1.1 * g * dx / a + w * .75 * dy / b + w * .8 * np.cos(np.arctan2(dy, dx) * 2) * .6
            riv = np.hypot(dx - g * a * .72, dy + b * .69) < w * 1.05; h = h + riv * w * .5; on = d < w; k = np.nonzero(near); u = on & (h > H[k]) ; H[k[0][u], k[1][u]] = h[u]; T[k[0][u], k[1][u]] = r.random()
    M = H > -1 + 1e-6; base = -w * 3.2; Z = np.where(M, H, base); gx = (np.roll(Z, -1, 1) - np.roll(Z, 1, 1)) / 2; gy = (np.roll(Z, -1, 0) - np.roll(Z, 1, 0)) / 2; edge = 4; gx, gy = np.clip(gx, -1.6, 1.6), np.clip(gy, -1.6, 1.6); N = np.stack([-gx, gy, np.ones_like(gx)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); im = np.asarray(Image.fromarray(((N * .5 + .5) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.6))) / 255.
    save('mail_n', im[..., 0], im[..., 1], im[..., 2]); hh = (Z - Z.min()) / (Z.max() - Z.min()); save('mail_m', hh, T, M.astype(float))
def snake(w=1024, h=2048):
    """Shield face, whole width .47 m, height .92 m: R red paint, G painted scale lines and eye (dark), B chips; rows from top"""
    s = 2; W, Hh = w * s, h * s; red = Image.new('L', (W, Hh)); d = ImageDraw.Draw(red); dark = Image.new('L', (W, Hh)); e = ImageDraw.Draw(dark); X = lambda u: u * W; Y = lambda v: v * Hh
    pts = np.array([(.40, .165), (.50, .150), (.585, .175), (.63, .225), (.60, .285), (.50, .325), (.39, .365), (.345, .425), (.385, .485), (.49, .52), (.60, .555), (.645, .61), (.605, .665), (.515, .70), (.435, .735), (.41, .775), (.445, .81), (.515, .835), (.555, .865), (.545, .895), (.50, .918)]); t = np.linspace(0, len(pts) - 1, 900); i = np.clip(t.astype(int), 0, len(pts) - 2); f = (t - i)[:, None]; g = lambda k: pts[np.clip(k, 0, len(pts) - 1)]; P = .5 * (2 * g(i) + (g(i + 1) - g(i - 1)) * f + (2 * g(i - 1) - 5 * g(i) + 4 * g(i + 1) - g(i + 2)) * f ** 2 + (3 * g(i) - g(i - 1) - 3 * g(i + 1) + g(i + 2)) * f ** 3); P = P * [W, Hh]; k = t / t[-1]; r = W * np.interp(k, [0, .06, .25, .55, .8, .93, 1], [.040, .044, .058, .055, .040, .020, .003]); D1 = np.gradient(P, axis=0); D1 /= np.linalg.norm(D1, axis=1, keepdims=True); Nn = np.stack([-D1[:, 1], D1[:, 0]], 1)
    body = [tuple(x) for x in np.concatenate([P + Nn * r[:, None], (P - Nn * r[:, None])[::-1]])]; d.polygon(body, fill=255)
    for a in range(20, 880, 9):
        q = P[a]; n1 = Nn[a]; t1 = D1[a]; rr = r[a]
        for m in np.arange(-1, 1.01, .5) + (.25 if a // 9 % 2 else 0):
            if abs(m) > .98: continue
            c = q + n1 * rr * m; z = rr * .30; e.line([tuple(c - n1 * z), tuple(c + t1 * z * 1.1), tuple(c + n1 * z)], fill=235, width=7, joint='curve')
    e.line(body + body[:1], fill=215, width=9, joint='curve')
    hx, hy = X(.30), Y(.163); u = W / 1000                                     # head, looking left, jaws open
    head = [(150, -52), (110, -78), (40, -86), (-30, -72), (-95, -44), (-160, -18), (-176, 4), (-150, 14), (-90, 6), (-30, 14), (16, 30), (-20, 46), (-84, 62), (-128, 84), (-120, 100), (-70, 98), (0, 86), (70, 74), (150, 50)]; head = [(hx + a * u, hy + b * u) for a, b in head]; d.polygon(head, fill=255); e.line(head + head[:1], fill=215, width=9, joint='curve')
    for a, b, c in (((-150, 14), (-138, 44), (-126, 12)), ((-70, 8), (-60, 34), (-48, 10)), ((-112, 78), (-104, 52), (-92, 74))): d.polygon([(hx + q[0] * u, hy + q[1] * u) for q in (a, b, c)], fill=255)
    e.ellipse([hx - 40 * u, hy - 58 * u, hx - 8 * u, hy - 34 * u], fill=255); e.line([(hx - 60 * u, hy - 58 * u), (hx + 10 * u, hy - 66 * u)], fill=235, width=8)
    tong = [(-20, 40), (-110, 40), (-190, 34), (-240, 14)]; d.line([(hx + a * u, hy + b * u) for a, b in tong], fill=255, width=int(11 * u)); d.line([(hx + a * u, hy + b * u) for a, b in ((-190, 34), (-236, 58))], fill=255, width=int(9 * u))
    R = np.asarray(red.resize((w, h), Image.BOX), float) / 255; G = np.asarray(dark.resize((w, h), Image.BOX), float) / 255; c = np.clip((noise(h, .7, 40, 1000, 11)[:, :w] - .70) * 9, 0, 1) * np.clip((noise(h, 1.5, 2, 30, 13)[:, :w] - .45) * 6, 0, 1); save('snake', R, G, np.maximum(c, lines(h, 260, 130, 1.3, 255, 12)[:, :w]))
def wood(n=1024):
    """Along v: R chips down to the wood, G height, B grain"""
    y = noise(n, .9, 3, 400, 21); st = noise(n, .8, 6, 500, 22); r = np.random.default_rng(23); f = np.fft.rfft2(r.normal(size=(n, n))); ky = np.fft.fftfreq(n)[:, None] * n; kx = np.fft.rfftfreq(n)[None] * n; g = np.fft.irfft2(f * np.exp(-(ky / 6) ** 2) * (kx > 4) / np.maximum(kx, 4) ** .5, (n, n)); g = np.clip((g - g.mean()) / g.std() / 5 + .5, 0, 1); ch = np.fft.irfft2(np.fft.rfft2(r.normal(size=(n, n))) * np.exp(-(ky / 10) ** 2 - (kx / 60) ** 2), (n, n)); ch = np.clip(((ch - ch.mean()) / ch.std() - 2.25) * 4, 0, 1); save('wood', np.clip(ch + lines(n, 120, 60, .8, 200, 24, .05, np.pi / 2) * .8, 0, 1), .5 + (g - .5) * .5 - ch * .2 + (y - .5) * .1, g)
if __name__ == '__main__': [globals()[k]() for k in (sys.argv[1:] or ['steel', 'mail', 'snake', 'wood'])]
