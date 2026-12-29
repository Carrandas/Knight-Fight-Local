"""Face expressions, eyes, teeth, lashes, brows of the ladies. Numpy only; uses lady_body."""
import numpy as np
from lady_body import *
KEYS = ['smile', 'worry', 'blink', 'wide', 'brow_down', 'brow_up', 'jaw_open', 'press', 'sneer', 'look_l', 'look_r', 'look_u', 'look_d', 'asym', 'gasp']
def roty(V, c, a):
    """Turns points about the lateral axis through c, a>0 = front goes down"""
    d = V - c; a = np.asarray(a); return c + np.stack([d[:, 0] * np.cos(a) + d[:, 2] * np.sin(a), d[:, 1], -d[:, 0] * np.sin(a) + d[:, 2] * np.cos(a)], 1)
class Face:
    def __init__(s, V, G, P):
        s.V, s.G, s.P = V, G, P; s.creased = 1.; m = {k: (P['marks'][k][1], P['marks'][k][2] + EYE[2]) if k in P['marks'] else SRC[k] for k in SRC}; s.m = {k: front(V, *v) for k, v in m.items()}; s.yc, s.zc, s.zm = s.m['corner'][1], s.m['corner'][2], s.m['mouth'][2]; s.N = normals(V, G); s.E = {g: eye(V, g) for g in (1, -1)}
        head = V[:, 2] > 1.40; x, y, z = V.T; zl = s.zm + (s.zc - s.zm) * np.clip(np.abs(y) / s.yc, 0, 1) ** 2; lipx = s.m['mouth'][0]; s.lipx = lipx - 9 * y ** 2
        # inside of the mouth: reached from the back of the bag without passing the lips
        core = (np.abs(y) < .034) & (np.abs(z - zl) < .03) & (x < s.lipx - .0065) & (x > .03); seed = np.argmin(np.linalg.norm(V - [lipx - .045, 0, s.zm], axis=1)); ins = np.zeros(len(V), bool); ins[seed] = True
        for _ in range(60): new = (G.mean(ins.astype(float)) > 0) & core; ins |= new
        s.inside = ins; s.zl = zl
        # share of the lower jaw: 0 above, 1 below, sharp between the lips, soft in the cheeks
        hx, hz = .022, EYE[2] - .035; line = s.zc + (hz - s.zc) * np.clip((s.m['corner'][0] - x) / (s.m['corner'][0] - hx), 0, 1.3); f = np.where(z > line, 0., 1.); near = (np.abs(y) < s.yc + .003) & (x > s.lipx - .02)
        up = (z > line + .020) | (near & ~ins & (z > zl + .0016)) | (x < hx) | (ins & (z > s.zm + .010)); lo = (near & ~ins & (z < zl - .0016)) | ((z < line - .022) & (z > EYE[2] - .118) & (x > .045)) | (ins & (z < s.zm - .008)); neck = z < EYE[2] - .165; fix = up | lo | neck; f[up] = 0; f[lo] = 1; f[neck] = 0; f0 = f.copy(); i = np.nonzero(head)[0]
        for _ in range(500): f = np.where(fix, f0, G.mean(f))
        s.jaw = np.clip(f, 0, 1) * head; s.hinge = np.array([hx, 0, hz]); s.lowlip = np.where(near, s.jaw, 0)
    def key(s, name, V=None):
        """Displaced points for the skin"""
        V0 = s.V; V = V0.copy(); m = s.m; ec = EYE; up = 1 - s.jaw; lo = s.jaw; face = sst(.03, .06, V0[:, 0]); G2 = lambda c, sg, amt, w=1.: sum((gauss(V0, np.array(c) * [1, g, 1], sg) * w * face)[:, None] * (np.array(amt) * [1, g, 1]) for g in ((1, -1) if abs(c[1]) > 1e-4 else (1,)))
        big = .03; cn = m['corner']; mo = m['mouth']; cos = lambda k: (lambda a: k * np.cos(np.clip(a, -1.57, 1.57)))
        def lid(V, du, dl, **k):
            for g in (1, -1): V = lids(V, s.E[g], du, dl, **k)
            return V
        if name == 'smile':
            V += G2(cn, (big, .013, .012), (-.0045, .0070, .0070)) + G2(m['cheek'] * [1, .72, 1] + [0, 0, -.008], (big, .015, .014), (.0030, .0024, .0064)) + G2(mo + [0, 0, .006], (.02, .014, .006), (-.0016, 0, .0030), up) + G2(mo - [0, 0, .006], (.02, .014, .006), (-.0016, 0, .0008), lo) + G2(cn + [0, .011, .006], (big, .0035, .010), (-.0014, 0, 0)) + G2(m['alar'], (big, .006, .006), (0, .0012, .0010)); V = lid(V, lambda a: 0 * a - .03, cos(.10))
        if name == 'worry':
            V += G2((.14, .014, ec[2] + .026), (big, .010, .010), (.0012, -.0022, .0062)) + G2((.13, .046, ec[2] + .022), (big, .012, .010), (0, 0, -.0012)) + G2(cn, (big, .008, .008), (-.001, -.0008, -.0024)) + G2((.15, 0, ec[2] + .03), (big, .0035, .012), (-.0005, 0, 0)) + G2(mo - [0, 0, .008], (.02, .012, .005), (.0006, 0, .0012), lo); V = lid(V, lambda a: .05 * sst(.2, -.7, a), cos(.03))
        if name == 'blink':
            for g in (1, -1): E = s.E[g]; close = lambda a, E=E: E.E(a, 'lo') * .72 + E.E(a, 'up') * .28; V = lids(V, E, lambda a, E=E: close(a) - E.E(a, 'up') - .03, lambda a, E=E: close(a) - E.E(a, 'lo'), .75, .035)
        if name == 'wide': V = lid(V, cos(.125), cos(-.035)); V += G2((.13, .032, ec[2] + .024), (big, .018, .010), (0, 0, .0022))
        if name == 'brow_down': V += G2((.14, .016, ec[2] + .020), (big, .012, .010), (.0010, -.0030, -.0050)) + G2((.13, .040, ec[2] + .022), (big, .014, .010), (0, -.0008, -.0032)) + G2((.15, .0055, ec[2] + .024), (big, .0022, .010), (-.0010, 0, 0)); V = lid(V, lambda a: -.09 * np.cos(a) - .04 * sst(.2, -.7, a), cos(.05))
        if name == 'brow_up': V += G2((.13, .030, ec[2] + .024), (big, .026, .011), (0, 0, .0058)) + G2((.13, .030, ec[2] + .050), (big, .03, .014), (0, 0, .0025)); V = lid(V, cos(.03), cos(0))
        if name == 'jaw_open': V = roty(V0, s.hinge, s.jaw * .25) + (s.jaw * -.003)[:, None] * [1, 0, 0] + G2(cn, (big, .010, .010), (-.002, -.0030, -.0010)) + G2(mo + [0, 0, .006], (.02, .016, .006), (0, 0, .0012), up)
        if name == 'press': V += G2(mo + [0, 0, .005], (.02, .017, .0045), (-.0022, 0, -.0016), up * (~s.inside)) + G2(mo - [0, 0, .006], (.02, .017, .0050), (-.0024, 0, .0022), lo * (~s.inside)) + G2(cn, (big, .007, .008), (-.0012, -.0010, -.0004)) + G2((mo[0], 0, mo[2] - .020), (.02, .014, .008), (.0010, 0, .0010))
        if name == 'sneer': V += G2(m['alar'] + [0, 0, .001], (big, .008, .010), (.0004, .0016, .0046)) + G2(mo + [0, .013, .006], (big, .010, .007), (.0005, .0008, .0050), up) + G2(cn + [0, .012, .014], (big, .005, .012), (-.0014, 0, .001)) + G2((.14, .012, ec[2] + .016), (big, .008, .008), (0, -.001, -.0020)); V = lid(V, cos(-.03), cos(.09))
        one = lambda c, sg, amt, w=1.: (gauss(V0, np.array(c), sg) * w * face)[:, None] * np.array(amt)          # one side only
        if name == 'asym':          # what no real face lacks: her left brow and lid, the right corner of the mouth, the nose do not do the same as the other side
            V += one((.13, .030, ec[2] + .024), (big, .016, .010), (0, 0, .0026)) + one((.14, -.016, ec[2] + .024), (big, .010, .010), (.0006, .0010, -.0014)) + one(cn * [1, -1, 1], (big, .010, .010), (-.0006, -.0010, -.0022)) + one(cn, (big, .010, .010), (0, .0004, .0009)) + one(m['alar'], (big, .007, .007), (0, .0004, .0010)); V = lids(V, s.E[-1], cos(-.045), cos(.03)); V = lids(V, s.E[1], cos(.02), cos(0))
        if name == 'gasp':          # lips drawn off the teeth, corners in and a little down, nostrils wide, cheeks long
            V += G2(mo + [0, .006, .006], (.02, .010, .006), (-.0004, 0, .0016), up * ~s.inside) + G2(mo - [0, 0, .006], (.02, .013, .007), (.0004, 0, -.0014), lo * ~s.inside) + G2(cn, (big, .009, .010), (.0010, -.0026, -.0008)) + G2(m['alar'], (big, .006, .006), (.0002, .0011, .0009)) + G2(cn + [0, .012, .010], (big, .007, .016), (-.0014, 0, 0)) + G2((mo[0], 0, mo[2] - .020), (.02, .014, .006), (-.0008, 0, .0006))
        if name == 'look_d': V = lid(V, cos(-.42), cos(-.10), span=.75, out=.02)
        if name == 'look_u': V = lid(V, cos(.16), cos(.10))
        return V
# ---------- eyes ----------
def eyeball(g, ri=.0063, n=96, rings=70):
    """Two shells round the gaze axis +X: inside with a sunk iris, outside the wet cornea. Returns points, faces, polar data (radius in iris radii, side y, z)"""
    A = np.concatenate([np.linspace(0, .62, 44), np.linspace(.66, 1.9, 22)]); ai = np.arcsin(ri / RE); out = []
    for shell in (0, 1):
        r = RE * np.sin(A); x = RE * np.cos(A); t = np.clip(1 - A / (ai * 1.12), 0, 1)
        if shell: x = x + .00012 + .0021 * (1 - (1 - t) ** 2) ** 1.25; r = r * 1.008
        else: k = r < ri; x = np.where(k, RE * np.cos(ai) - .0004 - .0009 * sst(ri, ri * .55, r), x)
        q = np.linspace(0, 2 * np.pi, n, endpoint=False); V = np.stack([np.repeat(x, n), np.outer(r, np.cos(q)).ravel(), np.outer(r, np.sin(q)).ravel()], 1); F = [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(len(A) - 1) for j in range(n)]; out.append((V, np.array(F), np.repeat(r / ri, n)))
    return out
def gaze(V, name, a=np.radians(35)):
    """Turned eyeball points (around the centre)"""
    c, s = np.cos(a), np.sin(a); x, y, z = V.T
    if name == 'look_l': return np.stack([x * c - y * s, x * s + y * c, z], 1)
    if name == 'look_r': return np.stack([x * c + y * s, -x * s + y * c, z], 1)
    if name == 'look_u': return np.stack([x * c - z * s, y, x * s + z * c], 1)
    if name == 'look_d': return np.stack([x * c + z * s, y, -x * s + z * c], 1)
# ---------- teeth ----------
def teeth(F):
    """Upper and lower row with gums. Returns list of (points, faces, tooth?1:0, upper?)"""
    x0 = F.m['mouth'][0] - .0105; z0 = F.zm + .0002; dn = F.P.get('teethdown', 0); out = []; W = [.0084, .0066, .0076, .0069, .0067, .0098], [.0053, .0058, .0066, .0068, .0070, .0102]; H = [.0102, .0090, .0098, .0085, .0080, .0074], [.0086, .0088, .0096, .0084, .0078, .0072]
    def arc(s, k): 
        a, b = (.0265, .040) if k == 0 else (.0245, .037); T = np.linspace(0, 1.45, 400); P = np.stack([b * (np.cos(T) - 1), a * np.sin(T) ** .92], 1); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); p = np.array([np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1])]); q = np.array([np.interp(s + 1e-4, L, P[:, 0]), np.interp(s + 1e-4, L, P[:, 1])]); d = unit(q - p); return p, d
    n, m = 14, 16; u = np.linspace(-np.pi / 2, np.pi / 2, n); v = np.linspace(0, 2 * np.pi, m, endpoint=False); pw = lambda x, e: np.sign(x) * np.abs(x) ** e
    for k in (0, 1):
        s = 0; sg = 1 if k == 0 else -1; xk = x0 - (0 if k == 0 else .0022)
        for w, h in zip(W[k], H[k]):
            c, d = arc(s + w / 2, k); s += w * (.985 if 'gap' not in F.P else F.P['gap']); e = np.array([-d[1], d[0]]); e = e if e[0] < 0 else -e; nrm = -e
            su = pw(np.sin(u), .55); cu = pw(np.cos(u), .35); X = np.outer(cu, pw(np.sin(v), .75)); Y = np.outer(cu, pw(np.cos(v), .55)); Z = np.repeat(su[:, None], m, 1); taper = 1 - F.P.get('taper', .16) * (Z * sg * .5 + .5); lx = X * .0030 * (1 - .35 * (1 - (Z * sg + 1) / 2)); ly = Y * w * .5 * taper; lz = Z * h * .5
            for g in (1, -1):
                P = np.stack([xk + c[0] + nrm[0] * lx + d[0] * ly, g * (c[1] + nrm[1] * lx + d[1] * ly), z0 + sg * (h * .5 - .0014) + lz + (-dn if k == 0 else -.0002 - .5 * dn)], -1).reshape(-1, 3); Fc = [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(n - 1) for j in range(m)]; out.append((P, Fc if g > 0 else [f[::-1] for f in Fc], 1, k == 0))
        S = np.linspace(-.043, .043, 61); prof = np.array([(.0002, .0072), (.0018, .0084), (.0026, .0105), (.0022, .014), (-.004, .017), (-.012, .017), (-.010, .008), (-.006, .0072)]); P = []
        for q in S: c, d = arc(abs(q), k); e = np.array([-d[1], d[0]]); e = e if e[0] < 0 else -e; g = 1 if q >= 0 else -1; bump = .0004 * np.cos(abs(q) / .0078 * 2 * np.pi); P += [[xk + c[0] - e[0] * a, g * (c[1] - e[1] * a), z0 + sg * (b + bump * (i < 2)) - dn * (1 if k == 0 else .5)] for i, (a, b) in enumerate(prof)]
        w = len(prof); out.append((np.array(P), [(i * w + j, (i + 1) * w + j, (i + 1) * w + (j + 1) % w, i * w + (j + 1) % w) for i in range(len(S) - 1) for j in range(w)], 0, k == 0))
    return out
# ---------- lashes and brows: strands (hairs, points, 3) ----------
def lashes(F, rng, upper=150, lower=70, length=.0078):
    """For each eye strands plus the lid angle data needed to move them; returns list of (S, which, g, a, e)"""
    out = []
    for g in (1, -1):
        E = F.E[g]
        for which, n, L in (('up', upper, length), ('lo', lower, length * .58)):
            a = np.sort(rng.uniform(-.78, 1.02, n)); clump = np.round(a * 11) / 11; a = a + (clump - a) * .25; e = E.E(a, which); sg = 1 if which == 'up' else -1; Lk = L * (.55 + .45 * sst(-.9, .5, a)) * rng.uniform(.75, 1.1, n); r0 = RE + .0014; e0 = e + sg * .015; fan = a * .55 + (clump - a) * 1.5 + rng.normal(0, .05, n); t = np.linspace(0, 1, 7); S = np.zeros((n, 7, 3)); p = np.stack([r0 * np.cos(e0) * np.cos(a), r0 * np.cos(e0) * np.sin(a), r0 * np.sin(e0)], 1); ang = np.where(which == 'up', -.35, .15) + e * .5
            for i in range(7):
                S[:, i] = p; ang2 = ang + (1.35 if which == 'up' else -.75) * t[i]; step = Lk / 6; p = p + step[:, None] * np.stack([np.cos(ang2) * np.cos(a + fan * .6), np.cos(ang2) * np.sin(a + fan * .6), np.sin(ang2)], 1)
            out.append((S * [1, g, 1] + E.C, which, g, a, e))
    return out
def brows(F, rng, P, n=420):
    """Brow hairs on the surface: P['brow'] = list of (y, z above the eye) from nose to temple"""
    pts = np.array(P['brow']); out = []; V, N = F.V, F.N; ix = np.nonzero((V[:, 0] > .05) & (V[:, 2] > EYE[2] + .003) & (V[:, 2] < EYE[2] + .05) & (np.abs(V[:, 1]) < .075))[0]
    u = rng.beta(1.25, 1.35, n); w = P['browwidth']; k = len(pts) - 1
    for g in (1, -1):
        cx, cz = np.polyfit(range(k + 1), pts[:, 0], 3), np.polyfit(range(k + 1), pts[:, 1], 3); y = np.polyval(cx, u * k); z = np.polyval(cz, u * k); dy = np.polyval(cx, u * k + .05) - y + 1e-6; dz = np.polyval(cz, u * k + .05) - z; v = rng.normal(0, .42, n).clip(-1, 1); half = w * np.interp(u, [0, .15, .55, 1], [.75 * P.get('browthin', 1.), 1 - .35 * (1 - P.get('browthin', 1.)), .8, .25]); th = np.arctan2(dz, dy) + np.interp(u, [0, .2, .6, 1], [1.25, .55, .15, -.05]) - v * np.interp(u, [0, .3, 1], [.1, .5, .3]) + rng.normal(0, .12, n); L = np.interp(u, [0, .3, 1], [.0060, .0085, .0060]) * rng.uniform(.7, 1.1, n); S = np.zeros((n, 5, 3)); t = np.linspace(0, 1, 5)
        for i in range(5):
            yy = y + np.cos(th) * L * t[i]; zz = z + v * half + np.sin(th) * L * t[i] - .25 * L * t[i] ** 2 * v; Q = np.stack([yy * g, zz + EYE[2]], 1); d = ((V[ix][None, :, 1:] - Q[:, None]) ** 2).sum(-1); j = np.argpartition(d, 4, axis=1)[:, :4]; wj = 1 / (np.take_along_axis(d, j, 1) + 1e-7); wj /= wj.sum(1, keepdims=True); X = (V[ix][j, 0] * wj).sum(1); S[:, i] = np.stack([X, Q[:, 0], Q[:, 1]], 1) + (N[ix][j] * wj[..., None]).sum(1) * (.0002 + .0014 * np.sin(np.pi * .8 * t[i]))
        out.append((S, g))
    return out
