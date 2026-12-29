"""Thousands of people: a few hundred modelled voices (glottal pulses, moving formants, breath), hands and whistles, layered by the thousand"""
from fx_core import *

def who(rng):
    """(pitch of speech, size of the mouth) of a man, woman or child"""
    k = rng.random(); return (rng.uniform(95, 150), rng.uniform(.95, 1.04)) if k < .52 else (rng.uniform(175, 245), rng.uniform(1.12, 1.2)) if k < .88 else (rng.uniform(260, 340), rng.uniform(1.27, 1.4))
def shout(rng, kind='cheer'):
    f, sc = who(rng); u = f < 160
    if kind == 'cheer': word = rng.choice(['iAa', 'eei', 'uu', 'uaei', 'ae', 'aa', 'oo', 'aei', 'ea', 'xa', 'io']); d = rng.uniform(.5, 1.7); pk = rng.uniform(1.9, 3.1) if u else rng.uniform(1.5, 2.4); c = [1, pk, pk * rng.uniform(.8, 1.05), pk * rng.uniform(.5, .8)]; at = [0, rng.uniform(.15, .4), rng.uniform(.5, .75), 1]
    elif kind == 'roar': word = rng.choice(['aa', 'xa', 'Aa', 'oa']); d = rng.uniform(1.2, 2.6); pk = rng.uniform(2., 3.2) if u else rng.uniform(1.7, 2.5); c = [pk * .7, pk, pk * .95, pk * .7]; at = [0, .15, .75, 1]
    elif kind == 'groan': word = rng.choice(['o', 'oo', 'au', 'ou', 'x']); d = rng.uniform(.8, 1.7); pk = rng.uniform(1.3, 1.9); c = [pk * .95, pk, pk * .75, pk * .55]; at = [0, .15, .55, 1]
    elif kind == 'ooh': word = rng.choice(['o', 'u', 'ou']); d = rng.uniform(.5, 1.1); pk = rng.uniform(1.4, 2.1); c = [pk * .8, pk * 1.1, pk, pk * .8]; at = [0, .3, .7, 1]
    elif kind == 'call': word = rng.choice(['ei', 'oa', 'aio', 'iAa', 'oi']); d = rng.uniform(.35, .9); pk = rng.uniform(1.6, 2.4); c = [pk * .85, pk, pk * 1.05, pk * .6]; at = [0, .2, .6, 1]
    elif kind == 'rise': word = rng.choice(['oa', 'ua', 'oA', 'uoa', 'xa']); d = rng.uniform(.6, 1.15); pk = rng.uniform(1.9, 2.8) if u else rng.uniform(1.5, 2.2); c = [pk * .55, pk * .68, pk * .95, pk * 1.08]; at = [0, .35, .85, 1]          # a shout that climbs with the flying sword
    m = int(d * 200); g = np.linspace(0, 1, m); effort = pk / 2.2; f0 = f * np.interp(g, at, c) * (1 + .018 * np.sin(2 * np.pi * rng.uniform(4.5, 6.5) * g * d + rng.uniform(0, 6))); F = path(word, m, sc); F[:, 0] *= 1 + .16 * effort; F = np.maximum(F, np.stack([f0 * 1.02, f0 * 1.5, F[:, 2], F[:, 3], F[:, 4]], 1)) if kind != 'groan' else F
    amp = np.interp(g, [0, rng.uniform(.05, .14), rng.uniform(.55, .8), 1], [0, 1, rng.uniform(.6, 1), 0]); q = dict(cheer=(.22, .22, .85), roar=(.35, .45, .75), groan=(.3, .15, 1.45), ooh=(.3, .1, 1.35), call=(.15, .15, .95), rise=(.3, .15, 1.05))[kind]
    if kind == 'rise': amp = np.interp(g, [0, .1, .5, .9, 1], [0, .25, .5, 1, 0])
    return nrms(voice(f0, F, amp, rng, q[0] * rng.uniform(.6, 1.5), q[1] * rng.uniform(.4, 1.6), q[2] * rng.uniform(.9, 1.2), .014))
def talk(rng, d=2.4):
    """Somebody talking: syllables, 4 to 6 a second, with closures, hisses and pauses; no words"""
    f, sc = who(rng); f *= 1.25; m = int(d * 200); g = np.arange(m) / 200; t = rng.uniform(0, .3); amp = np.zeros(m); F = np.tile(np.array(VOWEL['x']) * sc, (m, 1)); hiss = []; keys = [(0, VOWEL['x'])]
    while t < d - .2:
        L = rng.uniform(.11, .26); amp += np.interp(g, [t, t + .025, t + L * .6, t + L], [0, 1, .8, 0]) * rng.uniform(.5, 1); keys.append((t + L * .4, VOWEL[rng.choice(list('aoeiuAx'))])); t += L * rng.uniform(1., 1.25)
        if rng.random() < .3: hiss.append(t); t += .06
        if rng.random() < .14: t += rng.uniform(.2, .6)
    for k in range(5): F[:, k] = np.interp(g, [q[0] for q in keys], [q[1][k] for q in keys]) * sc
    f0 = f * (1.12 - .2 * (g / d)) * (1 + .1 * C.noise(g, int(rng.integers(1e6)), 1.6)); x = nrms(voice(f0, F, amp, rng, .1, .08, 1.25, .01))
    for h in hiss: n = norm(bp(rng.normal(size=sec(.07)), 2800 * sc, 7500, 1) * np.hanning(sec(.07))) * .1; x = add(x, n, h)
    return x
def gasp_in(rng):
    """Breath drawn in sharply"""
    f, sc = who(rng); d = rng.uniform(.3, .6); return nrms(breath(d, np.array(VOWEL[rng.choice(list('axA'))]) * sc * 1.08, [(0, 0), (d * .55, 1), (d * .8, .8), (d, 0)], rng, 500, 8000))
def clapper(rng, d=2.2):
    """One pair of hands: cupped or flat, each clap a little different"""
    x = np.zeros(sec(d + .1)); c = np.exp(rng.uniform(np.log(750), np.log(2300))); r = rng.uniform(3., 5.2); t = rng.uniform(0, .25)
    while t < d - .05: n = rng.normal(size=sec(.05)); e = np.exp(-tt(.05) / rng.uniform(.0035, .008)); y = bp(n * e, c * .62, min(9000, c * 2.1), 1) + .35 * lp(n * e, 500); y = norm(y) * rng.uniform(.6, 1); i = sec(t); x[i:i + len(y)] += y; t += rng.normal(1, .07) / r
    return nrms(x, .06)
def whistle(rng):
    d = rng.uniform(.35, 1.); m = int(d * 200); g = np.linspace(0, 1, m); a = rng.uniform(1500, 2300); k = rng.random(); f = a * (np.interp(g, [0, .3, .6, 1], [1, 1.5, 1.45, .95]) if k < .5 else np.interp(g, [0, .25, .4, .75, 1], [1.1, 1.25, .95, 1.7, 1.5])) * (1 + .012 * rng.normal(size=m).cumsum() / np.sqrt(np.arange(1, m + 1))); t = tt(m / 200); q = np.interp(t, np.arange(m) / 200, f); ph = 2 * np.pi * np.cumsum(q) / SR; x = np.sin(ph) + .08 * np.sin(2 * ph); air = rng.normal(size=len(t)); air = bp(air, a * .8, a * 2.2, 1); return nrms(fade((x + norm(air) * .3) * (1 + .15 * lp(rng.normal(size=len(t)), 60) * 8), .03, .08) * np.interp(t, [0, .05, m / 200 * .8, m / 200], [0, 1, .8, 0]), .07)
SPEC = dict(cheer=(130, lambda r: shout(r, 'cheer')), roar=(70, lambda r: shout(r, 'roar')), groan=(80, lambda r: shout(r, 'groan')), ooh=(40, lambda r: shout(r, 'ooh')), call=(40, lambda r: shout(r, 'call')), talk=(56, talk), gasp=(40, gasp_in), clap=(44, clapper), whistle=(16, whistle), zrise=(48, lambda r: shout(r, 'rise')))

# what the crowd does: (time, how many start per second, how loud each is). f = fall, h = hits: moved with the events
def score(T):
    a, b, f, c, z = T['hit1'], T['hit2'], T['fall'], T['catch'], T['clang']; th = T['throw']; l = T['land']
    return dict(
        zrise=[(0, 0, 0), (th - .3, 0, .3), (th - .15, 40, .45), (th, 80, .6), (c - .6, 120, .95), (c - .2, 130, 1.25), (c - .1, 0, 1.), (60, 0, 0)],                 # everybody sees the sword fly
        talk=[(0, 22, .8), (3.3, 22, .8), (5.5, 26, 1), (8.4, 24, .7), (11, 20, .45), (14, 24, .6), (17.5, 12, .6), (19, 2, .4), (a, 0, .2), (28.6, 4, .5), (31, 20, .75), (33.3, 26, .8), (35, 26, .65), (36.6, 20, .45), (36.95, 5, .22), (37.9, 4, .2), (38.1, 0, .2), (f, 0, .3), (f + 1.4, 10, .7), (46.45, 34, 1.2), (46.9, 44, 1.6), (49, 26, .85), (51.3, 22, .6), (53.7, 14, .5), (54.8, 4, .25), (c, 0, .2), (60, 0, 0)],
        cheer=[(0, 26, .55), (2.6, 34, .6), (3.2, 80, .9), (3.4, 170, 1.15), (4.7, 150, 1.05), (5.1, 30, .55), (7, 9, .4), (8.4, 6, .3), (11, 2, .2), (14, 9, .35), (16, 26, .55), (17.3, 90, .9), (17.7, 230, 1.25), (18.7, 240, 1.3), (19.4, 200, 1.1), (20.8, 120, .75), (22, 90, .6), (23.8, 90, .5), (a - .1, 90, .6), (a, 0, .3), (27.7, 4, .3), (28.1, 110, .85), (29.5, 120, .8), (31, 50, .6), (33.2, 16, .45), (34, 2, .3), (37.9, 0, .2), (38.05, 170, 1.05), (39.5, 190, 1.05), (39.7, 70, .5), (b - .1, 60, .5), (b, 0, .2), (c + .02, 0, .5), (c + .1, 150, 1.), (c + .35, 320, 1.6), (57.1, 210, 1.1), (57.55, 60, .7), (z - 1.05, 6, .4), (z - .8, 0, .2), (60, 0, 0)],
        roar=[(0, 7, .5), (3.2, 12, .6), (3.5, 45, 1), (4.7, 40, .9), (5.3, 0, .4), (16.4, 0, .4), (17.3, 30, .8), (17.7, 90, 1.25), (18.8, 90, 1.3), (20.8, 50, .8), (23.8, 40, .6), (a, 0, .2), (28, 0, .3), (28.3, 28, .7), (30, 20, .6), (31.5, 3, .4), (37.95, 0, .2), (38.1, 75, 1.05), (39.6, 80, 1.05), (39.8, 25, .5), (b, 0, .2), (c + .04, 0, .4), (c + .15, 60, 1), (c + .4, 130, 1.55), (57., 70, 1.1), (57.5, 12, .6), (z - 1.1, 0, .2), (60, 0, 0)],
        groan=[(0, 0, 0), (a + .2, 0, .5), (a + .3, 36, .7), (a + .8, 4, .5), (a + 1, 0, .4), (f + .12, 0, .6), (f + .18, 140, 1.3), (f + .7, 90, 1.15), (f + 1.5, 10, .6), (48, 3, .4), (51, 2, .4), (53, 0, 0), (60, 0, 0)],
        ooh=[(0, 0, 0), (13.4, 0, .4), (13.5, 10, .4), (13.9, 0, .3), (a + .1, 0, .6), (a + .16, 90, 1.), (a + .5, 0, .6), (b + .1, 0, .7), (b + .16, 110, 1.), (b + .5, 0, .5), (l - .05, 0, .4), (l + .12, 30, .65), (l + .5, 0, .4), (th - .1, 0, .4), (th + .06, 30, .65), (55.3, 8, .5), (c - .1, 0, .4), (60, 0, 0)],
        call=[(0, 3, .7), (3, 4, .8), (5, 2, .5), (8.4, .7, .4), (11, .3, .3), (15, 2, .5), (18, 7, 1), (20, 3, .6), (25.5, 0, .4), (28.5, 5, .8), (31, 6, .9), (33, 3, .7), (35, .6, .4), (36.7, 0, .2), (38.1, 5, .8), (40, 0, .4), (46.8, 0, .4), (47.4, 2.2, .7), (51, 1.4, .6), (53.7, .8, .5), (54.7, 0, .3), (c + .2, 7, 1.), (57.4, 2, .8), (z - 1., 0, .2), (60, 0, 0)],
        gasp=[(0, 0, 0), (a + .06, 0, .7), (a + .1, 160, 1.1), (a + .3, 0, .6), (b + .06, 0, .7), (b + .1, 200, 1.2), (b + .32, 0, .6), (f, 0, .5), (f + .05, 40, .7), (f + .2, 0, .6), (45.3, 0, .5), (45.42, 90, .9), (45.7, 10, .5), (46.45, 0, .4), (th - .04, 0, .5), (th + .03, 50, .6), (55, 0, .4), (z - .72, 0, .4), (z - .62, 70, .6), (z - .5, 0, .4), (60, 0, 0)],
        clap=[(0, 14, .7), (3.2, 30, .9), (3.4, 110, 1.4), (4.8, 80, 1.1), (5.3, 14, .7), (7, 5, .5), (8.4, 2, .3), (14, 2, .4), (17.4, 50, 1), (17.7, 110, 1.3), (19, 100, 1.2), (21, 40, .7), (a - .4, 10, .4), (a, 0, .3), (28.1, 60, .9), (28.7, 170, 1.4), (31, 100, 1.1), (33, 30, .7), (34, 2, .4), (37.9, 0, 0), (38.2, 40, .9), (39.5, 30, .8), (40, 0, .4), (c + .3, 0, .6), (c + .6, 90, 1.3), (57., 50, 1), (57.3, 4, .7), (57.5, 0, 0), (60, 0, 0)],
        whistle=[(0, .8, .5), (3.3, 5, 1), (4.7, 3, .8), (5.2, 0, .5), (17.3, 2, .8), (18.9, 6, 1), (20, 2, .7), (22, 0, .5), (28.3, 1, .7), (29, 4, .9), (32.5, 1.6, .8), (33.5, 0, .4), (38, 1, .7), (39.5, 3, .8), (40, 0, .4), (c + .3, 1, .7), (c + .6, 6, 1.), (57.2, 1, .7), (57.4, 0, .4), (60, 0, 0)])
def voices(kind):
    """The modelled people, kept on disk (they do not depend on the film): per person 5 slightly different speeds in 3 distances"""
    import hashlib, inspect
    import fx_core
    src = ''.join(inspect.getsource(f) for f in (who, shout, talk, gasp_in, clapper, whistle, path, voice, breath, shaped, tract)) + str(SPEC[kind][0]); f = f'{ROOT}/work/sound/bank/{kind}_{hashlib.md5(src.encode()).hexdigest()[:10]}.npz'
    if not os.path.exists(f):
        rng = np.random.default_rng(900 + sorted(SPEC).index(kind)); n, make = SPEC[kind]; out = {}
        for i in range(n):
            x = make(rng)
            for j in range(5): y = rate(x, (.88, .94, 1., 1.06, 1.13)[j] * rng.uniform(.985, 1.015)); out[f'{i}_{j}_0'] = y.astype(np.float32); out[f'{i}_{j}_1'] = lp(y, 6000, 1).astype(np.float32); out[f'{i}_{j}_2'] = lp(y, 2600, 1).astype(np.float32)
        os.makedirs(os.path.dirname(f), exist_ok=True); np.savez(f + '.new.npz', **out); os.replace(f + '.new.npz', f)
    q = np.load(f); return {k: q[k] for k in q.files}
def layer(kind):
    rng = np.random.default_rng(950 + sorted(SPEC).index(kind)); n = SPEC[kind][0]; T = moments(); pts = score(T)[kind]; pts = sorted(pts, key=lambda p: p[0]); g = np.arange(0, DUR, .01); bank = voices(kind); L = {k: Bus() for k in ('in', 'mid', 'far')}
    swell = np.interp(g, np.arange(0, 61, .45), np.exp(rng.normal(0, .3, 136))); dens = curve(g, pts) * (swell if kind in ('cheer', 'roar', 'clap', 'call') else 1); lev = curve(g, [(p[0], p[2]) for p in pts]); more = 1 if kind in ('talk', 'whistle', 'call') else 1.3; num = rng.poisson(dens * .01 * more)
    for i in np.nonzero(num)[0]:
        for _ in range(num[i]):
            k = f'{rng.integers(n)}_{rng.integers(5)}_'; z = rng.random(); pan = rng.uniform(-1, 1); t = g[i] + rng.random() * .01; a = lev[i] * rng.lognormal(0, .45)
            # one voice in twenty-five sits near us; the others melt together
            if z < (.5 if kind in ('call', 'whistle') else .05): L['in'].put(bank[k + '0'], t, a * (.8 if kind in ('call', 'whistle') else 1.25), pan)
            elif z < .35: L['mid'].put(bank[k + '1'], t, a * .3, pan)
            else: x = bank[k + '2']; L['far'].put(x, t, a * .13, pan); L['far'].put(x, t + rng.uniform(.012, .05), a * .1, -pan + rng.uniform(-.4, .4))
    dry = L['in'].x + L['mid'].x + L['far'].x; return dry + outdoors(L['in'].x * .22 + L['mid'].x * .45 + L['far'].x * .8, 1.) - (L['in'].x * .22 + L['mid'].x * .45 + L['far'].x * .8)
if __name__ == '__main__': k = sys.argv[1]; save('c_' + k, layer(k))
