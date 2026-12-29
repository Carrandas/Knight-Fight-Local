"""Wind, banners, trumpets, drums, and the people of the story: breath, heart, laugh, groan, cries, the princess"""
from fx_core import *

def wind():
    rng = np.random.default_rng(1201); b = np.zeros((N + SR * 4, 2)); g = np.arange(0, 64.2, .05)
    for c in (0, 1):
        gust = np.clip(.55 + .32 * C.noise(g, 31, .22) + .2 * C.noise(g, 33 + c, .6), .08, 1.4); f0 = 230 + 260 * gust; res = 520 + 230 * C.noise(g, 44 + c, .35)
        b[:, c] = shaped(64, lambda T, q: np.interp(T[:, 0], g, gust)[:, None] ** 1.6 * (1 / (1 + (q / np.interp(T[:, 0], g, f0)[:, None]) ** 2) + .1 * np.exp(-((q - np.interp(T[:, 0], g, res)[:, None]) / 90) ** 2) + .05 * np.exp(-((np.log(q + 1) - np.log(3300)) / .6) ** 2)) * (q > 70), rng, 4096)[:len(b)]                                          # body, a pole that hums a little, leaves of the wood
    lev = curve(np.arange(len(b)) / SR, [(0, .8), (4, .6), (8.4, .8), (9, 1.1), (11, .9), (17, .6), (19, .5), (36.6, .7), (36.9, 1.5), (37.9, 1.5), (38.1, .5), (46, .9), (55, .9), (60, .8)]); b = nrms(b, .1) * lev[:, None]
    # air rushing past at the gallop: 11, 12, 20, 21
    for n, a in ((10, .5), (11, 2.6), (12, 1.8), (20, 2.6), (21, 1.6), (22, 1.6)):
        d = ENDS[n] - STARTS[n]; fl = rng.uniform(5, 8)
        for c in (0, 1): x = nrms(shaped(d, lambda T, q: 1 / (1 + (q / 420) ** 1.5) * (.7 + .3 * np.sin(2 * np.pi * (fl + c) * T + 3 * np.sin(4 * T))) * (q > 90), rng, 2048), .1); b[sec(STARTS[n]):sec(STARTS[n]) + len(x), c] += fade(x, .02, .02) * a
    return b
def flap(rng, d=.5):
    """Heavy cloth cracking in the wind: a travelling fold ends in a snap"""
    n = rng.integers(2, 6); x = np.zeros(sec(d + .3)); t = rng.uniform(0, .05)
    for k in range(n):
        c = rng.uniform(260, 800); y = shaped(.16, lambda T, q: np.exp(-((np.log(q + 1) - np.log(c)) / .9) ** 2) * (np.minimum(1, T / .012) * np.exp(-T / rng.uniform(.018, .04))), rng, 512); y = norm(y) * rng.uniform(.4, 1); x = add(x, y, t)
        if rng.random() < .4: s = rng.normal(size=sec(.012)) * np.exp(-tt(.012) / .0018); x = add(x, bp(s, 900, 6000, 1) * .5, t + .008)
        t += rng.uniform(.06, .15)
    return norm(x)
def banners():
    rng = np.random.default_rng(1301); b = Bus(); fl = [flap(rng) for _ in range(26)]; t = .1
    while t < 58.7:
        g = .35 + .3 * float(C.noise(t, 31, .22)); lonely = 36.75 < t < 37.95; near = t < 3.4 or lonely; b.put(lp(fl[int(rng.integers(26))], 9000 if near else 3200, 1), t, max(.05, g) * rng.exponential(.7) * (1.4 if near else .55), rng.uniform(-.9, .9) if not lonely else .35); t += rng.exponential(.22 if near and not lonely else .42 if not lonely else .3)
    return outdoors(b.x, .3)
def trumpet(note, midi, want, dur, vel='v3', kind='sus'):
    """One recorded trumpet note, moved to the wanted pitch"""
    x = raw(f'Brass/Trumpet/{kind}/Sum_SHTrumpet_{kind}_{note}_{vel}_rr1.wav'); i = int(np.argmax(np.abs(x) > .06 * np.abs(x).max())); x = rate(x[max(0, i - 200):], 2 ** ((want - midi) / 12))[:sec(dur)]; return fade(nrms(x), .004, min(.12, dur * .4))
def calls():
    b = Bus(); rng = np.random.default_rng(1401)
    def play(t, notes, g, pan, top):                               # natural trumpets: only tones of the open fifth and fourth
        for d, m, L in notes:
            near = min([('F3', 65), ('A#3', 70), ('D4', 74), ('F4', 77), ('A4', 81)], key=lambda q: abs(q[1] - m))
            for k in range(3): b.put(lp(trumpet(*near, m + rng.normal(0, .06), L), top, 1), t + d + abs(rng.normal(0, .012)), g * rng.uniform(.8, 1.1), pan + rng.uniform(-.15, .15))
    play(1.95, [(0, 74, .12), (.14, 74, .1), (.26, 74, .12), (.4, 79, .8)], .15, .5, 1700); play(17.9, [(0, 74, .1), (.13, 74, .95)], .2, -.45, 4200)     # the score (in G) has its own trumpets: the same tones, far off
    # drums among the crowd (8)
    for k, t in enumerate(np.arange(17.62, 19.6, .29)): b.put(sample(DRUM + 'tenor/tenor_lower/tenor_' + ('ff_1', 'f_1', 'ff_2', 'f_2')[k % 4] + '.wav', .8, dur=.6, top=2600), t + rng.normal(0, .006), .3 * (1 if k % 2 == 0 else .65), .55)
    return outdoors(b.x, .7)

# ---------- people ----------
HELM = np.array((390, 780, 1650, 2700, 3900))
def in_helmet(x):
    """The hollow of a closed helmet around the mouth: some resonances, and short echoes from the steel"""
    y = x + .55 * bp(x, 330, 480, 1) * 2 + .4 * bp(x, 900, 1250, 1) * 1.5; k = sec(.00085); z = y.copy()
    for m, g in [(1, .45), (2, -.25), (3, .18)]: z[m * k:] += g * y[:-m * k]
    return z
def puff(rng, d, out=True, tense=1.):
    F = HELM * (1. if out else 1.18) * rng.uniform(.95, 1.05); return nrms(breath(d, F, [(0, 0), (d * (.12 if out else .45), 1), (d * .6, .7 if out else .9), (d, 0)], rng, 200 if out else 500, 5500 if out else 7500), .1) * tense
def heart(rng, t, slow=1.):
    """lub and dub, felt more than heard"""
    x = np.zeros(sec(.6 * slow))
    for at, f, g, d in [(0, 52, 1., .05), (.17 * slow, 68, .6, .035)]:
        q = tt(.32); y = np.sin(2 * np.pi * np.cumsum(f * (.8 + .5 * np.exp(-q / .02))) / SR) * np.exp(-q / (d * slow)) * np.minimum(1, q / .006); y = y + .25 * np.sin(4 * np.pi * np.cumsum(f * (.8 + .5 * np.exp(-q / .02))) / SR) * np.exp(-q / .03); x = add(x, y * g, at)
    return lp(x, 260)
def person(word, f0, amp, d, scale, rng, br=.2, rough=.2, tilt=1.1):
    m = int(d * 200); g = np.linspace(0, d, m); return norm(voice(curve(g, f0), path(word, m, scale), curve(g, amp), rng, br, rough, tilt))
def people():
    T = moments(); rng = np.random.default_rng(1501); b = Bus(); p = b.put
    def br(n, who, default): return [e['T'] for e in ev('breath', n) if (e.get('actor') or e.get('who')) == who] or default          # when a breath is seen
    def pant(ts, g, pan=0., d=.42, deep=1.):                                                                    # out of breath: pushed out at the moment that is seen, drawn in again right after
        for i, t in enumerate(ts):
            p(in_helmet(puff(rng, d * rng.uniform(.9, 1.1))), t - .04, g * rng.uniform(.85, 1.1), pan); p(in_helmet(puff(rng, d * .85, False)), t + d * .95, g * .62, pan)
    for t, d, g in [(4.95, .4, .05)] + [(e['T'] - .2, .45, .13 * e.get('strength', .6)) for e in ev('cloth', 3)] + [(7.9, .3, .05)]:                 # silk through fingers, pulled tight
        x = shaped(d, lambda T, q: np.exp(-((np.log(q + 1) - np.log(3800 + 1500 * T / d)) / .55) ** 2) * np.clip(np.sin(np.pi * T / d), 0, None) ** .7, rng, 512); j = np.arange(0, len(x) + 240, 240); p(norm(x * (.3 + rng.random(len(j))[np.arange(len(x)) // 240])), t, g, -.15)
    o = br(4, 'white', [10.1])[-1]; p(puff(rng, .75, False), o - .8, .22); p(puff(rng, 1.0 if o < 10.3 else .75), o, .3)                                                    # White, one calm breath (4)
    p(lp(person('x', [(0, 62), (1, 55)], [(0, 0), (.3, 1), (1.2, .7), (1.6, 0)], 1.6, .86, rng, .3, .6, 1.5), 700), 11.9, .05)                         # the dark one, a low rumble in the chest (5)
    p(in_helmet(puff(rng, .42)), br(6, 'white', [14.9])[0] - .06, .3, .05)                                                                              # breathes out before the visor falls (6)
    def helmet(t0, t1, every, g, tense):                                                                                      # breath in the closed helmet
        t = t0
        while t < t1: d = every * rng.uniform(.4, .46); p(in_helmet(puff(rng, d, False)), t, g * .75 * tense, .03); p(in_helmet(puff(rng, every * .5)), t + d + .02, g * tense, -.03); t += every * rng.uniform(.95, 1.05)
    helmet(23.8, T['hit1'] - .25, .62, .62, 1.); helmet(39.6, 41.6, .5, .8, 1.05); pant(br(14, 'white', [28.3, 29.1]), .34, 0., .45)
    for t in br(17, 'white', [33.4, 34.2]): p(puff(rng, .5), t - .03, .2); p(puff(rng, .45, False), t + .48, .13)      # out of breath, visor up (16, 17)
    [p(puff(rng, .55), t, .1, .4) for t in br(16, 'white', [31.2, 32.15])]
    # the slow world after a hit: one long breath knocked out, the heart
    for name, end in [('hit1', ENDS[13]), ('hit2', ENDS[23])]:
        h = T[name]; p(lp(in_helmet(person('xx', [(0, 150), (.3, 105)], [(0, 0), (.03, 1), (.3, 0)], .32, 1., rng, .9, .4, 1.4)), 1400), h + .05, .25); p(rate(in_helmet(puff(rng, .8, False)), .8), h + .75, .2); p(rate(in_helmet(puff(rng, .9)), .75), h + 1.55, .22)
        for k, t in enumerate(np.arange(h + .5, end - .1, .56)): p(heart(rng, t, 1.25), t, .45)
    for t in np.arange(39.62, T['hit2'] - .1, .345): p(heart(rng, t), t, .8 if t < 40.7 else .55)                    # racing heart (21, 22)
    # the dark one: a short low laugh (18), steps and settling breath (26)
    for k, (t, f, g) in enumerate([(STARTS[18] + q, f, g) for q, f, g in ((.85, 92, .7), (1.02, 86, 1.), (1.185, 80, .8), (1.35, 74, .45))]): p(person('xo', [(0, f * 1.1), (.15, f * .85)], [(0, 0), (.025, 1), (.09, .5), (.16, 0)], .17, .85, rng, .75, .65, 1.25), t, .3 * g, -.03)
    pant([t for t in br(26, 'dark', [50.9]) if t > T['land']], .2, .4, .5); pant([t for t in br(26, 'white', []) if t < ENDS[26] - .5], .1, -.35, .45)
    p(in_helmet(person('xo', [(0, 105), (.12, 88), (.3, 70)], [(0, 0), (.02, 1), (.12, .7), (.3, 0)], .3, .86, rng, .7, .7, 1.3)), T['land'] + .03, .3, .4)                 # the landing presses a grunt out of him
    f = T['fall']; p(in_helmet(person('xx', [(0, 165), (.22, 98)], [(0, 0), (.02, 1), (.22, 0)], .24, 1., rng, .9, .5, 1.3)), f + .02, .4, 0); pant([t for t in br(24, 'white', [45.4]) if t < ENDS[24] - .3], .16, 0, .5)          # the air is knocked out of him (24)
    # White wakes: the wind comes back, he groans, pushes himself up and pants (27)
    q = br(27, 'white', [51.37, 52.0, 52.5, 53.0, 53.5]); push = times('step', 27, 'white', [51.62, 51.83])[-1]
    p(lp(person('xu', [(0, 118), (.25, 132), (.6, 96)], [(0, 0), (.08, .8), (.35, 1), (.62, 0)], .64, 1., rng, .55, .5, 1.35), 2600), q[0], .3, -.05); p(in_helmet(person('xo', [(0, 112), (.2, 140), (.42, 104)], [(0, 0), (.06, .7), (.22, 1), (.42, 0)], .44, 1., rng, .6, .6, 1.3)), push + .02, .24, -.05); pant(q[1:], .3, 0, .3)
    # the princess: relief (15), gasp (25), a short cry as she throws (28)
    L = np.array(VOWEL['x']) * 1.17; p(breath(.9, L, [(0, 0), (.15, 1), (.5, .5), (.9, 0)], rng, 500, 8000) * 6, br(15, 'lady', [30.05])[0] - .05, .035, -.1); g = nrms(breath(.42, np.array(VOWEL['a']) * 1.18, [(0, 0), (.13, 1), (.3, .8), (.42, 0)], rng, 700, 7500)); q = br(25, 'lady', [46.6])[0]; p(g, q - .05, .6); p(person('a', [(0, 330), (.1, 390), (.2, 370)], [(0, 0), (.03, .3), (.12, .5), (.2, 0)], .21, 1.18, rng, 1.2, .1, 1.5), q - .03, .05); g0 = T['grab']; p(puff(rng, .28, False), g0 - .3, .14, -.1); p(person('xe', [(0, 290), (.1, 340), (.24, 270)], [(0, 0), (.03, .8), (.12, 1), (.25, 0)], .26, 1.18, rng, .6, .4, 1.2), g0 - .01, .13, -.05); p(puff(rng, .3, False), T['cry'] - .4, .13, -.05); th = T['throw']            # breath, tug, breath, cry
    p(person('xAa', [(0, 300), (.12, 470), (.26, 520), (.42, 380)], [(0, 0), (.05, .7), (.2, 1), (.42, 0)], .44, 1.17, rng, .45, .3, .95), T['cry'] - .06, .2, 0)
    for e in ev('cloth'):                                                                             # gowns and cloaks that are thrown about (25 to 28)
        if e['n'] in (25, 26, 28): x = shaped(.3, lambda T, q: np.exp(-((np.log(q + 1) - np.log(1500)) / .8) ** 2) * np.sin(np.pi * np.clip(T / .3, 0, 1)), rng, 512); p(norm(x), e['T'] - .1, .09 * e.get('strength', .5), 0)
    # White rises with a hoarse shout of effort (29); two short battle cries that run right into the blow, after a breath drawn in with the swords up (30)
    q = times('shout', 29, 'white', [56.3])[0]; p(in_helmet(person('xA', [(0, 150), (.15, 215), (.34, 170)], [(0, 0), (.04, .8), (.16, 1), (.34, 0)], .36, 1.02, rng, .4, .5, 1.)), q - .05, .2, -.1)
    c = T['clang']; pant([t for t in br(30, 'dark', []) if t < c - .8], .16, .4, .4); pant([t for t in br(30, 'white', []) if t < c - .8], .12, -.35, .35)
    w, d = (min(times('shout', 30, k, [c - .25])[0] - .1, c - .3) for k in ('white', 'dark')); p(in_helmet(puff(rng, .34, False)), w - .36, .2, -.35); p(in_helmet(puff(rng, .38, False)), d - .4, .24, .35); w = c - w; d = c - d
    p(in_helmet(person('Aaa', [(0, 175), (w * .6, 275), (w, 300), (w + .1, 240)], [(0, 0), (.05, .7), (w, 1), (w + .1, 0)], w + .12, 1.02, rng, .35, .45, .85)), c - w, .2, -.35); p(in_helmet(person('oaa', [(0, 98), (d * .6, 165), (d, 178), (d + .1, 130)], [(0, 0), (.05, .7), (d, 1), (d + .1, 0)], d + .12, .86, rng, .4, .7, .85)), c - d, .25, .35)
    return outdoors(b.x, .1)
if __name__ == '__main__': k = sys.argv[1]; save(k, dict(wind=wind, banners=banners, calls=calls, people=people)[k]())
