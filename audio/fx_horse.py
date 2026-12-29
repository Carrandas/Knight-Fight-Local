"""Hooves in wet mud, armour and harness tied to the real movement, and the horses' own voices"""
from fx_core import *

# ---------- one hoof ----------
def bubble(f, dur, rise, rng):
    """A bubble closing in mud: a short sine that climbs (Minnaert)"""
    t = tt(dur); return np.sin(2 * np.pi * np.cumsum(f * (1 + rise * t / dur)) / SR) * np.exp(-t / dur * 4) * np.minimum(1, t / .0015)
def drop(rng, near=1.):
    """One lump or drop of mud landing"""
    d = rng.uniform(.006, .03); t = tt(d); x = rng.normal(size=len(t)) * np.exp(-t / d * 5); f = np.exp(rng.uniform(np.log(500), np.log(4200))); x = bp(x, f * .6, min(16000, f * 1.9), 1); x = norm(x)
    if rng.random() < .45: x = add(x * .7, bubble(rng.uniform(500, 1900), rng.uniform(.012, .03), rng.uniform(.1, .7), rng) * .6, .002)
    return x
def hoof(rng, heavy=1., wet=1., hard=1.):
    """heavy: size of horse and force; wet: how much water; hard: gallop 1, walk .5"""
    d = .75; f1 = rng.uniform(72, 96) / heavy ** .5; t = tt(.3); f = f1 * (.62 + .75 * np.exp(-t / .022)); body = np.sin(2 * np.pi * np.cumsum(f) / SR + rng.uniform(0, 1)) * np.exp(-t / rng.uniform(.04, .065)) * np.minimum(1, t / .002)
    ground = lp(rng.normal(size=sec(.3)) * np.exp(-t / .03), rng.uniform(170, 300)); drum = sample(DRUM + 'other/ethnic/giant/hand/EthnicLargeHand_hit_' + rng.choice(['ff_1', 'ff_2', 'f_1', 'f_2', 'f_4']) + '.wav', rng.uniform(.62, .95) / heavy ** .3, top=420, dur=.35)
    slap = shaped(.2, lambda T, q: np.exp(-((np.log(q + 1) - np.log(c * np.exp(-T * 6))) / .75) ** 2) * (np.exp(-T / .022) + .22 * np.exp(-T / .07)) * (T > .001), rng, 256) if (c := rng.uniform(700, 1500)) else 0
    slap = slap * (1 + .8 * np.interp(np.arange(len(slap)), np.arange(0, len(slap) + 90, 90), rng.normal(size=len(np.arange(0, len(slap) + 90, 90)))))
    edge = plate_click(rng, 1.4, 3.5)[:sec(.05)] * rng.uniform(0, .5) if rng.random() < .3 else np.zeros(10)       # the shoe finds a stone
    x = mix((norm(body), 0, .78), (norm(ground), 0, .55), (drum, .001, .5), (norm(slap), .003, .95 * wet), (lp(edge, 5000), .001, .16 * hard))
    # the mud lets go again: suction, bubbles
    off = rng.uniform(.075, .12) / hard ** .5; k = rng.choice(['bubbles', 'bubbles2', 'bubbles4']); L = len(raw(M1 + k + '.wav')) / SR; suck = sample(M1 + k + '.wav', rng.uniform(1.1, 1.9), start=rng.uniform(0, L - .6), dur=.17, hz=320, top=5000); suck *= np.sin(np.linspace(0, np.pi, len(suck))) ** .7; x = add(x, suck * .28 * wet * rng.uniform(.4, 1.2), off)
    for _ in range(rng.integers(3, 9)): x = add(x, bubble(np.exp(rng.uniform(np.log(260), np.log(1300))), rng.uniform(.012, .045), rng.uniform(.2, 1.1), rng) * .11 * wet * rng.random(), off + rng.uniform(-.03, .07))
    # spatter
    for _ in range(int(rng.integers(12, 34) * wet * hard)): x = add(x, drop(rng) * .24 * rng.exponential(.7), .05 + rng.gamma(2., .085))
    return norm(fade(x, .0005, .05)) * rng.uniform(.8, 1.05)

# ---------- when the hooves come down ----------
GAITS = dict(gallop=(4.0, (('h_hoof.R', 0), ('h_hoof.L', .17), ('f_hoof.R', .37), ('f_hoof.L', .58))), canter=(3.1, (('h_hoof.R', 0), ('h_hoof.L', .31), ('f_hoof.R', .34), ('f_hoof.L', .62))), trot=(2.6, (('h_hoof.R', 0), ('f_hoof.L', .025), ('h_hoof.L', .5), ('f_hoof.R', .525))), walk=(1.75, (('h_hoof.R', 0), ('f_hoof.R', .24), ('h_hoof.L', .5), ('f_hoof.L', .74))))
def strikes(who):
    """[(time, place, force, leg, velocity, shot)]: from the animators' events, or else from the distance the horse covers"""
    out = []; rng = np.random.default_rng(5 if who == 'whiteHorse' else 6)
    for n in range(1, 31):
        p = C.staged_pos(n, who); q = [e for e in ev('hoof', n) if e.get('actor') == who]; t = C.times(n); ok = np.isfinite(p).all(1)
        if ok.sum() < 3: continue
        p = p[ok]; t = t[ok]; v = np.gradient(p, t, axis=0); s = np.linalg.norm(v, axis=1)
        if q:
            for e in q: k = int(np.clip(np.searchsorted(t, e['t']), 0, len(t) - 1)); out.append((e['T'], np.array(e.get('pos', p[k])), float(np.clip(e.get('strength', 1), .15, 1.4)), e.get('leg', ''), v[k], n))
            continue
        if s.max() < .8: continue
        slow = n in (13, 23); top = s.max(); g = 'gallop' if top > 5.5 and n not in (14, 26) else 'trot' if n == 14 or (n == 26) else 'walk'; L, legs = GAITS[g]; d = np.concatenate([[0], np.cumsum((s[1:] + s[:-1]) / 2 * np.diff(t))]) / L + (.13 if who[0] == 'w' else .55); fine = np.arange(0, t[-1], .002); df = np.interp(fine, t, d); sf_ = np.interp(fine, t, s)
        for leg, ph in legs:
            for k in np.nonzero(np.diff(np.floor(df - ph)) > 0)[0]:
                if sf_[k] < .5: continue
                i = int(np.searchsorted(t, fine[k])); i = min(i, len(p) - 1); out.append((STARTS[n] + fine[k] + rng.normal(0, .006), p[i] + [0, .25 if leg[-1] == 'L' else -.25, 0], dict(gallop=1, canter=.8, trot=.65, walk=.33)[g] * rng.uniform(.8, 1.1), leg, v[i], n))
    if not ev('hoof', 9):                                       # the horses rear, come down and jump away
        out = [o for o in out if not (o[5] == 9 and o[0] < 19.75)]
        for t, f in [(19.72, .9), (19.77, 1.1), (19.99, .9), (20.05, .8)]: out.append((t, np.array([-37.5, -1.05, 0]) if who[0] == 'w' else np.array([37.5, 1.05, 0]), f, 'x', np.zeros(3), 9))
    return sorted(out, key=lambda o: o[0])
SLOW = lambda t, T: (T['hit1'] < t < ENDS[13]) or (T['hit2'] < t < ENDS[23])
def hooves(who):
    dark = who[0] == 'd'; rng = np.random.default_rng(41 + dark); T = moments(); b = Bus(); heavy = 1.35 if dark else 1.; gal = [hoof(rng, heavy, 1.05 - .1 * dark, 1.) for _ in range(34)]; soft = [hoof(rng, heavy, .8, .5) for _ in range(20)]; last = -1
    for t, p, f, leg, v, n in strikes(who):
        k = int(rng.integers(0, 34 if f > .55 else 20)); k = k if k != last else (k + 1) % 20; last = k; x = gal[k] if f > .55 else soft[k]
        g = f ** 1.1 * (1.12 if leg.startswith('h') else 1) * (1.25 if dark else 1); far = hear(p, t, n)[0]
        if SLOW(t, T): b.at(lp(rate(x, .5), 900), t, p, g * .55, n); continue
        if far > 22 and n not in (9, 14, 24): g *= .5                      # the other horse at the far end: hardly heard
        b.at(rate(x, rng.uniform(.93, 1.07)), t, p, g, n, vel=v)
    # hooves nobody sees: White rides out behind the princess (15), away after the fall (24, 25), comes back (16 to 17)
    off = [(t, .16 * (1 - (t - 29.95) / 1.6), -.0) for t in np.arange(29.95, 31, .19)] if not dark else []
    off += [(t + d, .2 * np.exp(-(t - 46.4) / .55), .8 if not dark else -.8) for t in np.arange(46.4, 48, .46) for d in (0, .075, .165, .265)]
    for t, g, pan in off: b.put(lp(gal[int(rng.integers(34))], 1100), t + rng.normal(0, .008), g, pan)
    return outdoors(b.x, .16)

# ---------- armour, harness, chains ----------
WEIGHT = {'white': 1., 'dark': 1.15}
def small_metal(rng, dark):
    """Bank of touches between plates: modelled plates, real steel (spoons, chains)"""
    sp = raw(M2 + 'spoons_fun.wav'); on = onsets(sp); bank = []
    for _ in range(60): bank.append(lp(plate_click(rng, 1.25 if dark else 1., rng.uniform(1.4, 2.8)), rng.uniform(5000, 11000), 1))
    for o in on: r = rng.uniform(.45, .9) * (.85 if dark else 1); x = sample(M2 + 'spoons_fun.wav', r, start=max(0, o - .002), dur=.09, hz=400); x *= np.exp(-np.arange(len(x)) / SR / .022); bank.append(lp(norm(x), rng.uniform(4500, 9000), 1) * .8)
    return bank
def leather(rng):
    """Creak of wet leather: sticking and slipping, dull"""
    d = rng.uniform(.08, .22); n = int(d * rng.uniform(90, 190)); x = np.zeros(sec(d + .05))
    for t in np.sort(rng.random(n)) * d: i = sec(t); m = sec(.012); x[i:i + m] += rng.exponential(1) * np.exp(-np.arange(m) / SR / .0018) * np.sin(2 * np.pi * rng.uniform(500, 900) * np.arange(m) / SR) * np.sin(np.pi * t / d)
    return norm(bp(x, 250, 2600, 1))
def armour(who):
    dark = who == 'dark'; rng = np.random.default_rng(141 + dark); T = moments(); b = Bus(); bank = small_metal(rng, dark); hz = strikes(who + 'Horse'); lea = [leather(rng) for _ in range(12)]; chain = raw(M1 + 'chaingrindLoop.wav'); ch = [norm(fade(hp(chain[i:i + sec(.16)], 500), .01, .09)) for i in (rng.random(16) * (len(chain) - SR)).astype(int)]
    def touch(t, p, g, n):
        if SLOW(t, T): return
        x = bank[int(rng.integers(len(bank)))]; b.at(rate(x, rng.uniform(.86, 1.2)), t, p, g, n, near=3.2)
    # a) every hoof that lands shakes the rider
    for t, p, f, leg, v, n in hz:
        q = p + np.array([0, 0, 1.7])
        if hear(q, t, n)[0] > 30: continue
        for _ in range(rng.poisson(5.5 * f + .5)): touch(t + .02 + rng.gamma(2, .022), q + rng.normal(0, .25, 3), .15 * f ** .8 * rng.exponential(.8) + .01, n)
        if rng.random() < .35: b.at(lea[int(rng.integers(12))], t + .03, q, .07 * f ** .5, n)
        if rng.random() < (.75 if dark else .22): b.at(ch[int(rng.integers(16))], t + rng.uniform(.01, .05), q, (.16 if dark else .07) * f ** .6 * rng.uniform(.5, 1.2), n)
    # b) his own movement: jerks of the limbs in the motion itself
    for n in range(1, 31):
        tr = track(n).get(who)
        if tr is None: continue
        P, vis = tr; A = np.diff(P, 2, axis=0) * C.FPS ** 2; A = A - np.median(A, axis=1, keepdims=True) * .6; e = np.sqrt((A ** 2).sum(-1)).mean(1); e = np.clip(np.convolve(e, [.25, .5, .25], 'same'), 0, 60)
        for i in range(len(e)):
            if not vis[i + 1] or e[i] < 2: continue
            for _ in range(rng.poisson(min(3.5, e[i] * .06))): t = STARTS[n] + (i + rng.random()) / C.FPS; touch(t, P[i + 1].mean(0), .11 * min(1.3, (e[i] / 25) ** .6) * rng.exponential(.8), n)
    for e in ev('armour'):
        if e.get('actor', who) == who:
            for _ in range(rng.poisson(9 * e.get('strength', 1)) + 2): touch(e['T'] + rng.gamma(2, .035), e['pos'], .22 * e.get('strength', 1) ** .7 * rng.exponential(.8), e['n'])
    def burst(t, d, k, g, pan=0.):                              # sounds the story asks for, whatever the motion says
        for _ in range(k): b.put(rate(bank[int(rng.integers(len(bank)))], rng.uniform(.8, 1.2)), t + d * rng.beta(1.3, 2.2), g * rng.exponential(.8), pan + rng.normal(0, .1))
    if dark:
        for t in [e['T'] + d for e in ev('snort', 7) for d in (0, .14)] or (16.25, 16.4, 16.75, 16.9): b.put(ch[int(rng.integers(16))], t, .15, .1); b.put(ch[int(rng.integers(16))], t + .07, .11, .15); burst(t, .15, 6, .09, .1)          # the horse tosses its head
        burst(35.3, .4, 12, .14); burst(T['rail'] + .02, .3, 14, .16, .35); burst(T['land'] + .12, .9, 34, .2, .35); burst(57.1, 1.4, 34, .13, .4)
    else:
        burst(33.5, .5, 10, .1, -.2); burst(37.2, .4, 6, .05); [burst(e['T'] - .03, .35, int(6 + 16 * e.get('strength', .5)), .08 + .1 * e.get('strength', .5), -.1) for e in ev('armour', 27, 'white')];                                # rattles while he pushes himself up
        burst(T['catch'] + .05, .8, 24, .15); burst(57.1, 1.5, 26, .1, -.4)
        for t, g in [(6.0, .05), (7.1, .06), (8.1, .05), (9.6, .03)]: burst(t, .2, 4, g)
        x = np.zeros(sec(.55)); s = np.random.default_rng(9)                     # plates dragging through mud over plates as he pushes himself up
        scr = norm(fade(bp(raw(M1 + 'brick_scrape2.wav')[sec(.12):sec(.7)], 500, 6000), .1, .25)); push = times('step', 27, 'white', [51.6, 51.85]); b.put(scr, push[0] - .05, .15); b.put(rate(scr, 1.25), push[-1] + .12, .12); b.put(rate(scr, .85), (times('land', 27, 'white', [52.4])[0]) - .3, .08)
        for t, g in zip(times('grab', 27, 'white', [52.62, 52.93])[:2], (.62, .5)):                                   # the steel glove slaps an empty belt, twice
            b.put(mix((norm(leather(s)), 0, .2), (norm(lp(s.normal(size=sec(.05)) * np.exp(-tt(.05) / .008), 1800)), 0, .7), (plate_click(s, .9, 1.6), .002, .45), (plate_click(s, 1.2, 2), .011, .3), (sample(M1 + 'metal_hit11.wav', s.uniform(1.2, 1.4), dur=.12, top=5000), .001, .25)), t, g * 1.3)
    y = outdoors(b.x, .14); return .4 * np.tanh(y / .4)                                               # no single plate louder than the blows

# ---------- the horses speak ----------
def snort(rng, dur=.6, deep=1., flutter=1.):
    """Air through loose nostrils and lips"""
    a = tt(dur); fl = rng.uniform(24, 34) * flutter; w = np.cumsum(fl * (1 + .25 * np.sin(2 * np.pi * 2.1 * a + 1))) / SR; x = breath(dur, np.array((420, 1100, 2100, 3300, 4600)) / deep, [(0, 0), (.03, 1), (dur * .35, .75), (dur, 0)], rng, 150, 5200); am = .22 + .78 * np.maximum(0, np.sin(2 * np.pi * w)) ** 1.5; x = x * (am * np.clip(1.6 - a / dur, 0, 1) + (1 - np.clip(1.6 - a / dur, 0, 1)) * .5)
    lips = lp(np.maximum(0, np.sin(2 * np.pi * w)) ** 6 * rng.normal(1, .3, len(a)), 260) * np.interp(a, [0, .05, dur * .7, dur], [0, 1, .4, 0]); return norm(fade(norm(x) + hp(norm(lips), 60) * .45, .01, .08))
def whinny(rng):
    """Starts as a scream, falls and breaks up into a tremble"""
    d = 1.35; m = int(d * 200); g = np.linspace(0, 1, m); s = g * d; f = np.interp(g, [0, .07, .2, .5, .8, 1], [620, 1080, 1180, 860, 560, 380]); tr = np.interp(g, [0, .15, .35, 1], [0, .1, 1, 1]); ph = 2 * np.pi * np.cumsum(np.interp(g, [0, 1], [13.5, 9.5])) / 200; f = f * (1 + .1 * tr * np.sin(ph)); a = np.interp(g, [0, .04, .2, .6, 1], [0, .8, 1, .7, 0]) * (1 - .62 * tr * (.5 + .5 * np.sin(ph + 2.2)))
    F = np.stack([np.interp(g, [0, .3, 1], q) for q in [(900, 1150, 650), (1700, 1900, 1250), (2900, 2900, 2500), (4100, 4000, 3600), (5400, 5400, 5000)]], 1); return norm(add(voice(f, F, a, rng, .35, .3, .9, .02), snort(rng, .5, 1.) * .16, d - .15))
def horses():
    rng = np.random.default_rng(300); b = Bus(); T = moments(); sn = [snort(rng, rng.uniform(.4, .75), 1.) for _ in range(5)]; dk = [snort(rng, rng.uniform(.5, .85), 1.3, .85) for _ in range(5)]
    def blow(t, g, pan, k, bank): b.put(bank[k % 5], t, g, pan)
    for t, g, pan, k in [(5.7, .07, .3, 0), (7.5, .05, .3, 1), (15.0, .13, .1, 2), (31.9, .12, .4, 3), (37.45, .08, .2, 4)]: blow(t, g, pan, k, sn)
    a7 = (times('snort', 7, 'darkHorse', []) + [16.15, 16.72])[:2]; a7 = a7 if a7[1] > a7[0] + .3 else [16.15, 16.72]
    for t, g, pan, k in [(times('snort', 5, 'darkHorse', [11.75])[0], .36, -.3, 0), (a7[0], .3, -.3, 1), (a7[1], .34, -.3, 2), (17.1, .16, -.3, 3), (35.6, .1, -.4, 4), (50.95, .22, .4, 0)]: blow(t, g, pan, k, dk)
    wh = [e['T'] for e in ev('rear', 9) if e.get('actor', 'whiteHorse') == 'whiteHorse']; b.put(whinny(rng), wh[0] if wh else 19.12, .42, .1)
    # at the gallop a horse breathes once per stride
    for who, bank, spans in [('whiteHorse', sn, (10, 11, 12)), ('darkHorse', dk, (20, 22))]:
        for t, p, f, leg, v, n in strikes(who):
            if n in spans and leg.startswith('f') and leg.endswith('L'): b.at(fade(rate(bank[int(rng.integers(5))], 2.1), .03, .12), t + .02, p + np.array([0, 0, 1.6]), .13, n)
    for e in ev('snort'):
        if e['n'] not in (5, 7, 9): b.at((dk if e.get('actor', '')[:1] == 'd' else sn)[int(rng.integers(5))], e['T'], e['pos'], .2 * e.get('strength', 1), e['n'])
    return outdoors(b.x, .2)
if __name__ == '__main__':
    a = sys.argv[1]; save(a, dict(hoofW=lambda: hooves('whiteHorse'), hoofD=lambda: hooves('darkHorse'), armW=lambda: armour('white'), armD=lambda: armour('dark'), horses=horses)[a]())
