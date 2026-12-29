"""Lances, the fall, the landing, visors, swords and the last clang"""
from fx_core import *
from fx_horse import hoof, drop, small_metal, leather, snort

# ---------- wood ----------
def dying(x, tau): return x * np.exp(-np.arange(len(x)) / SR / tau)
def splinter_click(rng, size=1.):
    """A piece of dry ash wood breaking or falling on wood: a free bar (1 : 2.76 : 5.4 : 8.9), dead within 5 to 25 ms"""
    f = np.exp(rng.uniform(np.log(420), np.log(3600))) / size; return norm(fade(modal(f * np.array([1, 2.756, 5.404, 8.933]) * rng.uniform(.96, 1.04, 4), [1, .7, .45, .25] * rng.uniform(.4, 1.3, 4), np.array([.011, .007, .004, .0025]) * size ** .5 * rng.uniform(.6, 1.5), .16, rng, .00004) + np.concatenate([rng.normal(size=60) * np.linspace(1, 0, 60) * .5, np.zeros(sec(.16) - 60)]), .0001, .02))
def fibres(rng, dur, first, last, bite=1.):
    """Fibres tearing one after another: thousands of tiny breaks, dense at first, single snaps at the end"""
    x = np.zeros(sec(dur + .2)); bank = [splinter_click(rng, rng.uniform(.5, 1.7)) for _ in range(70)]; t = 0.
    while t < dur:
        r = first * (last / first) ** (t / dur) * (.35 + 1.3 * (np.sin(t * 61 + rng.random()) > -.2)); t += rng.exponential(1 / r); b = bank[int(rng.integers(70))]; b = b[:sec(rng.uniform(.004, .05))]; i = sec(t); m = min(len(b), len(x) - i)
        if m > 0: x[i:i + m] += b[:m] * min(6, rng.pareto(1.9) + .15) * np.exp(-t / dur * 1.6) * np.linspace(1, 0, m) ** .5
    return norm(x)
def lance_crack(rng, power=1.):
    """The blow in layers, all of it body: a dry crack, wood that splits, the shove into shield and chest. power 1: first hit; 1.3: deeper, harder"""
    p = power; r = 1 / p; t = tt(1.1); L = []
    L += [(sample(WOOD + 'slapstick2.wav', .8 * r, top=7500), 0, 1.), (sample(WOOD + 'slapstick1.wav', .52 * r, top=6500), .0025, 1.), (sample(WOOD + 'wood_click_ff_2.wav', .5 * r, top=6000), .001, .8), (sample(WOOD + 'slapstick3.wav', 1.1 * r, top=7000), .008, .5)]    # the dry crack (recorded wood on wood)
    f = 1.
    for k, at in enumerate(np.array([.020, .034, .052, .078, .104, .141, .185, .24, .31]) * p * rng.uniform(.92, 1.08, 9)):                                                 # the shaft splits: single, uneven snaps, each a piece of wood, further and further apart
        w = ('slapstick1.wav', 'wood_click_ff_2.wav', 'slapstick2.wav', 'wood_click3_loud.wav', 'slapstick3.wav')[(k * 2 + int(p > 1)) % 5]; L.append((dying(sample(WOOD + w, r * rng.uniform(.4, .85) * p ** .8, top=5200), .05), at, (1.1 if p > 1 else .95) * np.exp(-k / 5.5) * rng.uniform(.7, 1.15)))
    L += [(lp(fibres(rng, .34 * p, 900, 26), 4800), .006, .75), (lp(rate(fibres(rng, .4, 700, 24), .45), 2600), .01, .85), (sample(PERC + 'LogDrumLo_MedM_v3_rr1_Sum.wav', .5 * r, dur=.5), .004, .55)]            # fibres tearing, and the hollow groan of the long pole
    f = 48 + 74 * np.exp(-t / .03); body = np.sin(2 * np.pi * np.cumsum(f / p ** .7) / SR) * np.exp(-t / (.12 * p)) * np.minimum(1, t / .0015); chest = lp(rng.normal(size=len(t)) * np.exp(-t / .028), 260); L += [(body, 0, .8), (norm(chest), .002, .6), (sample(DRUM + 'bass/bdrum_muted_fff_1.wav', .95 * r, dur=.5), 0, .4), (sample(DRUM + 'tenor/tenor_lower/tenor_fff_1.wav', .62 * r, dur=.7), .001, .6)]
    shield = modal([96, 143, 188, 241, 297, 352, 433, 521, 640, 777, 912, 1130], [1, .9, .8, .9, .6, .6, .5, .4, .35, .3, .2, .15], np.array([.16, .15, .13, .12, .1, .09, .08, .07, .06, .05, .04, .04]) * p, 1.2, rng, .0004); L += [(norm(shield), .001, .85), (sample(M1 + 'metal_hit14.wav', .62 * r, dur=.6, top=3600), .003, .4 * p), (sample(M1 + 'metal_hit9.wav', .8 * r, dur=.5, top=4000), .014, .22)]
    for k in range(5): L.append((sample(WOOD + ('slapstick_quiet1.wav', 'slapstick_quiet2.wav', 'wood_click_f.wav')[k % 3], rng.uniform(.5, 1.1), top=6000), .3 + rng.gamma(2, .06), rng.uniform(.1, .3)))      # broken pieces knock on
    x = mix(*L); return lp(np.tanh(norm(x) * 1.5) / np.tanh(1.5), 9000, 2)                       # the air itself gives way: soft overload like a loud real blow
def rain(b, rng, t0, t1, slow, x0=0., g=1.):
    """Splinters turning in the air, knocking on shields, fence and mud, heard in slowed time"""
    for _ in range(int(34 * (t1 - t0))):
        t = t0 + (t1 - t0) * rng.beta(1.25, 1.5); s = splinter_click(rng, rng.uniform(.6, 2.2)); w = rate(s, rng.uniform(.42, .8) if slow else rng.uniform(.8, 1.1)); k = g * .2 * rng.exponential(.75); b.put(w, t, k, x0 + rng.uniform(-.8, .8))
        if rng.random() < .5: b.put(rate(w, rng.uniform(.9, 1.15)), t + rng.uniform(.03, .12), k * .5, x0 + rng.uniform(-.8, .8))               # turns over and touches again
        if rng.random() < .4: b.put(rate(drop(rng), .6 if slow else 1), t + rng.uniform(.0, .1), k * .8, x0 + rng.uniform(-.8, .8))
    for _ in range(5):                                                                             # bigger pieces: whirr past
        d = rng.uniform(.4, .8); t = rng.uniform(t0, t1 - .6); fl = rng.uniform(9, 17); c = rng.uniform(260, 600); w = shaped(d, lambda T, q: np.exp(-((q - c * (1.25 - .5 * T / d)) / (c * .35)) ** 2) * np.sin(np.pi * np.clip(T / d, 0, 1)) ** 2 * (.35 + .65 * np.maximum(0, np.sin(2 * np.pi * fl * T)) ** 2), rng); p0, p1 = rng.uniform(-.9, .9, 2); w = norm(w); b.put(w * np.linspace(1, 0, len(w)), t, .055 * g, p0); b.put(w * np.linspace(0, 1, len(w)), t, .055 * g, p1)
def creak(rng, d, f0, f1):
    """A beam that bends under a load: it sticks and slips, 60 to 120 times a second, uneven, in the hollow of a long pole"""
    x = np.zeros(sec(d + .12)); t = 0.; k = np.array([310, 545, 880, 1370, 2050]) * rng.uniform(.95, 1.05, 5); one = [norm(modal(k * rng.uniform(.98, 1.02, 5), [1, .9, .7, .5, .3], [.012, .01, .007, .005, .003], .06, rng, .0002)) for _ in range(9)]
    while t < d:
        i = sec(t); q = one[int(rng.integers(9))]; x[i:i + len(q)] += q * np.sin(np.pi * min(1, (t + .01) / d)) ** .6 * rng.uniform(.5, 1.2) * (rng.random() > .12); t += rng.normal(1, .1) / (f0 + (f1 - f0) * (t / d) ** 1.4)
    return norm(lp(x, 3800))
def lances():
    T = moments(); rng = np.random.default_rng(501); b = Bus()
    # wood handled at the racks, 17 and 18; the lance butt; the thrown stub in 14
    def slide(d):                                               # a long pole drawn over a rail: rough, hollow, climbing
        x = shaped(d, lambda t, q: np.exp(-((np.log(q + 1) - np.log(700 + 500 * t / d)) / .6) ** 2) * (.5 + .5 * np.sin(np.pi * t / d)), rng); k = np.arange(0, len(x) + 400, 400)
        return norm(fade(x * (.4 + .8 * np.interp(np.arange(len(x)), k, rng.random(len(k)))), .06, .1))
    clock = lambda r, g, t, pan: [b.put(rate(sample(WOOD + 'wood_click3_loud.wav', .42, top=3800), r), t, g, pan), b.put(sample(PERC + 'LogDrumLo_MedM_v2_rr1_Sum.wav', .5 * r, dur=.25, top=1200), t, g * .5, pan)]
    g = times('grab', 17, 'white', [33.55, 34.1])[0]; free = next((e['T'] for e in ev('hit', 17)), g + .6); b.put(slide(.55), g + .06, .16, -.45); clock(1, .3, g + .03, -.5); clock(1.15, .22, free, -.4); clock(.8, .12, free + .13, -.35)
    g = times('grab', 18, 'dark', [35.12])[0]; h = next((e['T'] for e in ev('hit', 18)), g + .06); b.put(slide(.3), h, .3, -.4); clock(1.05, .25, g, -.5); clock(.8, .5, h, -.5); clock(.95, .4, h + .16, -.45); clock(.7, .3, h + .25, -.4); b.put(sample(WOOD + 'slapstick_quiet1.wav', .55, top=5000), h + .02, .3, -.45); b.put(lp(fibres(rng, .12, 500, 60), 4000), h + .02, .1, -.45)
    e = next((e for e in ev('land', 14)), dict(T=29.83)); clock(.75, .12, e['T'], .25); b.put(lp(hoof(rng, .8, .8, .4), 2500), e['T'] + .02, .15, .25)
    for e in ev('land', 24) + ev('fall', 24):                                                                                 # his lance and the broken stub drop into the mud beside him
        if e.get('prop'): k = min(1., .6 + e.get('strength', .5)); x = mix((sample(WOOD + 'wood_click3_loud.wav', rng.uniform(.34, .42), top=2600), 0, .7), (sample(WOOD + 'slapstick_quiet2.wav', .5, top=2200), .012, .4), (lp(hoof(rng, .9, .9, .5), 2200), .004, .7), (sample(WOOD + 'wood_click3_loud.wav', .5, top=2200), .11, .25)); b.at(norm(x), e['T'], e['pos'], .4 * k, 24, near=4.)
    # the lance comes down on the arm: a knock of wood on steel in 11 and 20
    b.put(mix((sample(WOOD + 'wood_click3_loud.wav', .5, top=3500), 0, .6), (plate_click(rng, 1.2, 1.6), .003, .5)), 23.25, .14); b.put(mix((sample(WOOD + 'wood_click3_loud.wav', .4, top=3200), 0, .7), (plate_click(rng, 1.4, 1.3), .003, .6), (sample(M1 + 'metal_hit11.wav', .8, dur=.4, top=3000), 0, .4)), times('clang', 20, 'dark', [38.75])[0], .4)
    # the two hits
    for name, p, end, x in [('hit1', 1., ENDS[13], 0.), ('hit2', 1.32, ENDS[23], .05)]:
        h = T[name]; s = lance_crack(rng, p); s2 = lp(lance_crack(rng, p * .94), 3200)
        b.put(s, h, .92 * (1.3 if p > 1 else 1), x - .12); b.put(s2, h + (.013 if p == 1 else .004), .5, x + .3); b.put(lp(rate(s, .55), 420), h + .01, .2, x)                                       # one lance a moment after the other
        b.put(lp(rate(s, .25), 170) * np.exp(-np.arange(len(rate(s, .25))) / SR / .9), h + .06, .35, x)                                                           # time slows down: the blow sinks away
        rain(b, rng, h + .3, end + .25, True, x, 1. if p == 1 else .85)
    rain(b, rng, T['fall'] - .2, T['fall'] + .95, False, 0, .55)                                # the rest comes down around him
    # 130 kilos on the top rail (26): the boot stamps, the wood takes it and complains, and springs back when he drops
    r = T['rail']; go = max(r + .3, T['land'] - .42)
    b.put(mix((sample(WOOD + 'wood_click3_loud.wav', .36, top=2600), 0, .8), (sample(DRUM + 'other/ethnic/giant/hand/EthnicLargeHand_hit_ff_1.wav', .75, dur=.3, top=420), 0, .8), (sample(PERC + 'LogDrumLo_MedM_v2_rr1_Sum.wav', .42, dur=.4, top=1100), .002, .7), (sample(WOOD + 'slapstick_quiet1.wav', .5, top=3000), .004, .4)), r, .34, .35)
    b.put(creak(rng, go - r - .02, 62, 118), r + .05, .3, .35); b.put(lp(fibres(rng, .16, 120, 25), 3000), r + .1, .14, .35); b.put(creak(rng, .22, 120, 70), go, .16, .38); clock(.62, .2, go + .02, .38); clock(.7, .1, go + .13, .38)
    return outdoors(b.x, .3)

# ---------- bodies and steel ----------
def crash(rng, k=26, spread=.1, dark=False):
    """A man in armour coming down: many plates at once, then settling"""
    bank = small_metal(rng, dark); L = [(sample(M1 + f'metal_hit{i}.wav', r, dur=.8, hz=90, top=12000), at, g) for i, r, at, g in [(13, .85, 0, .8), (2, 1.05, .012, .4), (8, .7, .004, .6), (5, .9, .05, .22)]]
    for _ in range(k): L.append((bank[int(rng.integers(len(bank)))], rng.gamma(1.4, spread), .45 * rng.exponential(.8)))
    return norm(mix(*L))
def slam(rng, heavy=1.):
    """Something heavy flat into wet mud: air pressed out, wide slap, splash falling back"""
    t = tt(.7); f = (38 + 55 * np.exp(-t / .04)) / heavy ** .4; body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / .12) * np.minimum(1, t / .003)
    slap = shaped(.5, lambda T, q: np.exp(-((np.log(q + 1) - np.log(900 * np.exp(-T * 4))) / .95) ** 2) * (np.exp(-T / .035) + .3 * np.exp(-T / .13)), rng, 512); L = [(body, 0, 1.), (sample(DRUM + 'bass/bdrum_muted_ff_1.wav', .85, dur=.6), 0, .7), (norm(slap), .002, .95), (sample(M1 + 'bubbles4.wav', 1.3, start=.1, dur=.5, hz=250, top=4500), .1, .3)]
    for h in range(3): L.append((hoof(rng, 1.3, 1.3), .004 + .013 * h, .5))
    for _ in range(110): L.append((drop(rng), .06 + rng.gamma(2.2, .13), .24 * rng.exponential(.8)))
    return norm(mix(*L))
def clack(rng, heavy=1., hang=1.):
    """A visor dropping shut: steel edge on steel edge, a hollow helmet behind it"""
    f = plate(.24 * heavy ** .5, .2 * heavy ** .5, .0016, rng, .35); f = f[rng.random(len(f)) < .5]; a = rng.exponential(1, len(f)) / (1 + (700 / f) ** 2) * (f / 2000) ** -.55; ring = modal(f, a, rng.uniform(.6, 1.5, len(f)) * .05 * hang / (1 + f / 2400), .7, rng, .00004)
    hollow = modal(np.array([430, 690, 1130, 1580]) / heavy, [1, .7, .35, .2], [.035, .028, .02, .012], .3, rng, .0002)
    return norm(mix((norm(ring), 0, .75), (norm(hollow), .001, .6), (sample(PERC + 'BrakeDrum1_Hammer_v2_Sum.wav', .55 / heavy, dur=.5, top=6500), 0, .28), (dying(sample(M1 + 'metal_hit10.wav', .95 / heavy, dur=.7, hz=260, top=9000), .09 * hang), 0, .55), (plate_click(rng, 1.2, 1.4), .019, .4), (plate_click(rng, 1., 1.6), .043, .2)))
def bodies():
    T = moments(); rng = np.random.default_rng(601); b = Bus()
    # helmet over the head (5): sliding steel, then a dull heavy clunk
    h = T['helmet']; sl = norm(fade(bp(raw(M1 + 'brick_scrape.wav')[sec(.1):sec(.75)], 600, 7000), .25, .1)); b.put(sl, h - .62, .1, .05); sw = sample(PERC + 'susCymb1-scrape2_v1.wav', .7, dur=.5, hz=500, top=6000); b.put(fade(sw, .1, .25), h - .5, .05, 0)
    b.put(mix((sample(M1 + 'metal_hit11.wav', .6, dur=.6, top=2600), 0, .8), (clack(rng, 1.5, .5), .004, .35), (sample(DRUM + 'other/ethnic/giant/hand/EthnicLargeHand_hit_f_2.wav', .8, dur=.3, top=500), 0, .7), (plate_click(rng, 1.4, 1.5), .06, .2), (lp(clack(rng, 1.7, .4), 1500), .085, .3)), h, .62, .05)
    b.put(clack(rng, .95), T['visorW'], .5, 0); b.put(clack(rng, 1.4, 1.5), T['visorD'], .8, 0); b.put(lp(clack(rng, 1.6, 1.2), 900), T['visorD'], .5, 0)
    # White falls (24)
    f = T['fall']; parts_ = [e for e in ev('land', 24, 'white') if e.get('actor') == 'white' and -.12 < e['T'] - f < 1.4]
    for e in parts_:                                                                                    # shoulders first, then hips, heels, a hand: each with its own thud and splash
        big = e.get('part') == 'hips'; k = min(1.3, e.get('strength', .6)); w = slam(rng, 1.1) if big else hoof(rng, 1.25 if e.get('part') == 'heel' else .85, 1.3, .9); b.at(w, e['T'], e['pos'], (.62 if big else .55) * k, 24, near=3.); b.put(plate_click(rng, 1.3, 1.5), e['T'] + .006, .2 * k, 0)
    b.put(slam(rng, 1.2), f, 1., -.05); b.put(crash(rng, 46, .09), f + .004, .9, .05); b.put(lp(slam(rng, 1.4), 300), f + .02, .6, 0); b.put(crash(rng, 12, .12) * .5, max([e['T'] for e in parts_ if e['strength'] > .5], default=f + .19) + .01, .4, .1)       # arms and legs follow
    # Dark lands (26): two feet, a heavy man, everything settles
    l = T['land']; two = [e['T'] - l for e in ev('land', 26, 'dark') if .01 < e['T'] - l < .3]; b.put(mix((slam(rng, 1.35), 0, .9), (hoof(rng, 1.7, 1.2), .0, .7), (hoof(rng, 1.7, 1.2), two[0] if two else .05, .85), (lp(slam(rng, 1.5), 220), two[0] if two else .05, .5)), l, .95, .4); b.put(crash(rng, 26, .11, True), l + .01, .4, .42)
    v = T['rail']; b.put(leather(rng), v - .1, .22, .4); b.put(leather(rng), v - .62, .16, .4); b.put(mix((plate_click(rng, 1.4, 1.2), 0, .5), (plate_click(rng, 1.3, 1.2), .03, .4)), times('grab', 26, 'dark', [v - .07])[-1], .3, .4)
    # feet: 26 rising, 27 kneeling, 29 rising, 30 heavy quick steps
    steps = [(e['T'], .5 * e.get('strength', 1), e.get('actor') or 'dark', e['pos'], e['n']) for e in ev('step') + ev('land', 27) if e['n'] >= 26]; have = {s[4] for s in steps}
    for n, q in {26: [(50.95, .4, 'dark')], 27: [(51.62, .3, 'white'), (51.83, .35, 'white')], 29: [(56.3, .4, 'white')], 30: [(57.12, .45, 'dark'), (57.42, .3, 'white'), (57.5, .5, 'dark'), (57.9, .55, 'dark'), (58.28, .6, 'dark'), (58.42, .4, 'white'), (58.86, .7, 'dark'), (58.86, .5, 'white')]}.items():
        if n not in have: steps += [(t, g, w, None, n) for t, g, w in q]
    for t, g, w, pos, n in steps:
        if n == 30 and 0 < T['clang'] - t < .25: g *= .45                    # the last lunge does not steal the blow
        s = hoof(rng, 1.55 if w == 'dark' else 1.15, 1.1, .7); s = norm(mix((s, 0, 1), (slam(rng, 1.3), .002, .45))) if w == 'dark' and n == 30 else s; g = min(.9, g * (1.2 if w == 'dark' else .85)); pan = .4 if w == 'dark' else -.35
        if pos is None: b.put(s, t, g, pan)
        else: b.at(s, t, pos, g, n, near=4.)
        b.put(plate_click(rng, 1.3, 1.6), t + .015, g * .25, pan)
    return outdoors(b.x, .2)

# ---------- swords ----------
def blade(rng, L=.93, th=.0048, w=.045, ring=1., top=15000, bright=1.):
    """A tapered steel blade held at the grip: bending across the flat (the many low ones), across the edge, and twisting. Steel loses very little: high partials ring for a second, low ones are eaten by the hands."""
    n = np.arange(2, 42); c = 5090 / np.sqrt(12); flat = np.pi / 2 * c * th * .82 / L ** 2 * (n + .5) ** 2 / (1 + (n * th / L * 2.6) ** 2) ** .5; m = np.arange(1, 14); edge = np.pi / 2 * c * w * .72 / L ** 2 * (m + .5) ** 2 / (1 + (m * w / L * 2.4) ** 2); k = np.arange(1, 13); twist = k * 3180 * 2 * (th / w) * 1.02 / (2 * L) * 1.9 * (1 + .012 * k)
    f = np.concatenate([flat, edge, twist]) * rng.uniform(.988, 1.012, len(flat) + len(edge) + len(twist)); a = np.concatenate([np.ones(len(flat)), np.full(len(edge), 1.15), np.full(len(twist), .6)]) * rng.uniform(.25, 1.2, len(f)); a = a * (f / 1900) ** .9 / (1 + (f / 1900) ** 1.75) / (1 + (f / (7500 * bright)) ** 3)
    tau = ring * rng.uniform(.6, 1.35, len(f)) * 1.15 / (1 + (520 / f) ** 1.6) / (1 + (f / 5200) ** 1.15); k = f < top; return f[k], a[k], tau[k]
def ring_of(rng, dur, pairs=True, contact=.00005, **o):
    f, a, tau = blade(rng, **o)
    if pairs: d = rng.uniform(.4, 5.5, len(f)); f = np.concatenate([f, f + d]); a = np.concatenate([a, a * rng.uniform(.35, .85, len(a))]); tau = np.concatenate([tau, tau * rng.uniform(.8, 1.2, len(tau))])        # every partial is a close pair: it beats
    return norm(modal(f, a, tau, dur, rng, contact))
def rush(rng, dur, top, shape, v=1.):
    """Air along a blade: soft, no whistle"""
    return norm(shaped(dur, lambda T, q: (lambda s: np.exp(-((np.log(q + 1) - np.log(180 + top * s)) / (.75)) ** 2) * s ** 1.8)(curve(T[:, 0], shape)[:, None]), rng))
def swords():
    T = moments(); rng = np.random.default_rng(701); b = Bus(); D = 4.
    # Dark's sword as he rides by (26): only a breath of steel
    b.put(rush(rng, .7, 500, [(0, 0), (.35, 1), (.7, 0)]), 48.7, .08, -.1); b.put(hp(ring_of(rng, 1.2, ring=.6), 1500), 48.95, .035, 0)
    # torn from the guard's glove (28)
    g = T['grab']; sc = sample(PERC + 'susCymb1-scrape1_v1.wav', 1.35, dur=.32, hz=1200); b.put(mix((plate_click(rng, .8, 1.5), 0, .4), (fade(sc, .02, .15), .01, .25), (hp(ring_of(rng, 1.6, ring=.95), 900), .03, .55), (plate_click(rng, 1., 1.4), .05, .3)), g, .42, .25)
    th = T['throw']; ca = T['catch']; b.put(rush(rng, .5, 700, [(0, 0), (.36, 1), (.5, 0)]), th - .36, .2, 0); b.put(hp(ring_of(rng, 1.8, ring=.8), 1400), th, .09, 0)
    fl = max(.5, ca - th); w = rush(rng, fl + .1, 520, [(0, .5), (fl * .45, .28), (fl * .75, .55), (fl, 1), (fl + .1, 0)]); b.put(w * np.linspace(1, .2, len(w)), th, .11, .3); b.put(w * np.linspace(.1, 1, len(w)), th, .15, -.2)
    # the catch (29): leather palm, steel fingers closing, the blade answers
    p = lp(rng.normal(size=sec(.09)) * np.exp(-tt(.09) / .011), 1500); L = [(norm(p), 0, 1.), (norm(leather(rng)), .012, .25), (sample(WOOD + 'slapstick2.wav', .62, top=4200), .0, .75), (sample(DRUM + 'other/ethnic/giant/hand/EthnicLargeHand_hit_ff_2.wav', 1.1, dur=.2, top=700), 0, .55), (sample(M1 + 'metal_hit11.wav', 1.15, dur=.3, top=6500), .001, .5), (hp(ring_of(rng, 1.6, ring=.55), 700), .002, .42)] + [(plate_click(rng, rng.uniform(.5, .9), 1.7), .004 + .007 * k, .5 / (1 + .3 * k)) for k in range(5)]
    b.put(mix(*L), ca, 1., -.1); b.put(rush(rng, .5, 900, [(0, 0), (.3, 1), (.5, 0)]), ca + .28, .13, -.05); b.put(hp(ring_of(rng, 1.4, ring=.6), 1500), ca + .55, .05, -.1)
    # both raise and strike (30)
    c = T['clang']; b.put(rush(rng, .46, 900, [(0, 0), (.2, .35), (.42, 1), (.455, 1), (.46, 0)]), c - .46, .3, -.35); b.put(rush(rng, .54, 650, [(0, 0), (.25, .35), (.5, 1), (.535, 1), (.54, 0)]), c - .54, .36, .35)
    return outdoors(b.x, .3)
def clang():
    """The last sound of the film: two blades, edge to edge"""
    T = moments(); rng = np.random.default_rng(811); b = Bus(); D = 3.4
    white = dict(L=.93, th=.0048, w=.045, ring=1.9); dark = dict(L=1.02, th=.0058, w=.054, ring=2.1, bright=.85)
    A = [ring_of(rng, D, **white) for _ in range(2)]; B = [ring_of(rng, D, **dark) for _ in range(2)]; x = np.zeros((sec(D) + 100, 2))
    for y, l, r in [(A[0], .8, .3), (A[1], .45, .55), (B[0], .3, .8), (B[1], .55, .45)]: x[:len(y), 0] += y * l; x[:len(y), 1] += y * r
    t = np.arange(len(x)) / SR; chord = np.zeros(len(x))
    for f, a, tau, beat in [(642., .5, 1.3, .9), (1187., .75, 1.6, 1.3), (1779., .7, 1.7, 1.9), (2713., .62, 1.5, 2.3), (3621., .42, 1.2, 3.1), (4987., .3, .9, 3.7)]: chord += a * np.exp(-t / tau) * (np.sin(2 * np.pi * f * t) + .7 * np.sin(2 * np.pi * (f + beat) * t + 1.))           # a few partials stay behind and carry the end: not harmonic, but at rest with each other
    x = x / np.abs(x).max() + (chord / np.abs(chord).max() * .5 * (1 - np.exp(-t / .004)))[:, None]
    hit = mix((sample(PERC + 'Anvil_Hit1_v3_Sum.wav', .74), 0, .75), (sample(PERC + 'BrakeDrum1_Hammer_v3_Sum.wav', .83), .0006, .7), (sample(METAL + 'brake_fff.wav', 1.31), .001, .45), (sample(M2 + 'rtomtom_frame.wav', .87, dur=3.), 0, .32), (sample(M1 + 'metal_hit14.wav', 1.2, dur=.5, hz=500), 0, .5), (sample(DRUM + 'tenor/tenor_lower/tenor_fff_1.wav', .9, dur=.3, top=900), 0, .5))
    again = mix((sample(PERC + 'Anvil_Hit1_v2_Sum.wav', .81), 0, .4), (hp(ring_of(rng, 1.5, **white), 1200), 0, .4)); lock = sample(PERC + 'susCymb1-scrape2_v1.wav', 1.5, dur=.4, hz=1800); c = T['clang']
    b.c[:, sec(c):sec(c) + len(x)] += (x.T * .55).astype(np.float32); b.put(hit, c, 1.05, 0); b.put(again, c + .047, .3, .1); b.put(fade(lock, .08, .25), c + .09, .07, -.05)                          # they bounce once and lock, edge grinding on edge
    y = outdoors(b.x, .16); q = np.arange(len(y)) / SR - c                                              # hard, dense and short: the sharpest sound of the film, half a second of steel, and then nothing at all
    crack = hp(rng.standard_normal((sec(.03), 2)) * np.exp(-np.arange(sec(.03)) / SR / .005)[:, None], 2500); i = sec(c); y[i:i + len(crack)] += crack * .5
    y = np.tanh(y * 2.4); e = np.where(q < .09, 1., np.exp(-(q - .09) / .13)) * np.clip((.60 - q) / .22, 0, 1) ** 1.5; return y * e[:, None]
if __name__ == '__main__': a = sys.argv[1]; save(a, dict(lances=lances, bodies=bodies, swords=swords, clang=clang)[a]())
