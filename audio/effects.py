"""Sound effects of the joust -> out/effects.wav (60 s, 48 kHz stereo).   python audio/effects.py [--all]
Reads the events and motion in cache/anim and the cameras; falls back on the approved staging where an event is missing. Each part is a stem in work/sound/stems, made again only when its code, the events or the motion changed.
  fx_core   filters, modal synthesis, voices, the camera as ears, the outdoor acoustics       fx_horse  hooves, armour, horses' voices
  fx_blows  lances, falls, visors, swords, clang       fx_crowd  the people in the stands       fx_air    wind, banners, trumpet, breath and voices"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hashlib, subprocess, time
from fx_core import *
# stem: (file, level in dB, how much the slow, muffled world after a hit swallows it)
PARTS = dict(hoofW=('fx_horse', 0, 1), hoofD=('fx_horse', -3.5, 1), armW=('fx_horse', 9, 1), armD=('fx_horse', 8, 1), horses=('fx_horse', 0, 1), lances=('fx_blows', 3, 0), bodies=('fx_blows', 0, 0), swords=('fx_blows', 0, 0), clang=('fx_blows', 6, 0),
             c_cheer=('fx_crowd', -15, 1), c_roar=('fx_crowd', -14, 1), c_groan=('fx_crowd', -13, .75), c_ooh=('fx_crowd', -10, .75), c_gasp=('fx_crowd', -10, .55), c_call=('fx_crowd', -14, 1), c_talk=('fx_crowd', -17, 1), c_clap=('fx_crowd', -12.5, 1), c_whistle=('fx_crowd', -15, 1), c_zrise=('fx_crowd', -12, 1), wind=('fx_air', -14, .6), banners=('fx_air', -15, 1), calls=('fx_air', -4, 1), people=('fx_air', -2, 0))
def state(part):
    f = PARTS[part][0]; h = hashlib.md5()
    for q in ['fx_core', f] + (['fx_horse'] if f == 'fx_blows' else []): h.update(open(f'{ROOT}/audio/{q}.py', 'rb').read())
    h.update(repr(moments()).encode())
    if f == 'fx_horse' or part in ('bodies', 'lances', 'people'): h.update(repr(events()).encode())
    if part in ('armW', 'armD'): [h.update(track(n)[part == 'armW' and 'white' or 'dark'][0].round(3).tobytes()) for n in range(1, 31) if (part == 'armW' and 'white' or 'dark') in track(n)]
    return h.hexdigest()
def make():
    os.makedirs(STEMS, exist_ok=True)
    todo = []
    for p in PARTS:
        s = state(p); m = f'{STEMS}/{p}.md5'
        if '--all' in sys.argv or not os.path.exists(f'{STEMS}/{p}.npy') or not os.path.exists(m) or open(m).read() != s: todo.append((p, s))
    t0 = time.time(); cost = dict(bodies=9, lances=7, hoofW=8, hoofD=8, armW=6, armD=6, wind=6, people=4, clang=4, swords=4, horses=5, c_cheer=4, c_talk=4); jobs = [[] for _ in range(3)]     # three programs side by side, the work shared out evenly
    for p, h in sorted(todo, key=lambda q: -cost.get(q[0], 3)): min(jobs, key=lambda j: sum(cost.get(q[0], 3) for q in j)).append((p, h)); m = f'{STEMS}/{p}.md5'; os.path.exists(m) and os.remove(m)
    run = [subprocess.Popen([sys.executable, f'{ROOT}/audio/effects.py', '--parts'] + [x for q in j for x in q]) for j in jobs if j]; [r.wait() for r in run]; bad = [p for p, h in todo if not os.path.exists(f'{STEMS}/{p}.md5')]
    print('%d parts made in %.0f s' % (len(todo), time.time() - t0), 'FAILED (old version or silence used): ' + ' '.join(bad) if bad else '')
def parts(a):
    import fx_horse, fx_blows, fx_crowd, fx_air, traceback
    F = dict(hoofW=lambda: fx_horse.hooves('whiteHorse'), hoofD=lambda: fx_horse.hooves('darkHorse'), armW=lambda: fx_horse.armour('white'), armD=lambda: fx_horse.armour('dark'), horses=fx_horse.horses, lances=fx_blows.lances, bodies=fx_blows.bodies, swords=fx_blows.swords, clang=fx_blows.clang, wind=fx_air.wind, banners=fx_air.banners, calls=fx_air.calls, people=fx_air.people)
    for p, h in zip(a[::2], a[1::2]):
        try: save(p, F[p]() if p in F else fx_crowd.layer(p[2:])); open(f'{STEMS}/{p}.md5', 'w').write(h)
        except Exception: traceback.print_exc()
LIVE = ('armW', 'armD', 'bodies', 'swords', 'people')      # what the two men do themselves: sounds up to the last blow
def smooth(t, pts, w=.03): return np.convolve(np.pad(curve(t[::48], pts), 100, 'edge'), np.hanning(int(w * 1000) * 2 + 3) / np.hanning(int(w * 1000) * 2 + 3).sum(), 'same')[100:-100]
def world(T):
    """How much the world is swallowed (0 real, 1 far away under water): the slow time after both hits, and the narrow world inside the helmet"""
    a, b, f = T['hit1'], T['hit2'], T['fall']; return [(0, 0), (23.76, 0), (23.86, .5), (25.15, .5), (25.24, .0), (a + .12, 0), (a + .5, 1), (27.75, 1), (28.03, 0), (39.52, 0), (39.66, .72), (40.6, .72), (40.75, .9), (b - .2, .9), (b - .05, .3), (b + .1, .3), (b + .4, 1), (ENDS[23] - .1, 1), (f - .1, .75), (f, 0), (60, 0)]
def main():
    make(); T = moments(); t = np.arange(N) / SR; up = lambda c: np.interp(np.arange(N), np.arange(len(c)) * 48, c)[:, None]; w = np.clip(up(smooth(t, world(T))), 0, 1); hush = up(smooth(t, [(0, .9), (3.2, 1), (4.85, 1), (5.5, .42), (8.3, .35), (9, .3), (13, .35), (16, .55), (17.3, .85), (19.6, .75), (20.7, .55), (21.2, .45), (25.5, .45), (28, .9), (29.8, .8), (31, .5), (33.2, .45), (34, .4), (36.55, .4), (36.95, .18), (37.98, .18), (38.06, .7), (39.5, .6), (43, 1), (T['catch'], 1), (60, 1)], .06)); y = np.zeros((N, 2)); c = T['clang']; key = np.zeros((N, 2)); lev = {}; r = lambda x, a, b: 20 * np.log10(np.sqrt(np.mean(x[sec(a):min(N, sec(b))] ** 2)) + 1e-9); spans = [(str(n), STARTS[n], ENDS[n]) for n in range(1, 31)] + [('slo1', T['hit1'] + 1, ENDS[13]), ('slo2', T['hit2'] + 1, ENDS[23])]
    quiet = up(smooth(t, [(0, 1), (c - 1.2, 1), (c - .7, .7), (c - .25, .4), (c - .004, .32), (c + .004, 0), (60, 0)], .003)); swing = up(smooth(t, [(0, 1), (c - .004, 1), (c + .004, 0), (60, 0)], .003))                              # the clang: the crowd has fallen silent, the two men cry out right into the blow, and then everything else is gone at once
    before = up(smooth(t, [(0, 1)] + [q for h in (T['hit1'], T['hit2']) for q in [(h - .17, 1), (h - .06, .42), (h - .004, .42), (h + .004, 1)]] + [(60, 1)], .004))           # the air is held for a moment before each blow
    after = up(smooth(t, [(0, 1)] + [q for h, e in ((T['hit1'], ENDS[13]), (T['hit2'], ENDS[23])) for q in [(h + .25, 1), (h + .9, .5), (e, .6), (e + .2, 1)]] + [(60, 1)]))    # and silence after it
    def treat(x, p):
        g, m = PARTS[p][1:]
        if p[:2] == 'c_': x = x * hush
        if m:
            k = w * m
            if p in ('hoofW', 'hoofD'): k = np.where((t > 39.5)[:, None] & (t < T['hit2'])[:, None], k * .25, np.where((t > T['hit1'])[:, None] & (t < 28)[:, None] | (t > T['hit2'])[:, None] & (t < T['fall'])[:, None], k * .8, k))   # the hooves stay, all other sound is sucked away; in slow time they pound dully
            for i, j in ((23.5, 28.5), (39.2, 45.5)): i, j = sec(i), sec(j); q = k[i:j]; x[i:j] = x[i:j] * (1 - q) ** 1.6 + lp(x[i:j], 330, 2) * q * (.75 if p[:2] != 'c_' else .5)
        return x if p == 'clang' else x * (swing if p in LIVE else quiet) * (after if p == 'lances' else before if m else 1)
    groups = {}; table = '--table' in sys.argv
    for p in PARTS: groups.setdefault(p if table else (PARTS[p][2], p[:2] == 'c_', p[:4] == 'hoof', p in LIVE, p in ('lances', 'clang', 'people') and p), []).append(p)     # what is treated alike is added first
    for ps in groups.values():
        x = np.zeros((N, 2))
        for p in ps:
            if os.path.exists(f'{STEMS}/{p}.npy'): x += np.load(f'{STEMS}/{p}.npy') * np.float32(db(PARTS[p][1]))
        x = treat(x, ps[0]); y += x
        if table: lev[ps[0]] = [r(x, a, b) for _, a, b in spans]
        if ps[0] in ('lances', 'bodies', 'swords', 'clang', 'people', 'c_groan'): key += x * (1.6 if ps[0] == 'people' else 1)
    np.save(f'{STEMS}/_key.npy', np.sqrt(np.convolve((key ** 2).mean(1), np.ones(960) / 960, 'same'))[::48].astype(np.float32))
    y = hp(y, 28); y[:sec(.02)] *= np.linspace(0, 1, sec(.02))[:, None]
    if '--table' in sys.argv:
        print('shot ' + ' '.join(f'{p[-6:]:>6}' for p in lev) + '    all')
        for i, (n, a, b) in enumerate(spans): print(f'{n:>4} ' + ' '.join(f'{v[i]:6.0f}' if v[i] > -75 else '     .' for v in lev.values()) + f' {r(y, a, b):6.1f}')
    y, red = limit(y, db(-1.5)); f = f'{ROOT}/out/effects.wav'; sf.write(f + '.new.wav', y, SR, subtype='PCM_24'); os.replace(f + '.new.wav', f); print('effects.wav: %.1f LUFS, peak %.1f dB, limiter at most %.1f dB' % (loudness(y), 20 * np.log10(np.abs(y).max()), red))
if __name__ == '__main__': parts(sys.argv[2:]) if '--parts' in sys.argv else main()
