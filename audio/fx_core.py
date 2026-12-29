"""Basics for the sound effects: filters, modal synthesis, voices, samples, placement around the camera, outdoor acoustics, events. Owner: sound."""
import sys, os, json, functools
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt, oaconvolve, resample_poly
from scipy.ndimage import map_coordinates
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace('\\', '/')
sys.path.insert(0, ROOT + '/src')
import common as C
ANIM = os.environ.get('SOUND_ANIM', ROOT + '/cache/anim')            # another folder to try out motion that is not merged yet
SR = 48000; DUR = 60.0; N = int(SR * DUR); STEMS = ROOT + '/work/sound/stems'
LIB = 'C:/git/space-battle-challenge/tools/orchestra/VSCO-2-CE-master/'
M1 = 'Miscellania Raw/Misc 1/'; M2 = 'Miscellania Raw/Misc 2/'; WOOD = 'VSCO 1 Percussion/varWood/'; METAL = 'VSCO 1 Percussion/varMetal/various/'; DRUM = 'VSCO 1 Percussion/drums/'; PERC = 'Percussion/'
def db(x): return 10 ** (x / 20)
def sec(d): return int(round(d * SR))
def tt(d): return np.arange(sec(d)) / SR

# ---------- filters ----------
def lp(x, f, o=2): return sosfilt(butter(o, min(f, SR * .49), 'low', fs=SR, output='sos'), x, axis=0)
def hp(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x, axis=0)
def bp(x, a, b, o=2): return sosfilt(butter(o, [a, min(b, SR * .49)], 'band', fs=SR, output='sos'), x, axis=0)
def fade(x, a=.002, b=.01):
    x = x.copy(); i, j = min(sec(a), len(x)), min(sec(b), len(x))
    if i: x[:i] *= (np.sin(np.linspace(0, np.pi / 2, i)) ** 2)
    if j: x[-j:] *= (np.cos(np.linspace(0, np.pi / 2, j)) ** 2)
    return x
def norm(x, p=1.): return x * (p / (np.abs(x).max() + 1e-12))
def nrms(x, r=.1): return x * (r / (np.sqrt(np.mean(x ** 2)) + 1e-12))
def rate(x, r):
    """Plays x r times as fast (pitch and length)"""
    if abs(r - 1) < 1e-4: return x
    if r > 1.05: x = lp(x, SR * .47 / r, 4)
    return map_coordinates(x, [np.arange(int((len(x) - 1) / r)) * r], order=3, mode='nearest')
def curve(t, pts):
    """Straight lines through (time, value)"""
    return np.interp(t, [p[0] for p in pts], [p[1] for p in pts])
def add(a, b, at=0.):
    i = sec(at); n = i + len(b)
    if n > len(a): a = np.concatenate([a, np.zeros(n - len(a))])
    a[i:n] += b; return a
def mix(*parts):
    """parts: (signal, start, gain)"""
    r = np.zeros(1)
    for s, at, g in parts: r = add(r, s * g, max(0, at))
    return r

# ---------- recorded raw material (CC0, Versilian Studios) ----------
@functools.lru_cache(None)
def raw(name):
    x, sr = sf.read(LIB + name, dtype='float64'); x = x.mean(1) if x.ndim > 1 else x
    if sr != SR: g = np.gcd(sr, SR); x = resample_poly(x, SR // g, sr // g)
    return x
def sample(name, r=1., start=None, dur=None, hz=None, top=None, p=1.):
    """One recorded stroke, cut to its attack; r = speed; hz/top = high-pass/low-pass"""
    x = raw(name)
    if start is None: q = np.abs(x); i = int(np.argmax(q > q.max() * .08)); start = max(0, i / SR - .002)
    x = x[sec(start):] if dur is None else x[sec(start):sec(start + dur * r)]
    if hz: x = hp(x, hz)
    if top: x = lp(x, top)
    return norm(fade(rate(x, r), .0008, .03), p)
def onsets(x, gap=.05, th=.12):
    e = np.abs(x); k = sec(.003); e = np.maximum.reduceat(e, np.arange(0, len(e), k)); r = []; last = -9
    for i in range(1, len(e)):
        if e[i] > th * e.max() and e[i] > 2.5 * e[max(0, i - 3):i].mean() + 1e-9 and i * k / SR - last > gap: last = i * k / SR; r.append(last)
    return r

# ---------- modal synthesis ----------
def modal(f, a, tau, dur, rng, contact=0.):
    """Damped sines. contact = length of the blow in s: softens the high modes"""
    f, a, tau = map(np.asarray, (f, a, tau)); k = (f > 25) & (f < 20000); f, a, tau = f[k], a[k], tau[k]; t = tt(dur); y = np.zeros(len(t))
    if contact: a = a / (1 + (f * contact * 2.2) ** 2)
    for q, b, c in zip(f, a, tau): m = min(len(t), sec(c * 7) + 1); y[:m] += b * np.exp(-t[:m] / c) * np.sin(2 * np.pi * q * t[:m] + rng.uniform(0, .6))
    return y
def plate(a, b, h, rng, bent=.25, top=14000):
    """Mode frequencies of a steel plate a x b m, h thick; bent: curvature stiffens and scatters the low modes"""
    k = np.pi / 2 * h * 1560; m, n = np.meshgrid(np.arange(1, 30), np.arange(1, 30)); f = (k * (m ** 2 / a ** 2 + n ** 2 / b ** 2)).ravel(); f = np.sqrt(f ** 2 + (bent * 1800 * rng.uniform(.5, 1.5, f.shape)) ** 2); f = np.sort(f * rng.uniform(.97, 1.03, f.shape)); return f[f < top]
def plate_click(rng, size=1., damp=1., hard=1.):
    """Two armour plates touching: dense inharmonic modes that die within some hundredths of a second (straps, padding)"""
    f = plate(rng.uniform(.1, .26) * size, rng.uniform(.07, .16) * size, rng.uniform(.0011, .0018), rng); f = f[rng.random(len(f)) < min(1, 46 / len(f))]
    a = rng.exponential(1, len(f)) / (1 + (900 / f) ** 2) * (f / 2500) ** -.35; tau = rng.uniform(.6, 1.5, len(f)) * (.055 / damp) / (1 + f / 2600); x = modal(f, a, tau, .22, rng, .00006 / hard)
    n = rng.normal(size=sec(.004)) * np.exp(-tt(.004) / .0008); x[:len(n)] += n * .7 * np.abs(x).max(); return norm(fade(x, .0002, .03))

# ---------- noise with a moving spectrum ----------
def shaped(dur, H, rng, n=1024):
    """Noise whose spectrum is H(t[frames], f[bins]) -> (frames, bins)"""
    hop = n // 4; m = int(np.ceil(dur * SR / hop)) + 4; f = np.fft.rfftfreq(n, 1 / SR); t = (np.arange(m) - 1.5) * hop / SR; w = np.hanning(n + 1)[:n]; X = np.fft.rfft(rng.normal(size=(m, n)) * w, axis=1) * H(np.maximum(0, t)[:, None], f[None]); x = np.fft.irfft(X, n, axis=1) * w; y = np.zeros(m * hop + n)
    for k in range(4): q = x[k::4].reshape(-1); y[k * hop:k * hop + len(q)] += q
    return y[2 * hop:2 * hop + sec(dur)] / np.sqrt(n)

# ---------- voices ----------
VOWEL = dict(a=(820, 1280, 2650, 3500, 4600), o=(520, 900, 2500, 3400, 4500), e=(560, 1850, 2600, 3500, 4600), i=(330, 2250, 3000, 3600, 4700), u=(360, 820, 2350, 3300, 4400), A=(720, 1650, 2500, 3500, 4600), x=(520, 1450, 2500, 3500, 4600))
def tract(f, F, B=(90, 110, 160, 230, 320)):
    """Formant filter: F (frames,5), f broadcast with (frames, bins)"""
    H = 1.
    for k in range(5): c = F[:, k:k + 1]; H = H * c * c / np.sqrt((c * c - f * f) ** 2 + (f * B[k] * 1.3) ** 2)
    return H
def path(word, m, scale=1.):
    """Formants gliding through the vowels of a word, m control frames"""
    P = np.array([VOWEL[c] for c in word], float) * scale; k = np.linspace(0, len(word) - 1, m); k = np.floor(k) + C.ease((k - np.floor(k)) * 1.6 - .3) if len(word) > 1 else k; return np.stack([np.interp(k, np.arange(len(word)), P[:, j]) for j in range(5)], 1)
def voice(f0, F, amp, rng, breath=.12, rough=.15, tilt=1.1, jitter=.012):
    """f0, amp: values at 200 per second; F: formants (frames,5). A sum of harmonics with formants, jitter, creak and breath."""
    m = len(f0); d = m / 200; t = tt(d); g = np.arange(m) / 200; slow = np.interp(g, np.arange(0, d + .1, .04), np.cumsum(rng.normal(0, .3, len(np.arange(0, d + .1, .04)))) * .25); f0 = f0 * (1 + jitter * (rng.normal(size=m) * .5 + slow)); f = np.interp(t, g, f0); ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.zeros(len(t)); H = int(min(60, 9500 / max(60, np.median(f0)))); sub = 1 - rough * (.5 + .5 * np.sin(ph / 2 + 1.3)) + rough * .5 * np.interp(t, g, rng.normal(size=m))
    for h in range(1, H + 1):
        q = tract((f0 * h)[:, None], F)[:, 0] * h ** -tilt * amp; y += np.interp(t, g, q) * np.sin(ph * h + 1.7 * h * h % 6.28)
    y *= sub; r = np.sqrt(np.mean(y ** 2)) + 1e-9
    if breath: n = shaped(d, lambda T, q: tract(q, np.stack([np.interp(T[:, 0], g, F[:, k]) for k in range(5)], 1)) * np.interp(T[:, 0], g, amp)[:, None] * (q / (q + 700)), rng); y += n * breath * r / (np.sqrt(np.mean(n ** 2)) + 1e-9)
    return fade(y, .01, .03)
def breath(dur, F, amp, rng, low=300, high=9000):
    """Only air: F (5 formants) or word, amp: list of (time, level)"""
    return shaped(dur, lambda T, q: tract(q, np.repeat(np.array(F, float)[None], len(T), 0), (160, 200, 280, 380, 500)) * curve(T[:, 0], amp)[:, None] * (q / (q + low)) / (1 + (q / high) ** 4), rng)

# ---------- the camera as ears ----------
STARTS = {n: C.shot(n)['start'] / C.FPS for n in range(1, 31)}; ENDS = {n: (C.shot(n)['start'] + C.frames(n)) / C.FPS for n in range(1, 31)}
def shot_at(t): return next((n for n in range(30, 0, -1) if t >= STARTS[n] - 1e-6), 1)
@functools.lru_cache(None)
def cam(n): return C.camera(n)[0]
def hear(pos, t, n=None):
    """(distance, pan -1..1) of a place in the world at film time t"""
    n = n or shot_at(t); M = cam(n); i = min(len(M) - 1, max(0, int(round((t - STARTS[n]) * C.FPS)) + 1)); d = np.asarray(pos, float) - M[i][:3, 3]; r = np.linalg.norm(d) + 1e-6; return r, float(d @ M[i][:3, 0] / r)
class Bus:
    def __init__(s): s.c = np.zeros((2, N + SR * 4), np.float32)
    @property
    def x(s): return s.c.T.astype(float)
    def put(s, x, t, g=1., pan=0.):
        i = sec(t)
        if i < 0: x = x[-i:]; i = 0
        n = min(len(x), s.c.shape[1] - i)
        if n <= 0: return
        x = np.asarray(x[:n], np.float32); a = (min(1, max(-1, pan)) + 1) * np.pi / 4; s.c[0, i:i + n] += x * np.float32(g * np.cos(a)); s.c[1, i:i + n] += x * np.float32(g * np.sin(a))
    def at(s, x, t, pos, g=1., n=None, near=3., power=.85, wide=.75, vel=None):
        """A sound at a place: level, dull with distance, direction; vel (m/s vector) gives the pitch change of passing by"""
        n = n or shot_at(t); r, pan = hear(pos, t, n); g = g * (near / max(r, near * .5)) ** power
        if vel is not None:
            M = cam(n); i = min(len(M) - 2, max(1, int(round((t - STARTS[n]) * C.FPS)) + 1)); vc = (M[i + 1][:3, 3] - M[i - 1][:3, 3]) * C.FPS / 2; to = (M[i][:3, 3] - np.asarray(pos)) / r; x = rate(x, float(np.clip(343 / (343 - (np.asarray(vel) - vc) @ to), .9, 1.1)))
        if r > 5: x = lp(x, 17000 / (1 + r / 14), 1)
        s.put(x, t, g, pan * wide)
def tail(rng=None):
    """The place: stands on both sides at some 10 m (thick, soft reflections full of people), tents and the edge of the wood further away; no closed room"""
    rng = np.random.default_rng(77); n = sec(1.5); y = np.zeros((n, 2)); t = np.arange(n) / SR
    for c in (0, 1):
        for d, g, w, f in [(.031, .5, .004, 5000), (.058, .8, .012, 3600), (.083, .55, .016, 3000), (.118, .42, .02, 2600), (.171, .3, .03, 2200), (.236, .24, .04, 1800), (.33, .15, .06, 1500)]:
            d *= rng.uniform(.88, 1.14); k = sec(d); m = sec(w * 5); b = rng.normal(size=m) * np.exp(-np.arange(m) / SR / w) * (1 - np.exp(-np.arange(m) / SR / (w * .25))); y[k:k + m, c] += lp(b, f, 1) / np.sqrt(np.sum(b * b)) * g
        b = rng.normal(size=n) * np.exp(-t / .2) * np.clip((t - .05) / .15, 0, 1); b = lp(b, 1600, 1); y[:, c] += b / np.sqrt(np.sum(b * b)) * .55
    return y
def outdoors(x, amount=.3):
    h = tail(); return x + amount * np.stack([oaconvolve(x[:, c], h[:, c])[:len(x)] for c in (0, 1)], 1)

# ---------- what happens when ----------
# moments of the approved staging; an event of the same meaning in cache/anim replaces them
T0 = dict(hit1=25.63, hit2=42.17, fall=44.52, land=50.28, rail=49.5, grab=54.01, cry=54.71, throw=54.79, catch=55.99, clang=58.95, helmet=13.1, visorW=15.5, visorD=36.5)
@functools.lru_cache(None)
def events():
    r = []
    for n in range(1, 31):
        try: q = json.load(open(f'{ANIM}/{n:02d}.events.json'))
        except Exception: q = []
        for e in q:
            if -.03 <= e.get('t', -1) < ENDS[n] - STARTS[n]: r.append({**e, 'n': n, 'T': STARTS[n] + e['t']})
    return r
def ev(kind, n=None, actor=None): return [e for e in events() if e['kind'] == kind and (n is None or e['n'] == n) and (actor is None or e.get('actor', actor) == actor)]
def times(kind, n, actor, default):
    """Film times of such events in shot n, or the times given"""
    return [e['T'] for e in ev(kind, n, actor)] or default
@functools.lru_cache(None)
def moments():
    T = dict(T0)
    def take(name, kind, n, near=.7):
        q = [e for e in ev(kind, n) if abs(e['T'] - T0[name]) < near]
        if q: T[name] = max(q, key=lambda e: (e.get('strength', 1), -abs(e['T'] - T0[name])))['T']
    for a in [('hit1', 'hit', 13), ('hit2', 'hit', 23), ('fall', 'fall', 24), ('land', 'land', 26), ('grab', 'grab', 28), ('throw', 'throw', 28), ('catch', 'catch', 29), ('clang', 'clang', 30), ('helmet', 'clang', 5), ('visorW', 'visor', 6), ('visorD', 'visor', 18), ('cry', 'cry', 28)]: take(*a)
    T['rail'] = on_rail() or T0['rail']
    return T
def on_rail():
    """When Dark's boot stands on the top rail (26): the event at his foot there, or else the first still moment of a foot at that height in the motion itself"""
    q = [e['T'] for e in ev('step', 26, 'dark') + ev('land', 26, 'dark') + ev('armour', 26, 'dark') if e.get('pos') and 1.05 < e['pos'][2] < 1.6 and abs(e['pos'][1]) < .3]
    if q: return min(q)
    if 'dark' not in track(26): return None
    P = track(26)['dark'][0]; v = np.linalg.norm(np.gradient(P, axis=0), axis=-1) * C.FPS; ok = (P[..., 2] > 1.15) & (P[..., 2] < 1.5) & (np.abs(P[..., 1]) < .25) & (v < .5) & (P[..., 2] < P[:, :1, 2] - .2); k = np.nonzero(ok.any(1))[0]
    return STARTS[26] + (k[0] - 1) / C.FPS if len(k) else None
@functools.lru_cache(None)
def track(n):
    """The motion itself, for the armour: {actor: (F, bones, 3) places}, with visibility"""
    try: q = np.load(f'{ANIM}/{n:02d}.npz'); return {k[2:]: (q[k][:, :, :3, 3].astype(float), q['v/' + k[2:]]) for k in q.files if k.startswith('a/')}
    except Exception: return {}
def save(name, x, folder=STEMS): assert np.isfinite(x).all(), name + ' holds invalid values'; os.makedirs(folder, exist_ok=True); f = f'{folder}/{name}.npy'; np.save(f + '.new.npy', x[:N].astype(np.float32)); os.replace(f + '.new.npy', f)

# ---------- level ----------
def limit(x, ceil):
    """Looks 3 ms ahead at the 4x oversampled peak, lets go slowly"""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    pk = np.max([np.abs(resample_poly(x[:, c], 4, 1)).reshape(-1, 4).max(1) for c in (0, 1)], axis=0)[:len(x)]; g = np.minimum(1, ceil / np.maximum(pk, 1e-9)); L = sec(.003); g = -maximum_filter1d(-g, 2 * L + 1); q = g[::48]; o = q.copy(); a = np.exp(-.001 / .09)
    for i in range(1, len(q)): o[i] = min(q[i], 1 - (1 - o[i - 1]) * a)
    g = uniform_filter1d(np.minimum(g, np.interp(np.arange(len(g)), np.arange(len(o)) * 48, o)), L); return x * g[:, None], 20 * np.log10(g.min())
def kweight(x):
    """The ear's filter of ITU-R BS.1770 (48 kHz)"""
    return sosfilt(np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, .73248077421585], [1., -2., 1., 1, -1.99004745483398, .99007225036621]]), x, axis=0)
def blocks(x, d=.4, hop=.1):
    p = np.concatenate([[0], np.cumsum((kweight(x) ** 2).sum(1))]); i = np.arange(0, len(x) - sec(d) + 1, sec(hop)); return (p[i + sec(d)] - p[i]) / sec(d)
def loudness(x):
    b = blocks(x); L = lambda q: -.691 + 10 * np.log10(q + 1e-12); b = b[L(b) > -70]; return float(L(b[L(b) > L(b.mean()) - 10].mean()))
