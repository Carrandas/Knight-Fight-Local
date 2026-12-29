"""Effects + score -> out/soundtrack.wav (60 s, 48 kHz, about -16 LUFS, true peak below -1 dB).   python audio/mix.py [--table]
The music steps back under blows and voices, and is gone under the last clang."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fx_core import *
MUSIC, EFFECTS, GOAL = -17.5, -18., -16.            # loudness of each before they are added, and of the result
def read(f):
    x, sr = sf.read(f, dtype='float64'); x = np.stack([x, x], 1) if x.ndim == 1 else x[:, :2]
    if sr != SR: g = np.gcd(sr, SR); x = resample_poly(x, SR // g, sr // g)
    return np.concatenate([x[:N], np.zeros((max(0, N - len(x)), 2))])
def main():
    T = moments(); t = np.arange(N) / SR; e = read(ROOT + '/out/effects.wav'); e *= db(EFFECTS - loudness(e)); m = ROOT + '/out/music.wav'; have = os.path.exists(m)
    if have:
        m = read(m); m *= db(MUSIC - loudness(m)); k = np.load(STEMS + '/_key.npy').astype(float); L = 20 * np.log10(k + 1e-6); want = np.clip((L + 27) * .55, 0, 9)              # above -27 dB the music gives way, at most 9 dB
        g = np.zeros(len(want)); h = 0.
        for i, w in enumerate(want): h = w + (h - w) * (np.exp(-1 / 8) if w > h else np.exp(-1 / 260)); g[i] = h
        g = np.interp(np.arange(N) + 480, np.arange(len(g)) * 48, g); g += curve(t, [(0, 0), (T['hit1'] - .2, 0), (T['hit1'] - .07, 9), (T['hit1'], 7), (T['hit1'] + .5, 2), (28, 0), (39.5, 1), (T['hit2'] - .2, 1), (T['hit2'] - .07, 9), (T['hit2'], 7), (T['hit2'] + .6, 2), (T['fall'] - .1, 0), (T['fall'], 4), (T['fall'] + .7, 0), (60, 0)])
        c = T['clang']; end = curve(t, [(0, 1), (c - 1.2, 1), (c - .6, .6), (c - .2, .28), (c - .006, .22), (c, 0), (60, 0)]); m = m * (db(-g) * end)[:, None]
    else: print('no out/music.wav yet: effects only'); m = np.zeros((N, 2))
    c = T['clang']; held = curve(t, [(0, 1), (c - .42, 1), (c - .24, .16), (c - .10, .05), (c - .005, .045), (c - .001, 1), (60, 1)])[:, None]                # all breath is held just before the blades meet: a hole of a quarter of a second, then the clang
    y = (m + e) * held; red = 0
    for _ in range(4):
        y = y * db(GOAL - loudness(y)); y, r = limit(y, db(-1.4)); red = min(red, r)
        if abs(loudness(y) - GOAL) < .15: break
    f = ROOT + '/out/soundtrack.wav'; sf.write(f + '.new.wav', y, SR, subtype='PCM_24'); os.replace(f + '.new.wav', f); pk = max(np.abs(resample_poly(y[:, c], 4, 1)).max() for c in (0, 1))
    print('soundtrack.wav: %.1f LUFS, true peak %.1f dB, limiter at most %.1f dB' % (loudness(y), 20 * np.log10(pk), red))
    if '--table' in sys.argv:
        r = lambda x, n: 20 * np.log10(np.sqrt(np.mean(x[sec(STARTS[n]):sec(ENDS[n])] ** 2)) + 1e-9); print('shot music effects  sum'); [print(f'{n:4d} {r(m, n):6.1f} {r(e, n):6.1f} {r(y, n):6.1f}') for n in range(1, 31)]
if __name__ == '__main__': main()
