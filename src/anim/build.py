"""Collects everybody's motion per shot:  python src/anim/build.py 11,13 [--to work/me/anim] [--strict]
Order: rough version (first.py) -> horses (horse_motion.py) -> the modules below. A module has SHOTS = {number: function(T)}; the function reads T.poses['whiteHorse'] and calls T.actor / T.prop / T.par / T.event, which replaces the rough version."""
import sys, os, importlib, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tracks import Tracks
import first
MODULES = ['calm', 'charge', 'flight', 'fall', 'leap', 'getup', 'foot2', 'court', 'gasp', 'princess', 'faces']
if os.environ.get('FALL', 'b') == 'b': MODULES = [{'flight': 'flight_b', 'fall': 'fall_b'}.get(m, m) for m in MODULES]          # round 4: the acted fall (FALL=a: the simulated one of round 3)
def build(n, folder='cache/anim', strict=False):
    T = Tracks(n); first.shot_first(n, T); failed = []
    def safely(what, f):
        try: f()
        except Exception:
            if strict: raise
            failed.append(what)
            print(f'WARNING shot {n}: {what} failed:', traceback.format_exc().strip().splitlines()[-3:], flush=True)
    def horses():
        import horse_motion
        for h in ('whiteHorse', 'darkHorse'):
            r = horse_motion.horse(n, h)
            if r: T.actor(h, r[0], r[1]); T.events += r[2]
    safely('horse_motion', horses)
    for m in MODULES:
        if os.path.exists(f'{ROOT}/src/anim/{m}.py'):
            def go(m=m):
                M = importlib.import_module(m)
                if n in M.SHOTS: M.SHOTS[n](T)
            safely(m, go)
    if failed and os.path.exists(f'{ROOT}/{folder}/{n:02d}.npz'): print(f'WARNING shot {n}: {failed} failed, so the last good motion stays', flush=True); return
    T.save(folder)
if __name__ == '__main__':
    a = sys.argv[1:]; to = a[a.index('--to') + 1] if '--to' in a else 'cache/anim'; [build(int(n), to, '--strict' in a) for n in (a[0].split(',') if a and a[0][0].isdigit() else range(1, 31))]
