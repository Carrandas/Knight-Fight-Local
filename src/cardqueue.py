"""One graphics card and 32 GB of memory for everybody. Two places for lit renders (a heavy job takes both), five for quick grey looks. Works across processes; a place of a process that has ended is freed."""
import os, time, atexit, ctypes, random, threading
from common import ROOT
DIR = ROOT.split('/work/dev/')[0] + '/work/gpu'; mine = []
def _alive(p):
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, p)
    if not h: return False
    c = ctypes.c_ulong(); ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(c)); ctypes.windll.kernel32.CloseHandle(h); return c.value == 259
def _grab(k, kind='place'):
    f = f'{DIR}/{kind}{k}'
    try: h = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(h, str(os.getpid()).encode()); os.close(h); mine.append(f); return True
    except OSError:
        try:
            q = open(f).read()
            if q and not _alive(int(q)): os.remove(f)
        except (OSError, ValueError): pass
        return False
class _Mem(ctypes.Structure): _fields_ = [('n', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ('total', 'free', 'a', 'b', 'c', 'd', 'e')]
def free_gb(): m = _Mem(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.free / 2 ** 30
def _waits():
    """Is there a living program that has asked for, or has, the whole card?"""
    try: p = int(open(f'{DIR}/faces0').read() or 0); return p != os.getpid() and p > 0 and _alive(p)
    except (OSError, ValueError): return False
def begin(look=False, faces=False):
    """Before a scene is loaded: at most 3 lit scenes in memory (2 render, 1 gets ready), and enough free memory (a lit scene takes about 8 GB, a grey one 3). Only one program at a time may pass, so that they do not all see the same free memory."""
    if os.environ.get('GPU_HELD'): return
    os.makedirs(DIR, exist_ok=True); t0 = time.time(); said = False; need = 4.5 if look else 9.
    if faces and not look:                                                    # a shot with the new faces takes up to 11 GB: it waits for all three scene places and then runs alone
        need = 10.5; got = set()
        while not _grab(0, 'faces'): time.sleep(.4 + random.random() * .3)
        while len(got) < 3: got |= {k for k in (0, 1, 2) if k not in got and _grab(k, 'scene')}; time.sleep(.2)
    elif not look:
        while _waits(): time.sleep(1.)                                          # a heavy shot stands in line for all places: do not slip in before it, or it never gets them
        while not any(_grab(k, 'scene') for k in (0, 1, 2)): time.sleep(.4 + random.random() * .3)
    while True:
        if _grab(0, 'door'):
            f = mine.pop()
            if faces and time.time() - t0 > 600: need = 8.5                       # the user's own programs take the rest; better slow than never
            if free_gb() > need: time.sleep(.2); threading.Timer(4., lambda: os.path.exists(f) and os.remove(f)).start(); atexit.register(lambda: os.path.exists(f) and open(f).read() == str(os.getpid()) and os.remove(f)); return
            os.remove(f)
        if not said and time.time() - t0 > 20: said = True; print('waiting for free memory...', flush=True)
        time.sleep(.5 + random.random() * .5)
def release():
    while mine:
        try: os.remove(mine.pop())
        except OSError: pass
atexit.register(release)
def acquire(heavy=False, look=False):
    if any('/scene' not in m for m in mine) or os.environ.get('GPU_HELD'): return
    os.makedirs(DIR, exist_ok=True); said = False; t0 = time.time()
    while True:
        got = next(([0] for k in range(4) if _grab(k, 'look')), []) if look else [k for k in (0, 1) if _grab(k)] if heavy else next(([k] for k in (0, 1) if _grab(k)), [])
        if len(got) == (2 if heavy else 1): return
        if heavy:
            for m in [m for m in mine if '/place' in m]: mine.remove(m); os.path.exists(m) and os.remove(m)
        if not said and time.time() - t0 > 5: said = True; print('waiting for the graphics card...', flush=True)
        time.sleep(.3 + random.random() * .4)
