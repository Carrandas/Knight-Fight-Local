"""Makes the film: motion -> frames -> picture + sound.
  python tools/film.py                         preview: renders all shots small, writes out/preview.mp4
  python tools/film.py --shots 11,13,20-24     only these again; the other frames stay as they were
  python tools/film.py --continue              only the frames that do not exist yet
  python tools/film.py --join                  only picture + sound from the frames that exist
  python tools/film.py --final                 full size, out/final.mp4; continues where it stopped
Frames that do not exist (a shot that could not be rendered) are taken from the grey previz (out/grey), so the film is always complete."""
import argparse, glob, os, subprocess, sys, threading, time, queue, json
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/src', R + '/src/anim']; os.chdir(R); import common as c
B = r'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
p = argparse.ArgumentParser(); a = p.add_argument; a('--shots', default='1-30'); a('--final', action='store_true'); a('--width', type=int, default=0); a('--spp', type=int, default=0); a('--join', action='store_true'); a('--jobs', type=int, default=0, help='Blenders side by side; 3 (preview): the third only starts while 13 GB of memory are free; 1 for --final: two shots at 1920 wide overfill the 10 GB of the card and then hardly move'); a('--no-build', action='store_true'); a('--continue', dest='cont', action='store_true', help='preview: leave the frames that exist'); a('--frames', default='', help='for a test: only these film frames, e.g. 100-103'); a('--anim', default='', help='for a test: motion from another folder'); a('--no-join', action='store_true', help='only the frames; several of these may run side by side, --join afterwards'); a('--out', default=''); q = p.parse_args()
W, S = q.width or (1920 if q.final else 960), q.spp or (96 if q.final else 128); D = q.out or ('out/frames' if q.final else 'out/frames_preview'); os.makedirs(D, exist_ok=True); H = int(round(W * 822 / 1920 / 2) * 2); t0 = time.time()
say = lambda *x: print(f'{int(time.time() - t0) // 60:3d}:{int(time.time() - t0) % 60:02d} ', *x, flush=True)
def numbers(s): return [n for x in s.split(',') if x for n in (range(int(x.split('-')[0]), int(x.split('-')[-1]) + 1))]
shots = numbers(q.shots); only = set(numbers(q.frames)) if q.frames else None
if not q.join:
    if not q.no_build:
        first = [n for n in (13, 22, 23, 24, 27) if n in shots]; rest = [n for n in shots if n not in first]; r = subprocess.run([sys.executable, 'src/anim/build.py', ','.join(map(str, first))], capture_output=True, text=True, errors='replace') if first else None          # 24 starts from the pose that 23 leaves in cache/share, 29 from that of 27: one after the other, before all else
        [say(x) for x in ((r.stdout + r.stderr).splitlines() if r else ()) if 'WARNING' in x or 'Error' in x]
        ps = [subprocess.Popen([sys.executable, 'src/anim/build.py', ','.join(map(str, rest[k::4]))], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace') for k in range(4) if rest[k::4]]
        [say(x) for q_ in ps for x in q_.communicate()[0].splitlines() if 'WARNING' in x or 'Error' in x]; say('motion ready')
    COST = {}; tf = 'cache/shot_times.json'                                             # seconds per shot of the last render (else: number of frames): longest first, so that nothing long is left for the end
    try: COST = json.load(open(tf))
    except (OSError, ValueError): pass
    cost = lambda n: COST.get(str(n), [2., 40.])[0] * c.frames(n) + COST.get(str(n), [2., 40.])[1]
    todo = queue.Queue(); [todo.put(n) for n in sorted(shots, key=lambda n: -cost(n))]; bad = []; lock = threading.Lock()
    def work(k):
        import cardqueue
        while True:
            while k > 1 and not todo.empty() and cardqueue.free_gb() < 13: time.sleep(2)    # the third Blender only next to light shots; it gets its scene ready while two render
            try: n = todo.get_nowait()
            except queue.Empty: return
            s = c.shot(n); fr = [f for f in range(s['frames']) if (not only or s['start'] + f in only) and not ((q.final or q.cont) and os.path.exists(f"{D}/{s['start'] + f:04d}.png"))]
            if not fr: continue
            t1 = time.time()
            for attempt in (1, 2, 3):                                                      # a crash costs only the unfinished frames; an older picture stays until its new one is there
                left = [f for f in fr if attempt == 1 or not os.path.exists(f"{D}/{s['start'] + f:04d}.png") or os.path.getmtime(f"{D}/{s['start'] + f:04d}.png") < t1 - 1]
                if not left: break
                r = subprocess.run([B, '-b', '--factory-startup', '--python', 'src/assemble.py', '--', *(['--anim', q.anim] if q.anim else []), '--shot', str(n), '--at', ','.join(map(str, left)), '--width', str(W), '--spp', str(S), '--out', D], capture_output=True, text=True, errors='replace'); t = r.stdout + r.stderr
                for x in t.splitlines():
                    if 'WARNING: src' in x: say(f'shot {n}', x.strip())
                if 'DONE shot' in t:
                    d = next(x for x in t.splitlines() if 'DONE shot' in x); per = float(d.split(',')[-1].split()[0]); whole = time.time() - t1; say(d, f'| {whole:.0f} s, of which getting ready {whole - per * len(left):.0f} s')
                    if attempt == 1 and len(fr) > 9 and W < 1200:
                        with lock:
                            COST[str(n)] = [round(per, 2), round(max(5., whole - per * len(fr)), 1)]
                            with open(tf + '.part', 'w') as h: json.dump(COST, h)
                            os.replace(tf + '.part', tf)
                    break
                say(f'shot {n} attempt {attempt} failed:', ' / '.join(t.strip().splitlines()[-4:]))
            else: bad.append(n)
    os.environ['CARD_PLACES'] = '1'; th = [threading.Thread(target=work, args=(k,)) for k in range(q.jobs or (1 if q.final else 3))]; [(x.start(), time.sleep(.5)) for x in th]; [x.join() for x in th]
    say('frames ready', f'shots that failed: {bad}' if bad else '')
if only or q.no_join: sys.exit()
# picture: a breath of vignette, NO added grain (the user does not want it); grey previz where a frame is missing
N = c.META['total']; seq = D + '/seq'; os.makedirs(seq, exist_ok=True); miss = [i for i in range(N) if not os.path.exists(f'{D}/{i:04d}.png')]
for f in glob.glob(seq + '/*.png'): os.remove(f)                                          # links only, the frames themselves stay
for i in range(N):
    if i not in miss: os.link(f'{D}/{i:04d}.png', f'{seq}/{i:04d}.png')
if miss:
    from PIL import Image
    say(len(miss), 'frames are still grey previz'); from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex: list(ex.map(lambda i: Image.open(f'out/grey/{i:04d}.jpg').convert('RGB').resize((W, H)).save(f'{seq}/{i:04d}.png', compress_level=1), miss))
LIFT = {1: 1.13, 2: 1.00, 3: 1.15, 4: 1.05, 8: 1.18, 11: 1.05, 12: 1.14, 13: 1.03, 14: 1.10, 15: 1.15, 16: 1.06, 18: 1.04, 20: 1.08, 23: 1.03, 24: 1.20, 25: 1.15, 26: 1.03, 27: 1.11, 28: 1.15, 30: 1.03}          # the print: shots in the shade are lifted (gamma), so that the whole stays a sunny morning; preview and full film alike
PRINT = ','.join(f"eq=gamma={g}:contrast={1 + (g - 1) * .35:.3f}:saturation={1 + (g - 1) * .45:.3f}:enable='between(n,{c.shot(n)['start']},{c.shot(n)['start'] + c.frames(n) - 1})'" for n, g in LIFT.items()) + ',colorbalance=rm=.010:bm=-.012:rh=.012:bh=-.018'      # and a touch of morning warmth
snd = 'out/soundtrack.wav' if os.path.exists('out/soundtrack.wav') else None
o = 'out/final.mp4' if q.final else 'out/preview.mp4'; tmp = o[:-4] + '.part.mp4'
cmd = ['ffmpeg', '-v', 'error', '-y', '-framerate', '24', '-i', seq + '/%04d.png'] + (['-i', snd] if snd else ['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo']) + ['-vf', f"scale={W}:{H},{PRINT},vignette=PI/13:eval=init,format=yuv420p", '-r', '24', '-frames:v', str(N), '-t', f'{N / 24}', '-c:v', 'libx264', '-preset', 'slow' if q.final else 'veryfast', '-crf', '17' if q.final else '17', '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-movflags', '+faststart', tmp]
r = subprocess.run(cmd, capture_output=True, text=True); assert r.returncode == 0, r.stderr[-1500:]; os.replace(tmp, o); say('written', o, subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,width,height,nb_frames,duration', '-of', 'csv=p=0', o], capture_output=True, text=True).stdout.replace('\n', ' | '))
