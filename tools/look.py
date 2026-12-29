"""Quick look at shots: renders frames in Blender and makes one contact sheet (and a small film).
  python tools/look.py 11,30 [--count 9] [--light] [--width 640] [--spp 12] [--film] [--out work/look] [--anim cache/anim] [--no crowd,fx] [--cam x,y,z,lx,ly,lz,lens] [--at 0,5,9]
Without --light: grey-shaded, for movement. With --light: Cycles. --film: every frame, also out/<shot>.mp4. Prints the sheet's path; then Read the picture."""
import argparse, glob, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + '/src'); import common as c; from PIL import Image, ImageDraw
B = r'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
p = argparse.ArgumentParser(); a = p.add_argument; a('shots'); a('--count', type=int, default=9); a('--light', action='store_true'); a('--width', type=int, default=640); a('--spp', type=int, default=12); a('--film', action='store_true'); a('--out', default='work/look'); a('--anim', default='cache/anim'); a('--no', default=''); a('--cam', default=''); a('--at', default=''); q = p.parse_args(); os.chdir(R)
def one(n):
    F = c.frames(n); at = [int(x) for x in q.at.split(',')] if q.at else list(range(F)) if q.film else sorted({round((F - 1) * i / max(1, q.count - 1)) for i in range(q.count)}); d = f'{q.out}/s{n:02d}'; os.makedirs(d, exist_ok=True); [os.remove(f) for f in glob.glob(d + '/*.png')]
    r = subprocess.run([B, '-b', '--factory-startup', '--python', 'src/assemble.py', '--', '--shot', str(n), '--at', ','.join(map(str, at)), '--width', str(q.width), '--spp', str(q.spp), '--out', d, '--anim', q.anim, *([] if q.light else ['--look']), *(['--no', q.no] if q.no else []), *(['--cam=' + q.cam] if q.cam else [])], capture_output=True, text=True, errors='replace'); t = r.stdout + r.stderr
    if 'DONE shot' not in t: return f'shot {n} FAILED\n' + '\n'.join(t.splitlines()[-25:])
    fs = sorted(glob.glob(d + '/*.png')); pick = fs if len(fs) <= 16 else [fs[round((len(fs) - 1) * i / 11)] for i in range(12)]; ims = [Image.open(f).convert('RGB') for f in pick]; cols = 3 if len(ims) > 4 else min(2, len(ims)); w, h = ims[0].size; S = Image.new('RGB', (w * cols, h * -(-len(ims) // cols)))
    for i, m in enumerate(ims): S.paste(m, (i % cols * w, i // cols * h)); ImageDraw.Draw(S).text((i % cols * w + 6, i // cols * h + 4), f'shot {n} frame {int(os.path.basename(pick[i])[:4]) - c.shot(n)["start"]}', fill=(255, 255, 0))
    f = f'{q.out}/s{n:02d}.jpg'; S.save(f, quality=90)
    if q.film: subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '24', '-start_number', os.path.basename(fs[0])[:4], '-i', d + '/%04d.png', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', f'{q.out}/s{n:02d}.mp4'])
    return f + '   ' + ' | '.join(x.strip() for x in t.splitlines() if 'DONE' in x or 'scene ready' in x or 'WARNING: src' in x)
with ThreadPoolExecutor(2) as ex: [print(r, flush=True) for r in ex.map(one, [int(x) for x in q.shots.split(',')])]
