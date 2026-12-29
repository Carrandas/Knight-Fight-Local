"""Contact sheets from finished frames.
  python tools/sheet.py film work/tmp/a.jpg 1-10 [--n 4] [--dir out/frames_preview]   n moments of each shot, one row per shot, below each row the grey previz (--no-grey leaves it out)
  python tools/sheet.py row work/tmp/b.jpg 600-611 [--cols 4]                          consecutive film frames, larger"""
import os, sys
from PIL import Image, ImageDraw
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R + '/src'); os.chdir(R); import common as c
a = sys.argv[1:]; opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d; D = opt('--dir', 'out/frames_preview'); rng = lambda s: [n for x in s.split(',') for n in range(int(x.split('-')[0]), int(x.split('-')[-1]) + 1)]
def pic(i, w, grey=False):
    f = f'out/grey/{i:04d}.jpg' if grey else f'{D}/{i:04d}.png'
    if not os.path.exists(f): return Image.new('RGB', (w, round(w * 411 / 960)), (60, 0, 0))
    m = Image.open(f).convert('RGB'); return m.resize((w, round(w * m.height / m.width)), Image.LANCZOS)
if a[0] == 'film':
    n = opt('--n', 4); w = opt('--w', 480); rows = []
    for s in rng(a[2]):
        q = c.shot(s); fr = [q['start'] + round((q['frames'] - 1) * k / (n - 1)) for k in range(n)]; rows += [(s, fr, False)] + ([] if '--no-grey' in a else [(s, fr, True)])
    h = round(w * 411 / 960); S = Image.new('RGB', (w * n, h * len(rows))); d = ImageDraw.Draw(S)
    for y, (s, fr, g) in enumerate(rows):
        for x, f in enumerate(fr): S.paste(pic(f, w, g), (x * w, y * h)); d.text((x * w + 5, y * h + 3), f'{s} f{f - c.shot(s)["start"]}' + (' previz' if g else ''), fill=(255, 255, 0))
else:
    fr = rng(a[2]); n = opt('--cols', 4); w = opt('--w', 640); h = round(w * 411 / 960); S = Image.new('RGB', (w * n, h * -(-len(fr) // n))); d = ImageDraw.Draw(S)
    for i, f in enumerate(fr): S.paste(pic(f, w), (i % n * w, i // n * h)); d.text((i % n * w + 5, i // n * h + 3), str(f), fill=(255, 255, 0))
S.save(a[1], quality=88); print(a[1], S.size)
