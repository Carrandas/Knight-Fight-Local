"""The sky picture: Blender's physical sky (without sun disc) + the clouds of arena_clouds.cu -> assets/arena/sky.exr
  blender -b --factory-startup --python src/build/arena_sky.py -- clouds.raw W H"""
import bpy, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *
import cardqueue
raw, W, H = sys.argv[-3], int(sys.argv[-2]), int(sys.argv[-1]); SUN = unit([-.45, -.55, .75]); A = ROOT + '/assets/arena/'
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; w = bpy.data.worlds.new('sky'); S.world = w; w.use_nodes = True; nt = w.node_tree; bg = next(n for n in nt.nodes if n.type == 'BACKGROUND'); s = nt.nodes.new('ShaderNodeTexSky'); s.sun_disc = False; s.sun_elevation = float(np.arcsin(SUN[2])); s.sun_rotation = float(np.arctan2(SUN[0], SUN[1])); print('sky', s.sky_type, [p for p in s.bl_rna.properties.keys()][-14:])
for k, v in (('aerosol_density', .8), ('air_density', 1.1), ('ozone_density', 1.6), ('altitude', 100.)):
    if hasattr(s, k): setattr(s, k, v)
nt.links.new(s.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = 1
cd = bpy.data.cameras.new('c'); cd.type = 'PANO'; cd.panorama_type = 'EQUIRECTANGULAR'; c = bpy.data.objects.new('c', cd); S.collection.objects.link(c); S.camera = c; c.rotation_euler = (np.pi / 2, 0, -np.pi / 2)      # middle of the picture looks along +X
S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = 4; S.cycles.use_denoising = False; S.render.resolution_x, S.render.resolution_y = 1024, 512; S.render.image_settings.file_format = 'OPEN_EXR'; S.render.image_settings.color_depth = '32'; S.view_settings.view_transform = 'Raw'; f = A + 'sky_clear.exr'; S.render.filepath = f; bpy.ops.render.render(write_still=True)
im = bpy.data.images.load(f); q = np.array(im.pixels[:], np.float32).reshape(512, 1024, 4)[256:, ::-1, :3]                 # upper half, bottom row first; left-right turned: u grows with atan2(y, x)
print('clear sky: horizon', q[2].mean(0), 'middle', q[128].mean(0), 'zenith', q[-1].mean(0)); b = [int(1024 * (.5 + k / 4)) % 1024 for k in (0, 1, 2, -1)]; print('at 10 degrees +x +y -x -y', [q[28, k].round(2).tolist() for k in b])
def up(q):
    y = np.clip((np.arange(H) + .5) / H * 256 - .5, 0, 254.999); x = ((np.arange(W) + .5) / W * 1024 - .5) % 1024; i, j = y.astype(int), x.astype(int); a, b = (y - i)[:, None, None], (x - j)[None, :, None]; j2 = (j + 1) % 1024; g = lambda k: q[i + k][:, j] * (1 - b) + q[i + k][:, j2] * b; return (g(0) * (1 - a) + g(1) * a).astype(np.float32)
K = float(os.environ.get('SKY', '.105')); sky = up(q) * K; lum = sky.mean(-1, keepdims=True); v = ((np.arange(H) + .5) / H)[:, None, None]; sky = np.maximum(0, lum + (sky - lum) * 1.12) * (1. - .10 * np.exp(-v * 16.)); c = np.fromfile(raw, np.float32).reshape(H, W, 4)
if os.path.exists(A + 'cirrus.npy'): q = np.load(A + 'cirrus.npy').astype(np.float32); i = np.arange(H) * q.shape[0] // H; j = np.arange(W) * q.shape[1] // W; q = q[i][:, j][..., None]; sky = sky * (1 - q) + q * np.array([.92, .93, .95], np.float32) * (.30 + 1.1 * lum); print('cirrus', q.mean())      # thin high cloud behind the small ones
out = np.concatenate([sky * (1 - c[..., 3:]) + c[..., :3] * float(os.environ.get('CLOUD', '1.25')), np.ones((H, W, 1), np.float32)], -1); print('covered', c[: H // 2, :, 3].mean(), 'brightest', out.max((0, 1)))
o = bpy.data.images.new('sky', W, H, float_buffer=True, alpha=False); o.colorspace_settings.name = 'Non-Color'; o.pixels.foreach_set(out.astype(np.float32).ravel()); S.render.image_settings.color_depth = '16'; S.render.image_settings.exr_codec = 'ZIP'; S.render.image_settings.color_mode = 'RGB'; o.save_render(A + 'sky.new.exr', scene=S); os.replace(A + 'sky.new.exr', A + 'sky.exr'); print('SAVED sky', os.path.getsize(A + 'sky.exr') // 1000000, 'MB')
