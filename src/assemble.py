"""Puts one shot together and renders it. Inside Blender:
  blender -b --factory-startup --python src/assemble.py -- --shot 30 [--at 0,20,71 | --from 0 --to 72] [--width 960] [--spp 16] [--look] [--out work/x] [--save file.blend] [--no arena,fx,crowd] [--anim cache/anim]
--look: quick grey-shaded picture without light (Workbench), for judging movement. Frames are shot frames, 0 = the first; files are named by film frame."""
import bpy, sys, os, time, argparse, importlib, glob, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mathutils import Matrix
from common import *
from common import _staging
import bl, skel, tracks, cardqueue
def arguments():
    p = argparse.ArgumentParser(); a = p.add_argument; a('--shot', type=int, required=True); a('--at', default=''); a('--from', dest='a', type=int, default=0); a('--to', dest='b', type=int, default=None); a('--width', type=int, default=960); a('--spp', type=int, default=16); a('--look', action='store_true'); a('--out', default='work/out'); a('--save', default=''); a('--no', default=''); a('--anim', default='cache/anim'); a('--heavy', action='store_true'); a('--one', action='store_true', help='frame by frame, the slow way'); a('--skip', action='store_true', help='leave finished frames alone'); a('--cam', default='', help='own camera for a check: x,y,z,look x,y,z,lens'); return p.parse_args(sys.argv[sys.argv.index('--') + 1:])
def curves(o, path, values, frames, group=None, linear=True, index0=0):
    """Writes values (rows, k) as animation curves of o.path"""
    ad = o.animation_data or o.animation_data_create()
    if not ad.action: ad.action = bpy.data.actions.new(o.name); s = ad.action.slots.new(o.id_type, o.name); ad.action_slot = s; ad.action.layers.new('l').strips.new(type='KEYFRAME')
    bag = ad.action.layers[0].strips[0].channelbag(ad.action_slot, ensure=True); values = np.asarray(values, float); values = values[:, None] if values.ndim == 1 else values
    for i in range(values.shape[1]):
        c = bag.fcurves.new(path, index=i + index0); c.keyframe_points.add(len(frames)); co = np.empty(2 * len(frames)); co[0::2] = frames; co[1::2] = values[:, i]; c.keyframe_points.foreach_set('co', co); c.keyframe_points.foreach_set('interpolation', np.ones(len(frames), int) if linear else np.zeros(len(frames), int)); c.update()
def steady(q):
    """Quaternions without sign jumps"""
    q = q.copy()
    for i in range(1, len(q)): q[i] *= -1. if q[i] @ q[i - 1] < 0 else 1.
    return q
def move(o, M, frames):
    o.rotation_mode = 'QUATERNION'; curves(o, 'location', M[:, :3, 3], frames); s = np.linalg.norm(M[:, :3, :3], axis=1); curves(o, 'rotation_quaternion', steady(quat(M[:, :3, :3] / s[:, None, :])), frames)
    if abs(s - 1).max() > 1e-3: curves(o, 'scale', s, frames)
def show(objs, vis, frames):
    if vis.all(): return
    for o in objs:
        if not vis.any(): o.hide_render = o.hide_viewport = True; continue
        for p in ('hide_render', 'hide_viewport'): curves(o, p, 1. - vis.astype(float), frames, linear=False)
def animate(rig, sk, M, frames):
    """World matrices onto the flat skeleton: rest axes are the world axes, so a bone's own turn is its world rotation"""
    q = quat(M[:, :, :3, :3])
    for i, b in enumerate(sk.names): pb = rig.pose.bones[b]; pb.rotation_mode = 'QUATERNION'; p = f'pose.bones["{b}"].'; curves(rig, p + 'location', M[:, i, :3, 3] - sk.raw[b], frames); curves(rig, p + 'rotation_quaternion', steady(q[:, i]), frames); pb.scale = sk.size.get(b, (1, 1, 1))
def parameters(T, name, objs, frames):
    for k, v in T.d.items():
        if not k.startswith(f'n/{name}/'): continue
        p = k.split('/')[2]
        if p.startswith('show_'): show([o for o in objs if o.get('part') == p[5:]], v > .5, frames); continue
        for o in objs:
            if p.startswith('sk_'):
                ks = getattr(o.data, 'shape_keys', None)
                if ks and p[3:] in ks.key_blocks: curves(ks, f'key_blocks["{p[3:]}"].value', v, frames)
            else: o[p] = float(v[0]); (curves(o, f'["{p}"]', v, frames) if np.ptp(v) > 1e-6 else None)
def standin_arena():
    m = bl.material; c = bl.coll('arena')
    def box(n, size, at, mat): x, y, z = np.array(size) / 2; V = [(a * x + at[0], b * y + at[1], d * z + at[2]) for d in (-1, 1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; return bl.mesh(n, V, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], c, mat, False)
    mud, wood, seat, purple, gold = m('s.mud', (.09, .06, .04), .5), m('s.wood', (.2, .14, .09), .8), m('s.seat', (.16, .12, .09), .9), m('s.purple', (.08, .02, .12), .9), m('s.gold', (.6, .4, .12), .4, 1); box('ground', (400, 400, 1), (0, 0, -.5), mud); box('rail', (90, .1, .55), (0, 0, .95), wood)
    for x in np.arange(-45, 45.1, 3): box('post', (.14, .14, 1.35), (x, 0, .67), wood)
    for side in (-1, 1):
        for r in range(5): box('step', (72, 1, .45 + r * .45), (0, side * (11 + r), (.45 + r * .45) / 2), seat)
        box('front', (72, .1, 1.1), (0, side * 10.2, .55), wood)
    box('box', (8, 3.4, 1.4), (0, 12, .7), wood); box('back', (8, .15, 4), (0, 13.6, 3.2), purple); box('roof', (8.6, 4, .2), (0, 11.9, 5.1), purple); box('rail2', (8, .14, .1), (0, 10.3, 2.2), gold); [box('col', (.18, .18, 3.7), (x, 10.3, 3.2), gold) for x in (-3.95, 3.95)]
    tree = m('s.tree', (.05, .09, .03), .9)
    for i in range(34):
        for side in (-1, 1): V, F = bl.tube((-66 + i * 4, side * 25, 0), (-66 + i * 4, side * 25, 7), 3.5, 3); bl.mesh('tree', V, F, c, tree)
def sky():
    """Stand-in light; the arena brings its own world and sun"""
    S = bpy.context.scene; w = bpy.data.worlds.new('sky'); S.world = w; w.use_nodes = True; nt = w.node_tree; bg = next(n for n in nt.nodes if n.type == 'BACKGROUND'); s = nt.nodes.new('ShaderNodeTexSky'); s.sun_elevation = np.radians(46); s.sun_rotation = np.radians(207); nt.links.new(s.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = .13
def setup(n, no=(), anim='cache/anim', look=False):
    """Builds the scene of shot n; returns (tracks, frames per row). Scene frame = shot frame."""
    arena = f'{ROOT}/cache/arena_look.blend' if look and os.path.exists(f'{ROOT}/cache/arena_look.blend') else f'{ROOT}/assets/arena.blend'; real = os.path.exists(arena) and 'arena' not in no
    if real: bpy.ops.wm.open_mainfile(filepath=arena)
    else: bpy.ops.wm.read_factory_settings(use_empty=True)
    S = bpy.context.scene
    if not S.world: sky()
    if not real and 'ground' not in no: standin_arena()
    T = tracks.load(n, anim) or tracks.Tracks(n); [T.d.setdefault(k[:-6] + 'hair', 1 - T.d[k]) for k in list(T.d) if k.endswith('/show_helmet')]; [T.d.setdefault('n/shield_w/mud', T.d[k]) for k in ('n/white/mud',) if k in T.d]; fr = np.arange(T.F) - 1.; S.render.fps = FPS; S.frame_start, S.frame_end = 0, T.F - 3; col = bl.coll('actors'); ctx = {'T': T, 'n': n, 'frames': fr, 'rigs': {}, 'props': {}, 'scene': S, 'look': look, 'curves': curves, 'move': move, 'show': show}
    for k in sorted(T.d):
        if k[0] == 'a':
            name = k[2:]; c = bl.load('actors', name, col)
            if not c: c = bl.coll(name, col); bl.standin(name, c)
            rig = next(o for o in c.all_objects if o.type == 'ARMATURE')
            for f in sorted(glob.glob(f'{ROOT}/assets/actors/{name}_*.blend')):     # parts by another author (heads, hair), made for the same skeleton
                if '.new' in f: continue
                e = bl.load('actors', os.path.basename(f)[:-6], c)
                for o in list(e.all_objects):
                    if o.type == 'ARMATURE': bpy.data.objects.remove(o); continue
                    for m in o.modifiers:
                        if m.type == 'ARMATURE': m.object = rig
                    if o.parent is None: o.parent = rig
            ctx['rigs'][name] = rig; animate(rig, skel.ACTORS[name], T.d[k], fr); objs = [o for o in c.all_objects if o is not rig]; parameters(T, name, objs, fr); show(objs, T.d['v/' + name], fr)
        if k[0] == 'p':
            name = k[2:]; c = bl.load('props', name.split('#')[0], col); 
            if c: root = next(o for o in c.all_objects if o.parent is None); objs = list(c.all_objects)
            else: root = bl.standin_prop(name, col); objs = [root, *root.children]
            ctx['props'][name] = root; M_ = np.array(T.d[k], float)
            if name == 'helmet_d': M_[:, :3, :3] *= skel.DARK.size['head'][0]
            move(root, M_, fr); parameters(T, name, objs, fr); show(objs, T.d['v/' + name], fr)
    M, lens = camera(n); cd = bpy.data.cameras.new('film'); co = bpy.data.objects.new('film', cd); S.collection.objects.link(co); S.camera = co; cd.lens = lens; cd.sensor_width = 36; cd.clip_start, cd.clip_end = .05, 3000; move(co, M, fr); ctx['cam'] = co
    row = _staging()['rows'][shot(n)['start']]['racks']
    for i, q in enumerate(('rack_w.taken', 'rack_d.taken')):                 # three spare lances, two once the knight has taken one
        if q in bpy.data.objects and row[i] < 3: bpy.data.objects[q].hide_render = bpy.data.objects[q].hide_viewport = True
    for part in ('live', 'crowd', 'cloth', 'ribbon', 'fx', 'grade'):              # optional modules with add(ctx): flags and grass, people in the stands, cloth and hair in motion, mud and splinters, light and lens per shot
        if part in no or not os.path.exists(f'{ROOT}/src/{part}.py'): continue
        t = time.time()
        try: importlib.import_module(part).add(ctx); print(f'  {part}: {time.time() - t:.1f} s', flush=True)
        except Exception:
            if 'strict' in no: raise
            print(f'  WARNING: src/{part}.py failed, left out:', traceback.format_exc().strip().splitlines()[-1], flush=True)
    return ctx
def renderer(S, width, spp, look):
    S.render.resolution_x = width; S.render.resolution_y = int(round(width * 822 / 1920 / 2) * 2); S.render.resolution_percentage = 100; S.render.image_settings.file_format = 'PNG'; S.render.image_settings.color_depth = '8'; S.render.film_transparent = False
    if look: S.render.engine = 'BLENDER_WORKBENCH'; S.display.shading.light = 'STUDIO'; S.display.shading.color_type = 'MATERIAL'; S.display.shading.show_shadows = True; S.display.shading.show_cavity = True; S.display.render_aa = '5'; S.view_settings.view_transform = 'Standard'; return
    S.render.engine = 'CYCLES'; P = bpy.context.preferences.addons['cycles'].preferences; P.compute_device_type = 'OPTIX'; P.get_devices()
    for d in P.devices: d.use = d.type == 'OPTIX'
    C = S.cycles; C.device = 'GPU'; C.samples = spp; C.use_adaptive_sampling = False; C.use_denoising = True; C.denoiser = 'OPENIMAGEDENOISE'; C.denoising_use_gpu = True; C.denoising_prefilter = 'ACCURATE'; C.denoising_quality = 'HIGH'; C.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; C.max_bounces = 6; C.diffuse_bounces = 3; C.glossy_bounces = 4; C.transmission_bounces = 4; C.transparent_max_bounces = 12; C.sample_clamp_indirect = 6; C.caustics_reflective = C.caustics_refractive = False; C.use_light_tree = False; S.render.use_persistent_data = True; S.render.use_motion_blur = True; S.render.motion_blur_shutter = .5; S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'
def main():
    a = arguments(); n = a.shot
    if a.look: cardqueue.acquire(look=True)
    import newheads; cardqueue.begin(a.look, faces=sum(v[0] for v in newheads.PLAN.get(n, {}).values()) > 1.)          # only much hair (shot 3: 8.5 GB) makes a shot run alone; under a helmet 4.6 to 5.3 GB (measured in round 3, after the strands were thinned)
    t = time.time(); ctx = setup(n, a.no.split(','), a.anim, a.look); S = ctx['scene']; (a.look or 'newheads' in a.no.split(',')) or newheads.add(ctx); ctx['frames_to_do'] = a.at; renderer(S, a.width, a.spp, a.look); S.render.motion_blur_shutter = ctx.get('shutter', .5)
    if a.width < 1200 and n in (1, 3, 4, 5, 6, 7, 16, 17, 18, 19): S.render.use_motion_blur = False          # calm shots: blur is hardly seen in the small preview, and Blender works the scene out three times more for it; the full film has it everywhere
    if a.cam:
        q = [float(x) for x in a.cam.split(',')]; co = ctx['cam']; co.animation_data_clear(); d = np.array(q[:3]) - q[3:6]; R = frame_from(np.cross([0, 0, 1.], d), [0, 0, 1.]); z = unit(d); x = unit(np.cross([0, 0, 1.], z)); co.matrix_world = Matrix(mat4(np.stack([x, np.cross(z, x), z], -1), q[:3])); co.data.lens = q[6] if len(q) > 6 else 35; co.data.dof.use_dof = False
    if 'quick' not in a.no.split(','):
        ctx['own_camera'] = bool(a.cam)
        try: import quick; quick.bare(ctx, a.width) if a.look else quick.add(ctx, a.width, a.spp)
        except Exception: print('  WARNING: src/quick.py failed:', traceback.format_exc().strip().splitlines()[-3:], flush=True)
    if a.save: bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save)); print('SAVED', a.save)
    fr = [int(x) for x in a.at.split(',')] if a.at else list(range(a.a, a.b if a.b is not None else frames(n))); out = a.out if os.path.isabs(a.out) else f'{ROOT}/{a.out}'; os.makedirs(out, exist_ok=True); print(f'  scene ready: {time.time() - t:.1f} s', flush=True)
    todo = [f for f in fr if not (a.skip and os.path.exists(f"{out}/{shot(n)['start'] + f:04d}.png"))]
    if todo and not a.look: cardqueue.acquire(a.heavy)
    t = time.time()
    if a.look or a.one:
        for f in todo: name = f"{out}/{shot(n)['start'] + f:04d}"; S.frame_set(f); S.render.filepath = name + '.part.png'; bpy.ops.render.render(write_still=True); os.replace(name + '.part.png', name + '.png')
    else:                                                                     # as an animation: Blender then evaluates the scene only for the picture, not a second time for a window that nobody sees
        S.render.image_settings.compression = 15; S.render.use_overwrite = True; S.render.use_placeholder = False; S.render.use_file_extension = True; tmp = f'{out}/part{n:02d}_{os.getpid()}_'; S.render.filepath = tmp + '####'
        def written(*_):
            f = S.frame_current; q = f'{tmp}{f:04d}.png'
            if os.path.exists(q): os.replace(q, f"{out}/{shot(n)['start'] + f:04d}.png")
        bpy.app.handlers.render_write.append(written); runs = []
        for f in todo: runs[-1].append(f) if runs and f == runs[-1][-1] + 1 else runs.append([f])
        for r in runs: S.frame_start, S.frame_end, S.frame_step = r[0], r[-1], 1; bpy.ops.render.render(animation=True)
    print(f'DONE shot {n}: {len(todo)} frames, {(time.time() - t) / max(1, len(todo)):.2f} s per frame', flush=True)
if __name__ == '__main__':
    try: main()
    except Exception:
        import traceback; traceback.print_exc(); print('FAILED', flush=True); os._exit(1)
