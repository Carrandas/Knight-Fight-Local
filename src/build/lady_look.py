"""Check pictures of the ladies with the film's own pose, camera, lens, sun and sky, without the arena (a few seconds). Used by ladies.py --film shot:frame[:cropwidth],...  --shade 0/1 ; and alone on a saved actor:
  blender -b --factory-startup --python src/build/lady_look.py -- <file.blend> lady --film 25:14,15:10 --tag x"""
import bpy, sys, os, time
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
from mathutils import Matrix, Vector
from common import *
import skel
SUN = unit([-.45, -.55, .75])
def light(shade=False):
    S = bpy.context.scene
    with bpy.data.libraries.load(ROOT + '/assets/arena.blend') as (f, t): t.worlds = ['sky']
    S.world = t.worlds[0]; l = bpy.data.lights.new('film.sun', 'SUN'); l.energy = 7.; l.color = (1., .915, .79); l.angle = np.radians(.6); o = bpy.data.objects.new('sun', l); S.collection.objects.link(o); o.matrix_world = Matrix(mat4(frame_from(np.cross([0, 0, 1.], SUN), SUN), SUN * 60))
    def sheet(name, P, c, rough=.8):
        m = bpy.data.meshes.new(name); m.from_pydata(P, [], [(0, 1, 2, 3)]); q = bpy.data.objects.new(name, m); S.collection.objects.link(q); k = bpy.data.materials.new(name); k.use_nodes = True; b = next(n for n in k.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value = (*c, 1); b.inputs['Roughness'].default_value = rough; m.materials.append(k); return q
    sheet('curtain', [(-4, 13.5, 1.4), (4, 13.5, 1.4), (4, 13.5, 5.1), (-4, 13.5, 5.1)], (.06, .02, .13)); sheet('floor', [(-4, 9.9, 1.4), (4, 9.9, 1.4), (4, 13.6, 1.4), (-4, 13.6, 1.4)], (.30, .02, .025)); sheet('roof', [(-4.3, 9.9, 5.1), (4.3, 9.9, 5.1), (4.3, 13.9, 5.1), (-4.3, 13.9, 5.1)], (.06, .02, .12)); sheet('ground', [(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], (.10, .075, .055), .5)
    if shade: q = sheet('shade', [(-6, 9.3, 2.9), (4, 9.3, 2.9), (4, 9.3, 9), (-6, 9.3, 9)], (.3, .3, .3)); q.visible_camera = False; q.visible_diffuse = q.visible_glossy = False
def render_settings(spp):
    S = bpy.context.scene; S.render.engine = 'CYCLES'; P = bpy.context.preferences.addons['cycles'].preferences; P.compute_device_type = 'OPTIX'; P.get_devices(); [setattr(d, 'use', d.type == 'OPTIX') for d in P.devices]; C = S.cycles; C.device = 'GPU'; C.samples = spp; C.use_denoising = True; C.denoiser = 'OPTIX'; C.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; C.max_bounces = 6; C.diffuse_bounces = 3; C.glossy_bounces = 4; C.transmission_bounces = 4; C.transparent_max_bounces = 12; C.sample_clamp_indirect = 6; C.caustics_reflective = C.caustics_refractive = False; S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'; S.render.image_settings.file_format = 'PNG'; S.render.threads_mode = 'FIXED'; S.render.threads = 4
    if '--cpu' in sys.argv: C.device = 'CPU'; C.denoiser = 'OPENIMAGEDENOISE'
def film(who, col, args):
    """Poses the actor like the shot and renders a window round the head (width 1920 of the film, cut out)"""
    import cardqueue, tracks, lady_parts; S = bpy.context.scene; render_settings(int(args.get('spp', 32))); light(args.get('shade') == '1'); rig = next(o for o in col.all_objects if o.type == 'ARMATURE'); sk = skel.ACTORS[who]; cd = bpy.data.cameras.new('film'); co = bpy.data.objects.new('film', cd); S.collection.objects.link(co); S.camera = co; cd.sensor_width = 36; cd.sensor_fit = 'HORIZONTAL'; cd.clip_start = .05; tag = args.get('tag', who); meshes = [o for o in col.all_objects if getattr(o.data, 'shape_keys', None)]; got = False
    for q in args['film'].split(','):
        n, f, *w = q.split(':'); n, f = int(n), int(f); T = tracks.load(n, args.get('anim', 'cache/anim')); M = T.d['a/' + who][f + 1]; R = quat(M[:, :3, :3])
        for i, b in enumerate(sk.names): pb = rig.pose.bones[b]; pb.rotation_mode = 'QUATERNION'; pb.location = M[i, :3, 3] - sk.rest[b]; pb.rotation_quaternion = R[i]
        for o in meshes:
            for k in o.data.shape_keys.key_blocks[1:]: v = T.d.get(f'n/{who}/sk_{k.name}'); k.value = 0 if v is None else float(v[f + 1])
        for k in args.get('keys', '').split(','):
            if '=' in k:
                k, v = k.split('=')
                for o in meshes:
                    if k in o.data.shape_keys.key_blocks: o.data.shape_keys.key_blocks[k].value = float(v)
        C, lens = camera(n); C, lens = np.asarray(C)[f + 1], float(np.ravel(lens)[min(f + 1, np.size(lens) - 1)]); co.matrix_world = Matrix(C.tolist()); px = int(w[0]) if w else 640; hd = M[sk.names.index('head'), :3, 3] + [0, 0, .08 if px < 500 else -.15]; hd = hd if len(w) < 3 else sum(M[sk.names.index(b), :3, 3] for b in w[2].split('+')) / len(w[2].split('+')); p = np.linalg.inv(C) @ np.r_[hd, 1]; F = lens / 36 * 1920; sx, sy = p[0] / -p[2] * F, p[1] / -p[2] * F; zoom = float(w[1]) if len(w) > 1 else 1.; cd.lens = lens * 1920 / px; cd.shift_x, cd.shift_y = sx / px, sy / px; S.render.resolution_x = int(px * zoom); S.render.resolution_y = int(px * zoom * 1.1)
        for k in [k for k in T.d if k.startswith('p/sword_g')]:          # the grip and guard of the sword as plain rods
            if k.replace('p/', 'v/') in T.d and not T.d[k.replace('p/', 'v/')][f + 1]: continue
            for a_, b_, r_ in (((-.13, 0, 0), (.10, 0, 0), .014), ((.10, 0, 0), (1.05, 0, 0), .012), ((.10, -.1, 0), (.10, .1, 0), .010)): m = bpy.data.meshes.new('rod'); v_, f_ = lady_parts.tube(np.linspace(a_, b_, 5), r_); m.from_pydata(v_.tolist(), [], f_.tolist()); q_ = bpy.data.objects.new('rod', m); q_['graded'] = 1; S.collection.objects.link(q_); q_.matrix_world = Matrix(T.d[k][f + 1].tolist())
        for o in [o for o in S.collection.all_objects if o.get('graded') and o.name[:3] != 'rod' or o.get('old')]: bpy.data.objects.remove(o)
        import grade, assemble; had = set(bpy.data.objects); fr = np.arange(T.F) - 1.; grade.light({'n': n, 'T': T, 'scene': S, 'frames': fr, 'curves': assemble.curves}); S.frame_set(f); V = S.view_settings; V.exposure = .60 + grade.EXPOSE.get(n, 0.); V.use_white_balance = True; V.white_balance_temperature = 6700; V.white_balance_tint = 10; sun = bpy.data.lights['film.sun']; sun.color = (1., .865, .68); sun.energy = 8.2; grade.turn_sun(S)          # the film's own lamps and exposure
        for o in set(bpy.data.objects) - had: o['graded'] = 1
        cd.dof.use_dof = False; S.render.filepath = f'{ROOT}/work/ladies/r2/{tag}_{n}_{f}.png'
        if not got and '--cpu' not in sys.argv: cardqueue.acquire(); got = True
        t = time.time(); bpy.ops.render.render(write_still=True); [o.__setitem__('old', 1) for o in S.collection.all_objects if o.name[:3] == 'rod']; print('FILM %s %.1f s' % (q, time.time() - t), flush=True)
def sheet(who, col, args):
    """Close-ups in rest pose, turned toward the field: --sheet "view|key=.5,key=.3;view|..." ; views: f q p (front, three quarter, profile), b (bust), k (back)"""
    import cardqueue; S = bpy.context.scene; render_settings(int(args.get('spp', 48))); light(args.get('shade') == '1'); rig = next(o for o in col.all_objects if o.type == 'ARMATURE'); sk = skel.ACTORS[who]; A = Matrix.Translation((0, 10.9, 1.4)) @ Matrix.Rotation(-np.pi / 2, 4, 'Z'); _ = [(setattr(rig.pose.bones[b], 'rotation_mode', 'QUATERNION'), setattr(rig.pose.bones[b], 'location', A @ Vector(sk.rest[b]) - Vector(sk.rest[b])), setattr(rig.pose.bones[b], 'rotation_quaternion', A.to_quaternion())) for b in sk.names]; cd = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cd); S.collection.objects.link(co); S.camera = co; meshes = [o for o in col.all_objects if getattr(o.data, 'shape_keys', None)]; tag = args.get('tag', who); H = Vector(sk.rest['head']); '--cpu' in sys.argv or cardqueue.acquire(); sz = int(args.get('size', 560))
    for i, q in enumerate(args['sheet'].split(';')):
        v, _, ks = q.partition('|'); D = dict(k.split('=') for k in ks.split(',') if '=' in k)
        for o in meshes:
            for k in o.data.shape_keys.key_blocks[1:]: k.value = float(D.get(k.name, 0))
        p, l, w, asp = {'f': ((3, .25, .10), (.05, 0, .075), .25, 1.25), 'q': ((2.3, 1.9, .10), (.03, 0, .075), .27, 1.25), 'p': ((.03, 3, .09), (.03, 0, .07), .30, 1.2), 'b': ((3.4, 1.1, 0), (0, 0, -.17), .70, 1.2), 'k': ((-2.3, 1.0, .2), (0, 0, -.18), .75, 1.2), 'g': ((6, 1.4, -.3), (0, 0, -.62), 1.35, 1.45), 'e': ((2, .5, .10), (.10, .01, .09), .115, .6), 'h': ((2.2, 1.6, -.5), (.09, .32, -.735), .20, 1.0)}[v]; p, l = A @ (H + Vector(p)), A @ (H + Vector(l)); d = p - l; cd.sensor_width = 36; cd.lens = 36 * d.length / w; co.matrix_world = Matrix.Translation(p) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4(); S.render.resolution_x = sz; S.render.resolution_y = int(sz * asp); S.render.filepath = f'{ROOT}/work/ladies/r2/{tag}_{i}.png'; t = time.time(); bpy.ops.render.render(write_still=True); print('SHEET %s %.1f s' % (q, time.time() - t), flush=True)
if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:]; args = {a[i][2:]: a[i + 1] if i + 1 < len(a) and not a[i + 1].startswith('--') else '1' for i in range(2, len(a)) if a[i].startswith('--')}; import cardqueue; cardqueue.begin(look=True); bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(a[0]) as (s, d): d.collections = [a[1]]
    bpy.context.scene.collection.children.link(d.collections[0]); (sheet if 'sheet' in args else film)(a[1], d.collections[0], args); cardqueue.release()
