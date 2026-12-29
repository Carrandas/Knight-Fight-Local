"""assets/arena.blend without trees, straw, clods, castle -> cache/arena_look.blend, for quick grey looks. Run again after every change of the arena."""
import bpy, os; R = os.getcwd().replace('\\', '/'); bpy.ops.wm.open_mainfile(filepath=R + '/assets/arena.blend')
for o in list(bpy.data.objects):
    c = o.users_collection[0].name if o.users_collection else ''
    if c.split('.')[0] in ('trees', 'castle', 'tents') or (c == 'ground' and not o.name.startswith('mud')): bpy.data.objects.remove(o)
for i in list(bpy.data.images): bpy.data.images.remove(i)
bpy.ops.outliner.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=R + '/cache/arena_look.new.blend', compress=False); os.replace(R + '/cache/arena_look.new.blend', R + '/cache/arena_look.blend'); print('SAVED')
