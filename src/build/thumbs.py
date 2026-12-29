"""The thumb exists twice: stretched (moves with its own bones) and closed over the fingers (stiff with the hand). Which one is seen follows from how far the thumb bone is turned against the hand, so every fist, whoever animated it, has its thumb round the grip."""
import numpy as np
def switch(o, rig, shut, at=.62):
    """Hides left or right thumb of object o while it is not wanted; at: angle in radians between thumb tip and hand"""
    y = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', y); y = y.reshape(-1, 3)[:, 1]
    for s, m in (('.L', y > 0), ('.R', y <= 0)):
        g = o.vertex_groups.new(name='side' + s); g.add(np.nonzero(m)[0].tolist(), 1, 'REPLACE'); q = o.modifiers.new('thumb' + s, 'MASK'); q.vertex_group = g.name; q.invert_vertex_group = True
        for p in ('show_render', 'show_viewport'):
            d = q.driver_add(p).driver; v = d.variables.new(); v.name = 'a'; v.type = 'ROTATION_DIFF'
            for t, b in zip(v.targets, ('hand' + s, 'thumb2' + s)): t.id = rig; t.bone_target = b
            d.type = 'SCRIPTED'; d.expression = f'a < {at}' if shut else f'a >= {at}'
