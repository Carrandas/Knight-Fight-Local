"""Wind: the flags on their masts, the valance and gold fringe of the royal box. Geometry Nodes with the time of the film, so every frame (and part of a frame) can be drawn on its own."""
import bpy, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build'))
from common import *
def _tree(name, make):
    """Moves every point: make(g, time) returns the new position"""
    from arena_kit import Nodes, S
    t = bpy.data.node_groups.new(name, 'GeometryNodeTree'); t.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); t.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); g = Nodes(t); a = t.nodes.new('NodeGroupInput'); z = t.nodes.new('NodeGroupOutput')
    def at(k): n = t.nodes.new('GeometryNodeInputNamedAttribute'); n.data_type = 'FLOAT'; n.inputs[0].default_value = k; return S(g, next(o for o in n.outputs if o.enabled and o.name == 'Attribute'))
    s = t.nodes.new('GeometryNodeSetPosition'); t.links.new(a.outputs[0], s.inputs['Geometry']); p, off = make(g, at, S(g, t.nodes.new('GeometryNodeInputSceneTime').outputs['Seconds'])); t.links.new((p or off).o, s.inputs['Position' if p else 'Offset']); t.links.new(s.outputs[0], z.inputs[0]); return t
def flags(t0):
    def make(g, at, sec):
        t = sec + t0; u, v, ph, ax, ay, az, L = (at(k) for k in ('along', 'across', 'phase', 'ax', 'ay', 'az', 'length')); sin, m = g.sin, g.math
        gust = .66 + .24 * sin(t * 1.15 - ax * .05) + .10 * sin(t * 2.7 + ph)                        # 0 slack, 1 strong; gusts run along the field
        turn = .30 * sin(t * .8 - ax * .05 + .7) + .13 * sin(t * 2.1 + ph) + .28                    # where the wind blows to: along the field, a little toward the box
        w = 9.5 * t + ph; a = u * (.20 + .80 * u ** .6) * (1.15 - .35 * gust)
        y = a * (.115 * sin(u * 7.4 - w) + .045 * sin(u * 13.7 - w * 1.63 + v * 3. + ph) + .022 * sin(u * 24. - w * 2.4 + v * 5.))
        x = u * L * (.90 + .05 * gust - .035 * (1. + m('COSINE', u * 7.4 - w)) * u); droop = (1. - gust) * .60 + .05; z = v * (1. - .05 * sin(u * 9. - w)) - droop * u ** 1.35 * L * .62 + .035 * u * sin(u * 6. - w * .9 + 1.)
        x = x * (1. - .30 * droop * u); c, s = m('COSINE', turn), sin(turn); return g.vec(ax + x * c - y * s, ay + x * s + y * c, az + z), None
    return _tree('wave.flags', make)
def hang(t0):
    def make(g, at, sec):
        t = sec + t0; h, q, nx, ny = (at(k) for k in ('hang', 'along', 'nx', 'ny')); a = g.sin(t * 2.3 - q * .55) * .55 + g.sin(t * 3.7 - q * 1.3 + 1.) * .3 + g.sin(t * 6.1 + q * 2.9) * .15; b = g.math('POWER', h, 1.5); d = b * (.016 * a + .008); return None, g.vec(nx * d, ny * d, b * a * a * .004)
    return _tree('wave.hang', make)
BEAK = (-11.96, 15.8)                                          # mast (x, y) of that flag
def add(ctx):
    if ctx.get('look'): return
    t0 = shot(ctx['n'])['start'] / FPS
    for names, make in ((('flags',), flags), (('valance', 'fringe'), hang)):
        o = [bpy.data.objects[k] for k in names if k in bpy.data.objects]
        if o:
            t = make(t0)
            if ctx['n'] == 29 and 'flags' in names:                                            # the white flag right behind White's helmet looked like a beak: rolled up on its mast in this shot
                for q in o:
                    A = q.data.attributes; near = lambda k, v: np.abs(np.array([e.value for e in A[k].data]) - v) < .5; hit = near('ax', BEAK[0]) & near('ay', BEAK[1]); print('  flag rolled up', hit.sum())
                    for k, v in (('length', .06), ('across', .05)):
                        for i in np.where(hit)[0]: A[k].data[int(i)].value *= v
            for q in o: q.modifiers.new('wind', 'NODES').node_group = t
