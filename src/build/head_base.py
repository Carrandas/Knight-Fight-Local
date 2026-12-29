import bpy, sys, os
import numpy as np
from mathutils import Matrix
bpy.ops.wm.open_mainfile(filepath='assets/base/human_base.blend')
S=bpy.context.scene; dg=None
out={}
def grab(n,level=None):
    o=bpy.data.objects[n]
    if o.name not in S.collection.all_objects: S.collection.objects.link(o)
    for m in o.modifiers:
        if m.type=='MULTIRES': print(n,'levels',m.total_levels,m.levels,m.render_levels); m.levels=m.render_levels=level; m.sculpt_levels=0
    bpy.context.view_layer.update(); dg=bpy.context.evaluated_depsgraph_get(); e=o.evaluated_get(dg); me=e.to_mesh(); M=np.array(o.matrix_world)
    v=np.empty(len(me.vertices)*3,'f'); me.vertices.foreach_get('co',v); v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
    nq=len(me.polygons); L=np.empty(len(me.loops),'i'); me.loops.foreach_get('vertex_index',L); T=np.empty(nq,'i'); me.polygons.foreach_get('loop_total',T)
    uv=np.empty(len(me.loops)*2,'f'); me.uv_layers[0].data.foreach_get('uv',uv)
    fs=np.zeros(nq,'i')
    if '.sculpt_face_set' in me.attributes: me.attributes['.sculpt_face_set'].data.foreach_get('value',fs)
    print(n,len(v),nq,np.unique(T,return_counts=True),'facesets',np.unique(fs,return_counts=True),v.min(0),v.max(0))
    return dict(v=v,L=L,T=T,uv=uv.reshape(-1,2),fs=fs)
q={}
for lv in (0,1,2,3):
    try: d=grab('GEO-head_animation_realistic',lv)
    except Exception as ex: print(ex); break
    for k in d: q[f'head{lv}.{k}']=d[k]
for s in 'LR':
    for p in ('sclera','iris'):
        d=grab(f'GEO-head_animation_realistic.{p}.{s}')
        for k in d: q[f'{p}.{s}.{k}']=d[k]
d=grab('Hand  - Realistic',2)
for k in d: q[f'hand.{k}']=d[k]
d=grab('GEO-body_male_realistic',1)
for k in d: q[f'body.{k}']=d[k]
np.savez('assets/base/head_base.npz',**q)
