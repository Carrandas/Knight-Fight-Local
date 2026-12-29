# expressions that the film uses and the first export lacked: gasp (lips drawn off the teeth), asym (no face is equal left and right). -> assets/newheads/<name>_keys.npz; also <name>_info.json
import bpy,numpy as np,sys,json,time
R='C:/git/knight-face-test/'; OUT='C:/git/knight-fight-local/assets/newheads/'
E=dict(gasp={'C_jaw':(0,.16),'LR_mouth_stretch':.22,'LR_mouth_lowerLipDepress':.35,'LR_mouth_upperLipRaise':.18,'LR_mouth_cornerDepress':.12,'LR_nose':(0,.25)},
 asym={'L_brow_raiseOut':.42,'L_brow_raiseIn':.16,'R_brow_down':.14,'R_eye_blink':.13,'R_mouth_cornerPull':.20,'L_mouth_cornerDepress':.10,'C_jaw':(.07,0),'R_nose_nasolabialDeepen':.18})
for n in sys.argv[sys.argv.index('--')+1:]:
    t=time.time(); bpy.ops.wm.open_mainfile(filepath=R+f'metahuman/{n}_rig.blend')
    for o in [o for o in bpy.data.objects if o.type=='CURVES']: bpy.data.objects.remove(o)
    I=bpy.context.scene.character_dna.rig_instance_list[0]; fb=I.face_board; exec(open(R+'scripts/base.py').read()); BASE=dict(BASE)
    def pose(d):
        for b in fb.pose.bones:
            if b.name.startswith('CTRL_') and not b.name.startswith('CTRL_face') and 'switch' not in b.name.lower() and 'Aim' not in b.name: b.location=(0,0,0)
        for k,v in BASE.items():
            for q in 'LR': fb.pose.bones[f'CTRL_{q}_{k}'].location[1]=v
        for k,v in d.items():
            for nm in ([k.replace('LR_','CTRL_L_',1),k.replace('LR_','CTRL_R_',1)] if k.startswith('LR_') else ['CTRL_'+k]):
                b=fb.pose.bones.get(nm)
                if not b: print('MISSING',nm); continue
                if isinstance(v,tuple): b.location[0]+=v[0]; b.location[1]+=v[1]
                else: b.location[1]+=v
        I.evaluate(); bpy.context.view_layer.update()
    P=[bpy.data.objects[f'SKM_Face_{k}_lod0_mesh'] for k in ('head','teeth','eyeLeft','eyeRight','cartilage','eyelashes')]
    for o in P:
        for m in list(o.modifiers):
            if m.type=='SUBSURF': o.modifiers.remove(m)
    def pts(o): d=bpy.context.evaluated_depsgraph_get(); q=o.evaluated_get(d); me=q.data; v=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',v); M=np.array(o.matrix_world); return v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
    pose({}); base={o.name:pts(o) for o in P}; D={}
    for k,d in E.items():
        pose(d)
        for o in P:
            w=(pts(o)-base[o.name]).astype('f'); sh=o.name.replace('SKM_Face_','').replace('_lod0_mesh','')
            if np.abs(w).max()>2e-5: D[f'{sh}/{k}']=w
        print('KEY',n,k,round(float(max(np.abs(D[q]).max() for q in D if q.endswith(k)))*1000,1),'mm')
    np.savez_compressed(OUT+f'{n}_keys.npz',**D); print('KEYS',n,list(D),round(time.time()-t,1),'s',flush=True)
for n in ('white','dark','king','lady','queen'):
    with bpy.data.libraries.load(OUT+f'{n}_newhead.blend') as (a,b): b.collections=[c for c in a.collections if c.endswith('_newhead')]
    c=b.collections[0]; json.dump({k:(list(c[k]) if k.startswith('eye') else float(c[k])) for k in ('eye_l','eye_r','chin','top')},open(OUT+f'{n}_info.json','w')); print('INFO',n)
    for im in bpy.data.images: print('  IMG',n,im.name,im.size[:],im.packed_file is not None)
    bpy.data.batch_remove(list(c.objects)); bpy.data.orphans_purge(do_recursive=True)
