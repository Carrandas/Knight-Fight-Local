# the princess, 28 December: whole expressions after the AI example, made with the face controls of the MetaHuman; added to assets/newheads/lady_keys.npz. Blender with the character_dna add-on: blender -b --python tools/lady_keys.py -- lady
import bpy,numpy as np,sys,json,time
R='C:/git/knight-face-test/'; OUT='C:/git/knight-fight-local/assets/newheads/'
E=dict(glad={'LR_mouth_cornerPull':.62,'LR_eye_cheekRaise':.60,'LR_eye_squintInner':.28,'LR_mouth_upperLipRaise':.14,'LR_mouth_lowerLipDepress':.10,'LR_mouth_dimple':.12,'LR_nose_nasolabialDeepen':.10,'LR_brow_raiseOut':.10},
 fear={'LR_brow_raiseIn':.72,'LR_brow_lateral':.50,'LR_brow_down':.14,'LR_mouth_stretch':.16,'LR_mouth_lowerLipDepress':.12,'LR_mouth_cornerDepress':.10,'C_jaw':(0,.12)},
 will={'LR_brow_down':.55,'LR_brow_lateral':.45,'LR_eye_squintInner':.35,'LR_nose_nasolabialDeepen':.18,'LR_mouth_stretch':.10},
 shout={'C_jaw':(0,.62),'LR_mouth_upperLipRaise':.16,'LR_mouth_lowerLipDepress':.30,'LR_mouth_stretch':.16,'LR_eye_cheekRaise':.20,'LR_brow_down':.22,'LR_brow_raiseIn':.25,'LR_brow_lateral':.25,'LR_nose_nasolabialDeepen':.10})
for n in sys.argv[sys.argv.index('--')+1:]:
    t=time.time(); bpy.ops.wm.open_mainfile(filepath=R+f'metahuman/{n}_rig.blend')
    for o in [o for o in bpy.data.objects if o.type=='CURVES']: bpy.data.objects.remove(o)
    I=bpy.context.scene.character_dna.rig_instance_list[0]; fb=I.face_board; exec(open(R+'scripts/base.py').read()); BASE=dict(BASE)
    print('CONTROLS',sorted({b.name.replace('CTRL_L_','LR_').replace('CTRL_','') for b in fb.pose.bones if b.name.startswith('CTRL_') and any(k in b.name for k in ('eye','brow','mouth','nose')) and not b.name.startswith('CTRL_R_')}))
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
    old=dict(np.load(OUT+f'{n}_keys.npz')); old.update(D); np.savez_compressed(OUT+f'{n}_keys.npz',**old); print('KEYS',n,list(D),round(time.time()-t,1),'s',flush=True)
