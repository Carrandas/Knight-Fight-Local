"""The new faces and hair of the five main characters (MetaHuman head bent to the Seedream portraits, MetaHuman hair). assemble.setup() calls add(ctx) for lit renders.
The heads are made in C:/git/knight-face-test (see its README, "Version 3"). In assets/newheads: <name>_newhead.blend; <name>_info.json (eyes, chin, top); <name>_keys.npz (extra expressions gasp and asym, work of tools/head_keys.py). Dark's (round 4): one painted skin map with scars, relief and folds (node 'anger' deepens them), eyebrows and stubble as thin tubes; made by scripts/brute_dark in the same folder. They have the film's expression names as shape keys, so src/anim/faces.py and T.par drive them.
PLAN: per shot who gets the new head, with (share of the strands, points per strand). (0, 0) = under a helmet: the hair is not even loaded.
env NEWHEADS=white,lady (or none) and HAIRKEEP=.5 overrule the plan for a test. The grey --look pictures keep the old, light heads."""
import os,sys,json
import bpy,numpy as np
from mathutils import Matrix,Vector
from mathutils.kdtree import KDTree
from common import ROOT
DIR=os.environ.get('NEWHEADS_DIR') or f'{ROOT}/assets/newheads' # another folder for a test
NO=(0,0) # strands go with the size of the head in the picture (head height at 1920 wide: shot 4 431 pixels, 25 302, 16 195, 3 176, 15 149, 28 118, 1 97)
PLAN={1:dict(white=(.14,16),lady=(.14,16),king=(.10,12),queen=(.10,12)),3:dict(white=(.85,36),lady=(.80,38),king=(.10,12),queen=(.10,12)),4:dict(white=(.90,36)),5:dict(dark=NO),6:dict(white=NO),8:dict(lady=(.18,16),king=(.18,16),queen=(.20,16)),15:dict(lady=(.45,30),king=(.30,18)),16:dict(white=NO,lady=(.45,26),king=(.20,16),queen=(.18,14)),17:dict(white=NO),18:dict(dark=NO),21:dict(white=NO),25:dict(lady=(.80,38)),28:dict(lady=(.36,26),king=(.24,18))}
def plan(n):
    p=PLAN.get(n,{}); w=os.environ.get('NEWHEADS'); p=p if w is None else {x:p.get(x,(.6,30)) for x in w.split(',') if x and x!='none'}; h=os.environ.get('HAIRKEEP'); return p if h is None else {k:(float(h),v[1] or 30) for k,v in p.items()}
def who(n): return [],1. # used by assemble.py: names here make a shot run alone. Not needed any more since round 3: fewer strands and points, the heads add 0.4 to 0.5 GB (it was several)
HAIR=('hair_','beard','braid','moustache')
def fetch(name,hair):
    """The parts of a head in a collection; without hair they are not even read"""
    with bpy.data.libraries.load(f'{DIR}/{name}_newhead.blend') as (a,b): b.objects=[o for o in a.objects if '.new.' in o and (hair or not any(k in o for k in HAIR))]
    c=bpy.data.collections.new(name+'_newhead'); bpy.context.scene.collection.children.link(c); [c.objects.link(o) for o in b.objects if o]; return c,json.load(open(f'{ROOT}/assets/newheads/{name}_info.json'))
def lean(o,keep,M):
    """Fewer, thicker strands with fewer points: most of the memory of a shot with these heads is hair"""
    h=o.data; N=len(h.curves); P=len(h.points)//N; M=min(M,P); pick=np.random.default_rng(5).random(N)<=keep; n=int(pick.sum()); q=np.linspace(0,P-1,M); i=np.minimum(q.astype(int),P-2); f=(q-i).astype('f'); d=bpy.data.hair_curves.new(h.name+'.lean'); d.add_curves([M]*n)
    for a in h.attributes:
        if a.name.startswith('.') or a.data_type not in ('FLOAT','FLOAT_VECTOR'): continue
        k,key=(3,'vector') if a.data_type=='FLOAT_VECTOR' else (1,'value'); v=np.empty(len(a.data)*k,'f'); a.data.foreach_get(key,v)
        if a.domain=='POINT': v=v.reshape(N,P,k)[pick]; v=v[:,i]*(1-f[None,:,None])+v[:,i+1]*f[None,:,None]
        else: v=v.reshape(N,k)[pick]
        if a.name=='radius': v=v*max(keep,1e-3)**-.55
        t=d.attributes.get(a.name) or d.attributes.new(a.name,a.data_type,a.domain); t.data.foreach_set(key,v.astype('f').ravel())
    for m in h.materials: d.materials.append(m)
    o.data=d; bpy.data.hair_curves.remove(h)
def expressions(name,new):
    """Adds the expressions of <name>_keys.npz as shape keys; returns the head's rest points and how far each expression moves them"""
    f=f'{DIR}/{name}_keys.npz'; X=np.load(f) if os.path.exists(f) else {}; H=next(o for o in new if o.name.endswith('.new.head'))
    for o in new:
        if o.type!='MESH' or not o.data.shape_keys: continue
        part=o.name.split('.new.')[1]; v=np.empty(len(o.data.vertices)*3,'f'); o.data.shape_keys.key_blocks[0].data.foreach_get('co',v)
        for k in X:
            if k.split('/')[0]==part and k.split('/')[1] not in o.data.shape_keys.key_blocks: q=o.shape_key_add(name=k.split('/')[1],from_mix=False); q.value=0.; q.data.foreach_set('co',(v+X[k].ravel()).astype('f'))
    B=H.data.shape_keys.key_blocks; g=lambda k:(lambda v:(k.data.foreach_get('co',v),v.reshape(-1,3))[1])(np.empty(len(H.data.vertices)*3)); b=g(B[0]); return b,{k.name:g(k)-b for k in B[1:]}
def sweep(o,H,b,amount):
    """Hair that hangs over temples and forehead sides goes back behind the hairline of the portrait, at the same distance from the skin as before"""
    from mathutils.bvhtree import BVHTree
    h=o.data; N=len(h.curves); P=len(h.points)//N; X=np.empty(N*P*3,'f'); at=h.attributes['position'].data; at.foreach_get('vector',X); X=X.reshape(N,P,3).astype(float); x,y,z=X[...,0],X[...,1],X[...,2]; line=np.interp(z,[1.40,1.470,1.500,1.535,1.562,1.580],[-.004,-.010,-.026,-.046,-.072,-.13]); t=np.linspace(0,1,P)[None]
    d=np.maximum(0,line-y)*st((np.abs(x)-.022)/.026)*st((z-1.425)/.045)*st(t/.12)*amount; d=np.minimum(d,.045); flat=st((-y-.015)/.045)*st((z-1.487)/.03)*st(t/.10)*(amount if amount>.7 else 0); I=np.argwhere((d>.0008)|(flat>.02)); tr=BVHTree.FromPolygons([tuple(q) for q in b],[tuple(p.vertices) for p in H.data.polygons])
    for i,j in I:
        p=X[i,j].copy(); a=tr.find_nearest(p); far=(Vector(p)-a[0]).length; q=tr.find_nearest((p[0]*(1+1.2*d[i,j]),p[1]+d[i,j],p[2]+.12*d[i,j])); far-=max(0,far-.0085)*.62*flat[i,j]; X[i,j]=np.array(q[0]+q[1]*max(far,.0025)) if far<.035 else p+[0,d[i,j],0]
    at.foreach_set('vector',X.astype('f').ravel()); print('SWEEP',o.name,len(I),'points')
def locks(o,seed=4):
    """The king's beard: from the chin down it falls in separate wavy locks before and behind each other, longest in the middle, thin toward the sides and the tip; dark hair between the white. 'shade' (0 dark .. 1 white) goes per lock"""
    h=o.data; N=len(h.curves); P=len(h.points)//N; g=np.random.default_rng(seed); X=np.empty(N*P*3,'f'); at=h.attributes['position'].data; at.foreach_get('vector',X); X=X.reshape(N,P,3).astype(float); sh=np.empty(N*P,'f'); h.attributes['shade'].data.foreach_get('value',sh); sh=sh.reshape(N,P); ra=np.empty(N*P,'f'); h.attributes['radius'].data.foreach_get('value',ra); ra=ra.reshape(N,P)
    if 'moustache' in o.name: h.attributes['shade'].data.foreach_set('value',np.clip(.62+.38*sh,0,1).ravel()); h.attributes['radius'].data.foreach_set('value',(ra*1.5).ravel()); return
    top=1.402; G=60; c=np.random.default_rng(9); u=np.linspace(-1,1,G)+c.normal(0,.02,G); lay=np.arange(G)%3; cx=.066*u; cx=cx[c.permutation(G)] if 0 else cx; tip=X[:,-1]; low=tip[:,2]<top-.03; r=X[:,0]; key=tip[:,0]*.75+r[:,0]*.25; front=np.argsort(np.argsort(-tip[:,1]+g.normal(0,.012,N)))*3//N          # 0: at the back, 2: in front
    q=np.abs(key[:,None]-cx[None])+.03*(lay[None]!=front[:,None]); gi=q.argmin(1); d=np.maximum(0,top-X[...,2]); D=np.maximum(d[:,-1],1e-4); long=c.uniform(.86,1.14,G)*np.array([1.05,1.,.86])[lay]; end=.162*(1-.52*np.clip(np.abs(cx)/.068,0,1)**1.8)*long; e=end[gi]*(1-.50*g.random(N)**2.2)*(1-.30*g.random(N)*np.clip(np.abs(cx[gi])/.06,0,1)); k=np.where(low,np.clip(e/D,.2,1.6),1.); d2=d*k[:,None]; X[...,2]+=d-d2
    f=st(d2/.115); x0=X[...,0]*(1-.34*f); tx=cx[gi][:,None]*(1-.40*f); y0=X[...,1]; cy=np.array([np.median(X[gi==i,-1,1]) if (gi==i).any() else -.09 for i in range(G)]); w=np.where(low[:,None],(.56*st(d2/.085)),0); fr=np.where(g.random(N)<.07,1.8,1.)[:,None]; w=w/fr; X[...,0]=x0+(tx-x0)*w; back=np.array([.010,.001,-.009])[lay]; ty=np.median(cy)*.6+cy[gi]*.4+back[gi]; X[...,1]=y0+(ty[:,None]-.10*np.maximum(0,d2-.05)-y0)*w*.7
    ph=c.uniform(0,6.28,G)[gi][:,None]; wl=c.uniform(.040,.062,G)[gi][:,None]; am=c.uniform(.0030,.0062,G)[gi][:,None]*st(d2/.05)*fr**1.5*low[:,None]; a=6.283*d2/wl+ph+g.normal(0,.22,N)[:,None]; X[...,0]+=am*np.sin(a); X[...,1]+=.8*am*np.cos(a)
    tone=np.clip(np.array([.16,.62,.98])[lay]+c.normal(0,.13,G),0,1)[gi]; side=np.clip(np.abs(r[:,0])/.07,0,1); T=np.where(low,tone,.80-.34*side)[:,None]; mix=st(d2/.035); z=np.where(low[:,None],T*mix+(.78-.34*side[:,None])*(1-mix),T)+.30*(sh-.5)+np.where(g.random(N)<.12,-.45,0)[:,None]; h.attributes['shade'].data.foreach_set('value',np.clip(z,0,1).astype('f').ravel()); at.foreach_set('vector',X.astype('f').ravel()); print('LOCKS',o.name,int(low.sum()),'of',N)
def greys(mt):
    """Hair colour of the beard: from dark iron grey to white"""
    m=mt.copy(); m.name='beard.king'
    for nd in m.node_tree.nodes:
        if nd.type=='VALTORGB': e=nd.color_ramp.elements; e[0].color=(.115,.100,.085,1); e[1].color=(.95,.93,.88,1)
        if nd.type=='MIX': nd.inputs[6].default_value=(.10,.09,.075,1)
    return m
def beard(ctx,name,o,b,D):
    """Beard and moustache follow the skin under their roots. Jaw: the strand turns along with the jaw, its end only half; other expressions: the strand shifts, its end less"""
    h=o.data; N=len(h.curves); P=len(h.points)//N; X=np.empty(N*P*3,'f'); h.attributes['position'].data.foreach_get('vector',X); X=X.reshape(N,P,3).astype(float); kd=KDTree(len(b)); [kd.insert(q,i) for i,q in enumerate(b)]; kd.balance(); I=np.zeros((N,4),int); W=np.zeros((N,4))
    for i,r in enumerate(X[:,0]):
        for j,(_,k,dd) in enumerate(kd.find_n(r,4)): I[i,j]=k; W[i,j]=1/(dd+.0008)
    W/=W.sum(1)[:,None]; t=np.linspace(0,1,P)[None,:,None]; keys=[k for k in ('jaw_open','smile','press','sneer','worry','gasp','asym') if k in D and np.abs(ctx['T'].d.get(f'n/{name}/sk_{k}',np.zeros(1))).max()>.005]
    g=bpy.data.node_groups.new('new.follow.'+o.name,'GeometryNodeTree'); g.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry'); nn,ll=g.nodes.new,g.links.new; inp,out=nn('NodeGroupInput'),nn('NodeGroupOutput'); tot=None
    for k in keys:
        d=D[k]; r=(d[I]*W[...,None]).sum(1)[:,None]
        if k=='jaw_open': # the jaw as one stiff piece
            m=np.linalg.norm(d,axis=1); s=m>.72*m.max(); A,B=b[s],b[s]+d[s]; ca,cb=A.mean(0),B.mean(0); U,_,Vt=np.linalg.svd((A-ca).T@(B-cb)); R=(U@np.diag([1,1,np.sign(np.linalg.det(U@Vt))])@Vt).T; st_=lambda x:(x-ca)@R.T+cb-x; w=np.clip(np.linalg.norm(r,axis=2)/np.linalg.norm(st_(X[:,:1]),axis=2),0,1)[...,None]; v=r+w*(1-.5*t)*(st_(X)-st_(X[:,:1]))
        else: v=r*(1-.45*t)
        h.attributes.new('go_'+k,'FLOAT_VECTOR','POINT').data.foreach_set('vector',v.astype('f').ravel()); a=nn('GeometryNodeInputNamedAttribute'); a.data_type='FLOAT_VECTOR'; a.inputs[0].default_value='go_'+k; vn=nn('ShaderNodeValue'); vn.name=vn.label=k; s_=nn('ShaderNodeVectorMath'); s_.operation='SCALE'; ll(a.outputs[0],s_.inputs[0]); ll(vn.outputs[0],s_.inputs['Scale']); ctx['curves'](g,f'nodes["{k}"].outputs[0].default_value',ctx['T'].d[f'n/{name}/sk_{k}'],ctx['frames'])
        if tot is None: tot=s_.outputs[0]
        else: ad=nn('ShaderNodeVectorMath'); ll(tot,ad.inputs[0]); ll(s_.outputs[0],ad.inputs[1]); tot=ad.outputs[0]
    if tot is None: return
    sp=nn('GeometryNodeSetPosition'); ll(inp.outputs[0],sp.inputs['Geometry']); ll(tot,sp.inputs['Offset']); ll(sp.outputs[0],out.inputs[0]); o.modifiers.new('follow','NODES').node_group=g; print('BEARD',o.name,N,'strands follow',keys)
OLD=('skin','ball','eye','cornea','brows','lashes','hair','hairframe','hairshell','stubble','scalp','tear','teeth','tongue','caruncle','locks','crown','pearls','gems','beard','clasp'); st=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
def rest(o): v=np.empty(len(o.data.vertices)*3); (o.data.shape_keys.key_blocks[0].data if o.data.shape_keys else o.data.vertices).foreach_get('co',v); M=np.array(o.matrix_world); return v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
def moist(ctx,name,new):
    """The eye's catch-light: the bright sky above the camera, mirrored in the wet ball, whatever stands around him. With sk_tears a second, softer one along the lower lid"""
    for mt in {m for o in new if o.name.split('.new.')[-1].startswith('eye') and not o.name.endswith(('lashes','brows')) for m in o.data.materials if m}:
        nt=mt.node_tree; nn,ll=nt.nodes.new,nt.links.new; b=next(q for q in nt.nodes if q.type=='BSDF_PRINCIPLED'); ge=nn('ShaderNodeNewGeometry'); b.inputs['Roughness'].default_value=.22; b.inputs['Specular IOR Level'].default_value=.3; tot=None
        def vm(op,a,c): q=nn('ShaderNodeVectorMath'); q.operation=op; [ll(v,q.inputs[i]) if hasattr(v,'links') else setattr(q.inputs[i],'default_value',v) for i,v in ((0,a),(1,c))]; return q.outputs['Value' if op=='DOT_PRODUCT' else 'Vector']
        side=vm('CROSS_PRODUCT',(0,0,1.),ge.outputs['Incoming'])
        for up,sd,r0,r1,power,tears in ((.40,-.18,4.6,2.2,GLINT.get(name,.95),0),(.10,.38,2.6,.8,.28,0),(-.26,.08,6.5,1.,.34,1)):
            if tears and f'n/{name}/sk_tears' not in ctx['T'].d: continue
            q=nn('ShaderNodeVectorMath'); q.operation='SCALE'; ll(side,q.inputs[0]); q.inputs['Scale'].default_value=sd; L=vm('ADD',vm('ADD',ge.outputs['Incoming'],(0,0,up)),q.outputs[0]); no=nn('ShaderNodeVectorMath'); no.operation='NORMALIZE'; ll(L,no.inputs[0]); half=vm('ADD',no.outputs[0],ge.outputs['Incoming']); hn=nn('ShaderNodeVectorMath'); hn.operation='NORMALIZE'; ll(half,hn.inputs[0]); d=vm('DOT_PRODUCT',hn.outputs[0],ge.outputs['Normal'])
            mr=nn('ShaderNodeMapRange'); mr.interpolation_type='SMOOTHSTEP'; ll(d,mr.inputs[0]); mr.inputs[1].default_value=float(np.cos(np.radians(r0))); mr.inputs[2].default_value=float(np.cos(np.radians(r1))); mr.inputs[3].default_value=0.; mr.inputs[4].default_value=power; o_=mr.outputs[0]
            if tears: v=nn('ShaderNodeValue'); v.name='tears'; ctx['curves'](nt,'nodes["tears"].outputs[0].default_value',ctx['T'].d[f'n/{name}/sk_tears'],ctx['frames']); m=nn('ShaderNodeMath'); m.operation='MULTIPLY'; ll(o_,m.inputs[0]); ll(v.outputs[0],m.inputs[1]); o_=m.outputs[0]
            if tot is None: tot=o_
            else: a=nn('ShaderNodeMath'); ll(tot,a.inputs[0]); ll(o_,a.inputs[1]); tot=a.outputs[0]
        tx=next(q for q in nt.nodes if q.type=='TEX_IMAGE'); di=nn('ShaderNodeVectorMath'); di.operation='DISTANCE'; ll(tx.inputs[0].links[0].from_socket,di.inputs[0]); di.inputs[1].default_value=(.5,.5,0); mk=nn('ShaderNodeMapRange'); ll(di.outputs['Value'],mk.inputs[0]); mk.inputs[1].default_value=.31; mk.inputs[2].default_value=.24; m=nn('ShaderNodeMath'); m.operation='MULTIPLY'; ll(tot,m.inputs[0]); ll(mk.outputs[0],m.inputs[1]) # only on the iris: that is where a real eye bulges
        b.inputs['Emission Color'].default_value=(.93,.96,1.,1); ll(m.outputs[0],b.inputs['Emission Strength'])
SWEEP={'white':.82,'lady':.55}; GLINT={'dark':1.15,'king':.75,'queen':.75}
def skinweights(sk,v,idx):
    """Bone weights of the old skin at its nearest point, for the lower end of the new neck: it then moves with the chest and necklace"""
    kd=KDTree(len(sk.data.vertices)); V=rest(sk); [kd.insert(q,i) for i,q in enumerate(V)]; kd.balance(); names=[g.name for g in sk.vertex_groups]; return {i:{names[g.group]:g.weight for g in sk.data.vertices[kd.find(v[i])[1]].groups if g.weight>.004} for i in idx}
def swap(ctx,name,keep=1.,points=99):
    import assemble; f=f'{DIR}/{name}_newhead.blend'
    if name not in ctx['rigs'] or not os.path.exists(f): return
    rig=ctx['rigs'][name]; olds=[o for o in bpy.data.objects if o.name.split('.')[0]==name and len(o.name.split('.'))>1 and (o.name.split('.')[1].split('_')[0].rstrip('01') in OLD)]; balls=[o for o in olds if o.name.split('.')[1] in ('ball','eye')]; B=np.concatenate([rest(o)-np.array(rig.matrix_world.translation) for o in balls]); l,r=B[B[:,1]>0],B[B[:,1]<0]; el,er=(l.min(0)+l.max(0))/2,(r.min(0)+r.max(0))/2; sk=next(o for o in olds if o.name.split('.')[1]=='skin'); V=rest(sk); topo=V[:,2].max()
    c,info=fetch(name,keep>0); new=list(c.objects); [lean(o,keep,points) for o in new if o.type=='CURVES']; b0,D0=expressions(name,new); name=='king' and [locks(o) for o in new if o.type=='CURVES' and ('beard' in o.name or 'moustache' in o.name)]; [beard(ctx,name,o,b0,D0) for o in new if o.type=='CURVES' and ('beard' in o.name or 'moustache' in o.name)]; [sweep(o,next(q for q in new if q.name.endswith('.new.head')),b0,SWEEP[name]) for o in new if '.new.hair_' in o.name and name in SWEEP]; nl,nr=np.array(info['eye_l']),np.array(info['eye_r']); mid=(nl+nr)/2; s=(topo-(el[2]+er[2])/2)/(info['top']-mid[2]); print('SWAP',name,'size by height',round(s,3),'by eyes',round((el[1]-er[1])/(nl[0]-nr[0]),3),'old parts',len(olds)); s=float(os.environ.get('SIZE_'+name,0) or .5*s+.5*(el[1]-er[1])/(nl[0]-nr[0]))
    T=np.eye(4); T[:3,:3]=np.array([[0,-1,0],[1,0,0],[0,0,1.]])*s; T[:3,3]=(el+er)/2-T[:3,:3]@mid; zc=T[2,3]+s*info['chin']
    hairpart=next((o.get('part') for o in olds if o.get('part')),None)
    for o in new:
        if o.type=='MESH' and '.new.' in o.name and not any(t in o.name.lower() for t in ('crown','pearl','gems')):
            o.data.transform(Matrix(T.tolist()),shape_keys=True); v=np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',v); v=v.reshape(-1,3); o.parent=rig; o.matrix_parent_inverse=Matrix.Identity(4); o.matrix_basis=Matrix.Identity(4); w=np.ones(len(v))
            if o.name.endswith('head') and name in ('lady','king','queen'): # the end of the neck lies down on the skin of the body
                from mathutils.bvhtree import BVHTree
                tr=BVHTree.FromPolygons([tuple(q) for q in V],[tuple(p.vertices) for p in sk.data.polygons]); dl=np.zeros_like(v)
                for i in np.where((v[:,2]<zc-.040*s)&(v[:,2]>zc-.16*s))[0]:
                    h=tr.find_nearest(Vector(v[i]));
                    if h[0] is None or h[3]>.05: continue
                    dl[i]=(np.array(h[0])-np.array(h[1])*(.0002+.0012*st((zc-.080*s-v[i,2])/.02))-v[i])*st((zc-.040*s-v[i,2])/(.038*s))
                for kb in ([k.data for k in o.data.shape_keys.key_blocks] if o.data.shape_keys else [])+[o.data.vertices]: q=np.empty(len(v)*3); kb.foreach_get('co',q); kb.foreach_set('co',(q+dl.ravel()).astype('f'))
                v=v+dl; print('NECK',name,'moved mm',round(np.linalg.norm(dl,axis=1).max()*1000,1))
            if o.name.endswith('head'):
                w=np.maximum(st((v[:,2]-(zc-.060))/.050),0.); w=np.maximum(w,st((v[:,0]-.075)/.02)*(v[:,2]>zc-.02)); ax=np.hypot(v[:,0]-.005,v[:,1]); keep=(v[:,2]>zc-.035)|(ax<.080*s)&(v[:,2]>zc-.105*s); g=o.vertex_groups.new(name='keep'); g.add([int(i) for i in np.where(keep)[0]],1.,'REPLACE'); m=o.modifiers.new('neck','MASK'); m.vertex_group='keep'; o.modifiers.move(len(o.modifiers)-1,0)
            if o.name.endswith('stubble'): w=np.maximum(st((v[:,2]-(zc-.060))/.050),0.); w=np.maximum(w,st((v[:,0]-.075)/.02)*(v[:,2]>zc-.02)) # the hairs of the throat go with the skin
            gh,gn=o.vertex_groups.new(name='head'),o.vertex_groups.new(name='neck')
            for q in np.unique(np.round(w,2)): i=[int(j) for j in np.where(np.round(w,2)==q)[0]]; gh.add(i,float(q),'REPLACE'); gn.add(i,float(1-q),'REPLACE')
            if o.name.endswith('head') and name in ('lady','king','queen'):
                f=st((zc-.050*s-v[:,2])/(.035*s))*(v[:,2]>zc-.13*s); low=np.where(f>.004)[0]; bones={b.name for b in rig.data.bones}
                for i,g in skinweights(sk,v,low).items():
                    q=float(f[i]); tot=sum(x for k,x in g.items() if k in bones) or 1.; mixed={k:x/tot*q for k,x in g.items() if k in bones}; mixed['head']=mixed.get('head',0)+(1-q)*float(w[i]); mixed['neck']=mixed.get('neck',0)+(1-q)*(1-float(w[i]))
                    for k,x in mixed.items(): (o.vertex_groups.get(k) or o.vertex_groups.new(name=k)).add([int(i)],x,'REPLACE')
            a=o.modifiers.new('rig','ARMATURE'); a.object=rig; o.modifiers.move(len(o.modifiers)-1,1 if o.name.endswith('head') else 0)
        else:
            bn=rig.data.bones['head']; o.parent=rig; o.parent_type='BONE'; o.parent_bone='head'; o.matrix_parent_inverse=(bn.matrix_local@Matrix.Translation((0,bn.length,0))).inverted(); o.matrix_basis=Matrix(T.tolist())
            if name=='king' and ('crown' in o.name or 'gems' in o.name): o.matrix_basis=Matrix(T.tolist())@Matrix.Translation((0,.004,-.007))@Matrix.Diagonal((.95,.94,1.,1.)) # sits on the hair, no gap above the forehead
            if hairpart: o['part']=hairpart
    moist(ctx,name,new)
    for l in [o for o in bpy.data.objects if o.type=='LIGHT']: # lamps meant for his old head only (grade.py: eyes behind the slit, edge light in the box) shine on the new one
        for k in ('receiver_collection','blocker_collection'):
            c_=getattr(l.light_linking,k)
            if c_ and any(o.name in c_.objects for o in olds): [c_.objects.link(o) for o in new if o.name not in c_.objects]
    for mt in {m for o in new if o.name.endswith('.new.head') for m in o.data.materials if m}: # the colour of the roots on the skin: not darker than the hair
        for nd in mt.node_tree.nodes:
            if nd.type=='MIX' and name in ('lady','white') and nd.inputs[0].links and getattr(nd.inputs[0].links[0].from_node,'attribute_name','')=='scalp': nd.inputs[7].default_value=(.17,.10,.045,1) if name=='lady' else (.12,.072,.034,1)
    if name=='dark': # bad teeth, not gold ones
        for mt in {m for o in new if o.name.endswith('.new.teeth') for m in o.data.materials if m}: next(q for q in mt.node_tree.nodes if q.type=='BSDF_PRINCIPLED').inputs['Base Color'].default_value=(.36,.27,.13,1)
    for mt in {m for o in new if o.name.endswith('.new.head') for m in o.data.materials if m}: # folds of the skin over nose and forehead, deeper when he scowls or snarls
        if 'anger' in mt.node_tree.nodes: g=lambda k:np.asarray(ctx['T'].d.get(f'n/{name}/sk_{k}',np.zeros(1)),float); a_=np.clip(.18+.50*g('brow_down')+.95*g('sneer'),0,1.25)*np.ones(len(ctx['frames'])); ctx['curves'](mt.node_tree,'nodes["anger"].outputs[0].default_value',a_,ctx['frames'])
    TINT={'lady':(1.0,.90,.82),'white':(1.0,.97,.94)}.get(name)
    if TINT: # skin a little warmer, to match hands and chest
        for mt in {m for o in new if o.name.endswith('.new.head') for m in o.data.materials if m}:
            bs=next(q for q in mt.node_tree.nodes if q.type=='BSDF_PRINCIPLED'); nd=bs.inputs['Base Color'].links[0].from_node; nd.inputs[7].default_value=(*(np.array(nd.inputs[7].default_value[:3])*TINT),1)
    # hair in the film's way: warm colours, partly matt; long hair follows head, neck and chest and slides over the armour
    COL={'white':((.17,.09,.034),(.68,.43,.19)),'lady':((.40,.205,.07),(.89,.60,.26)),'queen':((.22,.14,.075),(.70,.51,.31)),'king':((.60,.55,.46),(.92,.89,.82))}
    if name=='king':
        for o in [o for o in new if o.type=='CURVES' and ('beard' in o.name or 'moustache' in o.name)]: o.data.materials[0]=bpy.data.materials.get('beard.king') or greys(o.data.materials[0])
    for mt in {m for o in new if o.type=='CURVES' for m in o.data.materials if m}:
        nt=mt.node_tree
        if name in COL and mt.name!='beard.king':
            for nd in list(nt.nodes):
                if nd.type=='VALTORGB': e=nd.color_ramp.elements; e[0].color=(*COL[name][0],1); e[1].color=(*COL[name][1],1)
                if nd.type=='MIX': nd.inputs[6].default_value=(*(np.array(COL[name][0])*.85),1)
        hb=next(q for q in nt.nodes if q.type=='BSDF_HAIR_PRINCIPLED'); ou=next(q for q in nt.nodes if q.type=='OUTPUT_MATERIAL'); df=nt.nodes.new('ShaderNodeBsdfDiffuse'); mx=nt.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value={'white':.24,'lady':.34}.get(name,.40); nt.links.new(hb.inputs['Color'].links[0].from_socket,df.inputs[0]); nt.links.new(hb.outputs[0],mx.inputs[1]); nt.links.new(df.outputs[0],mx.inputs[2]); nt.links.new(mx.outputs[0],ou.inputs['Surface'])
    for o in new:
        if '.hair_' not in o.name or name=='queen': continue
        sys.path.append(ROOT+'/src/build'); import men_bl,faulthandler; faulthandler.disable()
        sk_=assemble.skel.ACTORS[name]; k=(el[2]+er[2])/2/1.7385*1.86/1.684; men_bl.SCALE['new_'+name]=k; h=o.data; N=len(h.curves); X=np.empty(len(h.points)*3,'f'); h.attributes['position'].data.foreach_get('vector',X); X=X.reshape(-1,3)@T[:3,:3].T+T[:3,3]; h.attributes['position'].data.foreach_set('vector',X.astype('f').ravel()); ra=np.empty(len(X),'f'); h.attributes['radius'].data.foreach_get('value',ra); h.attributes['radius'].data.foreach_set('value',ra*s)
        o.parent=rig; o.parent_type='OBJECT'; o.matrix_parent_inverse=Matrix.Identity(4); o.matrix_basis=Matrix.Identity(4); z=(X[:,2]/k-1.574); t=np.tile(np.linspace(0,1,len(X)//N),N); hh=st((z+.20)/.14); c_=(1-hh)*st((-.13-z)/.13); rg=np.random.default_rng(3); fre=np.clip((t-.25)/.75,0,1)**1.6*np.repeat(.6+.8*rg.random(N),len(X)//N)
        for a,v,dom in (('w_neck',1-hh-c_,'POINT'),('w_chest',c_,'POINT'),('free',fre,'POINT'),('lift',.002+.012*rg.random(N),'CURVE')): h.attributes.new(a,'FLOAT',dom).data.foreach_set('value',v.astype('f'))
        col=c; fr=men_bl.frame(rig,sk_,col,('head','neck','chest'),'new_'+name); shell=None; so=bpy.data.objects.get(name+'.hairshell')
        if name=='white' and so: H=np.load(ROOT+'/cache/men/white_hair.npz'); shell=(so,(H['hair.centre']+men_bl.TO)*men_bl.SCALE['white'],H['hair.shell'].shape)
        men_bl.modifier(o,men_bl.onbones('new_'+name,[sk_.raw[b] for b in ('head','neck','chest')],fr,shell),Wind=1. if name=='white' else .35)
    for o in olds:
        if o.name.split('.')[1]=='skin' and name in ('lady','king','queen'): # their skin also holds arms and chest: only the head goes
            g=o.vertex_groups.new(name='body'); g.add([int(i) for i in np.where(V[:,2]<zc-.050)[0]],1.,'REPLACE'); m=o.modifiers.new('nohead','MASK'); m.vertex_group='body'; o.modifiers.move(len(o.modifiers)-1,0); continue
        o.animation_data_clear(); o.hide_render=o.hide_viewport=True
    for o in new: # nobody's face is equal left and right: a little of it always, also where the movement does not ask for it
        ks=getattr(o.data,'shape_keys',None)
        if ks and 'asym' in ks.key_blocks and f'n/{name}/sk_asym' not in ctx['T'].d: ks.key_blocks['asym'].value=.45
    assemble.parameters(ctx['T'],name,new,ctx['frames']); assemble.show(new,ctx['T'].d['v/'+name],ctx['frames'])
def add(ctx):
    for n,(keep,points) in plan(ctx['n']).items(): swap(ctx,n,keep,points)
    # White wears his helmet: the hair is tucked up inside. The strands made for it lay on his back plate like straw (the soft new hair was tried there too: with his head up it bunches on the collar like a pelt)
    for o in [o for o in bpy.data.objects if o.name.startswith('white.helmethair') or ctx['n']>=9 and o.name=='white.hair']: o.animation_data_clear(); o.hide_render=o.hide_viewport=True; print('TUCKED',o.name)
