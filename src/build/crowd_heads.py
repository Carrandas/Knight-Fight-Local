"""SECOND STEP of the people on the stands, always after crowd_people.py (without it they have the old clay faces; that happened in round 3).
  blender -b --factory-startup --python src/build/crowd_heads.py -- crowd_people_8.npz crowd_people_9.npz
New faces for the audience: takes the first file (bodies, hats, hair), replaces skin and eyes of all 32 heads by mixes of our heads -> crowd/crowd_people_4.npz"""
import bpy,numpy as np
from mathutils.kdtree import KDTree
import sys; R='C:/git/knight-face-test/'; FILES=['C:/git/knight-fight-local/assets/'+q for q in sys.argv[sys.argv.index('--')+1:]]; NB=30; SKIN,HAIR,TEETH,MOUTH,WHITE,IRIS,PUPIL=0,5,7,8,9,10,11; HEAD,JAW,BROW,LID=4,5,28,29; sm=lambda x,a,b:(lambda k:k*k*(3-2*k))(np.clip((x-a)/(b-a),0,1))
D=dict(np.load(FILES[0])); A=np.load(R+'groom/arche.npz'); F=A['f']; ax=lambda q:np.stack([-q[...,1],q[...,0],q[...,2]],-1)
N5=['white','dark','king','lady','queen']; Q={n:np.load(R+f'crowd/{n}.npz') for n in N5}; arc=ax(A['v']); SH={n:ax(Q[n]['v'])-arc for n in N5}; EY={n:ax(Q[n]['eyes'][:,:3]) for n in N5}; EA=np.mean([EY[n] for n in N5],0); EA[:,1]=[(EA[0,1]-EA[1,1])/2,-(EA[0,1]-EA[1,1])/2]
e0=arc[:,2]-EA[:,2].mean(); front=sm(arc[:,0],.02,.06); ay=np.abs(arc[:,1]); ck=(front>.9)&(np.abs(ay-.045)<.012)&(np.abs(e0+.03)<.012); CO={}
for n in N5: c=Q[n]['col'].astype(float); CO[n]=c/np.median(c[ck],0)
def mag(n,k): return np.linalg.norm(Q[n]['k_'+k],axis=1)
def nrm(x,p=99.7): return np.clip(x/np.percentile(x[x>1e-4],p),0,1)
piv=np.array([.0,0,EA[:,2].mean()-.035]); WJ=np.clip(1.1*nrm(mag('white','jaw_open')/np.linalg.norm(arc-piv,axis=1).clip(.05),97),0,1); WB=nrm(mag('white','brow_up'))*sm(e0,.008,.02); WL=nrm(mag('white','blink'),99.5)*(np.min([np.linalg.norm(arc-e,axis=1) for e in EA],0)<.024); s1=nrm(mag('white','smile')); WS=[s1*(e0<-.02)*sm(sg*arc[:,1],0,.012) for sg in (1,-1)]
def kd(P): k=KDTree(len(P)); [k.insert(q,i) for i,q in enumerate(P)]; k.balance(); return k
HK=(arc[:,2]>EA[:,2].mean()-.215)&(np.hypot(arc[:,0]+.0,arc[:,1])<.135)
def reduce_(ratio):
    ff=F[HK[F].all(1)]; us=np.unique(ff); mp=-np.ones(len(arc),int); mp[us]=np.arange(len(us)); m=bpy.data.meshes.new('d'); m.from_pydata(arc[us].tolist(),[],[list(dict.fromkeys(f)) for f in mp[ff].tolist()]); o=bpy.data.objects.new('d',m); bpy.context.scene.collection.objects.link(o)
    q=o.modifiers.new('d','DECIMATE'); q.ratio=ratio; q.use_collapse_triangulate=True; e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); v=np.empty(len(e.vertices)*3); e.vertices.foreach_get('co',v); v=v.reshape(-1,3); e.calc_loop_triangles(); f=np.empty(len(e.loop_triangles)*3,int); e.loop_triangles.foreach_get('vertices',f); f=f.reshape(-1,3); k=kd(arc[us]); ix=us[[k.find(x)[1] for x in v]]; k2=kd(v); own=np.array([k2.find(x)[1] for x in arc]); f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]; print('REDUCED',len(v),len(f)); return ix,f,own
lipA=(ay<.006)&(e0<-.045)&(e0>-.10)&(front>.9); lipA&=arc[:,0]>arc[lipA][:,0].max()-.012; UP,LO=np.where(lipA&(WJ<.35))[0],np.where(lipA&(WJ>.6))[0]; print('LIPS',len(UP),len(LO),WJ[lipA].round(2)[:12])
RED={0:reduce_(1.),1:reduce_(.06),2:reduce_(.032)}
for h in range(int(D['n'][2])):
    r=np.random.default_rng(900+h); sex,age=int(D['hsex'][h]),float(D['hage'][h]); al={'white':1.3-age,'dark':.8,'king':.15+1.3*age,'lady':.12,'queen':.12} if not sex else {'lady':1.5-1.3*age,'queen':.2+1.5*age,'white':.10,'dark':.06,'king':.06}
    w=r.dirichlet([max(.08,al[n])*1.3 for n in N5]); g=r.uniform(.75,1.35); V=arc+g*sum(w[i]*SH[n] for i,n in enumerate(N5)); E=EA+g*sum(w[i]*(EY[n]-EA) for i,n in enumerate(N5)); wc=w*np.array([1,.8,1,1,1])
    x,y=V[:,0],V[:,1]; e=V[:,2]-E[:,2].mean(); fr=front; bump=lambda c,s_:np.exp(-((e-c)/s_)**2); u=lambda a:r.uniform(-a,a)
    V=V.copy(); V[:,1]*=1+u(.05)+u(.09)*bump(-.095,.035)*fr; nose=np.exp(-(y/.016)**2)*sm(x,x[fr>.9].max()-.04,x[fr>.9].max()-.012); V[:,0]+=nose*(u(.007)*bump(-.036,.016)+u(.005)*bump(-.012,.012)); V[:,2]+=nose*u(.006)*bump(-.036,.014); V[:,2]+=fr*u(.007)*sm(-e,.08,.12); V[:,0]+=fr*u(.006)*bump(-.105,.02)*np.exp(-(y/.03)**2); V[:,1]+=y*fr*np.exp(-(y/.03)**2)*bump(-.068,.014)*u(.20)
    old=f'h{h}.0.'; ov,oa,om=D[old+'v'],D[old+'a'],D[old+'mix']; tri=D[old+'f'][D[old+'m']==0]; sk=np.unique(tri[(oa[tri]==SKIN).all(1)]); pu=ov[oa==PUPIL]; oe=np.array([pu[pu[:,1]*sg>0].mean(0)-[.0139,0,0] for sg in (1,-1)])
    s=(1.07 if sex else 1.09)*(1+u(.02)); T=lambda q:(q-E.mean(0))*s+oe.mean(0); P=T(V); NE=T(E); K=kd(ov[sk]); fi=[K.find(q) for q in P]; ni=sk[[q[1] for q in fi]]; nd=np.array([q[2] for q in fi]); np_=np.array([q[0][:] for q in fi]); zmin=ov[sk][:,2].min(); ee=P[:,2]-oe[0,2]; mixo=om[ni]
    face=sm(P[:,0],.03,.07)*sm(-ee,-.060,-.040)*sm(ee,-.125,-.105); hairy=np.clip(mixo*1.4,0,1); bl=np.maximum.reduce([sm(-ee,.120,.150)*1.,(1-face)*hairy*.95,(1-face)*.45,face*hairy*(ee<-.03)*.35]); P=P+(np_-P)*bl[:,None]; keep=(nd<.034)&(P[:,2]>zmin-.004)
    W=np.zeros((len(ov),NB)); np.put_along_axis(W,D[old+'k'].astype(int),D[old+'w'],1); W=W[ni]; hd=W[:,[HEAD,JAW,26,27,BROW,LID]].sum(1); W[:,[HEAD,JAW,26,27,BROW,LID]]=0; rest=hd.copy()
    for b,x_ in ((LID,.95*WL),(JAW,WJ),(26,.8*WS[0]),(27,.8*WS[1]),(BROW,.9*WB)): t=np.minimum(rest,hd*x_); W[:,b]=t; rest=rest-t
    W[:,HEAD]=rest; col=np.zeros((len(P),3)); tot=np.zeros(len(P))
    for i,n in enumerate(N5): m_=wc[i]*(np.ones(len(P)) if n!='king' else .02+.98*sm(e0,-.050,-.030)); col+=m_[:,None]*CO[n]; tot+=m_
    fm=sm(-e0,-.056,-.040)*sm(arc[:,0],.015,.045)*sm(e0,-.125,-.105); tint=1+(col/tot[:,None]-1)*fm[:,None]; tint=np.clip(tint,.05,1.5); mx=np.where((ee>-.03)&(face>.3)&(ee<.050),mixo*(1-face),mixo)
    seam=(P[UP][:,2].min()+P[LO][:,2].max())/2; xf=P[UP][:,0].max(); ot=ov[oa==TEETH]
    for lod in (0,1,2):
        o=f'h{h}.{lod}.'; a_,b_,m_,f_=D[o+'a'],D[o+'b'],D[o+'m'],D[o+'f']; v_=D[o+'v'].copy(); ix,tr,own=RED[lod]; cnt=np.bincount(own,minlength=len(ix)).clip(1); av=lambda q:np.stack([np.bincount(own,q[:,j],len(ix)) for j in range(3)],1)/cnt[:,None]; tn=tint[ix] if lod==0 else .35*tint[ix]+.65*av(tint)
        skt=(m_==0)&(a_[f_]==SKIN).all(1); brow=(m_==2)&(a_[f_]==HAIR).all(1)&(b_[f_]==SKIN).all(1); rest_f=~(skt|brow)
        ez=np.isin(a_,(WHITE,IRIS,PUPIL))&(np.linalg.norm(v_[:,[0,2]]-oe[0][[0,2]],axis=1)<.03)
        for j,sg in enumerate((1,-1)): q=ez&(v_[:,1]*sg>0); v_[q]=(v_[q]-oe[j])*(.0131*s/.0141)+NE[j]
        if lod<2 and np.isfinite(seam): q=np.isin(a_,(TEETH,MOUTH)); v_[q,2]+=seam-(ot[:,2].min()+ot[:,2].max())/2; v_[q,0]+=min(0,xf-.006-ot[:,0].max())
        kp=keep[ix]; t2=tr[kp[tr].all(1)]; used=np.unique(t2); mp=-np.ones(len(ix),int); mp[used]=np.arange(len(used)); us2=np.unique(f_[rest_f]); mo=-np.ones(len(v_),int); mo[us2]=np.arange(len(us2))+len(used); i_=ix[used]; W2=W[i_]; k_=np.argsort(-W2,1)[:,:3]; w2=np.take_along_axis(W2,k_,1); w2/=w2.sum(1,keepdims=True)
        J=D[o+'J'].copy(); J[LID]=[NE[:,0].mean(),0,NE[:,2].mean()]; tt=D[o+'tint'].copy(); tt[np.isin(a_,(WHITE,))]*=.72; Z=len(used); cat=lambda n_,z:np.concatenate([n_,z[us2]]).astype(z.dtype)
        D[o+'v'],D[o+'tint'],D[o+'mix'],D[o+'a'],D[o+'b'],D[o+'k'],D[o+'w'],D[o+'J']=cat(P[i_],v_),cat(tn[used],tt),cat(mx[i_],D[o+'mix']),cat(np.full(Z,SKIN),a_),cat(np.full(Z,HAIR),b_),cat(k_,D[o+'k']),cat(w2,D[o+'w']),J.astype('f4'); D[o+'f']=np.concatenate([mp[t2],mo[f_[rest_f]]]).astype('i4'); D[o+'m']=np.concatenate([np.zeros(len(t2)),m_[rest_f]]).astype('i1')
    if h%8==0: print('HEAD',h,'skin points',[int((D[f'h{h}.{l}.a']==SKIN).sum()) for l in range(3)],'seam',round(float(seam-oe[0,2]),4),w.round(2),flush=True)
# hats of felt and linen: finer, round, with dents and a worn edge
def fine_hat(h):
    o=f'h{h}.0.'; kind=int(D[o+'x'][2])
    if kind not in (1,2,3): return
    f,a,v=D[o+'f'],D[o+'a'],D[o+'v']; hf=(a[f]==6).all(1); q,g=np.unique(f[hf],return_inverse=True); g=g.reshape(-1,3); x={k:D[o+k][q].astype(float) for k in ('v','tint','mix')}; kk,ww,aa,bb=[D[o+k][q] for k in 'kwab']; r=np.random.default_rng(50+h)
    e=np.sort(np.concatenate([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]),1); u,c=np.unique(e,axis=0,return_counts=True); bd=np.unique(u[c==1])
    if kind<3 and len(bd): z=x['v'][bd,2]; t=bd[z>z.max()-.012]; t=t[np.ptp(x['v'][t],0).max()<.03] if len(t) else t; x['v'][t]=x['v'][t].mean(0) if len(t) else x['v'][t]
    for step in range(2):
        n=len(x['v']); e=np.concatenate([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]); u,j,c=np.unique(np.sort(e,1),axis=0,return_inverse=True,return_counts=True); j=j.ravel()+n; A_,B_,C_=np.split(j,3); X,Y,Z=g.T; x={k:np.concatenate([y,(y[u[:,0]]+y[u[:,1]])/2]) for k,y in x.items()}; kk,ww,aa,bb=[np.concatenate([y,y[u[:,0]]]) for y in (kk,ww,aa,bb)]; g=np.concatenate([np.stack(t,-1) for t in ((X,A_,C_),(A_,Y,B_),(C_,B_,Z),(A_,B_,C_))]); n=len(x['v'])
        e=np.unique(np.sort(np.concatenate([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]),1),axis=0); deg=np.bincount(e.ravel(),minlength=n)[:,None].clip(1)
        for it in range(8):
            y=x['v']; m=np.stack([np.bincount(e[:,0],y[e[:,1],i],n)+np.bincount(e[:,1],y[e[:,0],i],n) for i in range(3)],-1)/deg; x['v']=y+(.6 if it%2==0 else -.5)*(m-y)
    y=x['v']; nn=np.cross(y[g[:,1]]-y[g[:,0]],y[g[:,2]]-y[g[:,0]]); no=np.stack([np.bincount(g.ravel(),np.repeat(nn[:,i],3),len(y)) for i in range(3)],-1); no/=np.linalg.norm(no,axis=1,keepdims=True)+1e-12; p=r.random(9)*6.28; top=np.clip((y[:,2]-y[:,2].min())/.05,0,1)
    dent=.0045*np.sin(y[:,0]*38+p[0]+3*np.sin(y[:,2]*22+p[1]))*np.sin(y[:,1]*34+p[2])+.0022*np.sin(y[:,0]*90+p[3]+2*np.sin(y[:,1]*70+p[4]))+(.0016 if kind<3 else .0028)*np.sin(y[:,2]*150+4*np.sin(y[:,1]*40+p[5])+3*np.sin(y[:,0]*50+p[6])); x['v']=y+no*(dent*(.35+.65*top))[:,None]; x['tint']=x['tint']*(1+.10*np.sin(y[:,0]*24+p[7])*np.sin(y[:,1]*27+p[8])-.22*np.exp(-(((y[:,2]-y[:,2].min()-.02)/.012)**2))*(kind<3))[:,None]
    keep=np.unique(f[~hf]); mp=-np.ones(len(v),int); mp[keep]=np.arange(len(keep)); Z_=len(keep); cat=lambda k,z:np.concatenate([D[o+k][keep],z]).astype(D[o+k].dtype); new={k:cat(k,z) for k,z in (('v',x['v']),('tint',x['tint']),('mix',x['mix']),('k',kk),('w',ww),('a',aa),('b',bb))}; D[o+'f']=np.concatenate([mp[f[~hf]],g+Z_]).astype('i4'); D[o+'m']=np.concatenate([D[o+'m'][~hf],np.ones(len(g))]).astype('i1'); [D.__setitem__(o+k,z) for k,z in new.items()]
for h in range(int(D['n'][2])): fine_hat(h)
np.savez(FILES[1],**D); print('SAVED audience')
