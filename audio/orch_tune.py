"""Second look at the tuning of every sample: energy-weighted median of the partials against the note it is filed under.
Writes orch_tuning.json (file -> true midi, spread in cents). The sampler uses it instead of the first estimate."""
import json,os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import numpy as np, warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
def one(a):
    from orch_analyse import load,LIB
    f,mid,on,end,short=a; sr,x=load(LIB+f); m=x.mean(1); i=int((on+(.05 if short else .25))*sr); j=int(min(end,on+(.8 if short else 3.2))*sr); s=m[i:j]
    if len(s)<.08*sr: s=m[int(on*sr):int(on*sr)+int(.3*sr)]
    N=1<<19; A=np.abs(np.fft.rfft(s*np.hanning(len(s)),N)); q=np.fft.rfftfreq(N,1/sr); b=440*2**((mid-69)/12); C=[]; W=[]
    for h in range(1,11):
        if b*h>6000: break
        k=np.where((q>b*h*.94)&(q<b*h*1.06))[0]; p=k[A[k].argmax()]
        if p in(k[0],k[-1]): continue
        C.append(1200*np.log2(q[p]/b/h)); W.append(A[p])
    if not C: return f,mid,999.
    C=np.array(C); W=np.sqrt(np.array(W)/max(W)); o=C.argsort(); c=np.cumsum(W[o]); med=C[o][np.searchsorted(c,c[-1]/2)]; sp=float((np.abs(C-med)*W).sum()/W.sum()); return f,mid+med/100,sp
if __name__=='__main__':
    import orch_sampler as S
    J=[(r['file'],round(r['nom']+r['oct']) if r['nom'] is not None and abs(r['midi']-r['nom']-r['oct'])<1.7 else r['midi'],r['on'],r['end'],any(k in a for k in('stac','spic','pizz'))) for a,L in S.BY.items() if not a.startswith(('timp','org')) for r in L]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(one,J,chunksize=16))
    art={r['file']:(a,r['midi']) for a,L in S.BY.items() for r in L}; out={}; n={}
    for f,m,sp in R:
        a,old=art[f]; d=(m-old)*100; n.setdefault(a,[]).append((abs(d),sp)); 
        if sp<14 and abs(d)<80: out[f]=[round(m,3),round(sp,1)]
    json.dump(out,open(H+'/orch_tuning.json','w'),indent=0)
    for a,L in n.items(): L=np.array(L); print('%-9s %3d samples, was off by more than 10 cents: %d (worst %.0f), unclear pitch: %d'%(a,len(L),((L[:,0]>10)&(L[:,1]<14)).sum(),L[L[:,1]<14,0].max() if (L[:,1]<14).any() else 0,(L[:,1]>=14).sum()))
