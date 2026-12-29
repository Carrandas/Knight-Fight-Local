"""Orchestra sampler for VSCO 2 CE (recorded samples, CC0). numpy/scipy only.
A note is played by several 'players' (layers): other sample, few cents, few ms, own seat. Long notes: own swell, layer crossfade,
random crossfaded re-reading of the sustain (never the same loop twice), slow pitch drift. Short notes: round robins, never the same recording twice in a row."""
import os,json,re,zlib
import numpy as np
from scipy.signal import butter,sosfilt,fftconvolve,oaconvolve
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from orch_analyse import LIB,load
from scipy.ndimage import uniform_filter1d
def ma(x,w): return np.maximum(uniform_filter1d(x.astype(np.float64),int(w)),0)
SR=48000; HERE=os.path.dirname(os.path.abspath(__file__))
IDX=json.load(open(HERE+'/orch_index.json'))
TIMP={'1':41.6,'2':46.7,'3':49.4,'4':52.2,'5':54.45}; TROLL={'1':42.0,'2':47.5,'3':48.3,'4':51.6,'5':51.0}
BY={}; TUNE=json.load(open(HERE+'/orch_tuning.json')) if os.path.exists(HERE+'/orch_tuning.json') else {}   # second, finer tuning measurement: orch_tune.py
for r in IDX:
    a=r['art']; n=os.path.basename(r['file'])
    if a=='timp': r['midi']=TIMP[n[7]]
    elif a=='timproll': r['midi']=TROLL[n[7]]
    elif r['nom'] is not None and abs(r['midi']-r['nom']-r['oct'])>.35 and ('stac' in a or 'spic' in a or 'pizz' in a): r['midi']=r['nom']+r['oct']-(.2 if a=='cl.stac' else 0)
    if a=='cl.sus' and 'F#5' in n: r['nom']-=1
    if r['rms']<4e-4 or 'ArcoVib_G6_f' in n or 'ArcoVib_C7_f' in n: continue   # too soft to use, or the player slides into the note
    if r['file'] in TUNE: r['midi']=TUNE[r['file']][0]
    elif TUNE and a in('tu.stac','hn.stac','tp.stac','cl.stac'): continue   # no clear pitch
    BY.setdefault(a,[]).append(r)
V1='VSCO 1 Percussion/'; P_='Percussion/'
PERC={ # unpitched, soft -> loud
'bd':[P_+'BDrumNewhit_v%d_rr%d_Sum'%(v,k) for v in(1,2,3,4,5,6,7) for k in(1,2)],
'sn':[P_+'Snare2-HitSN_v%d_rr%d_Sum'%(v,k) for v in(1,3,5,7,9) for k in(1,2)],
'snroll':[P_+'Snare2-rollSN_v%d_rr1_Sum'%v for v in(1,3,5)],
'crash':[V1+'varMetal/Cymbals/clash/crash_hit_'+x for x in('pp_loose','mp_loose','ff_loose','fff_loose','fff_loose_2')],
'choke':[V1+'varMetal/Cymbals/clash/crash_hit_'+x for x in('ff_tight','ff_verytight')],
'scym':[V1+'varMetal/Cymbals/susp/susp_hit_softmall_'+x for x in('p','mp','f','ff')],
'cymroll':[V1+'varMetal/Cymbals/susp/susp_hit_softmall_'+x for x in('roll5_long_p','roll3_ff','roll4_fff_long')],
'tam':[V1+'varMetal/Gong/gong_hit_'+x for x in('pp','p','mp','mf','f','ff','fff')],
'tamroll':[V1+'varMetal/Gong/gong_roll_long_'+x for x in('f','ff')],
'tri':[P_+'Triangle3-Hit_v%d_rr%d_Sum'%(v,k) for v in(1,2) for k in(1,2)],
'anvil':[P_+'Anvil_Hit1_v%d_Sum'%v for v in(1,2,3)],
'tomL':[V1+'drums/tenor/tenor_lower/tenor_'+x for x in('mf_1','mf_2','mf_3','f_1','f_2','ff_1','ff_2','ff_3','fff_1','fff_2','fff_3','fff_4')],
'tomH':[V1+'drums/tenor/tenor_higher/tenorH_'+x for x in('mf_1','mf_2','f_1','f_2','f_3','ff_1','ff_2','ff_3','ff_4','fff_1','fff_2','fff_3')],
'big':[V1+'drums/other/ethnic/giant/mallet/EthnicLargeMallet_hit_'+x for x in('mf_1','f_1','ff_1','ff_2')],
'bdroll':[V1+'drums/bass/bdrum_'+x for x in('roll_quieter','roll_long1')],
'tamb':[P_+'Tamb1-Hit_v%d_rr%d_Sum'%(v,k) for v in(1,2) for k in(1,2)],
}
_c={}
def samp(f):
    if f not in _c:
        sr,x=load(LIB+f if f.endswith('.wav') else LIB+f+'.wav')
        if x.shape[1]==1: x=np.repeat(x,2,1)
        x=x-x.mean(0); _c[f]=(sr,np.concatenate([np.zeros((64,2),np.float32),x[:,:2].astype(np.float32),np.zeros((64,2),np.float32)]))
    return _c[f]
_pm={}
def pinfo(f):
    if f not in _pm:
        sr,x=samp(f); m=x.mean(1); w=int(.004*sr); e=np.sqrt(ma(m**2,w)); pk=e.max(); on=int(np.argmax(e>pk*.08)); att=int(np.argmax(e[on:]>pk*.6))/sr
        s=butter(1,120/(sr/2),'high',output='sos'); k=sosfilt(s,m); L=int(.05*sr); q=ma(k**2,L); end=len(e)-int(np.argmax(e[::-1]>pk*.0015))
        _pm[f]=dict(file=f,on=max(0,on/sr-64/sr-.002),att=att,end=end/sr,rms=float(np.sqrt(q.max()))*.75,midi=60.)
    return _pm[f]
# windowed-sinc table: 512 phases, 16 taps
_T=16;_ph=512; k=np.arange(_T)-(_T//2-1); fr=np.arange(_ph+1)[:,None]/_ph; z=k[None]-fr; TAB=(np.sinc(z*.97)*.97*np.cos(np.pi*np.clip(z/(_T/2),-1,1)/2)**2).astype(np.float32); TAB/=TAB.sum(1,keepdims=True); TAB=np.ascontiguousarray(TAB,np.float32)
try:
    import ctypes; _d=ctypes.CDLL(HERE+'/orch_fast.dll').rd; _d.argtypes=[ctypes.c_void_p]*2+[ctypes.c_longlong,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]; _d.restype=None
except OSError: _d=None
def read(x,pos):
    """x (n,2) at fractional positions"""
    if _d:
        out=np.zeros((len(pos),2),np.float32); a,b=int(np.searchsorted(pos,_T,'right')),int(np.searchsorted(pos,len(x)-_T-1,'left')); x=np.ascontiguousarray(x,np.float32); p=np.ascontiguousarray(pos[a:b],np.float64); q=np.empty((len(p),2),np.float32)
        if len(p): _d(x.ctypes.data,p.ctypes.data,len(p),TAB.ctypes.data,_T,_ph,q.ctypes.data); out[a:b]=q
        return out
    out=np.zeros((len(pos),2),np.float32); ok=(pos>_T)&(pos<len(x)-_T-1); p=pos[ok]
    if not len(p): return out
    i=p.astype(np.int64); f=((p-i)*_ph+.5).astype(np.int64); W=TAB[f]; a=i[0]-_T; b=i.max()+_T+2; 
    lo=min(i.min(),i[0])-_T; seg=x[lo:b]; J=(i-lo)[:,None]+(np.arange(_T)-(_T//2-1))[None]
    out[ok]=np.einsum('nkc,nk->nc',seg[J],W); return out
_ev={}
def evenv(f,k):
    if f not in _ev: sr,x=samp(f); m=x.mean(1); e=np.sqrt(ma(m**2,int(.22*sr))); st=int(sr/100); _ev[f]=(e[::st]+1e-7,st)
    e,st=_ev[f]; ref=np.percentile(e,75); return np.clip(ref/e,.5,3.2)**k,st
def smooth(u): u=np.clip(u,0,1); return u*u*(3-2*u)
def db(x): return 10**(x/20)
RANGE=34. # dB between ppp and fff
def level(d): return 10**((np.asarray(d)-1)*RANGE/20)
SHORT=('spic','stac','pizz')
class Player:
    """remembers what it played last, so no recording comes twice in a row"""
    def __init__(s,seed): s.r=np.random.default_rng(seed); s.last=[]; s.drift=0.
    def pick(s,art,midi,d,rank=0,spread=.6):
        L=BY[art]; best=[]
        noms=sorted({round(r['midi']) for r in L},key=lambda n:abs(n-midi)+(.35 if n<midi else 0)+s.r.random()*spread)
        near=noms[:3] if abs(noms[min(2,len(noms)-1)]-midi)<=4.5 else noms[:2]
        if rank and len(near)>rank and abs(near[rank]-midi)<=4.5: near=near[rank:]+near[:rank]
        for c,n in enumerate(near):
            g=[r for r in L if round(r['midi'])==n]; vs=sorted({r['v'] for r in g}); tgt=d*(len(vs)-1) if len(vs)>1 else 0
            for r in g: best.append((abs(n-midi)*.5+c*1.1+abs(vs.index(r['v'])-tgt)*2.2+(6 if r['file'] in s.last[-2:] else 1.5 if r['file'] in s.last[-5:] else 0)+s.r.random()*.8,r))
        r=min(best,key=lambda q:q[0])[1]; s.last.append(r['file']); s.last=s.last[-8:]; return r
def tilt(x,hf,fc):
    """dynamics as brightness: scale what lies above fc by hf(t)"""
    s=butter(1,min(fc,9000)/(SR/2),output='sos'); lp=sosfilt(s,x,axis=0).astype(np.float32); return lp+(x-lp)*hf[:,None].astype(np.float32)
def sustain(pl,art,midi,dur,dfun,cents=0,rel=.2,atk=None,legato=False,rank=0,strings=False,hold=False,port=0.):
    """one player, one long note. dfun(t array, seconds from the note start) -> dynamic 0..1. returns (offset seconds, stereo)"""
    n=int((dur+rel)*SR); t=np.arange(n)/SR; g=t[::480]; d=np.interp(t,g,dfun(np.minimum(g,dur))); lo,hi=float(d.min()),float(d.max())
    vs=[lo+.15*(hi-lo),hi] if hi-lo>.22 else [float(d.mean())]; out=np.zeros((n,2),np.float32); r0=None; early=0
    drift=np.interp(t,np.arange(0,dur+rel+1,.6),pl.r.normal(0,2.2,len(np.arange(0,dur+rel+1,.6))))
    if port: drift=drift-port*(1-smooth(t/.10))       # a small slide into the note
    for q,dv in enumerate(vs):
        r=pl.pick(art,midi,dv,rank)
        if q and r is r0: break
        r0=r; sr,x=samp(r['file']); ratio=2**((midi-r['midi']+(cents+drift)/100)/12)*sr/SR; on=r['on']; att=r['att']; end=r['end']
        if strings: st=on+min(att*(1. if dur<.6 else .8 if dur<1.3 else .5),.8)*(1.0 if legato else .85); fi=(atk if atk else .09 if not legato else .10)
        elif hold: st=on; fi=.006 if atk is None else atk
        else: st=on+(min(att,.12)*.6+.055 if legato else -.004); fi=(.055 if legato else .006) if atk is None else atk
        st=max(st,.0); body0=min(on+max(att,.25)+.25,end*.5); lim=end-.12; need=n; at=0; pos0=st*sr+64; w=0
        while at<n:
            pos=pos0+np.concatenate([[0],np.cumsum(ratio[at:-1])]); m=int(np.searchsorted(pos,lim*sr)); m=min(m,n-at); last=m>=n-at; xf=int(min(.45,.3+pl.r.random()*.25)*SR); xf=min(xf,max(m//3,64))
            s=read(x,pos[:m]); G,gs=evenv(r['file'],.65 if strings else .4); s*=np.interp(pos[:m],np.arange(len(G))*gs,G)[:,None].astype(np.float32); e=np.ones(m,np.float32); f=int((fi if w==0 else 0)*SR) if w==0 else pxf; f=min(max(f,8),m); e[:f]*=np.sin(np.linspace(0,np.pi/2,f)) if w else smooth(np.linspace(0,1,f))
            if not last and m>xf: e[-xf:]*=np.cos(np.linspace(0,np.pi/2,xf))
            seg=s*e[:,None]*(.12/(r['rms']+1e-6)); 
            if len(vs)==2: u=smooth((d[at:at+m]-lo)/(hi-lo)); seg=seg*(np.sin(u*np.pi/2) if q else np.cos(u*np.pi/2))[:,None]
            out[at:at+m]+=seg.astype(np.float32)
            if last or m<=xf: break
            at+=m-xf; pxf=xf; w+=1; span=max(.05,(lim-body0)*.55); pos0=(body0+pl.r.random()*span)*sr+64
        early=max(early,fi*.55 if (strings or legato) else min(att,.09)*.7/ (ratio[0]*SR/sr))
    e=np.ones(n); nr=int(rel*SR); e[-nr:]=np.cos(np.linspace(0,np.pi/2,nr))**1.5
    out*=(level(d)*e)[:,None].astype(np.float32); f0=440*2**((midi-69)/12)
    return -early,tilt(out,.42+.62*d,max(700,min(f0*2.2,3500)))
def short(pl,art,midi,dur,d,cents=0,rank=0,ring=True):
    r=pl.pick(art,midi,d,rank); sr,x=samp(r['file']); ratio=2**((midi-r['midi']+cents/100)/12)*sr/SR; ln=(r['end']-r['on']+.02)/(ratio*SR/sr)
    if not ring: ln=min(ln,max(dur,.13)+.10)
    n=int(ln*SR); s=read(x,np.arange(n)*ratio+max(0,r['on']-.004)*sr+64); f=min(int(.09*SR),n//2); s[-f:]*=np.cos(np.linspace(0,np.pi/2,f))[:,None].astype(np.float32); s[:48]*=np.linspace(0,1,48)[:,None].astype(np.float32)
    s*=np.float32(level(d)*.12/(r['rms']+1e-6)); f0=440*2**((midi-69)/12)
    return -min(r['att'],.10)*.75/(ratio*SR/sr),tilt(s,np.full(n,.5+.55*d),max(900,min(f0*2.5,4000)))
def drum(pl,name,d,rate=1.,dur=None,rel=.4):
    L=PERC[name]; k=d*(len(L)-1); c=[(abs(i-k)+(4 if f in pl.last[-2:] else 0)+pl.r.random()*.9,f) for i,f in enumerate(L)]; f=min(c)[1]; pl.last.append(f); r=pinfo(f); sr,x=samp(f)
    ratio=rate*2**(pl.r.normal(0,.18)/12)*sr/SR; n=int((r['end']-r['on'])/(ratio*SR/sr)*SR)
    if dur: n=min(n,int((dur+rel)*SR))
    s=read(x,np.arange(n)*ratio+r['on']*sr+64); q=min(int((rel if dur else .12)*SR),n//2); s[-q:]*=np.cos(np.linspace(0,np.pi/2,q))[:,None].astype(np.float32); s[:32]*=np.linspace(0,1,32)[:,None].astype(np.float32)
    return -min(r['att'],.02),s*np.float32(level(d)*.12/(r['rms']+1e-6))
def rolled(pl,name,dur,dfun,rate=1.,rel=.8):
    """drum or cymbal roll with our own swell"""
    L=PERC[name]; n=int((dur+rel)*SR); t=np.arange(n)/SR; d=dfun(np.minimum(t,dur)); r=pinfo(L[int(round(float(d.max())*(len(L)-1)))]); sr,x=samp(r['file']); ratio=rate*sr/SR
    m=x.mean(1); w=int(.25*sr); e=np.sqrt(ma(m**2,w))+1e-6; a0,a1=.4*sr,max(1.2,r['end']*.75)*sr; out=np.zeros((n,2),np.float32); at=0; pos0=a0; first=True
    ref=np.percentile(e[int(a0):int(a1)],70) if a1>a0 else e.max()
    while at<n:
        m_=min(n-at,int((a1-pos0)/ratio)); xf=min(int(.4*SR),m_//3); last=m_>=n-at; p=pos0+np.arange(m_)*ratio; s=read(x,p); g=ref/np.maximum(np.interp(p,np.arange(len(e)),e),ref*.25); env=np.ones(m_)
        if xf>8:
            if not first: env[:pxf]=np.sin(np.linspace(0,np.pi/2,pxf))
            if not last: env[-xf:]*=np.cos(np.linspace(0,np.pi/2,xf))
        out[at:at+m_]+=s*(g*env)[:,None].astype(np.float32)
        if last: break
        at+=m_-xf; pxf=xf; first=False; pos0=a0+pl.r.random()*(a1-a0)*.4
    e=np.ones(n); q=int(rel*SR); e[-q:]=np.cos(np.linspace(0,np.pi/2,q))**2; f=min(int(.05*SR),n); e[:f]*=np.linspace(0,1,f)
    return 0.,tilt(out*(level(d)*e*.12/(ref+1e-9))[:,None].astype(np.float32),.35+.7*d,1200)
def seat(x,pan,width=.55):
    """stereo sample to a seat: narrower image, constant power"""
    m=x.mean(1); s=(x[:,0]-x[:,1])*.5*width; a=(np.clip(pan,-1,1)+1)*np.pi/4; l,r=np.cos(a)*1.414,np.sin(a)*1.414
    return np.stack([m*l+s,m*r-s],1).astype(np.float32)
# ---------------------------------------------------------------- one hall
def hall(rt=2.5,seed=5):
    """late tail: noise in 9 bands, each with its own decay; no fixed echoes, so nothing rings"""
    r=np.random.default_rng(seed); n=int(3.6*SR); t=np.arange(n)/SR; o=np.zeros((n,2)); F=[31,63,125,250,500,1000,2000,4000,8000,16000]; RT=[1.9,2.3,2.7,2.7,2.55,2.35,1.95,1.45,.95,.55]
    for f,T in zip(F,RT):
        c=r.standard_normal(n); k=.75 if f<150 else .35 if f<400 else .08; lo,hi=f/1.4142,min(f*1.4142,SR*.49); s=butter(2,[lo/(SR/2),hi/(SR/2)],'band',output='sos')
        for ch in(0,1): z=sosfilt(s,k*c+np.sqrt(1-k*k)*r.standard_normal(n)); o[:,ch]+=z/np.sqrt((z**2).mean())*np.sqrt((hi-lo)/700.)*np.sqrt(2.4/T)*np.exp(-6.9*t/(T*rt/2.5))*{31:.45,63:.7,125:.95,250:1.05,500:1.,1000:.95,2000:.78,4000:.56,8000:.33,16000:.13}[f]
    pre=int(.020*SR); a=np.zeros((n+pre,2)); a[pre:]=o*(1-np.exp(-t/.018))[:,None]*np.clip((3.6-t)/.6,0,1)[:,None]; H=np.abs(np.fft.rfft(a[:,0],1<<19)); q=np.fft.rfftfreq(1<<19,1/SR); return (a/np.sqrt((H[(q>300)&(q<1500)]**2).mean())).astype(np.float32)  # unit gain in the middle
def early(x,y,seed=3,W=26.,D=42.,H=17.):
    """early reflections of a seat at x (-1..1 = left..right), y (0 front .. 1 back) in a shoebox hall, listener 9 m before the stage"""
    r=np.random.default_rng(seed); src=np.array([x*8.,9+y*11.,1.6]); n=int(.14*SR); o=np.zeros((n,2)); d0=np.linalg.norm(src)
    for i in(-2,-1,0,1,2):
        for j in(-1,0,1):
            for k in(0,1):
                if i==j==k==0: continue
                p=np.array([i*W+(src[0] if i%2==0 else -src[0]),(src[1] if j==0 else 2*24.-src[1] if j==1 else -2*18.-src[1]),src[2] if k==0 else 2*H-src[2]]); d=np.linalg.norm(p); dl=(d-d0)/343+r.uniform(0,.0012); m=int(dl*SR)
                if not 0<m<n-80: continue
                az=np.arctan2(p[0],abs(p[1])); g=(d0/d)*.72**(abs(i)+abs(j)+k)*(-1 if r.random()<.5 else 1); a=(np.sin(az)+1)*np.pi/4; w=int(4+10*(abs(i)+abs(j)+k)); h=np.hanning(w+2)[1:-1]; h/=h.sum()
                for ch,c in((0,np.cos(a)),(1,np.sin(a))): q=m+int((.00028*np.sin(az)*(1 if ch==0 else -1)+.0003)*SR); o[q:q+w,ch]+=g*c*h*1.414
    return o.astype(np.float32)
def conv(x,h): return np.stack([oaconvolve(x[:,c],h[:,c])[:len(x)] for c in(0,1)],1).astype(np.float32)
