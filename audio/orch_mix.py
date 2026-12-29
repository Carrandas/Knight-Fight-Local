"""Seats, one hall, balance, master. Reads work/score/stems/*.npy, writes the 24-bit WAV (60.000 s, peak -3 dB)."""
import os,sys,subprocess,re,struct
import numpy as np
from scipy.signal import butter,sosfilt,resample_poly
from scipy.ndimage import maximum_filter1d,uniform_filter1d
import orch_sampler as S
from orch_engine import I,STEMS as ST
SR=48000; N=60*SR
HP=dict(sv=180,vn1=170,vn2=160,va=110,vc=55,cb=32,hn=70,tp=140,tb=65,tt=50,tu=32,fl=220,pc=400,ob=200,cl=120,bn=50,hp=60,gl=500,xy=250,ti=45,org=30,pr=28)
AIR=dict(sv=.5,vn1=2.,vn2=2.,va=1.5,vc=1.,cb=1.,hn=1.5,tp=.5,tb=1.,tt=1.,tu=0.,fl=1.,pc=0,ob=0,cl=1.,bn=1.,hp=1.5,gl=0,xy=0,ti=1.5,org=0,pr=1.5) # dB above 5 kHz
def wav24(p,x):
    y=(np.clip(x,-1,1)*8388607).round().astype('<i4'); b=y.reshape(-1,1).view(np.uint8).reshape(-1,4)[:,:3].tobytes(); n=x.shape[1]
    open(p,'wb').write(b'RIFF'+struct.pack('<I',36+len(b))+b'WAVEfmt '+struct.pack('<IHHIIHH',16,1,n,SR,SR*n*3,n*3,24)+b'data'+struct.pack('<I',len(b))+b)
def lufs(p):
    o=subprocess.run(['ffmpeg','-nostats','-i',p,'-af','ebur128=peak=true','-f','null','-'],capture_output=True,text=True).stderr; o=o[o.rfind('Summary'):]
    g=lambda k: float(re.search(k+r':\s+(-?[\d.]+|-inf)',o).group(1)); return g('I'),g('LRA'),g('Peak')
def sf(x,s): return sosfilt(s,x,axis=0).astype(np.float32)
def one(i):
    c=I[i]; x=np.load(ST+i+'.npy'); x=sf(x,butter(2,HP[i]/(SR/2),'high',output='sos')); h=x-sf(x,butter(1,5000/(SR/2),output='sos')); x=x+h*(10**(AIR[i]/20)-1); y=c['y']; m=np.repeat(x.mean(1)[:,None],2,1)
    er=S.conv(m,S.early(c['pan'],y,seed=len(i)+ord(i[0])))*(.50+.25*y); er=sf(er,butter(1,6500/(SR/2),output='sos')); return (x*10**(-2.0*y/20)+er).astype(np.float32),(x*(.62+.5*y)*(1 if i not in('pr','ti') else .7)).astype(np.float32)
def limiter(x,ceil):
    """look-ahead limiter on the 4x oversampled peak; slow release, so it is not heard"""
    pk=np.zeros(len(x))
    for c in(0,1): u=np.abs(resample_poly(x[:,c],4,1)).reshape(-1,4).max(1); pk=np.maximum(pk,u[:len(pk)])
    g=np.minimum(1,ceil/np.maximum(pk,1e-9)); L=int(.004*SR); g=-maximum_filter1d(-g,2*L+1); k=48; q=g[::k].copy(); a=np.exp(-k/SR/.15); o=q.copy()
    for j in range(1,len(q)): o[j]=min(q[j],1-(1-o[j-1])*a)
    g=np.minimum(g,np.interp(np.arange(len(g)),np.arange(len(o))*k,o)); g=uniform_filter1d(g,L); return x*g[:,None],float(20*np.log10(g.min())),float(100*(g<.89).mean())
def curve(pts,t): return np.interp(t,*zip(*pts))
def mix(path,cond,tail,gap,room,target,ceil=-3.2,wet=.62):
    """cond, tail, gap: (second, dB) balance of everything and of the hall alone; room: (second, 0..1) make space at 1.3-4 kHz right after a blow"""
    from concurrent.futures import ThreadPoolExecutor
    ins=[i for i in I if os.path.exists(ST+i+'.npy')]; D=0; W=0
    with ThreadPoolExecutor(4) as ex:
        for i,(d,w) in zip(ins,ex.map(one,ins)): D=D+d; W=W+w
    t=np.arange(len(D))/SR; H=S.conv(W,S.hall(rt=2.2)); H=sf(H,butter(1,110/(SR/2),'high',output='sos'))*(wet*10**(curve(tail,t)/20))[:,None].astype(np.float32)
    m=(D+H)*(10**((curve(cond,t)+curve(gap,t))/20))[:,None].astype(np.float32); m=m+.35*(m-sf(m,butter(1,6500/(SR/2),output='sos'))); m=m[:N]*np.float32([1.06,.945]); t=t[:N]; e=np.zeros(N)
    for h,k in room: e=np.maximum(e,k*np.clip((t-h+.01)/.03,0,1)*np.exp(-np.maximum(t-h-.25,0)/.3))
    m=m-(.36*e)[:,None].astype(np.float32)*sf(m,butter(1,[1300/(SR/2),4000/(SR/2)],'band',output='sos')); low=sf(m,butter(2,130/(SR/2),output='sos')); mono=low.mean(1,keepdims=True); m=m-low+mono*.75+low*.25   # deep bass in the middle
    m=sf(m,butter(2,27/(SR/2),'high',output='sos')); m*=(np.interp(t,[0,.03,59.75,59.985],[0,1,1,0])**1.5)[:,None].astype(np.float32)
    print('dry %.1f dB, hall %.1f dB'%tuple(20*np.log10(np.sqrt((q**2).mean())) for q in(D,H)))
    tmp=ST+'tmp.wav'; m=m/np.abs(m).max()*.9; wav24(tmp,m); l,_,_=lufs(tmp); g=target-l
    for _ in range(4):
        y,red,pc=limiter(m*10**(g/20),10**(ceil/20)); wav24(tmp,y); l,lra,pk=lufs(tmp)
        if abs(l-target)<.1: break
        g+=target-l
    y*=10**((-3-max(pk,-99))/20); wav24(tmp,y); l,lra,pk=lufs(tmp); os.replace(tmp,path); print('music.wav: %.1f LUFS, range %.1f LU, true peak %.1f dBTP, limiter at most %.1f dB, %.1f%% of the time over 1 dB'%(l,lra,pk,red,pc))
