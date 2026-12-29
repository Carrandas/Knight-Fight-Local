"""Measure every VSCO 2 CE sample we may use: true pitch, onset, usable sustain, loudness, brightness.
Result: audio/orch/index.json. Run once (about a minute); the sampler reads it."""
import os,re,json,sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter,sosfilt
from concurrent.futures import ProcessPoolExecutor
LIB='C:/git/space-battle-challenge/tools/orchestra/VSCO-2-CE-master/'
ARTS={ # articulation: folders (several = extra round robins)
'vn.sus':['Strings/Violin Section/susVib'],'vn.spic':['Strings/Violin Section/Spic'],'vn.trem':['Strings/Violin Section/Trem'],'vn.pizz':['Strings/Violin Section/Pizz'],
'vs.sus':['Strings/Solo Violin/Arco Vib'],'vs.spic':['Strings/Solo Violin/spic'],'vs.trem':['Strings/Solo Violin/Trem'],
'va.sus':['Strings/Viola Section/susvib'],'va.spic':['Strings/Viola Section/spic'],'va.trem':['Strings/Viola Section/trem'],'va.pizz':['Strings/Viola Section/pizz'],
'vc.sus':['Strings/Cello Section/susvib'],'vc.spic':['Strings/Cello Section/spic'],'vc.trem':['Strings/Cello Section/trem'],'vc.pizz':['Strings/Cello Section/pizzT'],
'cb.sus':['Strings/Solo Contrabass/SusVib','Strings/Solo Contrabass/SusNV'],'cb.spic':['Strings/Solo Contrabass/Spic'],'cb.trem':['Strings/Solo Contrabass/Trem'],'cb.pizz':['Strings/Solo Contrabass/Pizz'],
'harp':['Strings/Harp'],
'hn.sus':['Brass/F Horn/sus'],'hn.stac':['Brass/F Horn/stac'],'hn.mute':['Brass/F Horn/mute'],
'tb.sus':['Brass/OldTrombone/Sustain'],'tb.stac':['Brass/OldTrombone/Short'],'tt.sus':['Brass/Tenor Trombone/sus'],'tt.stac':['Brass/Tenor Trombone/stac'],
'tp.sus':['Brass/Trumpet/sus'],'tp.vib':['Brass/Trumpet/susvib'],'tp.stac':['Brass/Trumpet/stac'],
'tu.sus':['Brass/Tuba/sus'],'tu.stac':['Brass/Tuba/stac'],
'fl.sus':['Woodwinds/Flute/susvib','Woodwinds/Flute/expvib'],'fl.nv':['Woodwinds/Flute/susNV'],'fl.stac':['Woodwinds/Flute/stac'],
'ob.sus':['Woodwinds/Oboe/Vib'],'ob.stac':['Woodwinds/Oboe/Stacc'],'cl.sus':['Woodwinds/Clarinet/susLong'],'cl.stac':['Woodwinds/Clarinet/stac'],
'bn.sus':['Woodwinds/Bassoon/vib','Woodwinds/Bassoon/sus'],'bn.stac':['Woodwinds/Bassoon/stac'],'pc.sus':['Woodwinds/Piccolo/Sus'],'pc.stac':['Woodwinds/Piccolo/Stac'],
'glock':['Percussion/Glock'],'xylo':['Percussion/Xylo'],'marimba':['Percussion/Marimba'],'timp':['Percussion/Timpani'],'timproll':['Percussion/Timpani/Rolls'],
'org.loud':['Keys/Organ/Loud'],'org.quiet':['Keys/Organ/Quiet']}
NN={'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
def load(p):
    sr,x=wavfile.read(p)
    if x.dtype==np.int16: x=x.astype(np.float32)/32768
    elif x.dtype==np.int32: x=x.astype(np.float32)/2147483648
    else: x=x.astype(np.float32)
    if x.ndim==1: x=x[:,None]
    return sr,x
def f0(x,sr,lo=25,hi=4600,cand=None):
    """harmonic comb with penalty between the partials; cand = list of midi numbers to try (+-1.6 semitones)"""
    n=len(x); N=1<<int(np.ceil(np.log2(max(n*2,sr*4)))); w=np.hanning(n); S=np.abs(np.fft.rfft(x*w,N)); S=np.sqrt(S/ (S.max()+1e-12)); df=sr/N
    def score(f):
        H=min(14,int(9000/f)); H=max(H,2); h=np.arange(1,H+1); wt=1/h**.55
        a=np.interp(np.outer(f,h)/df,np.arange(len(S)),S) if np.ndim(f) else 0
        b=np.interp(np.outer(f,h-.5)/df,np.arange(len(S)),S)
        return ((a-.75*b)*wt).sum(1)/wt.sum()
    best=None
    for m in cand:
        f=440*2**((m+np.arange(-1.6,1.601,.01)-69)/12)
        H=max(2,min(14,int(9000/f[0]))); h=np.arange(1,H+1); wt=1/h**.55
        a=np.interp(np.outer(f,h)/df,np.arange(len(S)),S); b=np.interp(np.outer(f,h-.5)/df,np.arange(len(S)),S)
        s=((a-.75*b)*wt).sum(1)/wt.sum(); i=int(s.argmax())
        if best is None or s[i]>best[0]: best=(float(s[i]),float(69+12*np.log2(f[i]/440)))
    return best
def one(a):
    art,p=a; sr,x=load(LIB+p); m=x.mean(1); name=os.path.basename(p)[:-4]
    env=np.sqrt(np.convolve(m**2,np.ones(int(.01*sr))/int(.01*sr),'same')); pk=env.max()+1e-9
    on=int(np.argmax(env>pk*.05)); on=max(0,on)
    a70=int(np.argmax(env[on:]>pk*.5))/sr
    thr=pk*(.12 if '.sus' in art or 'trem' in art or 'vib' in art or 'org' in art or 'nv' in art or 'mute' in art else .02)
    end=len(env)-int(np.argmax(env[::-1]>thr))
    r=re.search(r'_?([A-G])(#?)(-?\d)(?![0-9])',name.replace('Sum_SH','').replace('Timpani','T')); nom=None
    seg=m[on+int(.12*sr):min(end,on+int(2.6*sr))]
    if len(seg)<.12*sr: seg=m[on:on+int(.4*sr)]
    out=dict(art=art,file=p,sr=sr,ch=x.shape[1],dur=len(m)/sr,on=on/sr,att=a70,end=end/sr,peak=float(np.abs(x).max()))
    if art in('timp','timproll'): cand=list(range(36,62))
    elif r: nom=12*(int(r.group(3))+1)+NN[r.group(1)]+(1 if r.group(2) else 0); cand=[nom+o for o in(-12,0,12,24)]
    else: cand=list(range(28,96))
    s,mid=f0(seg,sr,cand=cand); out.update(nom=nom,midi=mid,score=s)
    # loudness of the body (300 Hz high shelf like ear weighting: simple K-ish highpass at 120)
    sos=butter(1,120/(sr/2),'high',output='sos'); k=sosfilt(sos,m); L=min(end,on+int(2.0*sr)); body=k[on:L]
    e=np.convolve(body**2,np.ones(int(.05*sr))/int(.05*sr),'same'); out['rms']=float(np.sqrt(np.sort(e)[int(len(e)*.6):].mean())) if len(e)>10 else 1e-3
    S=np.abs(np.fft.rfft(seg*np.hanning(len(seg))))**2; f=np.fft.rfftfreq(len(seg),1/sr); out['cent']=float((S*f).sum()/S.sum())
    v=re.search(r'_v(\d)',name); out['v']=int(v.group(1)) if v else (2 if re.search(r'_f(_|$)',name) else 1)
    out['floor']=float(20*np.log10((env[-int(.05*sr):].mean()+1e-9)/pk))
    return out
if __name__=='__main__':
    jobs=[(a,d+'/'+f) for a,ds in ARTS.items() for d in ds for f in sorted(os.listdir(LIB+d)) if f.endswith('.wav')]
    with ProcessPoolExecutor(5) as ex: R=list(ex.map(one,jobs,chunksize=8))
    by={}
    for r in R: by.setdefault(r['art'],[]).append(r)
    for a,L in by.items():
        o=[round((r['midi']-r['nom'])/12) for r in L if r['nom'] is not None]; oc=max(set(o),key=o.count)*12 if o else 0
        for r in L:
            if r['nom'] is None: continue
            t=r['nom']+oc
            if abs(r['midi']-t)>1.7:
                r['redo']=1; sr,x=load(LIB+r['file']); m=x.mean(1); on=int(r['on']*sr); s,mid=f0(m[on+int(.1*sr):on+int(2.6*sr)],sr,cand=[t]); r['midi']=mid; r['score']=s
            r['oct']=oc
        print(a,len(L),'oct',oc,'redo',sum('redo' in r for r in L),'cents off: max %.0f med %.0f'%(max(abs(r['midi']-(r['nom']+oc if r['nom'] is not None else round(r['midi']))) for r in L)*100,100*np.median([r['midi']-(r['nom']+oc if r['nom'] is not None else round(r['midi'])) for r in L])),'range %.0f-%.0f'%(min(r['midi'] for r in L),max(r['midi'] for r in L)),'dur %.1f-%.1f'%(min(r['end']-r['on'] for r in L),max(r['end']-r['on'] for r in L)),'on<%.2f'%max(r['on'] for r in L))
    json.dump(R,open(os.path.dirname(os.path.abspath(__file__))+'/orch_index.json','w'),indent=0)
