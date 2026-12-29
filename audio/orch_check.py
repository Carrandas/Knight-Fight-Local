"""Read the score like a musician and measure the result.  python audio/orch_check.py read | bal | mix | tune | pic [from to]"""
import sys,os; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import warnings; warnings.filterwarnings('ignore')
import numpy as np, collections
import score as s
from orch_engine import I,STEMS
PC=['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B']; nm=lambda p: PC[p%12]+str(p//12-1); A=sys.argv[1:]
SEC=[('arena',0,3.33),('crowd',3.33,4.83),('bow',4.83,8.42),('white',8.42,11),('dark',11,13.4),('helm',13.4,14),('pos1',14,15.9),('pos2',15.9,17.6),('roar',17.6,19),('rear',19,19.75),('ch1a',19.75,22.7),('ch1b',22.7,25.6),('hit1',25.62,25.9),('slow',26.2,28),('relief',28,29.9),('her',29.9,31),('pass',31,33.3),('lance',33.3,35),('grin',35,36.7),('still',36.95,38),('ch2',38,39.58),('heart',39.6,40.6),('void',40.85,41.6),('hit2',42.16,42.6),('lament',42.8,44.9),('slam',44.94,45.4),('hush',45.5,46.45),('gasp',46.5,48),('leap',48,50.3),('land',50.35,51.2),('rise',51.3,53.7),('grab',53.7,54.78),('fly',54.79,55.9),('burst',55.97,57.5),('stride',57.5,58.9),('clash',58.94,59.2),('end',59.5,60)]
if 'read' in A:
    RG=dict(vn1=(55,96),vn2=(55,93),sv=(55,96),va=(48,86),vc=(36,77),cb=(28,60),hn=(41,77),tp=(53,84),tb=(40,67),tt=(34,65),tu=(29,60),fl=(60,98),pc=(74,106),ob=(58,89),cl=(50,91),bn=(34,72),hp=(24,103),gl=(77,108),xy=(60,108),ti=(38,56))
    d=collections.defaultdict(list)
    for e in s.S.ev: d[e['i']].append(e)
    for i,L in d.items():
        if i=='pr': continue
        bad=sorted({(nm(e['p']),round(float(s.T(e['b'])),1)) for e in L if not RG[i][0]<=e['p']<=RG[i][1]}); print(i,len(L),nm(min(e['p'] for e in L)),nm(max(e['p'] for e in L)),'OUT' if bad else '',bad[:12])
    for a,(b,num,den) in enumerate(s.T.bars):
        row=[]; x=b
        while x<b+num-1e-6:
            E=[e for e in s.S.ev if e['i']!='pr' and e['b']<=x+.03 and e['b']+e['d']>x+.08]; q=collections.defaultdict(set)
            for e in E: q[e['p']%12].add(e['i'])
            low=min([e['p'] for e in E],default=0); row.append((nm(low) if E else '-')+': '+' '.join(PC[p]+('('+','.join(sorted(v))+')' if len(v)<=2 else '') for p,v in sorted(q.items(),key=lambda t:-len(t[1])))); x+=1
        print('%6.2fs %s'%(float(s.T(b)),' | '.join(row)))
db=lambda x:20*np.log10(np.sqrt(np.mean(x**2))+1e-9)
from scipy.signal import butter,sosfilt
def kw(x): x=sosfilt(butter(1,90/24000,'high',output='sos'),x,axis=0); h=sosfilt(butter(1,1700/24000,'high',output='sos'),x,axis=0); return x+.55*h
if 'bal' in A:
    for part in (SEC[:19],SEC[19:]):
        print('%-5s'%''+' '.join('%5s'%n[0][:5] for n in part))
        for i in I:
            if not os.path.exists(STEMS+i+'.npy'): continue
            x=kw(np.load(STEMS+i+'.npy')); print('%-5s'%i+' '.join('%5s'%('.' if (d:=db(x[int(a*48000):int(b*48000)]))<-55 else '%.0f'%d) for _,a,b in part))
if 'mix' in A or 'pic' in A:
    from scipy.io import wavfile
    sr,x=wavfile.read(H+'/../out/music.wav'); x=(x/2147483648. if x.dtype==np.int32 else x/32768.); assert sr==48000 and len(x)==2880000,(sr,x.shape); m=x.mean(1)
if 'mix' in A:
    print('length %.6f s, peak %.2f dBFS, biggest sample step %.3f at %.2f s; mono sum %.1f dB, L/R correlation %.2f, balance L-R %.1f dB'%(len(x)/sr,20*np.log10(np.abs(x).max()),np.abs(np.diff(x,axis=0)).max(),np.abs(np.diff(x,axis=0)).max(1).argmax()/sr,db(m)-db(x),np.corrcoef(x[:,0],x[:,1])[0,1],db(x[:,0])-db(x[:,1])))
    B=[20,60,120,250,500,1000,2000,4000,8000,20000]; print('%-7s level '%'part'+' '.join('%6d'%b for b in B[1:])); k=kw(x)
    for n,a,b in SEC:
        c=x[int(a*sr):int(b*sr)]; F=(np.abs(np.fft.rfft(c,axis=0))**2).sum(1); f=np.fft.rfftfreq(len(c),1/sr); print('%-7s %5.1f '%(n,db(k[int(a*sr):int(b*sr)]))+' '.join('%6.1f'%(10*np.log10(F[(f>=l)&(f<h)].sum()/F.sum()+1e-9)) for l,h in zip(B,B[1:])))
    w5=240; e=np.convolve(sosfilt(butter(1,60/24000,'high',output='sos'),m)**2,np.ones(w5)/w5)[w5//2:][::48]; L=np.log(e+1e-7); fl=np.r_[np.zeros(6),L[12:]-L[:-12],np.zeros(6)]; t=np.arange(len(L))/1000
    print('steepest rise near the wanted moments (ms late, dB in 12 ms):')
    for w in [s.SH[3],s.SH[5],13.4,s.SH[9],s.SH[9]+.75,s.T_HIT1,s.SH[14],s.SH[16],s.SH[17],s.SH[19]-.208,s.SH[20],s.T_HIT2,s.T_SLAM,s.SH[25],s.SH[26],s.T_LAND,s.T_THROW,s.T_CATCH,s.T_CLASH]: j=np.where((t>w-.12)&(t<w+.12))[0]; q=j[fl[j].argmax()]; print('%.2f:%+.0f(%.0f)'%(w,(t[q]-w)*1000,fl[q]*4.34),end='  ')
    lv=lambda a,b: db(k[int(a*sr):int(b*sr)]); print('\nblow against 0.3-1.3 s later: ',' '.join('%.2f: %.0f dB'%(w,lv(w,w+.12)-lv(w+.35,w+1.2)) for w in(s.T_HIT1,s.T_HIT2,s.T_SLAM)),' clash against 59.5-59.9: %.0f dB'%(lv(58.95,59.07)-lv(59.5,59.9)))
    for nme,w in (('helmet',13.4),('gallop',s.SH[9]),('hit 1',s.T_HIT1),('charge 2',s.SH[20]),('hit 2',s.T_HIT2),('slam',s.T_SLAM),('landing',s.T_LAND),('throw',s.T_THROW),('catch',s.T_CATCH),('blades',s.T_CLASH)): print('%-9s %.2f  dB per 20 ms, | = the moment: '%(nme,w)+' '.join(('| ' if j==0 else '')+'%.0f'%lv(w+j*.02,w+j*.02+.02) for j in range(-6,9)))
    print('0.5 s levels:',' '.join('%.1f:%.0f'%(a/2,lv(a/2,a/2+.5)) for a in range(120)))
if 'pic' in A:
    from PIL import Image,ImageDraw
    a,b=(float(A[-2]),float(A[-1])) if len(A)>2 else (0,60); mm=m[int(a*sr):int(b*sr)]; W=1800; hop=len(mm)/W; n=8192 if b-a>20 else 4096; w=np.hanning(n); F=np.geomspace(35,18000,560); q=np.fft.rfftfreq(n,1/sr); im=[]
    for c in range(W): g=mm[int(c*hop):int(c*hop)+n]; g=np.pad(g,(0,n-len(g))); im.append(np.interp(F,q,20*np.log10(np.abs(np.fft.rfft(g*w))+1e-6)))
    im=np.array(im).T[::-1]; im=np.clip((im+28)/68,0,1); C=np.stack([np.clip(im*2.2-.5,0,1),np.clip(im*1.8-.8,0,1)**1.2,np.clip(np.sin(im*3.1)*.8,0,1)+np.clip(im*4-3,0,1)*.5],2); J=Image.fromarray((np.clip(C,0,1)*255).astype(np.uint8)).resize((1800,760)); d=ImageDraw.Draw(J)
    for fr in(50,100,200,500,1000,2000,5000,10000): d.text((2,760*(1-np.log(fr/35)/np.log(18000/35))-6),str(fr),fill='white')
    for k,u,v in SEC:
        if a<=u<b: X=(u-a)/(b-a)*1800; d.line((X,0,X,760),fill=(90,140,90)); d.text((X+3,4+12*(SEC.index((k,u,v))%3)),k,fill='white')
    J.save(H+'/../work/score/spec.png')
if 'tune' in A:
    from orch_analyse import f0
    for i in('vn1','vn2','sv','va','vc','cb','hn','tp','tb','tt','tu','fl','ob','cl','bn'):
        x=np.load(STEMS+i+'.npy').mean(1); r=[]
        for e in s.S.ev:
            if e['i']!=i or e['ch']>1 or e['a'] not in('sus',): continue
            a,b=float(s.T(e['b'])),float(s.T(e['b']+e['d']))
            if b-a<.35 or any(o is not e and o['i']==i and o['b']<e['b']+e['d']-.01 and o['b']+o['d']>e['b']+.01 for o in s.S.ev): continue
            g=x[int((a+.12)*48000):int((b-.02)*48000)]; r.append((f0(g,48000,cand=[e['p']])[1]-e['p'],nm(e['p']),round(a,1)))
        if r: v=np.array([q[0] for q in r])*100; print(i,'%d long notes: median %+.0f cents, spread %.0f, worst %s'%(len(v),np.median(v),v.std(),[(p,t,round(c*100)) for c,p,t in sorted(r,key=lambda q:-abs(q[0]))[:4]]))
