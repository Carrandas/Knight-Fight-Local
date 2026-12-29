"""Score engine: small notation -> notes -> MIDI file and recorded-orchestra rendering. Used by audio/score.py."""
import os,re,struct,json,time,sys
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); STEMS=HERE+'/../work/score/stems/'; sys.path.insert(0,HERE)
import warnings; warnings.filterwarnings('ignore')
NAME={'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
def midi(s): return NAME[s[0]]+(s.count('#')-s[1:].count('b'))+12*(int(re.search(r'-?\d+$',s).group())+1)
LV=dict(n=.0,ppp=.12,pp=.24,p=.36,mp=.47,mf=.58,f=.71,ff=.85,fff=1.)
class Tempo:
    """segments of beats; inside a segment the beat length changes evenly (ratio = last beat length / first)"""
    def __init__(s): s.seg=[]; s.b=0.; s.t=0.; s.bars=[]
    def add(s,beats,t_end,ratio=1.,metre=None):
        T=t_end-s.t; d0=2*T/(beats*(1+ratio)); s.seg.append((s.b,s.t,beats,d0,d0*ratio)); 
        if metre:
            b=s.b
            for num,den in metre: s.bars.append((b,num,den)); b+=num*4/den
            assert abs(b-s.b-beats)<1e-6,(b-s.b,beats)
        s.b+=beats; s.t=t_end
    def __call__(s,b):
        b=np.asarray(b,float); o=np.zeros_like(b); 
        for b0,t0,n,d0,d1 in s.seg: x=np.clip(b-b0,0,n) if b0+n<s.b else np.maximum(b-b0,0); o=np.where(b>=b0,t0+d0*x+(d1-d0)*x*x/(2*n),o)
        return o
class Score:
    def __init__(s,tempo): s.t=tempo; s.ev=[]; s.k=0
    def lane(s,b0,dyn):
        if isinstance(dyn,(int,float)): return np.array([0.]),np.array([float(dyn)])
        L=dyn.split(); 
        if len(L)==1 and L[0] in LV: return np.array([float(s.t(b0))]),np.array([LV[L[0]]])
        q=[re.match(r'([\d.]+)([a-z]+)',x).groups() for x in L]; return np.array([float(s.t(b0+float(a))) for a,_ in q]),np.array([LV[x] for _,x in q])
    def P(s,inst,b0,txt,dyn='mf',art='sus',n=None,leg=True,tr=0,g=0.,tight=False,atk=None):
        """notes: 'A4:3 D4:1 | C4+E4:2 r:1' pitch:beats (length stays until changed); marks after the pitch: ' short  > accent  ^ marcato (long + short attack)"""
        b=b0; d=1.; lt,lv=s.lane(b0,dyn); s.k+=1; prev=None
        for w in txt.replace('|',' | ').split():
            if w=='|':
                if not any(abs(x[0]-b)<1e-6 for x in s.t.bars): print('BAR?',inst,'beat',round(b,3),'from',b0,txt[:50])
                continue
            m=re.match(r"^([^:'>^]+)(['>^]*)(?::([\d./]+))?$",w); assert m,w; ps,mk,ln=m.groups()
            if ln: d=eval(ln)
            if ps!='r':
                P=[midi(q)+tr for q in ps.split('+')]; cur=(b,ps)
                a=art
                if "'" in mk: a={'sus':'short','trem':'short'}.get(art,art)
                lg=bool(leg and art=='sus' and "'" not in mk and len(P)==1 and prev is not None and abs(prev[0]-b)<1e-6 and prev[1]!=P[0])
                for p in P: s.ev.append(dict(i=inst,b=b,d=d,p=p,a=a,mk=mk,lt=lt,lv=lv,k=s.k,n=n,leg=lg,ch=len(P),g=g,tight=tight,atk=atk,nxt=False,iv=P[0]-prev[1] if lg else 0))
                if lg: s.ev[-2]['nxt']=True
                prev=(b+d,P[0]) if len(P)==1 and "'" not in mk else None
            else: prev=None
            b+=d
        return b
    def D(s,name,b0,step,pat,add=0.,pan=None,g=0.,dur=None,rel=.4):
        """drum pattern: one character per step, 1-9 = soft to loud"""
        for i,c in enumerate(pat.replace('|','').replace(' ','')):
            if c!='.': s.ev.append(dict(i='pr',b=b0+i*step,d=step,p=name,a='hit',v=min(1.,.1+.1*int(c)+add),pan=pan,g=g,dur=dur,rel=rel))
    def R(s,name,b0,beats,dyn,rate=1.,g=0.,pan=None,rel=.8):
        lt,lv=s.lane(b0,dyn); s.ev.append(dict(i='pr',b=b0,d=beats,p=name,a='roll',lt=lt,lv=lv,rate=rate,g=g,pan=pan,rel=rel))
# ------------------------------------------------------------------ players and seats
# pan -1..1, depth 0 front..1 back, level dB, layers (sample family, delay ms, cents, pan offset, dB), General MIDI program
I=dict(
 vn1=dict(pan=-.58,y=.12,g=1.5,gm=48,L=[('vn',0,1,-.08,0),('vn',12,-5,.12,-2),('vs',6,3,.0,-9)]),
 vn2=dict(pan=-.24,y=.30,g=2.,gm=48,rk=1,L=[('vn',4,-2,-.1,0),('vn',15,5,.1,-2)]),
 sv=dict(pan=-.30,y=.04,g=6.0,gm=40,L=[('vs',0,0,0,0)]),
 va=dict(pan=.14,y=.32,g=1.5,gm=48,L=[('va',0,0,-.08,0),('va',13,5,.1,-2)]),
 vc=dict(pan=.46,y=.20,g=2.,gm=48,L=[('vc',0,0,-.08,0),('vc',12,-5,.1,-2)]),
 cb=dict(pan=.68,y=.50,g=-1.,gm=43,L=[('cb',0,0,-.1,0),('cb',10,-4,.08,-2),('cb',18,4,.0,-3)]),
 hn=dict(pan=-.38,y=.72,g=3.7,gm=60,L=[('hn',0,0,-.08,0),('hn',9,4,.07,-1),('hn',17,-4,.0,-2)]),
 tp=dict(pan=.16,y=.78,g=4.5,gm=56,L=[('tp',0,0,-.06,0),('tp',8,4,.08,-3),('tp',15,-4,.0,-4)]),
 tb=dict(pan=.40,y=.84,g=3.0,gm=57,L=[('tb',0,0,-.07,0),('tb',10,-4,.07,-2)]),
 tt=dict(pan=.52,y=.86,g=3.0,gm=57,L=[('tt',0,0,0,0),('tb',12,4,.06,-4)]),
 tu=dict(pan=.60,y=.88,g=2.0,gm=58,L=[('tu',0,0,0,0)]),
 fl=dict(pan=-.14,y=.50,g=-1.,gm=73,L=[('fl',0,0,-.04,0),('fl',11,5,.05,-3)]),
 pc=dict(pan=-.05,y=.52,g=-5.,gm=72,L=[('pc',0,0,0,0)]),
 ob=dict(pan=.07,y=.50,g=.5,gm=68,L=[('ob',0,0,0,0)]),
 cl=dict(pan=-.12,y=.60,g=-3.,gm=71,L=[('cl',0,0,-.04,0),('cl',12,-4,.05,-3)]),
 bn=dict(pan=.12,y=.60,g=-3.,gm=70,L=[('bn',0,0,0,0),('bn',12,4,.05,-3)]),
 hp=dict(pan=-.66,y=.42,g=-5.,gm=46,L=[('harp',0,0,0,0)]),
 gl=dict(pan=-.45,y=.80,g=-4.,gm=9,L=[('glock',0,0,0,0)]),
 xy=dict(pan=-.35,y=.82,g=-4.,gm=13,L=[('xylo',0,0,0,0)]),
 ti=dict(pan=-.06,y=.90,g=1.8,gm=47,L=[('timp',0,0,0,0)]),
 org=dict(pan=0.,y=1.,g=2.,gm=19,L=[('org',0,0,0,0)]),
 pr=dict(pan=.1,y=.88,g=0.,gm=0,L=[]))
DR=dict(bd=(-.10,9.,36),sn=(.12,1.5,38),snroll=(.12,-1.,38),crash=(-.2,5.,49),choke=(-.2,2.,55),scym=(.3,2.,51),cymroll=(.28,1.,49),tam=(.36,5.,52),tamroll=(.36,0,52),tri=(-.3,-7.,81),anvil=(.45,-2.,76),tomL=(-.3,4.,41),tomH=(-.16,2.,45),big=(.08,8.,35),bdroll=(-.1,4.,35),tamb=(.3,-5.,54))
FAM=dict(sus='sus',trem='trem',spic='spic',pizz='pizz',short='S',mute='mute',vib='vib')
def artof(f,a):
    if f in('harp','glock','xylo','timp'): return 'timproll' if a=='roll' else f
    if f=='org': return 'org.loud' if a=='loud' else 'org.quiet'
    if a in('short','spic'): return f+('.spic' if f in('vn','va','vc','cb','vs') else '.stac')
    if a=='pizz': return f+'.pizz'
    if a=='trem': return f+'.trem'
    if a=='mute': return 'hn.mute'
    if a=='vib' and f=='tp': return 'tp.vib'
    return f+'.sus'
def render_inst(args):
    """one instrument (or the drums), whole piece, dry but seated"""
    import orch_sampler as S
    inst,evs,T,seed,bn=args; c=I[inst]; N=int(T*S.SR); out=np.zeros((N+S.SR*8,2),np.float32); r=np.random.default_rng(seed); pl=[S.Player(seed*31+q) for q in range(12)]; log=[]
    dt=np.cumsum(r.normal(0,.0022,4000)); dt-=np.convolve(dt,np.ones(200)/200,'same'); dt=np.clip(dt,-.008,.008)
    def put(x,t,pan,g):
        s=int(round(t*S.SR)); x=S.seat(x,pan)*np.float32(10**(g/20)); a=max(0,-s); 
        if s+len(x)>len(out): x=x[:len(out)-s]
        out[max(s,0):s+len(x)]+=x[a:]
    for e in evs:
        t0,t1=e['t'],e['t1']; dur=t1-t0
        if inst=='pr':
            pan,g,_=DR[e['p']]; pan=pan if e['pan'] is None else e['pan']; p0=pl[hash(e['p'])%7 if 0 else sum(map(ord,e['p']))%11]
            if e['a']=='hit': o,x=S.drum(p0,e['p'],e['v']+r.normal(0,.018),dur=e['dur'],rel=e['rel']); put(x,t0+o+r.normal(0,.0045),pan+r.normal(0,.02),g+e['g'])
            else: o,x=S.rolled(p0,e['p'],dur,lambda t,e=e,t0=t0:np.interp(t0+t,e['lt'],e['lv']),e['rate'],e['rel']); put(x,t0,pan,g+e['g'])
            continue
        lay=c['L'][:e['n']] if e['n'] else c['L'][:max(1,len(c['L'])-(1 if e['ch']>1 else 0)-(1 if e['ch']>2 else 0))]; soft=e['a'] in('short','spic','pizz') or lay[0][0] in('harp','glock','xylo') or (inst=='ti' and e['a']!='roll')
        acc=(.10 if '>' in e['mk'] else .16 if '^' in e['mk'] else 0); base=c['g']+e['g']-6*np.log10(e['ch']); drift=float(dt[int(t0*20)%4000]); sig=.003 if e['tight'] else .0065; hum=r.normal(0,sig)+(0 if e['tight'] else drift)
        for q,(fam,ms,ct,po,lg) in enumerate(lay):
            if fam=='vn' and e['p']>88: fam='vs'   # above the section samples: solo violins
            art=artof(fam,e['a']); p0=pl[q]; tj=t0+hum+ms/1000*(.5 if e['tight'] else 1)+r.normal(0,.003); cents=ct+r.normal(0,2.5); pan=c['pan']+po+((e['p']%5)-2)*.02; st=fam in('vn','va','vc','cb','vs')
            lev=lambda t: np.interp(t0+np.asarray(t,float),e['lt'],e['lv'])
            if soft:
                d=float(np.clip(lev(0)+acc+r.normal(0,.03)+(.02 if abs(e['b']%1)<.01 else -.02),.05,1)); o,x=S.short(p0,art,e['p'],dur,d,cents,(q+c.get('rk',0))%3,ring=st or fam in('harp','glock','xylo','timp')); put(x,tj+o,pan,base+lg+dict(vn=.5,vs=.5,va=-.5,vc=-4.,cb=-6. if e['a']!='pizz' else -3.,harp=0,glock=0,xylo=0,timp=0).get(fam,2.)); continue
            ext=.075 if e['nxt'] else -.03 if dur>.3 and not st else 0; D=max(.08,dur+ext); rel={True:.22 if dur>.5 else .13,False:.16 if dur>.4 else .10}[st] if e['a']!='roll' else .5; rel=.45 if inst=='org' else rel
            sw=(.05 if dur>.8 else .0)*(1 if e['a']!='roll' else 0); a0=acc+(.05 if not st and inst!='org' and not e['leg'] else 0)
            f=lambda t: np.clip(lev(t)+a0*np.exp(-np.asarray(t)/.14)+sw*(np.sin(np.pi*np.clip(np.asarray(t)/max(D,.1),0,1)**.8)-.5),.02,1)
            atk=e['atk']; 
            if st and atk is None and e['a']=='sus': atk=.045 if dur<.45 else .30 if lev(0)<.3 and not e['leg'] else .10
            o,x=S.sustain(p0,art,e['p'],D,f,cents,rel,atk,e['leg'],(q+c.get('rk',0))%3,st,hold=e['a']=='roll' or inst=='org',port=float(np.sign(e['iv'])*min(abs(e['iv']),7)*22) if inst=='sv' and abs(e['iv'])>3 else 0.); put(x,tj+o,pan,base+lg)
            if '^' in e['mk'] and q<2:
                d=float(np.clip(lev(0)+.08,.05,1)); o,x=S.short(p0,artof(fam,'short'),e['p'],.2,d,cents,q,ring=st); put(x,tj+o,pan,base+lg-1)
    out=out[:N]; os.makedirs(STEMS,exist_ok=True); np.save(STEMS+inst+'.npy',out); return inst,float(np.sqrt((out**2).mean())),len(evs)
def render(score,T=61.,only=None,procs=4):
    from concurrent.futures import ProcessPoolExecutor
    import hashlib,pickle; src=open(HERE+'/orch_engine.py','rb').read().split(b'# ---- MIDI')[0]+open(HERE+'/orch_sampler.py','rb').read()+open(HERE+'/orch_tuning.json','rb').read(); src=re.sub(rb'(?s)\nI=dict\(.*?\nFAM',b'',src)
    ev={}; 
    for e in score.ev: e=dict(e); e['t']=float(score.t(e['b'])); e['t1']=float(score.t(e['b']+e['d'])); ev.setdefault(e['i'],[]).append(e)
    jobs=[(i,sorted(L,key=lambda e:e['t']),T,100+list(I).index(i),None) for i,L in ev.items() if not only or i in only]; 
    sig={j[0]:hashlib.md5(src+repr((I[j[0]],DR if j[0]=='pr' else 0,[sorted((k,np.round(v,6).tolist() if isinstance(v,np.ndarray) else v) for k,v in e.items() if k!='k') for e in j[1]],T)).encode()).hexdigest() for j in jobs}; old=json.load(open(STEMS+'made.json')) if os.path.exists(STEMS+'made.json') else {}
    if not only: jobs=[j for j in jobs if old.get(j[0])!=sig[j[0]] or not os.path.exists(STEMS+j[0]+'.npy')]   # play again only what changed
    jobs.sort(key=lambda j:-sum((e['t1']-e['t']+.3) for e in j[1])*len(I[j[0]]['L'] or [1]))
    with ProcessPoolExecutor(procs) as ex:
        for i,r,n in ex.map(render_inst,jobs): old[i]=sig[i]; json.dump(old,open(STEMS+'made.json','w')); print('  %-4s %5d notes  rms %.1f dB'%(i,n,20*np.log10(r+1e-9)),flush=True)
# ---- MIDI
def vlq(n):
    o=[n&127]; n>>=7
    while n: o.append((n&127)|128); n>>=7
    return bytes(o[::-1])
def write_midi(score,path,names,end_beat):
    Q=480; tm=score.t; trk=[]
    def track(ev):
        ev=sorted(ev,key=lambda x:(x[0],x[1])); o=b''; last=0
        for tick,_,data in ev: o+=vlq(max(0,tick-last))+data; last=max(tick,last)
        o+=vlq(0)+b'\xff\x2f\x00'; return b'MTrk'+struct.pack('>I',len(o))+o
    ev=[(0,0,b'\xff\x03'+vlq(len(b'The joust'))+b'The joust')]; b=0.
    while b<end_beat-1e-6:
        d=float(tm(b+.5)-tm(b))*2; u=int(round(d*1e6)); ev.append((int(round(b*Q)),1,b'\xff\x51\x03'+struct.pack('>I',u)[1:])); b+=.5
    for bb,num,den in tm.bars: ev.append((int(round(bb*Q)),0,b'\xff\x58\x04'+bytes([num,int(np.log2(den)),24,8])))
    trk.append(track(ev))
    # 20 pitched instruments on 15 channels: only like shares with like (glockenspiel and xylophone never play together and send their program before each note)
    CH=dict(vn1=0,vn2=0,sv=7,va=1,vc=1,cb=1,hn=2,tp=3,tb=4,tt=4,tu=5,fl=6,pc=7,ob=8,cl=10,bn=11,hp=12,gl=13,xy=13,ti=14,org=15,pr=9); PAN=dict(vn2=I['vn1']['pan'],pc=I['sv']['pan'],vc=I['va']['pan'],cb=I['va']['pan'],tt=I['tb']['pan']); GM=dict(cb=48)
    for i in I:
        L=[e for e in score.ev if e['i']==i]
        if not L: continue
        c=CH[i]; nm=names[i].encode(); ev=[(0,0,b'\xff\x03'+vlq(len(nm))+nm)]
        if i!='pr': ev.append((0,1,bytes([0xC0|c,GM.get(i,I[i]['gm'])]))); ev.append((0,1,bytes([0xB0|c,10,int(64+PAN.get(i,I[i]['pan'])*60)])))
        for e in L:
            t=int(round(e['b']*Q)); n=DR[e['p']][2] if i=='pr' else e['p']; lv=e['v'] if 'v' in e else float(np.interp(tm(e['b']),e['lt'],e['lv']))+(.1 if e.get('mk') else 0); d=e['d']*(.45 if e['a'] in('short','spic','pizz') else .97)
            if i=='pr' and e['a']=='roll':
                k=max(1,int(e['d']*8))
                for q in range(k): v=float(np.interp(tm(e['b']+q/8),e['lt'],e['lv'])); ev+=[(t+q*60,3,bytes([0x99,n,max(1,min(127,int(v*120)))])),(t+q*60+50,2,bytes([0x89,n,0]))]
                continue
            if i in('gl','xy','sv','pc'): ev.append((t,1,bytes([0xC0|c,I[i]['gm']])))
            ev+=[(t,3,bytes([0x90|c,n,max(1,min(127,int(12+lv*112)))])),(t+max(20,int(d*Q)),2,bytes([0x80|c,n,0]))]
            if e['a'] in('sus','trem','roll','loud','vib','mute') and e['d']>=1:
                for q in np.arange(0,e['d'],.5): v=float(np.interp(tm(e['b']+q),e['lt'],e['lv'])); ev.append((t+int(q*Q),1,bytes([0xB0|c,11,max(1,min(127,int(30+v*97)))])))
        trk.append(track(ev))
    open(path,'wb').write(b'MThd'+struct.pack('>IHHH',6,1,len(trk),Q)+b''.join(trk))
