import struct,sys,os
d=open(os.path.dirname(os.path.abspath(__file__))+'/../out/score.mid','rb').read(); f,n,q=struct.unpack('>HHH',d[8:14]); p=14; T=[]
for k in range(n):
    assert d[p:p+4]==b'MTrk'; L=struct.unpack('>I',d[p+4:p+8])[0]; e=p+8+L; p+=8; t=0; ev=[]; name=''
    while p<e:
        v=0
        while True:
            c=d[p]; p+=1; v=v<<7|c&127
            if c<128: break
        t+=v; s=d[p]; p+=1
        if s==255:
            ty=d[p]; ln=d[p+1]; b=d[p+2:p+2+ln]; p+=2+ln
            if ty==3: name=b.decode()
            if ty==0x51: ev.append((t,'tempo',int.from_bytes(b,'big')))
        else:
            m=s>>4; ln=1 if m in(12,13) else 2; ev.append((t,m,d[p:p+ln])); p+=ln
    assert p==e; T.append((name,ev))
tm=[(t,v) for t,k,v in T[0][1] if k=='tempo']
def sec(tick):
    s=0
    for (a,u),(b,_) in zip(tm,tm[1:]+[(10**9,0)]):
        if tick<=a: break
        s+=(min(tick,b)-a)/q*u/1e6
    return s
print(n,'tracks, tempo %.0f..%.0f'%(6e7/max(v for _,v in tm),6e7/min(v for _,v in tm)))
for name,ev in T[1:]:
    on=[t for t,m,b in ev if m==9 and b[1]>0]; print('  %-14s %4d notes, first %.2f s, last %.2f s'%(name,len(on),sec(on[0]),sec(on[-1])))
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import score as s; print('MIDI clock against tempo map, ms:',[round((sec(b*q)-float(s.T(b)))*1000,1) for b in (s.BOW,s.HIT1,s.PASS,s.HIT2,s.SLAM,s.LAND,s.BURST,s.CLASH,s.END)])
