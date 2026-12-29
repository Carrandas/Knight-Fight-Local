"""THE JOUST - orchestral score for the one-minute film. Everything you hear is a recorded instrument (VSCO 2 CE, CC0).
  python audio/score.py            write out/score.mid, play all parts, mix out/music.wav       python audio/score.py mid   only the MIDI file
  python audio/score.py vn1 hn     play only these parts again, then mix                        python audio/score.py mix   only mix
Notation (audio/orch_engine.py): P(instrument, start beat, 'pitch:beats ...', dynamics, art). '|' = bar line, r = rest, + = chord,
marks: ' short, > accent, ^ marcato. Length stays until changed. Dynamics: 'mf' or '0p 4f' (beat, level). D = drum pattern, 1-9 soft-loud. R = roll.

THEMES
  WHITE  1 3 5 | 6 5 4 3 | 2 4 b7 ...   G4:1.5 B4:.5 D5:2 | E5:1.5 D5:.5 C5 B4 | A4:1.5 C5:.5 F5:2     a chord that climbs, each wave higher; the flat seventh (F) is the old, chivalrous colour
  DARK   1 b3 b5 4 | b8                 G2:1.5 Bb2:.5 Db3:1 C3:1 | Gb2:1                               the same gesture bent crooked: the fifth has become a tritone, and it ends with a stamp
         The dark motif on the fifth of a chord makes V7 flat 9, so both themes sound together in the charges (0:23, 0:57).
  LOVE   up a sixth, sighing down       Bb4 | G5:1.5 F5:.5 Eb5 C5 | Ab5:1.5 G5:.5                      always in E flat, always led by her violin; her sixth (F-D) is also the throw of the sword
KEYS    G (arena, first charge) - E flat (love) - G/D flat (Dark) - C minor (he makes up his mind) - silence - G minor, broken - F as dominant - B flat: the theme wins, and is cut off by the blades."""
import sys,os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); OUT=HERE+'/../out/'
import warnings; warnings.filterwarnings('ignore')
import numpy as np
from orch_engine import Tempo,Score,I,render,write_midi,midi
# ------------------------------------------------------------------ the picture: shot starts from work/shots.txt, frames / 24
FR=[int(l.split('frames')[1].split()[0]) for l in open(HERE+'/../work/shots.txt') if 'frames' in l]; SH=dict(zip(range(1,31),np.cumsum([0]+FR[:-1])/24)); assert sum(FR)==1440 and len(FR)==30
import json
def seen(n,kind,default,near=.45,actor=None):
    """seconds into shot n of the strongest such event of the motion near the time the score was written for (a small list of accents follows the picture)"""
    try: q=[e for e in json.load(open(os.environ.get('SOUND_ANIM',HERE+'/../cache/anim')+'/%02d.events.json'%n)) if e['kind']==kind and abs(e['t']-default)<near and e.get('actor',actor)==(actor or e.get('actor'))]
    except Exception: q=[]
    return SH[n]+(round(max(q,key=lambda e:(e.get('strength',1),-e['t']))['t'],3) if q else default)
T_HIT1=seen(13,'hit',.42); T_HIT2=seen(23,'hit',.42); T_SLAM=seen(24,'fall',.19); T_THROW=seen(28,'throw',1.08); T_CATCH=seen(29,'catch',.70); T_CLASH=seen(30,'clang',1.95); T_LAND=seen(26,'land',2.28)
T_HELM=seen(5,'clang',2.1); T_VISOR=seen(6,'visor',1.5); T_GRAB=seen(28,'grab',.31); T_BELT=[seen(27,'grab',1.78,.09),seen(27,'grab',1.97,.09)]
# ------------------------------------------------------------------ tempo map: beats, end time, (last/first beat length), bars
T=Tempo()
def seg(beats,t_end,ratio=1.,bars=None): b=T.b; T.add(beats,float(t_end),ratio,bars); return b
def rub(w,t_end,bars):
    """rubato: relative length of every beat"""
    b=x=T.b; c=T.t+np.cumsum(w)/sum(w)*(float(t_end)-T.t)
    for n,d in bars: T.bars.append((x,n,d)); x+=n*4/d
    for e in c: T.add(1,float(e))
    return b
ARENA=seg(8,SH[2],.97,[(4,4)]*2); CROWD=seg(4,SH[3],.95,[(4,4)])                                   # fanfare
BOW=rub([1.,1.12,1.,.92,1.05,1.12],SH[4],[(3,4)]*2); WHITE=rub([1.03,.95,1.,1.1],SH[5],[(4,4)])                                   # love, then his face
DARK=rub([(T_HELM-SH[5])/4]*4+[SH[6]-T_HELM],SH[6],[(5,4)])                                         # beat 4 = the helmet, 13.1
POS1=seg(4,SH[7],.96,[(4,4)]); POS2=seg(4,SH[8],.96,[(4,4)]); ROAR=seg(4,SH[9],.96,[(4,4)])        # tightening
REAR=seg(2,SH[9]+.75,1.,[(2,4)]); CH1=seg(16,T_HIT1,.76,[(4,4)]*4)                                 # the horse rears; gallop, ever faster
HIT1=seg(4,SH[14],1.,[(4,4)]); SLOW=rub([.86,.95,1.06,1.2],SH[15],[(4,4)]); HER=seg(2,SH[16],1.06,[(2,4)])
PASS=rub([1.07,1.,.93,1.04],SH[17],[(4,4)]); LANCE=seg(4,SH[18],.95,[(4,4)]); GRIN=seg(4,SH[19],1.,[(4,4)]); STILL=seg(2,SH[20],1.,[(2,4)])
CH2=seg(5,SH[21],.96,[(5,4)]); HEART=seg(3,SH[22],.92,[(3,4)]); VOID=seg(4,T_HIT2,1.,[(4,4)])
HIT2=rub([1.,1.05,.94,1.,1.1],T_SLAM,[(5,4)]); SLAM=seg(3,SH[25],1.,[(3,4)]); GASP=seg(3,SH[26],1.08,[(3,4)])
LEAP=seg(4,T_LAND,1.03,[(4,4)]); LAND=seg(2,SH[27],1.,[(2,4)]); RISE=seg(4,SH[28],1.,[(4,4)])
GRAB=seg(3,T_THROW,.95,[(3,4)]); FLY=rub([1.08,1.,.94],T_CATCH,[(3,4)]); BURST=seg(8,T_CLASH,.64,[(4,4)]*2); CLASH=seg(3,60.,1.,[(3,4)]); END=T.b
S=Score(T); P,D,R=S.P,S.D,S.R
_g=np.linspace(0,END,60001); _t=T(_g)
def at(t): return float(np.interp(t,_t,_g))                                                         # beat at a moment of the picture
NM=['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B']
KEY={'G':[7,9,11,0,2,4,6],'Gmix':[7,9,11,0,2,4,5],'D':[2,4,6,7,9,10,0],'Bb':[10,0,2,3,5,7,9],'F':[5,7,9,10,0,2,4]}
def run(a,b,key,n,beats,mk="'"):
    """n notes of a scale ending on b, evenly in 'beats'"""
    b=midi(b); up=1 if midi(a)<b else -1; L=[]; m=b
    while len(L)<n: 
        if m%12 in KEY[key]: L.append(m)
        m-=up
    return ' '.join('%s%d%s:%g/%d'%(NM[m%12],m//12-1,mk,beats,n) for m in L[::-1])
def arp(ch,pat,l='1/3',mk="'"):
    """chord 'low .. high', pattern of indices; above the top it goes on an octave higher"""
    c=[midi(x) for x in ch.split()]; f=lambda i: c[i%len(c)]+12*(i//len(c)); return ' '.join('%s%d%s:%s'%(NM[f(int(i))%12],f(int(i))//12-1,mk,l) for i in pat.split())
def tr(txt): return txt

# ================================================================== 0:00 THE ARENA  G major. Trumpets call, horns answer over an open fifth; the crowd shot is the first tutti
P('tp',ARENA,"r:.5 D4':1/4 D4' G4>:.75 B4':.25 D5:1.5 E5':.5 | D5:1.6 r:.9 C5':1/4 C5' F5>:.75 E5':.25 | D5>:1 G5>:1.5 E5:.5 D5>:.8",'0mf 1f 2.5mf 3.5f 5.5mp 7f 8ff 11ff',n=2)
P('tp',ARENA,"r:.5 D4':1/4 D4' D4>:.75 G4':.25 B4:1.5 C5':.5 | B4:1.6 r:.9 A4':1/4 A4' C5>:.75 C5':.25 | B4>:1 E5>:1.5 C5:.5 A4>:.8",'0mf 1mf 2.5mf 3.5mf 5.5mp 7f 8f 11f',n=1,g=-1.5)
P('hn',ARENA,"G3+D4:3.5 r:.5",'0pp 1.2mf 2.5p 3.5n',g=-1); P('hn',ARENA+4,"r:.5 G3>:.75 B3':.25 D4:1 E4:.5 F4>:1 C4:.5 | D4:.5"[:0] or "r:.5 G3>:.75 B3':.25 D4:1 C4:.5 F4>:.75 G4':.25",'0f 2.5mf 4f',g=1)
P('hn',CROWD,"G4>:1 C4>:1 E4:1 F#4>:.8",'0ff 2f 4ff',g=.5)
P('tb',ARENA+4,"D3+G3+B3>:1.5 r:1 F3+A3+C4:1.5 | D3+G3+B3>:1 E3+G3+C4>:1.5 E3+A3+C4:.5 F#3+A3+D4>:.8",'0mf 1.5mp 2.5mf 4f 7.8ff',g=-1); P('tt',ARENA+4,"G2:1.5 r:1 F2':.5 F2:1 | G2:1 C3:1 A2:1 D2:.8",'0mf 4f'); P('tu',ARENA+4,"G1:1.5 r:1 F1':.5 F1:1 | G1:1 C2:1 A1:1 D2:.8",'0mf 4f')
P('cb',ARENA,"G1:4 | G1:2 F1:2 | G1:1 C2:1 A1:1 D2:.8",'0p 2mp 4mf 8f'); P('vc',ARENA,"G2+D3:4 | G2+D3:2 F2+C3:2 | G2:1 C3:1 A2:1 D3:.8",'0p 2mp 4mf 8f')
P('vn1',ARENA+1,"D5+G5:3 | G5:1.5 A5:.5 A5:1.25 "+run('D5','G5','Gmix',3,.75)+" | D6>:1 C6:.5 B5:.5 G5:.5 E5:.5 A5:.8",'0pp 1mp 3p 4mf 7f 9ff 10.8f',g=-.5); P('vn2',ARENA+1,"B4:3 | B4:2 C5:2 | B4+G5:1 G4+E5:1.5 E5:.5 F#4+D5:.8",'0pp 1mp 3p 7f 10.8f'); P('va',ARENA+1,"G4:3 | G4:2 A4:2 | D4+G4:1 E4+C4:1.5 E4:.5 D4+A4:.8",'0pp 1mp 3p 7f 10.8f')
P('fl',ARENA+6.5,"C6':1/4 C6' F6':.75 E6':.25 | D6':1/3 E6' D6' G6' E6' C6' E6' C6' A5' F#5' A5' D6'",'0mf 1.5f 5f'); P('ob',CROWD,"B5':1/3 C6' B5' E5' G5' E5' C5' E5' G5' A5:.8",'f'); P('cl',CROWD,"G5':1/3 A5' G5' C5' E5' G5' A4' C5' E5' D5:.8",'f'); P('bn',ARENA+4,"G2:1.5 r:1 F2':.5 F2:1 | G2:1 C3:1 A2:1 D3:.8",'0mf 4f'); P('pc',CROWD,"D6':1/3 E6' D6' G6':1 r:1 D7':1/3",'mf')
P('ti',ARENA,"G2:1",'0ppp .9mp',art='roll'); P('ti',ARENA+1,"G2:1 r:.5 G2:.25 G2:.25 G2:.5 D3:.5 | G2:1 r:1.5 C3:.5 C3:1 | G2:1 C3:1 A2:.5 A2:.5 D3:.6",'0mp 3mf 7f'); D('tamb',ARENA+1,.5,'3.23.2 4.23.23. 65556565'); D('tomH',ARENA+1,.25,'4..2..3.3.22 5..2..3.....4.5. 6.4.6.445.4.6...',add=-.05); D('bd',ARENA,1,'.3..5.5.6656'); D('crash',ARENA+4,4,'46'); D('tri',ARENA+1,1,'5.55.55555.')
R('cymroll',ARENA+6,2,'0ppp 2mp',rel=.4)

# ================================================================== 0:04.8 HER BOW  E flat: solo violin, harp, soft strings (D major slips up a half step)
LOVE="Bb4:1 G5:1.5 F5:.5 | Eb5:.5 C5:.5 Ab5:1.5 G5:.5"
P('sv',BOW,LOVE,'0p 1mf 2.5mp 3.5p 4mf 5.5mp 6p'); P('hp',BOW,"Eb3:.5 Bb3 Eb4 G4 Bb4 Eb5 | Ab3 Eb4 Bb3:.5 F4 Ab4 D5",'0mp 2p 3p 4mp 6p')
P('vn2',BOW,"Eb4+G4:3 | Eb4:1 F4:2",'0ppp 1p 2.5pp 4p 6pp'); P('va',BOW,"Bb3:1.5 C4:.5 Bb3:1 | C4:1 D4:1.5 Eb4:.5",'0ppp 1mp 2.5p 4mp 6p'); P('vc',BOW,"Eb3:3 | Ab2:1 Bb2:2",'0ppp 1p 3pp 4p 6pp'); P('cb',BOW,"Eb2:3 | Ab1:1 Bb1:2",'pp',art='pizz')
P('fl',BOW+4,"C5:1.5 Bb4:.5",'0ppp 1p 2pp',n=1); P('cl',BOW,"G4:2 Ab4:1 | Eb4:1 Ab4:1.5 G4:.5",'0ppp 1p 6pp',n=1)

# ================================================================== 0:08.4 HE TURNS TO HIS ENEMY  the White theme for the first time, one horn; under it E flat turns to minor, then to C flat
P('hn',WHITE,"Eb4:1.5 G4:.5 Bb4:1.9",'0mp 1mf 2f 3mf 3.9pp',n=2,g=1.5); P('sv',WHITE,"G5:1.6",'0p 1.6n')
P('vc',WHITE,"Eb3:2 Db3:1 Cb3:1",'0p 2mp 4mf'); P('cb',WHITE,"Eb2:2 Db2:1 Cb2:1",'0pp 2p 4mf'); P('va',WHITE,"G3+Eb4:2 Gb3+Eb4:2",'0pp 1p 2p 4mf'); P('vn2',WHITE+2,"Eb4+Gb4:2",'0ppp 2mp',art='trem'); P('bn',WHITE+2,"Db3:1 Cb3:1",'0pp 2mf'); P('cl',WHITE+2,"Gb4:2",'0ppp 1.5p 2pp',n=1); P('hp',WHITE,"Eb2+Bb2:2 Db2:1 Cb2:1",'mp')
R('bdroll',WHITE+2,2,'0ppp 2mp',rel=.2); P('ti',WHITE+3,"G2:1",'0ppp 1mp',art='roll')

# ================================================================== 0:11 THE DARK KNIGHT  the crooked motif; its last note is the helmet at 13.4
DM="G2:1.5 Bb2:.5 Db3:1 C3:1"
P('bn',DARK,DM+" Gb2:.9",'0mf 1.5f 3mf 4f 5p',g=2); P('tt',DARK,DM+" Gb2^:.9",'0mp 1.5mf 2f 3mf 4f 4.9pp'); P('tu',DARK,DM+" Gb2^:.8",'0mp 2mf 3mp 4f 4.8pp',tr=-12); P('cb',DARK,DM+" Gb2>:1",'0f 2f 3mf 4ff 5p',tr=-12); P('vc',DARK,DM+" Gb2>:1",'0mf 2f 3mf 4ff 5p')
P('va',DARK+.5,"G3+Db4:3.5",'0ppp 2p 3.4mp 3.5pp',art='trem'); P('vn2',DARK+2,"Db4+G4:2",'0ppp 2mp',art='trem'); P('hn',DARK+2,"Db4+C4:1.9",'0ppp 1.5mf 1.9f',art='mute',n=2,g=-1); D('bd',DARK,.5,'5...4...6.'); D('tam',DARK,1,'2...3',g=-2); D('tomL',DARK+4,1,'6'); D('big',DARK+4,1,'5'); P('tt',DARK+4,"Gb2':.4",'mf',tight=True); P('ti',DARK,"G2:2 G2:2 F#2:1",'0mp 4f'); P('vc',DARK+4,"Gb2':1",'f',art='pizz')

# ================================================================== 0:14 INTO POSITION  a trot in the low strings; White's head in the major over G, Dark's answer, the bar shrinks each time
tro=lambda p,n,l="2/3 1/3": ' '.join("%s':2/3 %s':1/3"%(p,p) for _ in range(n))
P('vc',POS1,"G2':2/3 G2':1/3 G2':2/3 D3':1/3 G2':2/3 G2':1/3 G2':2/3 D3':1/3 | "+"G2':1/3 G2' G2' "*1+"G2' G2' D3' G2' G2' Ab2' G2' G2' Db3' | "+"D3':1/3 A2' D3' "*3+"D3' Eb3' D3'",'0mp 4mf 8f 12ff',art='spic'); P('cb',POS1,"G1':1 G1' G1' G1' | G1':2/3 G1':1/3 G1':2/3 G1':1/3 G1':2/3 G1':1/3 G1':2/3 Db2':1/3",'0mp 8f',art='pizz'); P('cb',ROAR,"D2:4",'0mf 4ff')
P('hn',POS1,"G3>:1.5 B3:.5 D4:2",'0mf 2f 4mp',g=2); P('cl',POS1,"G4:1.5 B4:.5 D5:1.8",'0mp 2mf 3.8p',n=1); P('va',POS1,"G3+D4:4 | Bb3+Db4:4",'0pp 3p 4mp 8f',art='trem'); P('vn2',POS1+2,"B4:2 | Db5+G4:4",'0ppp 2p 6f',art='trem')
D('sn',at(T_VISOR),1,'4'); P('vn1',at(T_VISOR),"D5+G5':.5",'mf',art='pizz')                              # visor
P('bn',POS2,DM,'0f 4ff',g=1); P('tb',POS2,DM.replace('G2','G2').replace('Bb2','Bb2'),'0mf 4ff',tr=0,n=1); P('tt',POS2,DM,'0f 4ff'); P('tu',POS2,DM,'0mf 4ff',tr=-12); P('hn',at(16.24),"Db4+G4>:.5",'f',art='mute',g=-1); P('hn',at(16.94),"C4+G4>:.6",'f',art='mute',g=-1)
P('ti',POS1,"G2:2/3 G2:1/3 G2:2/3 r:1/3 G2:2/3 G2:1/3 G2:2/3 r:1/3 | G2:2/3 G2:1/3 G2:2/3 G2:1/3 G2:2/3 G2:1/3 G2:1/3 G2:1/3 G2:1/3",'0p 4mp 8f'); P('ti',ROAR,"D3:4",'0mp 4fff',art='roll'); D('bd',POS1,1,'3.4.5.6.8767'); D('tomL',POS2,1/3,'3.23.24.34.4 6.46.46566.7',add=0.); D('sn',ROAR,1/6,'444333555444555555666777',add=-.05)
# the roar and one trumpet blast
P('tp',ROAR+1,"D5':1/3 D5' D5' A5^:1.9",'0ff 1ff 1.8f 2.9ff'); P('hn',ROAR+1,"D4':1/3 D4' D4' D4+A4^:1.9",'0f 1ff 1.8mf 2.9ff'); P('tb',ROAR,"D3+A3:2 C4+F#3+A3:1.9",'0mf 2mf 3.9ff'); P('tt',ROAR,"D2^:3.9",'0mf 3.9ff'); P('tu',ROAR,"D2:3.9",'0mf 3.9ff')
r3=run('D4','A5','D',12,4); P('vn1',ROAR,r3,'0mf 4ff',art='spic'); P('vn2',ROAR,"A4+D5:4",'0mf 4ff',art='trem'); P('va',ROAR,"F#4+C5:4",'0mf 4ff',art='trem'); P('fl',ROAR,r3,'0mf 4ff',tr=0); P('cl',ROAR,r3,'0mf 4ff'); P('ob',ROAR+2,run('D5','A5','D',6,2),'0f 2ff'); P('bn',ROAR,"D2:3.9",'0mf 4ff'); R('cymroll',ROAR+1,3,'0ppp 3ff',rel=.3); D('crash',ROAR,1,'5')

# ================================================================== 0:19 THE FIRST CHARGE  G major, 12/8. The horse rears (2 beats), then the whole White theme; from bar 3 the dark motif runs against it
P('tp',REAR,"G4+B4+D5^:1.3 r:.2 D5':1/4 D5'",'0ff 1.3f 1.5ff'); P('hn',REAR,"G3':1/6 B3' D4' G4>:.9 r:.1 D4:.5",'0ff 2ff',g=1); P('tb',REAR,"D3+G3+B3^:1.3 r:.7",'0ff 1.3mf'); P('tt',REAR,"G2^:1.3",'0ff 1.3mf'); P('tu',REAR,"G1^:1.3",'0ff 1.3mf')
P('vn1',REAR,"G5:.5 "+run('D5','F#6','G',9,1.5),'0ff 2fff',art='spic'); P('fl',REAR,"G6>:.5 "+run('D5','F#6','G',9,1.5),'0ff 2fff'); P('cl',REAR,"G5>:.5 "+run('D5','F#5','G',9,1.5),'0ff 2ff'); P('vn2',REAR,"D5+B4:2",'0ff 1mf 2ff',art='trem'); P('va',REAR,"G4+D4:2",'0ff 1mf 2ff',art='trem'); P('vc',REAR,"G2+D3:1 G2':1/3 A2' B2' C3' D3' F#3'",'0ff 2ff'); P('cb',REAR,"G1>:1 G1':.5 D2':.5",'ff'); P('bn',REAR,"G2:2",'ff')
D('crash',REAR,1,'7'); D('bd',REAR,.5,'8.56'); P('ti',REAR,"G2:1 G2:1/3 G2 G2 D3 D3 D3",'0ff 2fff'); D('tomL',REAR+1,1/6,'445566',add=.05)
CW="G4^:1.5 B4:.5 D5^:2 | E5^:1.5 D5:.5 C5:1 B4:1 | "
P('hn',CH1,CW+"F4>:2 A4:1 C5:1 | C5>:1 D5:1 Eb5>:1 D5:.62",'0ff 7f 8f 12ff 15.8fff',g=2); P('hn',CH1,"G3:1.5 B3:.5 D4:2 | E4:1.5 D4:.5 C4:1 B3:1",'0ff 8f',n=1,g=-1.5); P('vn1',CH1,CW+"A4>:1.5 C5:.5 F5>:2 | E5>:1 F#5:1 G5:1 A5:.62",'0ff 8ff 12ff 15.8fff',tr=12,g=.5)
P('tp',CH1,"r:1 D5':1/3 D5' D5' G5>:2/3 D5':1/3 r:1 | r:1 G4':1/3 C5' E5' D5>:2/3 D5':1/3 r:1 | A4^:1.5 C5:.5 F5^:2 | E5^:1 F#5^:1 G5^:1 A5^:.62",'0f 7f 8ff 15.8fff',g=.5); P('tp',CH1,"r:1 B4':1/3 B4' B4' D5>:2/3 B4':1/3 r:1 | r:1 E4':1/3 G4' C5' B4>:2/3 B4':1/3 r:1 | F4:1.5 A4:.5 C5:2 | C5:1 D5:1 Eb5:1 F#5:.62",'0f 8f 15.8ff',n=1,g=-2)
P('tb',CH1,"D3+G3+B3^:2/3 D3+G3+B3':1/3 r:1 D3+G3+B3^:2/3 D3+G3+B3':1/3 r:1 | E3+G3+C4^:2/3 E3+G3+C4':1/3 r:1 D3+G3+B3^:2/3 D3+G3+B3':1/3 r:1 | F3+A3+C4^:2",'0ff 8f 10mf')
STR="C3>:.75 Eb3:.25 Gb3:.5 F3:.5 | A2^:1.5 C3:.5 Eb3^:1 D3^:.62"
for i,d,g in(('tb','0ff 2ff 5.8fff',1),('tt','0ff 5.8fff',1),('bn','0ff 6fff',1)): P(i,CH1+10,STR,d,g=g)
P('tu',CH1+10,STR,'0ff 5.8fff',tr=-12); P('tt',CH1,"G2^:2/3 G2':1/3 r:1 G2^:2/3 G2':1/3 r:1 | C3^:2/3 C3':1/3 r:1 B2^:2/3 B2':1/3 r:1 | F2^:2",'ff'); P('tu',CH1,"G1^:2/3 G1':1/3 r:1 G1^:2/3 G1':1/3 r:1 | C2^:2/3 C2':1/3 r:1 B1^:2/3 B1':1/3 r:1 | F1^:2",'ff'); P('bn',CH1,"G2:4 | C3:2 B2:2 | F2:2",'ff')
P('vc',CH1,' '.join([arp('G2 D3 G3','0 1 2 0 1 2 0 1 2 1 2 1'),'|',arp('C3 G3 C4','0 1 2 0 1 2'),arp('B2 G3 B3','0 1 2 0 1 0'),'|',arp('F2 C3 F3','0 1 2 0 1 2 0 1 2 0 1 0'),'|',arp('D3 A3 C4','0 1 2 0 1 2'),"Eb3':1/3 G3' C4' D3' F#3' r:1/3"]),'0ff 8f 16fff',art='spic')
P('cb',CH1,"G1':2/3 G1':1/3 "*4+"| "+"C2':2/3 C2':1/3 "*2+"B1':2/3 B1':1/3 "*2+"| "+"F1':2/3 F1':1/3 "*4+"| "+"D2':2/3 D2':1/3 "*3+"D2':1/2 r:1/2",'0ff 8f 16fff',art='spic')
P('va',CH1,' '.join([arp('G3 B3 D4','0 2 1 0 2 1 0 2 1 0 2 1'),'|',arp('G3 C4 E4','0 2 1 0 2 1'),arp('G3 B3 D4','0 2 1 0 2 1'),'|',arp('A3 C4 F4','0 2 1 0 2 1 0 2 1 0 2 1'),'|',arp('A3 C4 E4','0 2 1'),arp('A3 D4 F#4','0 2 1'),arp('G3 C4 Eb4','0 2 1'),arp('A3 D4 F#4','0 1')+' r:1/3']),'0ff 8f 16fff',art='spic')
P('vn2',CH1,"B4+D5:4 | C5+E5:2 B4+D5:2 | A4+C5:2 C5+F5:2 | C5+E5:1 D5+F#5:1 Eb5+G5:1 F#5+A5:.62",'0ff 1mf 4f 7mf 8f 12f 15.8fff',art='trem')
P('cl',CH1,' '.join([arp('G4 B4 D5','2 1 0 2 1 0 2 1 0 2 1 2'),'|',arp('G4 C5 E5','2 1 0 2 1 0'),arp('G4 B4 D5','2 1 0 2 1 0'),'|',arp('A4 C5 F5','2 1 0 2 1 0 2 1 0 2 1 2'),'|',arp('A4 C5 E5','2 1 0'),arp('A4 D5 F#5','2 1 0'),arp('G4 C5 Eb5','2 1 2'),arp('A4 D5 F#5','2 3')+' r:1/3']),'0f 8f 16ff')
P('fl',CH1+3,run('C6','F#6','G',6,1)+" | G6>:1.5 r:2.5 | F6>:1.5 r:1.5 "+run('A5','D6','F',6,1)+" | E6:1 F#6:1 G6:1 A6:.62",'0f 1ff 5f 9ff 12.8fff'); P('pc',CH1+12,"E6:1 F#6:1 G6:1 A6:.62",'0f 3.8ff'); P('ob',CH1,"D5:4 | E5:1.5 D5:.5 C5:1 B4:1 | C5:2 F5:2 | E5:1 F#5:1 G5:1 A5:.62",'0f 15ff')
D('crash',CH1,4,'9576'); D('bd',CH1,1,'8.7.7.6.8.7.8788'); D('tomL',CH1,1/3,'8.67.67.67.6 7.67.67.67.6 8.67.67.6766 8678.7867878.'.replace(' ',''),add=0.); D('sn',CH1,1/3,'6.35.36.35.4 6.35.36.35.4 6.45.46.4545 64665766768.'.replace(' ',''),add=-.03); D('tamb',CH1,1,'5555555555556666')
P('ti',CH1,"G2:5/3 G2:1/3 G2:1 D3:1 | C3:5/3 C3:1/3 G2:1 G2:1 | F2:5/3 F2:1/3 F2:1 F2:2/3 F2:1/3 | D3:1 D3:2/3 D3:1/3 C3:1 D3:1/3 D3:1/4",'0ff 8f 16fff'); R('cymroll',CH1+12.5,3.15,'0pp 3.15ff',rel=.1)

# ================================================================== 0:25.6 THE FIRST HIT  full stop; one string note that was already there stays hanging
def blow(b,low,n,tam,ti):
    for i,t in(('tt',low),('tu',low)): P(i,b,t+"^:%g"%n,'0fff %gmf'%n,tight=True,tr=0 if i=='tt' else -12)
    P('cb',b,low+"':.5",'fff',art='spic',tight=True,tr=-12); P('vc',b,low+"':.5",'fff',art='spic',tight=True); P('ti',b,ti+':1','ff',tight=True); D('bd',b,1,'9',g=1); D('big',b,1,'9'); D('tomL',b,1,'8'); D('tam',b,1,str(tam),g=-3,dur=.35,rel=1.3)
blow(HIT1,'G2',.35,4,'G2'); P('tb',HIT1,"D3+Ab3^:.3",'fff',tight=True); P('hn',HIT1,"D4+Ab4^:.25",'ff',tight=True)
P('vn1',CH1+15,"A6:5",'0pp 1mp 2mp 3.4mp 5p',n=2,atk=.25); P('sv',HIT1,"A5:4",'0ppp 1.5p 2.6mp 4pp',atk=.4); P('hp',HIT1,"r:1.1 E6:.55 B5:.6 D6:.7 F#5:.5",'0p 3.5pp'); P('gl',HIT1+1.6,"A6:1.2 E6:1",'pp'); P('cb',HIT1+.8,"G1:3.2",'0ppp 1.5pp 3.2ppp')

# ================================================================== 0:28 HE STILL SITS  the high A falls to G: relief; the gallop dies away in the plucked basses; horn and cellos breathe his theme
P('vn1',SLOW,"G6:1.5 F#6:.5 G6:1.5",'0p 1mp 3.5n',n=2,g=-1); P('sv',SLOW,"G5:2.5",'0p 2.4n'); P('vn2',SLOW,"D5+B4:2 E5+C5:1 D5+B4:1",'0p 1mf 4p'); P('va',SLOW,"G4+D4:2 G4+E4:1 G4+D4:1",'0p 1mf 4p')
P('hn',SLOW,"G3>:1.5 B3:.5 D4:1 E4:.5 D4:.5",'0mf 2f 4mp',g=1.5); P('vc',SLOW,"G3:1.5 B3:.5 D4:1 E4:.5 D4:.5",'0mf 2f 4p'); P('cb',SLOW,"G1':2/3 G1':1/3 G1':2/3 G1':1/3 C2':1 G1':1",'0mf 4pp',art='pizz'); P('ti',SLOW,"G2:2/3 G2:1/3 G2:2/3 G2:1/3 r:1 G2:1",'0mp 4ppp'); P('bn',SLOW,"G2:2 C3:1 G2:1",'0mp 4pp'); P('cl',SLOW,"B4:2 C5:1 B4:1",'0p 1mp 4pp'); P('hp',SLOW,"G2+D3+B3:2 C3+G3:1 G2+D3:1",'mp')
# 0:29.9 she breathes out
P('fl',HER,"F5:.5 D5:.5 Bb4:1",'0p 1mp 2p',n=2,g=2); P('sv',HER+1,"Bb4:1",'0pp 1mf'); P('ob',HER+.5,"Ab4:1.5",'0ppp 1p 1.5pp',n=1); P('vn2',HER,"F4:1 Ab4:1",'0pp 2mp'); P('va',HER,"D4:1 F4:1",'0pp 2mp'); P('vc',HER,"D3:1 Bb2:1",'0pp 2mp'); P('cb',HER+1,"Bb1:1",'0pp 1mp'); P('hp',HER,"D3:.25 F3 Bb3 D4 F4 Ab4 Bb4 D5",'0p 2mf')

# ================================================================== 0:31 HE RIDES PAST HER  love in all violins; under it cellos and horn sing his own theme
P('vn1',PASS,"G5:1.5 F5:.5 Eb5:.5 C5:.5 Ab5:1",'0f .7f 2mf 3f 4ff',g=1.5); P('sv',PASS,"G5:1.5 F5:.5 Eb5:.5 C5:.5 Ab5:1",'0mf .7f 2mp 3mf 4f'); P('fl',PASS,"G6:1.5 F6:.5 Eb6:.5 C6:.5 Ab6:1",'0pp .7p 4mp',n=1)
P('vn2',PASS,"Bb4+G4:2 Ab4+Eb4:1 F4+D5:1",'0mp .8mf 2mp 4f'); P('va',PASS,"Eb4:1 D4:.5 Eb4:.5 C4:1 D4:1",'0mp .8mf 2mp 4f'); P('vc',PASS,"Eb3:1.5 G3:.5 Bb3:1 B3:1",'0mf 2f 4f',g=1); P('hn',PASS,"Eb3:1.5 G3:.5 Bb3:1 B3:1",'0mp 2mp 4f',g=0); P('cb',PASS,"Eb2:2 Ab1:1 G1:1",'0mp 4f'); P('bn',PASS,"Eb2:2 Ab2:1 G2:1",'0mp 4mf'); P('cl',PASS,"Bb4:2 C5:1 D5:1",'0p 4mf')
P('hp',PASS,"Eb3:.25 Bb3 Eb4 G4 Bb4 G4 D5 Bb4 Ab3 C4 Eb4 Ab4 G3 B3 F4 Ab4",'0mf 4f'); R('cymroll',PASS+2.5,1.5,'0ppp 1.5p',rel=.6); P('gl',PASS,"G5:2",'pp')

# ================================================================== 0:33.3 HE MAKES UP HIS MIND  C minor: his theme hardened, marching
for i,d,g in(('hn','0mf 2f 4ff',0),('vc','0mf 2f 4ff',.5),('va','0mf 2f 4ff',0)): P(i,LANCE,"C3^:1.5 Eb3:.5 G3^:1 F#3:.9" if i=='vc' else "C4^:1.5 Eb4:.5 G4^:1 F#4:.9",d,g=g)
P('vn1',LANCE,"G5:.5 Eb5:3.5",'0mf 1mp 4f',art='trem'); P('vn2',LANCE,"C5+G4:2 C5+Ab4:1 C5+A4:1",'0mp 4f',art='trem'); P('tb',LANCE,"C3+G3:2 C3+Ab3:1 C3+A3:.9",'0p 3.9f'); P('tt',LANCE,"C3:2 Ab2:1 F#2:.9",'0mp 3.9f'); P('cb',LANCE,"C2':2/3 C2':1/3 C2':1 Ab1':2/3 Ab1':1/3 F#1':1/3 F#1' F#1'",'0f 4ff',art='spic'); P('bn',LANCE,"C2:2 Ab2:1 F#2:1",'0mf 4f'); P('ti',LANCE,"C3:2/3 C3:1/3 C3:1 Ab2:2/3 Ab2:1/3 F#2:1/3 F#2 F#2",'0mp 4ff'); D('sn',LANCE,1/3,'4.23.24.3454',add=-.05); D('bd',LANCE,1,'5.55')

# ================================================================== 0:35 DARK GRINS  the motif, bare; the stamp is his visor at 36.5. Then one held note
GR="G2^:1.5 Bb2:.5 Db3^:1 C3:.5 "
for i,o,d in(('tb',0,'0ff 3ff'),('tt',0,'0ff 3ff'),('tu',-12,'0ff 3ff'),('bn',0,'0ff 3ff')): P(i,GRIN,GR+"Gb2^':.4",d,tr=o)
P('cb',GRIN,GR.replace('^','>')+"Gb2>:.4",'ff',tr=-12); P('vc',GRIN,"G2+Db3:3.5 Gb2':.5",'0mp 2f 3.5ff',art='trem'); P('va',GRIN,"Db4+Ab3:3.5",'0mp 2p 3.5ff',art='trem'); P('hn',at(35.72),"Db4+G4>:.6",'0ff .6mf',art='mute'); P('ti',GRIN,"G2:3.5 F#2:.5",'0ff 3.5ff'); D('bd',GRIN,.5,'7...5..8'); D('big',GRIN+3.5,.5,'6'); D('anvil',GRIN+3.5,.5,'3',g=-3); D('tomL',GRIN,1/3,'6.35.36.4',add=0.); D('tam',GRIN,1,'4',g=-2)
P('sv',STILL-.3,"D5:2.2",'0pp .7mf 1.4mp 2.1n',atk=.2); P('vn2',STILL-.3,"D5:2.2",'0ppp .7mp 1.4p 2.1n',n=1,atk=.25)

# ================================================================== 0:38 THE SECOND CHARGE  the dark motif rides alone, five beats to the bar, no rest
D2="G2^:1.5 Bb2:.5 Db3^:1 C3^:1 Gb2^:.95"
for i,o,g in(('tb',0,1),('tt',0,1),('tu',-12,1),('hn',12,1),('bn',0,0)): P(i,CH2,D2,'fff',tr=o,g=g)
P('tp',CH2,"r:1 G4+Db5':1/3 G4+Db5' G4+Db5' r:1 Gb4+C5^:.6 r:.4 Gb4+Db5^:.95",'ff',g=-.5)
P('vc',CH2,"G2':1/3 G2' Ab2' G2' G2' Bb2' Db3' G2' Db3' C3' G2' C3' Gb2' Gb2' G2'",'fff',art='spic'); P('va',CH2,"G3':1/3 G3' Ab3' G3' G3' Bb3' Db4' G3' Db4' C4' G3' C4' Gb3' Gb3' G3'",'fff',art='spic'); P('cb',CH2,"G1':2/3 G1':1/3 G1':2/3 G1':1/3 Db2':2/3 Db2':1/3 C2':2/3 C2':1/3 Gb1':2/3 Gb1':1/3",'fff',art='spic'); P('cl',CH2,"G4':1/3 G4' Ab4' G4' G4' Bb4' Db5' G4' Db5' C5' G4' C5' Gb4' Gb4' G4'",'ff')
P('vn1',CH2,"G5+Db6:3 Gb5+C6:1 Gb5+Db6:1",'0ff 1f 5ff',art='trem'); P('vn2',CH2,"Db5+Ab5:3 C5+Gb5:2",'0ff 1f 5ff',art='trem'); P('fl',CH2,"Db6:3 C6:1 Db6:1",'ff'); D('crash',CH2,1,'8.6.7'); D('bd',CH2,1,'98889'); D('big',CH2,1,'8.7.8'); D('tomL',CH2,1/3,'86786786786888.',add=.05); D('tomH',CH2,1/3,'5.65.65.65.655',add=0.); D('anvil',CH2,1,'5.546',g=-3); D('sn',CH2,1/3,'7.57.57.57.5777',add=-.05); D('tam',CH2,1,'4',g=-2); P('ti',CH2,"G2:2/3 G2:1/3 G2:2/3 G2:1/3 Db3:1 C3:1 F#2:2/3 F#2:1/3",'fff')
# 0:39.6 inside his helmet: heartbeat; his own theme, afraid
for k in range(3): D('bd',HEART+k,1,'6',g=2); D('bd',HEART+k+.36,1,'4',g=2)
P('ti',HEART,"G2:.36 G2:.64 G2:.36 G2:.64 G2:.36 G2:.64",'0mp 3mf'); P('hn',HEART,"G3:1.5 Bb3:.5 Db4:.95",'0pp 2.9f',art='mute',n=2,g=1); P('vn1',HEART,"D6+Eb6:2.95",'0ppp 2.95f',art='trem'); P('vn2',HEART,"G5+Ab5:2.95",'0ppp 2.95f',art='trem'); P('va',HEART,"Db4+G4:2.95",'0ppp 2.95f',art='trem'); P('cb',HEART,"G1:2.95",'0p 2.95mf',art='trem')
# 0:40.7 everything sucked away; from 41.75 the two walls come together
P('sv',VOID-.4,"Eb6:3.6",'0pp .8p 3.6ppp',atk=.15,g=-3); D('bd',VOID+.2,1,'3.2',g=3); v0=at(SH[23]-.1); vl=HIT2-v0
P('vc',v0,"G2+Db3:%g"%(vl-.04),'0ppp %gff'%vl,art='trem'); P('va',v0,"Ab3+Db4:%g"%(vl-.04),'0ppp %gff'%vl,art='trem'); P('tb',v0+.2,"Db3+G3+Ab3:%g"%(vl-.25),'0ppp %gff'%(vl-.25)); P('vn2',v0,"Ab4+D5:%g"%(vl-.04),'0ppp %gff'%vl,art='trem'); R('cymroll',v0,vl-.02,'0ppp %gff'%vl,rel=.04); R('bdroll',v0,vl-.02,'0ppp %gf'%vl,rel=.04)

# ================================================================== 0:42.2 THE SECOND HIT  deeper; then only the oboe: his theme upside down, falling with him
blow(HIT2,'G2',.8,7,'G2'); P('tt',HIT2,"Ab2^:.7",'0fff .7mf',tight=True); P('cb',HIT2,"G1:2.4",'0ff .6mf 2.4ppp',tight=True,atk=.02); P('tb',HIT2,"Db3+G3^:.35",'ff',tight=True)
P('ob',HIT2+1.05,"D5:1.2 Eb5:.2 D5:.3 Bb4:1.05 G4:1.1",'0p .7f 1.6f 2.4mf 3.2mp 3.8pp',g=3.5); P('va',HIT2+2.7,"Bb3+Eb4:2.2",'0ppp 1.2pp 2.2n',g=-1); P('vc',HIT2+2.7,"C3+G3:2.2",'0ppp 1.2pp 2.2n',g=-1)
# 0:44.5 he strikes the ground
D('bd',SLAM,1,'8',g=1); D('big',SLAM,1,'6'); D('tam',SLAM,1,'3',g=-3,dur=.3,rel=1.); P('cb',SLAM,"G1':1",'ff',art='pizz',tight=True); P('ti',SLAM,"G2:2",'mf',tight=True); P('tu',SLAM,"G1:1.2",'0f 1.2ppp',tight=True); P('vc',SLAM,"G2':1",'f',art='pizz',tight=True)
P('cb',SLAM+.3,"G1:2.6",'0pp 1.4ppp 2.6pp'); P('cl',SLAM+1.1,"Eb4:.9 D4:.85",'0ppp .5p 1.7n',n=1,g=1); P('va',SLAM+1.7,"C4+Eb4:1.25",'0ppp 1.25mf',art='trem')

# ================================================================== 0:46.5 HER GASP  the love theme, its sixth made small
P('vn1',GASP,"C6+Db6>:1.4",'0ff .25p 1.4ppp',art='trem',tight=True); P('vn2',GASP,"Gb5+C5>:3",'0ff .25mp 3pp',art='trem',tight=True); P('va',GASP,"Eb4+A4>:2 Eb4+Bb4:1",'0ff .25mp 3pp',art='trem',tight=True); P('vc',GASP,"C3':1",'f',art='pizz'); P('vc',GASP,"C3+Gb3:2 Bb2+F3:1",'0mf .3p 3p'); P('hp',GASP,"C3+Gb3:1",'f'); P('fl',GASP,"Db6':1/3",'f')
P('sv',GASP+.25,"Bb4:.5 Gb5:1.25 F5:1",'0mp .7f 1.7mf 2.75n',g=1); P('cb',GASP+2,"Bb1:1",'pp')

# ================================================================== 0:48 DARK COMES  a slow march, his stamp is the landing at 50.35
for i,o,d,g in(('tt',0,'0mf 2f 4ff',1),('tu',-12,'0mf 2f 4ff',1),('bn',0,'0f 4ff',1),('cb',-12,'0f 4ff',1),('vc',0,'0f 4ff',0)): P(i,LEAP,"G2>:1.5 Bb2:.5 Db3>:1 C3>:.97",d,tr=o,g=g)
P('hn',LEAP+2,"Db4+G3:1 C4+Gb3:.97",'0mf 1.97ff',art='mute',n=2); P('va',LEAP,"Db4+G3:4",'0pp 2p 4f',art='trem'); P('vn2',LEAP+2,"Ab4+D5:2",'0ppp 2f',art='trem'); P('tb',LEAP+2.9,"C3:.35 Db3 Eb3:.35",'0mf 1ff',n=1)
D('bd',LEAP,1,'7676',g=1); D('tomL',LEAP,1/3,'6..5.36..5.47..6.47.6787'[:12],add=0.); D('tomL',LEAP+2+2/3,1/3,'4.35',add=.1); D('sn',LEAP,1/3,'4..3.24..3.3',add=-.1); P('ti',LEAP,"G2:1 r:2/3 G2:1/3 G2:1 G2:2/3 G2:1/3",'0mf 4ff'); D('tam',LEAP,1,'3',g=-3); R('cymroll',LEAP+2.9,1.08,'0ppp 1.08f',rel=.1); D('anvil',LEAP,1,'2121',g=-5)
for i,o in(('tt',0),('tu',-12),('bn',0),('cb',-12)): P(i,LAND,"F#2^:1.9",'0fff .5mf 1.6f 1.9mf',tr=o,tight=True)
P('tb',LAND,"C3+F#3:1.9",'0ff .4mp 1.6ff 1.9f',tight=True); P('vc',LAND,"F#2+C3:1.9",'0ff .4mp 1.6ff 1.9f',art='trem'); P('va',LAND,"F#3+C4:1.9",'0f .4mp 1.6ff 1.9f',art='trem'); P('hn',LAND+.4,"Gb3+C4:1.4",'0ppp 1.2f 1.4mf',art='mute',n=2); D('bd',LAND,1,'9',g=1); D('big',LAND,1,'8'); D('tomL',LAND,1,'7'); P('ti',LAND,"F#2:2",'fff',tight=True); D('tam',LAND,1,'5',g=-2)

# ================================================================== 0:51.3 HE GETS UP  the White theme wakes: low, broken; the hand finds no sword and the phrase stops; a look to the box
P('vc',RISE,"r:.3 G3:.8 Bb3:.3 D4:.7",'0pp .4mf 1.1mp 1.8f 2.1n',g=2); P('hn',RISE,"r:.3 G3:.8 Bb3:.3 D4:.7",'0pp 1.1p 1.8mf 2.1n',n=1,g=1); P('bn',RISE,"r:.3 G2:.8 Bb2:.3 D3:.6",'0pp 1.8mf 2n',n=1); P('cb',RISE,"G1:2",'0pp 1.8mp 2n'); P('va',RISE+.3,"Bb3:1 G3:.75",'0ppp 1.4p 1.7n')
P('vc',at(T_BELT[0]),"F#2':.4",'mp',art='pizz'); P('cb',at(T_BELT[0]),"F#1':.4",'mp',art='pizz'); P('vc',at(T_BELT[1]),"F#2':.4",'p',art='pizz')                            # nothing there, twice
P('cl',RISE+2.75,"G3:.25 C4:.25 Eb4:.75",'0pp 1.25mf',g=1); P('va',RISE+2.75,"G3:.25 C4:.25 Eb4:.75",'0pp 1.25mf'); P('sv',RISE+3.15,"D5:.4 Eb5:.45",'0ppp .85mf'); P('vc',RISE+3,"C3:1",'0ppp 1mf'); P('cb',RISE+3,"C2:1",'0ppp 1mf'); P('ti',RISE+3,"F2:1",'0ppp 1mp',art='roll')

# ================================================================== 0:53.7 THE SWORD  F, dominant of B flat: everything runs upward; at 54.79 it leaves her hands: her sixth, F-D, and no ground under it
P('cb',GRAB,"F1:2.95",'0mp 2.95ff',art='trem'); P('vc',GRAB,"F2+C3:2.95",'0mp 2.95ff',art='trem'); P('ti',GRAB,"F2:2.95",'0mp 2.95ff',art='roll'); P('tb',GRAB,"C3+F3+Bb3:1.5 C3+F3+A3:1.45",'0p 2.95ff'); P('tt',GRAB,"F2:2.95",'0p 2.95f'); P('hn',GRAB,"F3:.5 C4>:1 Eb4:.75 F4:.7",'0mp 2.95ff',g=1); P('bn',GRAB,"F2:2.95",'0mp 2.95f')
g1=run('F4','C6','Bb',12,3); P('vn1',GRAB,"F5:1 "+run('G5','C6','Bb',6,2),'0mf 3ff'); P('vn2',GRAB,g1,'0mp 3ff',art='spic'); P('cl',GRAB,g1,'0mp 3ff'); P('fl',GRAB+1,run('F4','C6','Bb',8,2),'0mf 2ff'); P('va',GRAB,run('F3','A4','Bb',12,3),'0mp 3ff',art='spic'); P('ob',GRAB+1,run('F4','C5','Bb',6,2),'0mf 2f'); P('hp',GRAB,run('F3','C6','Bb',18,3,''),'0mp 3ff')
D('sn',at(T_GRAB),1,'6'); D('scym',at(T_GRAB),1,'4'); D('sn',GRAB+1,1/6,'334445556667',add=-.05); R('cymroll',GRAB+.5,2.5,'0ppp 2.5ff',rel=.15); D('tomL',GRAB,1/3,'4.35.45.6',add=0.)
P('vn1',FLY,"D6>:2 C6:.5 Eb6:.5",'0ff .5mf 1.5f 3fff'); P('sv',FLY,"D6>:2 C6:.5 Eb6:.5",'0f .5mf 3f'); P('fl',FLY,"D6>:2 C6:.5 Eb6:.5",'0ff .5mf 3ff'); P('vn2',FLY,"G5+Bb5:1.5 A5+C6:1.5",'0ff .5mp 3ff',art='trem'); P('va',FLY,"Bb4+Eb4:1.5 C5+F4:1.5",'0ff .5mp 3ff',art='trem')
P('hn',FLY,"Bb3+F4:1 C4+G4:.75 C4+A4:1.2",'0mp 2.9ff',g=1); P('hp',FLY,"F4:1/6 Bb4 D5 F5 Bb5 D6 F6 Bb6 D7:1/3",'0f 2mf'); P('gl',FLY,"D6:1.5 F6:.5 A6:1",'mf'); D('tri',FLY,1,'6'); D('scym',FLY,1,'4'); R('cymroll',FLY+.6,2.35,'0ppp 2.35fff',rel=.05); P('ti',FLY+1.5,"F2:1.45",'0p 1.45fff',art='roll'); P('cb',FLY+1.5,"F1:1.45",'0mp 1.45ff',art='trem'); P('vc',FLY+1.5,"F2+Eb3:1.45",'0mp 1.45ff',art='trem'); P('tb',FLY+1.5,"C3+F3+Eb4:1.4",'0p 1.4ff'); D('sn',FLY+1.5,1/6,'445566778',add=-.05); P('tp',FLY+2,"F4':1/3 F4' F4'",'0f 1ff')

# ================================================================== 0:55.97 HE HAS IT  B flat: the White theme in full brass; from 57.0 the dark motif strides under it on C (F7 flat 9); faster and faster into the blades
P('tp',BURST,"Bb4^:1.5 D5:.5 F5^:2 | C5^:.75 Eb5:.25 Ab5^:1 G5:.5 A5:.5 Bb5^:1/3 Bb5' r:1/3",'0fff 3ff 8fff',g=1.5); P('tp',BURST,"F4^:1.5 Bb4:.5 D5^:1 C5:1 | Ab4^:.75 C5:.25 Eb5^:1 Eb5:.5 F5:.5 F5^:1/3 F5' r:1/3",'0ff 8fff',n=1,g=-1)
P('hn',BURST,"Bb3^:1.5 D4:.5 F4^:2 | C4^:.75 Eb4:.25 Ab4^:1 G4:.5 A4:.5 Bb4^:1/3 Bb4' r:1/3",'fff',g=2.5); P('vn1',BURST,"Bb5>:1.5 D6:.5 F6>:2 | C6>:.75 Eb6:.25 Ab6>:1 G6:.5 A6:.5 Bb6:.65",'0fff 3ff 8fff',g=1); P('vn2',BURST,"D5+Bb5:2 D5+Bb5:1 C5+A5:1 | C5+Ab5:2 C5+A5:1 D5+Bb5:.65",'0fff .6ff 8fff',art='trem')
P('tb',BURST,"D3+F3+Bb3^:1.5 D3+F3+Bb3':.5 D3+G3+Bb3^:1 F3+A3+C4^:1 | Eb3+Ab3+C4^:2 Eb3+A3+C4^:1 F3+Bb3+C4^:.62",'0fff 8fff'); DB="C3^:1.5 Eb3:.5 Gb3^:1 F3^:.62"
P('tt',BURST,"Bb2^:1.5 Bb2':.5 G2^:1 F2^:1 | "+DB,'fff',g=1.5); P('tu',BURST,"Bb2^:1.5 Bb2':.5 G2^:1 F2^:1 | "+DB,'fff',tr=-12,g=1.5); P('bn',BURST,"Bb2:2 G2:1 F2:1 | "+DB,'fff'); P('vc',BURST,arp('Bb2 F3 Bb3','0 1 2 0 1 2')+" G2':1/3 D3' G3' F2' C3' F3' | C3>:1.5 Eb3:.5 Gb3>:1 F3>:.62",'fff',art='sus',g=1); P('cb',BURST,"Bb1:1.5 Bb1':.5 G1:1 F1:1 | "+"C2:1.5 Eb2:.5 Gb2:1 F2:.62",'fff',g=1)
P('va',BURST,' '.join([arp('F3 Bb3 D4','0 1 2 1 2 1'),arp('G3 Bb3 D4','0 1 2'),arp('F3 A3 C4','0 1 2'),'|',arp('Ab3 C4 Eb4','0 1 2 1 2 1'),arp('A3 C4 Eb4','0 1 2'),arp('A3 C4 F4','0 1')]),'fff',art='spic'); P('cl',BURST,' '.join([arp('F4 Bb4 D5','0 1 2 1 2 1'),arp('G4 Bb4 D5','0 1 2'),arp('F4 A4 C5','0 1 2'),'|',arp('Ab4 C5 Eb5','0 1 2 1 2 1'),arp('A4 C5 Eb5','0 1 2'),arp('A4 C5 F5','0 1')]),'ff'); P('ob',BURST,"Bb4:1.5 D5:.5 F5:2 | Eb5:2 Eb5:1 F5:.65",'ff')
P('fl',BURST,"D6>:2 r:1 "+run('A5','Bb6','Bb',6,1)+" | C7:2 A6:1 Bb6:.65",'0ff 8fff'); P('pc',BURST+4,"Ab6:2 A6:1 Bb6:.65",'ff'); P('hp',BURST,"Bb2:1/6 F3 Bb3 D4 F4 Bb4 D5 F5 Bb5 D6",'ff'); P('gl',BURST,"Bb5:1.5 D6:.5 F6:2",'f')
D('crash',BURST,4,'98'); D('bd',BURST,1,'9.788.89'); D('big',BURST,1,'8.677.78'); D('tam',BURST,1,'4',g=-2); D('tomL',BURST,1/3,'8.67.67.67.68678678788.',add=0.); D('sn',BURST,1/6,'7...5.6...5.6...5.6.5.657...5.6.5.6767677778888...',add=-.03); D('tamb',BURST,1,'66666777'); P('ti',BURST,"Bb2:5/3 Bb2:1/3 G2:1 F2:1 | C3:5/3 C3:1/3 F2:1/3 F2 F2 F2 F2",'fff'); R('cymroll',BURST+4.5,3.2,'0pp 3.2fff',rel=.1); D('anvil',BURST+4,1,'3344',g=-5)

# ================================================================== 0:58.95 THE BLADES  his fifth (F) against the other's tritone (E): one short blow, then nothing but steel
for i,t in(('tp','Bb4+F5'),('hn','Bb3+E4+F4'),('tb','Bb2+E3+F3'),('tt','Bb2'),('tu','Bb1')): P(i,CLASH,t+"^:.42",'0fff .42f',tight=True)
P('vn1',CLASH,"Bb5+F6':.5",'fff',art='spic',tight=True); P('vn2',CLASH,"E5+Bb5':.5",'fff',art='spic',tight=True); P('va',CLASH,"F4+Bb4':.5",'fff',art='spic',tight=True); P('vc',CLASH,"Bb2+F3':.5",'fff',art='spic',tight=True); P('cb',CLASH,"Bb1':.5",'fff',art='spic',tight=True); P('ti',CLASH,"Bb2:1",'fff',tight=True); D('bd',CLASH,1,'9',g=1); D('big',CLASH,1,'9'); D('tomL',CLASH,1,'8'); D('choke',CLASH,1,'8')

NAMES=dict(vn1='Violins I',vn2='Violins II',sv='Solo violin',va='Violas',vc='Cellos',cb='Basses',hn='Horns',tp='Trumpets',tb='Trombones',tt='Bass trombone',tu='Tuba',fl='Flutes',pc='Piccolo',ob='Oboe',cl='Clarinets',bn='Bassoons',hp='Harp',gl='Glockenspiel',xy='Xylophone',ti='Timpani',org='Organ',pr='Percussion')
# the conductor: balance of everything (s, dB); the hall alone: it steps back after a blow, so that the picture falls silent
COND=[(0,.5),(4.7,0),(4.9,6.5),(8.4,7),(9.5,5),(11,4),(14,4),(17.5,2),(19,-.5),(25.6,-.5),(25.9,2),(26.6,6),(28,5.5),(29.8,6),(30,8),(31,6),(33.3,3),(35,1),(36.6,1),(36.8,6),(37.9,5),(38,-1.5),(39.5,-1.5),(39.7,3),(40.7,2),(42.1,1),(42.17,-.5),(42.5,1),(43,6),(T_SLAM-.05,6),(T_SLAM,2),(45.4,5),(46.4,6),(46.5,6.5),(48,4),(50.3,1),(51.3,2),(51.6,7),(53.6,7),(54.2,3),(54.8,2),(55.9,.5),(56,.5),(60,.5)]
def stop(t,depth=-13,hold=1.,back=1.2): return [(t+.02,0),(t+.38,depth),(t+.38+hold,depth*.6),(t+.38+hold+back,0)]
def gap(t,d): return [(t-.13,0),(t-.075,-d),(t-.03,-d),(t-.012,0)]                                       # the whole orchestra lifts its bows just before a blow
GAP=[(0,0)]+gap(SH[9],4)+gap(T_HIT1,10)+gap(T_HIT2,4)+gap(T_LAND,5)+gap(T_CATCH,6)+gap(T_CLASH,3)+[(T_CLASH+.4,0),(60,0)]
TAIL=[(0,0),(4.83,0),(5.1,-3),(5.8,0)]+stop(T_HIT1,-11,.6,1.)+[(36.72,0),(36.95,-12),(37.4,-10),(37.9,0)]+[(SH[22],0),(SH[22]+.15,-9),(41.6,0)]+stop(T_HIT2,-11,.4,.8)+[(T_CLASH+.05,0),(59.2,-9),(59.45,-20),(59.8,-40),(60,-50)]
ROOM=[(T_HIT1,1),(T_HIT2,1),(T_SLAM,.8),(T_HELM,.5),(T_CATCH,.4),(T_CLASH,1)]
if __name__=='__main__':
    import time; t0=time.time(); a=sys.argv[1:]
    print('bars start at (s):',{k:round(float(T(v)),2) for k,v in dict(ARENA=ARENA,CROWD=CROWD,BOW=BOW,WHITE=WHITE,DARK=DARK,POS1=POS1,POS2=POS2,ROAR=ROAR,REAR=REAR,CH1=CH1,HIT1=HIT1,SLOW=SLOW,HER=HER,PASS=PASS,LANCE=LANCE,GRIN=GRIN,STILL=STILL,CH2=CH2,HEART=HEART,VOID=VOID,HIT2=HIT2,SLAM=SLAM,GASP=GASP,LEAP=LEAP,LAND=LAND,RISE=RISE,GRAB=GRAB,FLY=FLY,BURST=BURST,CLASH=CLASH,END=END).items()}); print(len(S.ev),'notes')
    write_midi(S,OUT+'score.mid',NAMES,END)
    if 'mid' in a: sys.exit()
    if a!=['mix']: render(S,only=[x for x in a if x in I] or None); print('played',round(time.time()-t0,1),'s')
    from orch_mix import mix; mix(OUT+'music.wav',COND,TAIL,GAP,ROOM,-19.); print('done',round(time.time()-t0,1),'s')
