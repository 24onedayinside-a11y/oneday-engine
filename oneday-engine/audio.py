import numpy as np, soundfile as sf
from render import L,TS,D,TOTAL,OUT,SC
SR=44100; rng=np.random.default_rng(2); N=int((TOTAL+1)*SR); mix=np.zeros(N)
def tt(d): return np.arange(int(d*SR))/SR
def add(t,x,g=1.0):
    i=int(t*SR)
    if i>=N: return
    x=x[:N-i]; mix[i:i+len(x)]+=x*g
def env(n,a,r): 
    e=np.ones(n); na=int(a*SR); nr=int(r*SR)
    if na: e[:na]=np.linspace(0,1,na)
    if nr: e[-nr:]=np.linspace(1,0,nr)
    return e
def tone(f,d,a=.01,r=.1,harm=(1,)): 
    t=tt(d); y=sum(h*np.sin(2*np.pi*f*(i+1)*t) for i,h in enumerate(harm)); return y*env(len(t),a,r)
def pop(f,d=.05,g=1): t=tt(d); return np.sin(2*np.pi*f*t)*np.exp(-t*60)*g
def whoosh(d=.45):
    t=tt(d); n=rng.normal(0,1,len(t)); c=np.cumsum(n); i=np.arange(len(t))
    y=(c-c[np.maximum(i-8,0)])/8-(c-c[np.maximum(i-70,0)])/70; return y*np.sin(np.pi*t/d)**2*.5
def kick(): t=tt(.25); return np.sin(2*np.pi*(55*t-80*t*t+90*np.exp(-t*30)*.01*t))*np.exp(-t*14)
def hat(): t=tt(.04); return rng.normal(0,1,len(t))*np.exp(-t*120)
bpm=96; beat=60/bpm; chords=[(220,261.6,329.6),(174.6,220,261.6),(261.6,329.6,392),(196,246.9,293.7)]
pent=[440,523.3,587.3,659.3,784,880]
low_start,low_end=TS[10],TS[14]
for b in range(0):  # music removed
    tb=b*beat; low=low_start<=tb<low_end
    ch=chords[(b//4)%4]
    if b%4==0:
        for f in ch:
            f2=f*(.5 if low else 1); add(tb,tone(f2,beat*4,.6,1.0,(1,.3,.1)),.045)
        add(tb,tone(ch[0]/2,beat*4,.1,.8,(1,.4)),.06)
    if not low:
        if b%2==0: add(tb,kick(),.10)
        add(tb+beat/2,hat(),.018)
        f=pent[(b*5+b//3)%6]; add(tb+beat*.5,tone(f,.22,.005,.2,(1,.3)),.025)
        if b%2==1: add(tb+beat*.75,tone(pent[(b*3)%6]*2,.18,.005,.15),.012)
# scene sfx
for l in range(len(L)):
    t0=TS[l]; text=L[l][0].replace("|"," ")
    add(max(0,t0-.05),whoosh(),.35 if l else .0)
    for i in range(len(text.split())): add(t0+.4+i*.2,pop(1700,.04),.05)
    if any('sfx' in r for r in SC):
        for nm,off in SC[l].get('sfx',[]):
            ts=t0+off
            if nm=='alarm4':
                for k in range(4): add(ts+k*.42,tone(990,.16,.01,.06,(1,.2)),.10)
            elif nm=='ding':
                for k in range(2): add(ts+k*.35,tone(1760,.12,.005,.05),.09)
            elif nm=='shift':
                t=tt(1.2); add(ts,np.sin(2*np.pi*np.cumsum(300+500*t/1.2)/SR)*np.sin(np.pi*t/1.2)**2,.05)
            elif nm=='chime':
                for k,f in enumerate((523.3,659.3,784,1046.5)): add(ts+k*.16,tone(f,.6,.01,.5,(1,.3)),.07)
        continue
    if l in(0,21):
        for k in range(4): add(t0+.15+k*.42,tone(990,.16,.01,.06,(1,.2)),.10)
    if l in(2,13,17):
        for k in range(2): add(t0+1.1+k*.35,tone(1760,.12,.005,.05),.09)
    if l==10:
        t=tt(1.2); y=np.sin(2*np.pi*np.cumsum(330-150*t/1.2)/SR)*np.exp(-t*1.5); add(t0+.3,y,.12)
    if l in(10,11,12):
        for k in range(int(D[l]/1.1)):
            add(t0+.2+k*1.1,tone(62,.18,.01,.12),.22); add(t0+.2+k*1.1+.28,tone(55,.16,.01,.12),.16)
    if l==14:
        for k,f in enumerate((523.3,659.3,784,1046.5)): add(t0+.3+k*.16,tone(f,.6,.01,.5,(1,.3)),.07)
    if l in(15,16):
        t=tt(1.6); add(t0+.1,np.sin(2*np.pi*np.cumsum(300+500*t/1.6)/SR)*np.sin(np.pi*t/1.6)**2,.05)
    if l==18:
        for k in range(21): add(t0+.5+k*1.8/21,pop(800+k*35,.04),.09)
    if l==13: add(t0+1.9,tone(880,.4,.01,.3),.06)
mix=np.tanh(mix*1.25)*.85
sf.write(OUT+'/audio.wav',np.stack([mix,mix],1),SR)
print('audio',len(mix)/SR)
