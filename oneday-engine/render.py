import sys, os, subprocess, math, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool
from world import *

OW,OH=1080,1920; RW,RH=int(os.environ.get('RW',810)),int(os.environ.get('RH',1440))
LORA='fonts/Lora-Variable.ttf'; LORAI='fonts/Lora-Italic-Variable.ttf'
POP='fonts/Poppins-Medium.ttf'; POPB='fonts/Poppins-Bold.ttf'
def F(p,s,var=None):
    f=ImageFont.truetype(p,s)
    if var:
        try: f.set_variation_by_name(var)
        except Exception: pass
    return f
RED=(255,96,76); GOLD=(250,200,90); GREEN=(110,225,150)
import json
SCRIPT=os.environ.get('SCRIPT','scripts/01_type1_diabetes.json'); OUT=os.environ.get('OUT','out')
_J=json.load(open(SCRIPT)); _sc=_J['scenes']; SC=_sc; HUDC=_J.get('hud'); ENDN=_J.get('endnote')
BIG=[r.get('big') for r in _sc]; CVD=[r.get('cvd') for r in _sc]; NOTE=[r.get('note') for r in _sc]
L=[(r['text'],r['env'],r['place'],r['time'],r['g0'],r['g1'],r['shot'],r['overlay'],r['npc']) for r in _sc]
def dur(i):
    n=len(L[i][0].replace('|',' ').split())
    return 4.2 if i==0 else max(3.0,.6+n*.23+1.5)
D=[dur(i) for i in range(len(L))]; FR=[int(round(d*30)) for d in D]
TS=np.concatenate([[0],np.cumsum([f/30 for f in FR])]); TOTAL=TS[-1]

# ---------- color-vision simulation (Machado 2009, severity 1.0, applied in linear RGB) ----------
_LIN=((np.arange(256)/255.)**2.2).astype('f4')
_MAT={'deut':np.array([[.367322,.860646,-.227968],[.280085,.672501,.047413],[-.011820,.042940,.968881]],'f4'),
      'tri':np.array([[1.255528,-.076749,-.178779],[-.078411,.930809,.147602],[.004733,.691367,.303900]],'f4'),
      'mono':np.array([[.2126,.7152,.0722]]*3,'f4')}
def cvd_apply(img,mode,m=1.):
    if not mode or m<=0: return img
    m=m*(.85 if mode=='deut' else 1.)
    M=np.eye(3,dtype='f4')*(1-m)+_MAT[mode]*m
    lin=_LIN[img]; o=np.clip(lin.reshape(-1,3)@M.T,0,1).reshape(lin.shape)
    return (255*o**(1/2.2)+.5).astype('u1')

# ---------- world cache ----------
_W={}
def world(key):
    if key in _W: return _W[key]
    if key=='bed_m': sc,env=bedroom(True); env['sun_col']=(1.0,.72,.42); env['exp']=.9; tint=(1.07,1.0,.92)
    elif key=='bed_n': sc,env=bedroom(False); env['exp']=1.25; tint=(.9,.98,1.18)
    elif key=='kit_m': sc,env=kitchen(False); env['exp']=.72; tint=(1.03,1.0,.95)
    elif key=='kit_e': sc,env=kitchen(True); env['exp']=.78; tint=(1.08,.98,.88)
    elif key=='park': sc,env=park(False); env['exp']=.7; env['sun_col']=(1.1,.95,.75); tint=(1.02,1.02,1.0)
    else: sc,env=park(True); env['exp']=.62; env['sun_col']=(.8,.8,.9); tint=(.96,1.0,1.08)
    _W[key]=(sc,env,tint); return _W[key]
def sky_img(w,h,top=(100,150,225),bot=(228,238,248)):
    t=np.linspace(0,1,h)[:,None,None]; a=np.array(top,'f4')/255; b=np.array(bot,'f4')/255
    return np.broadcast_to(a*(1-t)+b*t,(h,w,3)).copy()

def noise(t,f,ph=0): return math.sin(t*f+ph)+.5*math.sin(t*f*2.1+ph*1.7+1)+.25*math.sin(t*f*3.7+ph*2.3)
def lerpv(a,b,u): return tuple(a[i]+(b[i]-a[i])*u for i in range(len(a)))

_PK={}
def pack_tex(kind):
    if kind in _PK: return _PK[kind]
    im=Image.new('RGBA',(256,320),(238,230,206,255)); d=ImageDraw.Draw(im)
    d.rectangle((0,0,255,46),fill=(60,110,170,255)); d.text((128,24),"SNACK BAR",font=F(POPB,26),fill=(255,255,255,255),anchor='mm')
    if kind=='label2':
        d.rectangle((12,120,244,236),outline=(30,30,30,255),width=4); d.text((128,150),"CONTAINS:",font=F(POPB,30),fill=(30,30,30,255),anchor='mm'); d.text((128,198),"PEANUTS",font=F(POPB,44),fill=(200,35,35,255),anchor='mm')
    else:
        d.text((128,100),"INGREDIENTS",font=F(POPB,28),fill=(30,30,30,255),anchor='mm')
        for i in range(5): d.rectangle((24,130+i*26,232-(i%3)*34,138+i*26),fill=(120,120,120,255))
        d.text((128,288),"read every time",font=F(LORAI,22,'Italic'),fill=(60,60,60,255),anchor='mm')
    _PK[kind]=im; return im
# ---------- hands ----------
def meter_obj(dyn,M,val,sub='mg/dL',warn=False):
    dyn.box((0,0,0),(.095,.016,.17),(236,236,240),M=M); dyn.box((0,.002,.075),(.06,.018,.03),(70,90,140),M=M)
    col=(255,95,75) if warn else (130,255,170); bg=(40,10,10) if warn else (8,28,18)
    dyn.quad((0,.0095,-.02),(1,0,0),(0,0,-1),.08,.092,screen_tex(val,sub,bg=bg,fg=col,size=(220,254),fs=92),em=1.3,M=M)
def rh(a=0,b=0,c=0): return rot(-a,b,c)
def hands(dyn,Mc,pose,u,t,tr,skin,sleeve,val='118',warn=False):
    sh=lambda a:(tr*(noise(t,17,a)),tr*(noise(t,19,a+3)),tr*.5*noise(t,15,a+6))
    def H(M_local,**kw): hand(dyn,Mc@M_local,skin=skin,sleeve=sleeve,**kw)
    b=.012*math.sin(t*1.7)     # breathing
    if pose=='rest':
        H(mat(rh(-.2,0,.15),(.1+sh(0)[0],-.26+b,-.5)),curl=.2); H(mat(rh(-.2,0,-.15),(-.11,-.27+b,-.5)),curl=.15,flip=-1)
    elif pose=='reach':
        q=ease(u); H(mat(rh(-.25+.2*q,-.2*q,.15),lerpv((.08,-.15,-.42),(.1,-.03,-.7),q)),curl=.2*(1-q)); H(mat(rh(-.25,0,-.15),(-.09,-.16+b,-.42)),curl=.15,flip=-1)
    elif pose in('meter','meter_k','meter_p','meter_n'):
        q=ease(u*3 if pose!='meter_p' else 1)
        Mm=mat(rh(-1.0,0,0),(0,-.0-.14*(1-q),-.34)); H(mat(rh(-1.0,.1,-.12),(-.06,-.05-.14*(1-q),-.29)),curl=.5,flip=-1)
        meter_obj(dyn,Mc@Mm@mat(None,(0,.012,.0)),val,warn=warn)
        H(mat(rh(-.8,-.15,.2),(.11+.015*math.sin(t*3)*(1 if u>.5 else 0),-.12-.05*(1-q),-.3)),curl=.7)
    elif pose=='pen':
        q=ease((u-.2)*2.2);
        H(mat(rh(-.3,-.5,.1),(.12-.08*q,-.2,-.3)),curl=.8)
        dyn.box((0,0,0),(.026,.026,.16),(240,240,244),M=Mc@mat(rh(0,-1.0,0),(.1-.1*q,-.2,-.34))); dyn.box((0,0,-.1),(.01,.01,.04),(140,140,150),M=Mc@mat(rh(0,-1.0,0),(.1-.1*q,-.2,-.34)))
        dyn.box((0,0,.09),(.03,.03,.05),(240,120,60),M=Mc@mat(rh(0,-1.0,0),(.1-.1*q,-.2,-.34)))
        H(mat(rh(-.3,.2,-.1),(-.14,-.22,-.36)),curl=.2,flip=-1)
    elif pose=='fork':
        q=.5-.5*math.cos(t*2.0)
        p=lerpv((.1,-.2,-.42),(.03,-.04,-.22),q)
        H(mat(rh(-.7*q-.2,0,.1),p),curl=.8)
        dyn.box((0,0,0),(.01,.01,.17),(210,210,216),M=Mc@mat(rh(-.7*q-.2,0,.1),(p[0],p[1]+.01,p[2]-.1))); dyn.box((0,0,-.1),(.024,.01,.04),(225,225,230),M=Mc@mat(rh(-.7*q-.2,0,.1),(p[0],p[1]+.01,p[2]-.1)))
        dyn.box((0,.014,-.06),(.03,.02,.03),(240,200,90),M=Mc@mat(rh(-.7*q-.2,0,.1),(p[0],p[1]+.01,p[2]-.1)))
        H(mat(rh(-.25,0,-.15),(-.09,-.2,-.4)),curl=.15,flip=-1)
    elif pose=='juice':
        q=ease(u*1.6)
        p=lerpv((.08,-.15,-.45),(.02,-.02,-.2),q)
        H(mat(rh(-.2-.5*q,0,.1),p),curl=.9)
        dyn.box((.0,.03,-.04),(.06,.1,.045),(255,170,40),M=Mc@mat(rh(-.2-.5*q,0,.1),(p[0],p[1],p[2]))); dyn.box((.0,.04,-.04),(.056,.04,.046),(240,240,240),M=Mc@mat(rh(-.2-.5*q,0,.1),(p[0],p[1],p[2])))
        dyn.box((.0,.09,-.05),(.006,.05,.006),(240,60,60),M=Mc@mat(rh(-.2-.5*q,0,.1),(p[0],p[1],p[2])))
        H(mat(rh(-.25,0,-.15),(-.09,-.18+sh(2)[1],-.42)),curl=.15,flip=-1)
    elif pose=='shake':
        H(mat(rh(-.25,0,.15),(.08+sh(0)[0],-.15+sh(0)[1],-.42)),curl=.4); H(mat(rh(-.25,0,-.15),(-.09+sh(4)[0],-.16+sh(4)[1],-.42)),curl=.4,flip=-1)
    elif pose=='socks':
        q=ease(u*1.5); pr=lerpv((.1,-.32,-.45),(.1,-.1,-.4),q); pl=lerpv((-.1,-.32,-.45),(-.1,-.1,-.4),q)
        Rr=rh(-.25,0,.1); Rl=rh(-.25,0,-.1)
        H(mat(Rr,pr),curl=.7); H(mat(Rl,pl),curl=.7,flip=-1)
        for (P,R_,col) in ((pr,Rr,(205,45,45)),(pl,Rl,(55,150,70))):
            Mq=Mc@mat(R_,P)
            dyn.box((0,.09,-.02),(.06,.16,.04),col,M=Mq); dyn.box((0,.175,-.02),(.064,.035,.044),(240,240,244),M=Mq); dyn.box((0,.03,-.075),(.06,.05,.08),col,M=Mq)
    elif pose in('label','label2'):
        q=ease(u*1.8); pr=lerpv((.12,-.34,-.42),(.1,-.1,-.36),q); pl=lerpv((-.12,-.34,-.42),(-.1,-.12,-.36),q)
        H(mat(rh(-.2,0,.15),pr),curl=.75); H(mat(rh(-.2,0,-.15),pl),curl=.75,flip=-1)
        c=lerpv((0,-.3,-.4),(0,.025,-.37),q)
        dyn.box(c,(.17,.22,.012),(238,230,206),M=Mc); dyn.quad((c[0],c[1],c[2]+.0075),(1,0,0),(0,1,0),.165,.208,pack_tex(pose),em=.85,M=Mc)
    elif pose=='slap':
        q=ease(u*2.5); H(mat(rh(-.25+.3*q,-.3*q,.15),lerpv((.08,-.15,-.42),(.12,-.02,-.62),q)),curl=.1)

# ---------- shot definitions ----------
def cam(u,t,k0,k1,shake=0.,pw=1.0):
    q=ease(u**pw if pw!=1 else u)
    eye=np.array(lerpv(k0[0],k1[0],q),'f4'); yaw,pit,roll=[k0[i]+(k1[i]-k0[i])*q for i in (1,2,3)]
    # breathing + gentle handheld
    eye+=np.array([noise(t,1.1,0)*.004,noise(t,1.5,1)*.004+math.sin(t*1.7)*.003,noise(t,.9,2)*.004],'f4')
    yaw+=noise(t,.7,3)*.006+shake*noise(t,9,1)*.02; pit+=noise(t,.8,5)*.005+shake*noise(t,11,2)*.02; roll+=noise(t,.6,4)*.004+shake*noise(t,7,3)*.03
    return eye,yaw,pit,roll
SK={'me':(206,150,114),'mom':(224,170,132),'friend':(150,100,72)}
def shot(l,u,t):
    """returns dict: env,eye,yaw,pit,roll,fov,pose,focus,ap,extra(list of (fn)),lid,vig,sat,shake,blur,val,warn"""
    key=L[l][6]; env=L[l][1]; g=L[l][4]+(L[l][5]-L[l][4])*ease(u)
    d=dict(env=env,fov=78,pose='rest',focus=1.2,ap=.35,lid=0.,vig=.62,sat=1.,shake=0.,blur=0.,val=str(int(round(g))),warn=g<70,npc=[],tr=0.,lift=0.)
    BE=(.42,.98,2.05)
    if key=='wake':
        # eyes open: lid curve with two blinks
        lid=1.0 if t<.35 else (1-ease((t-.35)/.5)); lid=max(lid, .5*math.exp(-((t-1.65)/.12)**2));
        k=cam(u,t,(BE,0.1,.55,0),(BE,1.22,-.12,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['lid']=lid*(1 if t<2.4 else 0)
        d['pose']='reach' if t>2.9 else 'rest'; d['pu']=(t-2.9)/1.2; d['focus']=1.4 if t>1 else .9
        if t>2.9: d['focus']=.7
    elif key=='nightstand':
        k=cam(u,t,(BE,1.22,-.12,0),(BE,1.3,-.35,.02)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='rest'; d['focus']=.95
    elif key=='meter':
        k=cam(u,t,(BE,1.05,-.45,0),(BE,.7,-.55,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='meter'; d['pu']=u; d['focus']=.35; d['ap']=.5
    elif key in('sit','sit2'):
        a=(BE[0],1.05,1.95)
        k=cam(u,t,((.35,1.05,1.75),.9,-.5,0),((.35,1.05,1.75),.75 if key=='sit' else .3,-.3,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='rest'; d['focus']=.55
    elif key=='look':
        k=cam(u,t,((.35,1.05,1.75),.3,-.25,0),((.35,1.05,1.75),-.7,-.05,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='rest'; d['focus']=2.5; d['ap']=.25
    elif key=='pen':
        k=cam(u,t,((0,1.28,.55),0.0,-.35,0),((0,1.28,.55),0.0,-1.05,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='pen'; d['pu']=u; d['focus']=.5; d['npc']=[('mom',(0,0,-1.6),0)]
    elif key=='meter_k':
        k=cam(u,t,((0,1.28,.55),.0,-.45,0),((0,1.28,.55),.0,-.62,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='meter_k'; d['pu']=u; d['focus']=.38; d['ap']=.5
    elif key=='eat':
        k=cam(u,t,((0,1.28,.55),.0,-.38,0),((0,1.28,.55),.0,-.3,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='fork'; d['focus']=.7; d['npc']=[('mom',(0,0,-1.6),0)]
    elif key=='eat_e' or key=='eat_e2':
        k=cam(u,t,((0,1.28,.55),.0,-.38,0),((0,1.28,.55),.0,-.28,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='fork'; d['focus']=.75 if key=='eat_e' else 1.8; d['npc']=[('mom',(0,0,-1.6),0)]
    elif key=='bench':
        k=cam(u,t,((-1.6,1.15,-2.0),-.3,-.12,0),((-1.6,1.15,-2.0),.2,-.35,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='fork'; d['focus']=.8
        d['npc']=[('friend',(-1.6,0,-4.0),math.pi*.0)]
    elif key=='walk_low':
        z=-1.0-3.0*u; k=cam(u,t,((0,1.65+.035*math.sin(t*10),z),0,-.04,0),((0,1.65+.035*math.sin(t*10),z-.2),0,-.15,0.05),shake=.5); d.update(zip(('eye','yaw','pit','roll'),k))
        d['pose']='rest'; d['focus']=6-3*u; d['ap']=.3+.6*u; d['vig']=.8+.7*u; d['blur']=.3*u; d['sat']=1-.35*u; d['tr']=.01*u
    elif key=='shaky':
        k=cam(u,t,((0,1.6,-4.0),0,-.25,.07),((0,1.55,-4.0),-.1,-.4,-.08),shake=1.4); d.update(zip(('eye','yaw','pit','roll'),k))
        d['pose']='shake'; d['focus']=.5; d['ap']=.6; d['vig']=1.5; d['blur']=.35+.12*math.sin(t*2.6); d['sat']=.6; d['tr']=.014
    elif key=='juice':
        k=cam(u,t,((0,1.5,-4.0),0,-.12,0),((0,1.5,-4.0),0,-.05,0),shake=.3); d.update(zip(('eye','yaw','pit','roll'),k))
        d['pose']='juice'; d['pu']=u; d['focus']=.6 if u<.5 else 1.6; d['vig']=1.2-.5*u; d['blur']=.2*(1-u); d['sat']=.75+.2*u; d['tr']=.006*(1-u)
        d['npc']=[('friend',(.1,0,-5.0),math.pi)]
    elif key=='meter_p':
        k=cam(u,t,((0,1.5,-4.0),0,-.55,0),((0,1.5,-4.0),0,-.6,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='meter_p'; d['pu']=1.; d['focus']=.38; d['ap']=.5; d['vig']=.9; d['sat']=.9
        d['val']='62' if u<.45 else '76'; d['warn']=u<.45
    elif key=='meter_n':
        k=cam(u,t,((.3,1.0,1.8),1.05,-.5,0),((.3,1.0,1.8),.9,-.6,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='meter_n'; d['pu']=1.; d['focus']=.38; d['ap']=.5
    elif key in('ceil','ceil2','ceil3'):
        k=cam(u,t,(BE,.2,.2+.2*u*0,0),(BE,.35,.9,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='rest'; d['focus']=2.0; d['ap']=.3
        eye=np.array(BE,'f4');
    elif key=='socks':
        k=cam(u,t,((.35,1.05,1.75),.9,-.55,0),((.35,1.05,1.75),.9,-.7,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='socks'; d['pu']=u; d['focus']=.5; d['ap']=.5
    elif key=='traffic':
        z=-1.0-2.2*u; k=cam(u,t,((0,1.65+.03*math.sin(t*9),z),0,.12,0),((0,1.65+.03*math.sin(t*9),z-.2),-.05,.16,0)); d.update(zip(('eye','yaw','pit','roll'),k))
        d['pose']='rest'; d['focus']=4.5-1.0*u; d['ap']=.3
    elif key=='park_walk':
        z=-1.0-3.0*u; k=cam(u,t,((0,1.65+.03*math.sin(t*9),z),.1,-.04,0),((0,1.65+.03*math.sin(t*9),z-.2),-.1,-.08,0)); d.update(zip(('eye','yaw','pit','roll'),k))
        d['pose']='rest'; d['focus']=6.0; d['ap']=.3
    elif key=='kit_look':
        k=cam(u,t,((0,1.28,.55),.5,-.18,0),((0,1.28,.55),-.35,-.12,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='rest'; d['focus']=1.8; d['ap']=.3
    elif key=='kit_plate':
        k=cam(u,t,((0,1.28,.55),.05,-.15,0),((0,1.28,.55),-.05,-.15,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='rest'; d['focus']=.3; d['ap']=.7
    elif key in('label','label2'):
        k=cam(u,t,((0,1.28,.55),.0,-.22,0),((0,1.28,.55),.03,-.2,0)); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']=key; d['pu']=u; d['focus']=.37; d['ap']=.55
    elif key=='weak_p':
        k=cam(u,t,((0,1.5,-4.0),0,-.12,.04),((0,1.5,-4.0),.1,-.3,-.08),shake=.6); d.update(zip(('eye','yaw','pit','roll'),k))
        d['pose']='rest'; d['focus']=.6; d['ap']=.6; d['vig']=1.6; d['blur']=.5; d['sat']=.55; d['tr']=.01; d['npc']=[('friend',(.1,0,-6.6),math.pi)]
    elif key=='epi_p':
        k=cam(u,t,((0,1.5,-4.0),0,-.35,0),((0,1.5,-4.0),0,-1.05,0),shake=.3); d.update(zip(('eye','yaw','pit','roll'),k))
        d['pose']='pen'; d['pu']=u; d['focus']=.5; d['ap']=.55; d['vig']=1.2; d['blur']=.12*(1-u); d['sat']=.75
    elif key=='alarm':
        lid=0. ; ring=1 if t<2.2 else 0
        k=cam(u,t,(BE,1.22,-.12,0),(BE,1.25,-.15,0),shake=ring*.6); d.update(zip(('eye','yaw','pit','roll'),k)); d['pose']='slap' if t>1.3 else 'rest'; d['pu']=(t-1.3)/1.2; d['focus']=.9
        d['lid']=ease((t-3.0)/1.2) if t>3.0 else 0.
    return d

# ---------- overlays ----------
def over(out,rgba,x,y):
    h,w=rgba.shape[:2]; y0=max(0,y); y1=min(OH,y+h); x0=max(0,x); x1=min(OW,x+w)
    if y1<=y0 or x1<=x0: return
    c=rgba[y0-y:y1-y,x0-x:x1-x]; a=c[...,3:4].astype('f4')/255; reg=out[y0:y1,x0:x1].astype('f4')
    out[y0:y1,x0:x1]=np.clip(reg*(1-a)+c[...,:3]*a,0,255).astype('u1')
def shadowed(layer,blur=7,op=.7,off=(0,4)):
    a=np.array(layer.split()[3]).astype('f4'); sh=cv2.GaussianBlur(a,(0,0),blur)*op
    sh=np.roll(sh,off,(1,0)); base=np.zeros(layer.size[::-1]+(4,),'u1'); base[...,3]=np.clip(sh,0,255); b=Image.fromarray(base)
    b.alpha_composite(layer); return np.array(b)
_cap={}
def caption(l,nwords):
    k=(l,nwords)
    if k in _cap: return _cap[k]
    txt=L[l][0]; acc=RED
    if l==0:
        parts=txt.split('|'); lay=Image.new('RGBA',(OW,640),(0,0,0,0)); d=ImageDraw.Draw(lay)
        d.text((OW/2,90),parts[0],font=F(LORA,58),fill=(255,255,255,255),anchor='mm')
        big=parts[1].strip('*'); fb=F(LORA,128,'Bold')
        while d.textlength(big,font=fb)>OW-90: fb=F(LORA,fb.size-6,'Bold')
        d.text((OW/2,230),big,font=fb,fill=RED+(255,),anchor='mm'); d.text((OW/2,370),parts[2],font=F(LORAI,48,'Italic'),fill=(235,225,215,255),anchor='mm')
        _cap[k]=(shadowed(lay),)+(0,1170); return _cap[k]
    words=txt.split(); fr=F(LORA,66,'Medium'); fi=F(LORAI,70,'Medium Italic'); lay=Image.new('RGBA',(OW,420),(0,0,0,0)); d=ImageDraw.Draw(lay)
    toks=[]; ac=False
    for w in words:
        a=False
        if w.startswith('*'): ac=True
        a=ac;
        if w.endswith('*') or w.rstrip('.,:?!').endswith('*'): ac=False
        toks.append((w.replace('*',''),a))
    lines=[[]]; maxw=860
    wd=lambda t,a:d.textlength(t+' ',font=fi if a else fr)
    for i,(w,a) in enumerate(toks):
        if sum(wd(x_,y_) for x_,y_,_ in lines[-1])+wd(w,a)>maxw and lines[-1]: lines.append([])
        lines[-1].append((w,a,i))
    y=40
    for ln in lines:
        tw=sum(wd(x,y_) for x,y_,_ in ln); x=OW/2-tw/2
        for (w,a,i) in ln:
            if i<nwords: d.text((x,y),w,font=fi if a else fr,fill=(acc if a else (255,255,255))+(255,),anchor='lm')
            x+=wd(w,a)
        y+=88
    _cap[k]=(shadowed(lay),0,1230-(len(lines)-2)*0); return _cap[k]
def hud(out,l,u,t):
    txt,env,place,tm,g0,g1,key,ov,npc=L[l]; g=g0+(g1-g0)*ease(u); gi=int(round(g))
    lay=Image.new('RGBA',(OW,620),(0,0,0,0)); d=ImageDraw.Draw(lay)
    if HUDC: return hud_custom(out,lay,d,l,gi,place,tm)
    def sp(x,y,s,f,fill,anchor='mm',gap=3):
        w=sum(d.textlength(c,font=f)+gap for c in s)-gap; xx=x-w/2 if anchor=='mm' else x
        for c in s: d.text((xx,y),c,font=f,fill=fill,anchor='lm'); xx+=d.textlength(c,font=f)+gap
    sp(OW/2,92,place,F(POP,23),(255,255,255,215)); d.text((OW/2,140),tm,font=F(POPB,46),fill=(255,255,255,255),anchor='mm')
    col=RED if g<70 else ((250,170,60) if g>180 else (255,255,255)); sp(84,300,"BLOOD GLUCOSE",F(POP,23),(255,255,255,215),'l')
    d.text((84,378),str(gi),font=F(POPB,116),fill=col+(255,),anchor='lm'); wd=d.textlength(str(gi),font=F(POPB,116)); d.text((84+wd+14,398),"mg/dL",font=F(POP,28),fill=(255,255,255,215),anchor='lm')
    # bar: scale 40..300, in-range band 70..180
    bx0,bx1,by=84,520,466; x=lambda v:bx0+(bx1-bx0)*(min(300,max(40,v))-40)/260
    d.rectangle((bx0,by-2,bx1,by+2),fill=(255,255,255,70)); d.rectangle((x(70),by-4,x(180),by+4),fill=GREEN+(110,)); d.rectangle((x(g)-3,by-13,x(g)+3,by+13),fill=col+(255,))
    note="steady" if 70<=g<=180 else ("low · act now" if g<70 else "high")
    if key in('meter','meter_k','meter_p','meter_n'): note="reading from the meter"
    if l==0: note="a normal day"
    d.text((84,512),note,font=F(LORAI,26,'Italic'),fill=(255,255,255,200),anchor='lm')
    arr=shadowed(lay,5,.6); over(out,arr,0,0)
def hud_custom(out,lay,d,l,gi,place,tm):
    def sp(x,y,s,f,fill,anchor='mm',gap=3):
        w=sum(d.textlength(c,font=f)+gap for c in s)-gap; xx=x-w/2 if anchor=='mm' else x
        for c in s: d.text((xx,y),c,font=f,fill=fill,anchor='lm'); xx+=d.textlength(c,font=f)+gap
    sp(OW/2,92,place,F(POP,23),(255,255,255,215)); d.text((OW/2,140),tm,font=F(POPB,46),fill=(255,255,255,255),anchor='mm')
    sp(84,300,HUDC['label'],F(POP,23),(255,255,255,215),'l')
    d.text((84,378),str(gi),font=F(POPB,116),fill=(255,255,255,255),anchor='lm'); wd=d.textlength(str(gi),font=F(POPB,116))
    if HUDC.get('unit'): d.text((84+wd+14,398),HUDC['unit'],font=F(POP,28),fill=(255,255,255,215),anchor='lm')
    note=NOTE[l] or ("a normal day" if l==0 else HUDC.get('note',''))
    if note: d.text((84,470),note,font=F(LORAI,26,'Italic'),fill=(255,255,255,200),anchor='lm')
    over(out,shadowed(lay,5,.6),0,0)
def inset(out,kind,u,t):
    S=300; ss=2; im=Image.new('RGBA',(S*ss,S*ss),(0,0,0,0)); d=ImageDraw.Draw(im); c=S*ss/2
    d.ellipse((4,4,S*ss-4,S*ss-4),fill=(28,18,22,235),outline=RED+(255,),width=7)
    if kind=='inset_pancreas':
        d.rounded_rectangle((c-190,c-45,c+170,c+35),30,fill=(240,170,140,255)); d.rounded_rectangle((c+110,c-90,c+190,c+55),20,fill=(240,170,140,255))
        for i in range(7): xx=c-150+i*38; d.rectangle((xx,c-20,xx+22,c+4),fill=(250,214,90,255) if i%2 else (210,120,100,255))
        d.line((c-150,c-130,c+150,c+130),fill=RED+(255,),width=14); d.text((c,c+170),"NO INSULIN",font=F(POPB,40),fill=RED+(255,),anchor='mm')
    elif kind=='inset_cones':
        cols=((235,80,70),(90,205,110),(80,130,240)); names=('L','M','S')
        for i in range(3):
            cx=c-150+i*150; a=1.0 if i!=1 else (.35+.25*math.sin(t*5))
            col=tuple(int(v*a+30*(1-a)) for v in cols[i])+(255,)
            d.polygon([(cx,c-125),(cx-48,c+25),(cx+48,c+25)],fill=col); d.rounded_rectangle((cx-48,c+25,cx+48,c+58),12,fill=col)
            d.text((cx,c+110),names[i],font=F(POPB,40),fill=(255,255,255,235),anchor='mm')
        d.line((c-80,c-100,c+80,c+90),fill=RED+(255,),width=12); d.text((c,c+190),"CONE CELLS",font=F(POPB,38),fill=RED+(255,),anchor='mm')
    else:
        for i in range(6): d.rectangle((c-170+i*60,c+10,c-130+i*60,c+50),fill=(250,214,90,255))
        a=ease(u*1.4)
        for i in range(6):
            xx=c-150+i*56; yy=c-150+(c+10-(c-150)-42)*a*(.4+.1*(i%3))+(i%2)*10; d.rectangle((xx,yy,xx+30,yy+30),fill=(230,235,250,255),outline=(90,110,200,255),width=5)
        d.text((c,c+170),"IMMUNE ATTACK",font=F(POPB,36),fill=RED+(255,),anchor='mm')
    im=im.resize((S,S),Image.LANCZOS); sc=1+.04*math.sin(t*2)
    over(out,np.array(im),690,520)
def bars(out,kind,u,t):
    lay=Image.new('RGBA',(OW,260),(0,0,0,0)); d=ImageDraw.Draw(lay)
    if kind in('target1','target2'):
        lo,hi=(80,130) if kind=='target1' else (0,180); x0,x1=90,850; X=lambda v:x0+(x1-x0)*min(300,max(0,v))/300
        d.rounded_rectangle((x0,100,x1,128),14,fill=(255,255,255,60)); d.rounded_rectangle((X(lo) if lo else x0,100,X(hi),128),14,fill=GREEN+(235,))
        for v in (0,70,130,180,300): d.text((X(v),160),str(v),font=F(POP,24),fill=(255,255,255,200),anchor='mm')
        d.text((x0,50),("target before meals" if kind=='target1' else "target 2 hours after eating").upper(),font=F(POP,24),fill=(255,255,255,220),anchor='lm')
    else:
        x0,x1=90,850; w=(x1-x0)/24; p=ease(u*1.2)
        for i in range(24): d.rounded_rectangle((x0+i*w+2,95,x0+(i+1)*w-2,135),6,fill=GREEN+(235,) if i<16.8*p else (255,255,255,70))
        d.text((x0,50),"TIME IN RANGE",font=F(POP,24),fill=(255,255,255,220),anchor='lm'); d.text((x1,50),"about 70%" if kind=='bar70' else "16-17 h of 24",font=F(LORAI,34,'Italic'),fill=GREEN+(255,),anchor='rm')
        d.text((x0,168),"24 hours",font=F(POP,22),fill=(255,255,255,170),anchor='lm')
    over(out,shadowed(lay,5,.6),0,1500)
def countbig(out,u,t):
    lay=Image.new('RGBA',(OW,420),(0,0,0,0)); d=ImageDraw.Draw(lay); n=2.1*ease(u*1.6)
    d.text((OW/2,120),f"{n:.1f} million",font=F(LORA,150,'Bold'),fill=GOLD+(255,),anchor='mm'); d.text((OW/2,250),"people in the US with type 1 (CDC)",font=F(LORAI,44,'Italic'),fill=(255,255,255,235),anchor='mm')
    over(out,shadowed(lay,8,.75),0,560)
def oddsbig(out,u,t):
    lay=Image.new('RGBA',(OW,520),(0,0,0,0)); d=ImageDraw.Draw(lay); a=ease(u*1.8)
    fb=F(LORA,118,'Bold')
    for y,(n,w) in ((90,("1 in 12"," men")),(230,("1 in 200"," women"))):
        w1=d.textlength(n,font=fb); w2=d.textlength(w,font=fb); x0=OW/2-(w1+w2)/2
        d.text((x0,y),n,font=fb,fill=RED+(int(255*a),),anchor='lm'); d.text((x0+w1,y),w,font=fb,fill=(255,255,255,int(255*a)),anchor='lm')
    d.text((OW/2,360),"red-green type, Northern European ancestry (MedlinePlus)",font=F(LORAI,36,'Italic'),fill=(255,255,255,int(235*a)),anchor='mm')
    over(out,shadowed(lay,8,.75),0,520)
_PL={}
def plate_img(sim):
    if sim in _PL: return _PL[sim]
    S=640; rg=np.random.RandomState(7); img=Image.new('RGBA',(S,S),(0,0,0,0)); dd=ImageDraw.Draw(img)
    m=Image.new('L',(S,S),0); ImageDraw.Draw(m).text((S/2,S/2+10),"42",font=F(POPB,430),fill=255,anchor='mm'); m=np.array(m)
    A=[(232,118,74),(214,92,62),(240,150,96),(200,80,60)]; B=[(132,172,86),(160,186,98),(110,150,78),(176,190,110)]
    sp=27
    for gy in range(0,S,sp):
        for gx in range(0,S,sp):
            x=gx+sp/2+(gy//sp%2)*sp/2+rg.uniform(-5,5); y=gy+sp/2+rg.uniform(-5,5)
            if (x-S/2)**2+(y-S/2)**2>(S/2-14)**2: continue
            r=rg.uniform(8,12.5); inside=m[int(min(S-1,y)),int(min(S-1,x))]>128
            col=(A if inside else B)[rg.randint(4)]; dd.ellipse((x-r,y-r,x+r,y+r),fill=col+(255,))
    arr=np.array(img); rgb=arr[...,:3].copy()
    if sim: rgb=cvd_apply(rgb,'deut',1.)
    bg=np.zeros((S,S,3),'u1')+np.array((236,230,214),'u1'); al=arr[...,3:4]/255.
    full=np.dstack([np.clip(bg*(1-al)+rgb*al,0,255).astype('u1'),np.full((S,S),255,'u1')])
    circ=Image.new('L',(S,S),0); ImageDraw.Draw(circ).ellipse((6,6,S-6,S-6),fill=255); full[...,3]=np.array(circ)
    _PL[sim]=Image.fromarray(full); return _PL[sim]
def plate(out,kind,u,t,l):
    sim=(kind=='plate' and t>D[l]*.48); lay=Image.new('RGBA',(OW,860),(0,0,0,0)); d=ImageDraw.Draw(lay)
    p=plate_img(sim); lay.alpha_composite(p,((OW-640)//2,60))
    d.ellipse(((OW-640)//2-2,58,(OW+640)//2+2,702),outline=(255,255,255,200),width=5)
    lab=("RED-GREEN DEFICIENCY: ?" if sim else ("NORMAL VISION: 42" if kind=='plate' else "WHAT NUMBER DO YOU SEE?"))
    d.text((OW/2,775),lab,font=F(POPB,40),fill=(RED if sim else (255,255,255))+(255,),anchor='mm')
    over(out,shadowed(lay,8,.7),0,250)
def bigcard(out,l,u):
    b=BIG[l]; lay=Image.new('RGBA',(OW,420),(0,0,0,0)); d=ImageDraw.Draw(lay); a=ease(u*1.8)
    d.text((OW/2,110),b['l1'],font=F(LORA,170,'Bold'),fill=RED+(int(255*a),),anchor='mm')
    d.text((OW/2,250),b['l2'],font=F(LORAI,46,'Italic'),fill=(255,255,255,int(235*a)),anchor='mm')
    over(out,shadowed(lay,8,.75),0,540)
def endnote(out):
    lay=Image.new('RGBA',(OW,200),(0,0,0,0)); d=ImageDraw.Draw(lay)
    e1,e2=((ENDN or {}).get("l1","Example day · educational, not medical advice"),(ENDN or {}).get("l2","Sources: CDC · NIDDK · ADA")); d.text((OW/2,50),e1,font=F(POP,28),fill=(255,255,255,235),anchor='mm'); d.text((OW/2,100),e2,font=F(POP,28),fill=(255,255,255,235),anchor='mm')
    over(out,shadowed(lay,5,.7),0,1480)
def bubble(out,text,x,y):
    f=F(POP,34); im=Image.new('RGBA',(10,10)); w=int(ImageDraw.Draw(im).textlength(text,font=f))+60; h=84
    lay=Image.new('RGBA',(w+10,h+30),(0,0,0,0)); d=ImageDraw.Draw(lay); d.rounded_rectangle((2,2,w,h),34,fill=(250,248,244,245)); d.polygon([(w//2-14,h-2),(w//2+14,h-2),(w//2,h+22)],fill=(250,248,244,245))
    d.text((w//2,h//2+1),text,font=f,fill=(30,26,28,255),anchor='mm'); over(out,shadowed(lay,6,.5),int(x-w/2),int(y))

# ---------- frame ----------
_yy=np.linspace(0,1,OH)[:,None,None].astype('f4')
GRAD=1-.62*np.clip((_yy-.5)/.28,0,1)**1.4-.0
GRAD=np.minimum(GRAD,1)
_R=None
def frame(l,k):
    global _R
    if _R is None: _R=Renderer(RW,RH)
    t=k/30; u=t/D[l]; s=shot(l,u,t); wsc,env,tint=world(s['env']); env=dict(env)
    dyn=Scene(); skin=SK['me']; sleeve=(150,70,60) if s['env'].startswith('kit') else ((70,100,140) if 'bed' not in s['env'] else (200,200,205))
    view,f=fps_view(s['eye'],s['yaw'],s['pit'],s['roll']); Mc=cam_world(view); eye=np.array(s['eye'],'f4')
    # clock on nightstand
    if s['env'].startswith('bed'):
        tm=("6:45" ); dyn.quad((.936,.705,1.62),(0,0,1),(0,1,0),.18,.08,clock_tex(tm),em=1.25)
        if s['env']=='bed_n': pass
    # viewmodel light so hands read well
    dyn.light(tuple(eye+f*.25+np.array([0,.25,0],'f4')),(.22,.17,.12) if s['env']!='bed_n' else (.14,.14,.22),1.3)
    hands(dyn,Mc,s['pose'],s.get('pu',u),t,s['tr'],skin,sleeve,val=s['val'],warn=s['warn'])
    # player torso for looking down
    if s['pose'] in('pen','meter_k','fork') and s['env'].startswith('kit'):
        dyn.box((0,.92,.75),(.5,.7,.24),sleeve)
    if L[l][6]=='traffic':
        dyn.box((.45,1.3,-6.5),(.14,2.6,.14),(70,72,80)); dyn.box((.45,2.2,-6.5),(.5,1.3,.34),(36,36,40))
        green=u>.5
        for j,(y,c1) in enumerate(((2.6,(255,50,40)),(2.2,(255,190,40)),(1.8,(60,230,110)))):
            on=(j==0 and not green) or (j==2 and green); dyn.box((.45,y,-6.34),(.26,.26,.06),c1 if on else (50,40,40),em=1.6 if on else 0.)
    for (who,pos,yaw) in s['npc']:
        sk=SK[who]; sh=(200,80,70) if who=='mom' else (60,140,170); mouth=.7 if (L[l][8] and .6<t<2.6 and int(t*5)%2==0) else 0
        person(dyn,(pos[0],pos[1],pos[2]),yaw,skin=sk,shirt=sh,pants=(60,60,90) if who=='friend' else (110,90,120),hair=(30,20,16),mouth=mouth,bob=.01*math.sin(t*2),hairstyle=1 if who=='mom' else 0)
    if s['env']=='bed_m' and L[l][6] in('wake','nightstand','alarm','meter'): pass
    rgb,z=_R.render([wsc,dyn],view,s['fov'],env)
    sky=sky_img(RW,RH) if s['env'].startswith('park') else None
    out=post(rgb,z,s['focus'],s['ap'],bloom=.45,tint=tint,vig=s['vig'],grain=.022,sky=sky,frame=k,blur_all=max(s['lid']*.9,s['blur']),sat=s['sat'])
    cm=CVD[l]
    if cm:
        if l==0: mm=ease((t-2.0)/.8)
        elif l>0 and CVD[l-1]==cm: mm=1.
        else: mm=ease((t-.5)/.7)
        out=cvd_apply(out,cm,mm)
    if s['lid']>0: out=(out.astype('f4')*(1-.96*min(1,s['lid']))).astype('u1')
    out=cv2.resize(out,(OW,OH),interpolation=cv2.INTER_CUBIC)
    out=(out.astype('f4')*GRAD).astype('u1')
    # transition: open eyes at scene start
    if k<8 and l>0: out=(out.astype('f4')*(.35+.65*ease(k/8))).astype('u1')
    # overlays
    if l!=0 or t>.35: hud(out,l,u,t)
    ov=L[l][7]
    if ov and ov.startswith('inset') and t>.5: inset(out,ov,u,t)
    if ov in('target1','target2','bar70','bar24'): bars(out,ov,u,t)
    if ov=='count': countbig(out,u,t)
    if ov=='odds': oddsbig(out,u,t)
    if ov=='big': bigcard(out,l,u)
    if ov in('plate','plate_n'): plate(out,ov,u,t,l)
    if ov=='end': endnote(out)
    nw=len(L[l][0].replace('|',' ').split()); st=[.4+i*.2 for i in range(nw)] if l else [1.1,1.1,1.1,1.1,1.1,1.5,1.5,1.5,1.5,1.5,1.5,1.5]
    if l==0:
        if t>3.0*0+1.2: c,x,y=caption(0,nw); over(out,c,0,y) if True else None
    else:
        n=sum(1 for q in st if t>=q)
        if n>0: c,x,y=caption(l,n); over(out,c,0,y)
    if L[l][8] and 0.9<t<min(D[l]-.3,3.2): bubble(out,L[l][8],760,880)
    return out
def render_scene(l):
    out=f'{OUT}/s{l:02d}.mp4'; tmp=f'{OUT}/tmp{l:02d}.mp4'
    ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{OW}x{OH}','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',tmp],stdin=subprocess.PIPE)
    for k in range(FR[l]): ff.stdin.write(frame(l,k).tobytes())
    ff.stdin.close(); ff.wait()
    if ff.returncode==0: os.replace(tmp,out)
    return l
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    if sys.argv[1]=='preview':
        pts=[tuple(map(float,a.split(':'))) for a in sys.argv[2:]]
        ims=[Image.fromarray(frame(int(l),int(t*30))).resize((360,640)) for l,t in pts]
        c=Image.new('RGB',(360*len(ims),640)); [c.paste(im,(i*360,0)) for i,im in enumerate(ims)]; c.save(f'{OUT}/prev.png'); print('total',TOTAL)
    elif sys.argv[1]=='render':
        ids=[int(x) for x in sys.argv[2:]] or range(len(L))
        with Pool(max(1,int(os.environ.get('WORKERS',min(2,os.cpu_count() or 1))))) as p: print(p.map(render_scene,ids))
