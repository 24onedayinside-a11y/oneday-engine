import numpy as np, math, random
from PIL import Image, ImageDraw, ImageFont
from e3 import *

FM='fonts/DejaVuSansMono-Bold.ttf'
FP='fonts/Poppins-Bold.ttf'
def font(p,s): return ImageFont.truetype(p,s)
def fps_view(eye,yaw,pitch=0,roll=0):
    f=np.array([math.sin(yaw)*math.cos(pitch),math.sin(pitch),-math.cos(yaw)*math.cos(pitch)],'f4')
    up=np.array([0,1,0],'f4')
    if roll:
        # rotate up about f by roll (rodrigues)
        k=f; c,s=math.cos(roll),math.sin(roll); up=up*c+np.cross(k,up)*s+k*np.dot(k,up)*(1-c)
    return lookat(eye,np.array(eye,'f4')+f,up),f
def cam_world(view): return np.linalg.inv(view).astype('f4')   # camera->world (camera looks down -Z, +X right, +Y up)

def screen_tex(text,sub=None,bg=(12,30,20),fg=(120,255,160),size=(256,160),fs=96,small=None):
    im=Image.new('RGBA',size,bg+(255,)); d=ImageDraw.Draw(im)
    f=font(FM,fs); w=d.textlength(text,font=f); d.text(((size[0]-w)/2,size[1]*.12),text,font=f,fill=fg)
    if sub: f2=font(FP,int(fs*.30)); w=d.textlength(sub,font=f2); d.text(((size[0]-w)/2,size[1]*.74),sub,font=f2,fill=fg)
    return im
def clock_tex(text,fg=(255,70,50)):
    im=Image.new('RGBA',(256,112),(14,4,4,255)); d=ImageDraw.Draw(im); f=font(FM,92); w=d.textlength(text,font=f)
    d.text(((256-w)/2,6),text,font=f,fill=fg); return im
_plain={}
def plain(col):
    if col not in _plain: _plain[col]=Image.new('RGBA',(8,8),col+(255,))
    return _plain[col]
def poster(title,c1,c2,seed=0):
    r=random.Random(seed); im=Image.new('RGBA',(200,280),c1+(255,)); d=ImageDraw.Draw(im)
    d.ellipse((40,60,160,180),fill=c2+(255,)); d.rectangle((0,200,200,280),fill=tuple(int(x*.5) for x in c1)+(255,))
    d.text((14,226),title,font=font(FP,26),fill=(255,240,220,255)); return im

HAIR=(40,28,22); SKIN=(205,150,115)
def hand(sc,M,skin=SKIN,curl=0.,thumb=0.,pen=False,sleeve=(70,90,150),flip=1):
    """right-hand model in local space: palm centered at origin, fingers along -Z, forearm along +Z (toward elbow)."""
    sc.box((0,0,0),(.085,.028,.09),skin,M=M)
    for i,x in enumerate((-.032,-.011,.011,.032)):
        L=(.075,.085,.08,.065)[i]; cu=curl
        sc.box((x*flip,-.004-.02*cu,-.045-L/2*(1-.5*cu)),(.019,.021,L*(1-.35*cu)),skin,M=M,R=rx(-.9*cu*1.0))
        if cu>.3: sc.box((x*flip,-.04*cu-.012,-.05-.02),(.019,.02,.04),skin,M=M)
    sc.box((.05*flip,-.004,-.018-.02*thumb),(.022,.022,.07),skin,M=M,R=ry(.55*flip*(1-.6*thumb)))
    sc.box((0,.004,.22),(.065,.055,.34),skin,M=M)
    sc.box((0,.01,.46),(.085,.075,.34),sleeve,M=M)
def room_walls(sc,x0,x1,z0,z1,h,wall,floor_a,floor_b,ceil=(238,232,222),holes=None):
    w=.08
    # floor boards
    z=z0
    i=0
    while z<z1:
        sc.box(((x0+x1)/2,-.02,z+.09),(x1-x0,.04,.18),floor_a if i%2==0 else floor_b); z+=.18; i+=1
    sc.box(((x0+x1)/2,h+.02,(z0+z1)/2),(x1-x0,.04,z1-z0),ceil)
    sc.box(((x0+x1)/2,h/2,z0-w/2),(x1-x0+.2,h,w),wall)                  # back (-z)
    sc.box(((x0+x1)/2,h/2,z1+w/2),(x1-x0+.2,h,w),wall)                  # +z
    sc.box((x0-w/2,h/2,(z0+z1)/2),(w,h,z1-z0),wall)                     # -x
    if holes:
        (hz0,hz1,hy0,hy1)=holes
        sc.box((x1+w/2,hy0/2,(z0+z1)/2),(w,hy0,z1-z0),wall); sc.box((x1+w/2,(hy1+h)/2,(z0+z1)/2),(w,h-hy1,z1-z0),wall)
        sc.box((x1+w/2,(hy0+hy1)/2,(z0+hz0)/2),(w,hy1-hy0,hz0-z0),wall); sc.box((x1+w/2,(hy0+hy1)/2,(hz1+z1)/2),(w,hy1-hy0,z1-hz1),wall)
    else: sc.box((x1+w/2,h/2,(z0+z1)/2),(w,h,z1-z0),wall)                     # +x
    bb=tuple(int(c*.92) for c in ceil)
    for (c,s) in (((x0+.02,.06,(z0+z1)/2),(.04,.12,z1-z0)),((x1-.02,.06,(z0+z1)/2),(.04,.12,z1-z0)),(((x0+x1)/2,.06,z0+.02),(x1-x0,.12,.04)),(((x0+x1)/2,.06,z1-.02),(x1-x0,.12,.04))):
        sc.box(c,s,bb)
def window_x(sc,x,zc,yc,w,h,col=(255,244,214),frame=(240,236,228)):
    sc.box((x-.03,yc,zc),(.02,h,w),col,em=1.4)
    for (dy,dz,sy,sz) in ((h/2,0,.06,w+.1),(-h/2,0,.06,w+.1),(0,w/2,h+.06,.06),(0,-w/2,h+.06,.06),(0,0,h,.04),(0,0,.04,w)):
        sc.box((x-.05,yc+dy,zc+dz),(.07,sy,sz),frame)

def bedroom(morning=True):
    sc=Scene(); x0,x1,z0,z1,h=-2.3,2.3,-2.6,2.6,2.7
    wall=(214,178,142) if morning else (120,110,140)
    room_walls(sc,x0,x1,z0,z1,h,wall,(128,84,52),(118,76,46),holes=(-.55,.95,.85,2.05))
    # +x wall has window opening: draw window glow in front
    window_x(sc,x1+.02,.2,1.45,1.5,1.2,col=(255,236,190) if morning else (60,80,150))
    # curtains
    for dz in (-.9,1.3): sc.box((x1-.12,1.4,.2+dz*.62),(.1,1.8,.4),(190,90,80) if morning else (90,70,110))
    # bed (head at +z, player looks toward -z)
    sc.box((0,.18,1.3),(1.5,.3,2.5),(110,70,45)); sc.box((0,.20,2.55),(1.6,1.1,.1),(100,62,40))
    sc.box((0,.42,1.3),(1.42,.2,2.4),(196,184,168))
    sc.box((0,.55,.55),(1.44,.14,1.5),(52,96,110)); sc.box((0,.63,.55),(1.46,.04,1.5),(60,110,124))
    sc.box((0,.58,-.18),(1.44,.2,.16),(205,194,178))
    for px in (-.38,.38): sc.box((px,.60,2.05),(.62,.14,.4),(222,214,202),R=rx(-.08))
    # nightstand right of bed
    sc.box((1.12,.3,1.7),(.5,.6,.5),(120,78,50)); sc.box((1.12,.62,1.7),(.54,.04,.54),(135,90,58))
    sc.box((.87,.42,1.7),(.01,.01,.46),(60,40,28))
    # lamp
    sc.box((1.25,.8,1.85),(.07,.3,.07),(210,190,150)); sc.box((1.25,1.05,1.85),(.28,.22,.28),(255,222,160),em=.9 if not morning else .3)
    sc.light((1.2,1.0,1.75),(1.0,.62,.3) if not morning else (.35,.22,.1),3.2)
    # alarm clock (quad display)
    sc.box((1.0,.69,1.62),(.12,.1,.2),(40,40,46))
    # glucometer
    sc.box((.98,.67,1.88),(.075,.02,.12),(235,235,240));
    # water glass
    sc.box((1.3,.7,1.55),(.07,.12,.07),(180,220,240))
    # wardrobe on -x
    sc.box((-1.95,1.2,1.0),(.6,2.4,1.5),(150,110,76)); sc.box((-1.64,1.2,.55),(.02,2.2,.02),(90,60,40)); sc.box((-1.64,1.2,1.45),(.02,2.2,.02),(90,60,40))
    # desk at -z
    sc.box((0,.72,-2.25),(1.7,.06,.7),(170,120,80));
    for dx in (-.8,.8): sc.box((dx,.36,-2.25),(.06,.72,.6),(140,96,64))
    sc.box((0,1.0,-2.4),(.7,.42,.04),(18,22,30)); sc.box((0,.84,-2.4),(.06,.2,.06),(50,50,56))
    sc.quad((0,1.0,-2.375),(1,0,0),(0,1,0),.66,.38,screen_tex('',bg=(30,60,110),size=(256,150)),em=.9)
    sc.box((.05,.76,-2.1),(.45,.015,.16),(30,32,38))
    # shelf with books
    sc.box((-1.0,1.7,-2.52),(1.2,.04,.22),(130,90,58))
    r=random.Random(3); xx=-1.55
    cols=[(190,60,60),(70,120,190),(230,190,80),(80,160,110),(170,90,170),(240,130,60)]
    while xx<-.5: w=r.uniform(.04,.08); hh=r.uniform(.2,.32); sc.box((xx+w/2,1.72+hh/2,-2.5),(w,hh,.16),r.choice(cols)); xx+=w+.005
    # posters
    sc.quad((1.0,1.6,-2.54),(1,0,0),(0,1,0),.55,.75,poster('BEARS',(210,80,60),(240,190,90),1),em=.55)
    sc.quad((1.6,1.55,-2.54),(1,0,0),(0,1,0),.45,.6,poster('MIDNIGHT',(50,60,120),(240,160,90),2),em=.5)
    # rug
    sc.box((0,.012,-.2),(2.2,.02,1.6),(180,80,70)); sc.box((0,.022,-.2),(1.9,.02,1.3),(220,170,100))
    # plant
    sc.box((1.85,.2,-2.2),(.3,.4,.3),(190,110,80)); sc.box((1.85,.65,-2.2),(.5,.5,.5),(70,150,80)); sc.box((1.85,.95,-2.2),(.32,.3,.32),(90,180,95))
    # chair + clothes
    sc.box((-1.2,.45,-1.9),(.45,.06,.45),(60,60,70)); sc.box((-1.2,.75,-2.1),(.45,.6,.05),(60,60,70))
    # ceiling lamp
    sc.box((0,2.55,0),(.02,.3,.02),(60,60,60)); sc.box((0,2.35,0),(.4,.14,.4),(250,240,220),em=.3)
    env=dict(sun_dir=(1.0,.55,.25),sun_col=(2.4,1.7,1.0) if morning else (.18,.24,.5),sky=(.34,.26,.2) if morning else (.06,.07,.14),ground=(.12,.08,.06) if morning else (.03,.03,.06),
             fog=(.2,.13,.1) if morning else (.03,.03,.07),fog_d=.02,exp=1.0 if morning else 1.15,sh_ctr=(0,1,0),sh_rad=4.2)
    sc.light((0,2.3,0),(.5,.4,.28) if morning else (.1,.1,.2),6)
    return sc,env

# ---------------- people ----------------
def person(sc,pos,yaw,skin=SKIN,shirt=(190,60,60),pants=(50,60,90),hair=HAIR,mouth=0.,arm_r=0.,arm_l=0.,bob=0.,look=0.,hairstyle=0,sleeve=None,cup=None):
    M=mat(ry(yaw),(pos[0],pos[1]+bob,pos[2]))
    sc.box((-.11,.4,0),(.17,.8,.2),pants,M=M); sc.box((.11,.4,0),(.17,.8,.2),pants,M=M)
    sc.box((-.11,.05,.04),(.18,.1,.3),(40,34,32),M=M); sc.box((.11,.05,.04),(.18,.1,.3),(40,34,32),M=M)
    sc.box((0,1.1,0),(.46,.6,.26),shirt,M=M)
    for sx,ar in ((-1,arm_l),(1,arm_r)):
        Ra=rx(-ar*1.5)
        sc.box((sx*.31,1.12-.0,0),(.14,.58,.15),shirt if sleeve is None else sleeve,M=M@mat(Ra,(0,0,0))@mat(None,(0,0,0)),R=None) if False else None
        # arm pivots at shoulder (sx*.31,1.38,0): hanging down along -y
        P=M@mat(Ra,(sx*.31,1.38,0))
        sc.box((0,-.22,0),(.14,.44,.15),shirt,M=P); sc.box((0,-.5,0),(.12,.16,.13),skin,M=P)
    H=M@mat(ry(look),(0,1.62,0))
    sc.box((0,0,0),(.34,.34,.32),skin,M=H)
    sc.box((0,.17,-.0),(.36,.08,.34),hair,M=H); sc.box((0,.04,-.17),(.36,.3,.04),hair,M=H) if hairstyle==1 else None
    for ex in (-.075,.075):
        sc.box((ex,.03,.162),(.07,.06,.01),(250,250,250),M=H); sc.box((ex,.03,.168),(.035,.05,.01),(30,24,22),M=H)
        sc.box((ex,.09,.164),(.08,.018,.01),(40,28,22),M=H)
    sc.box((0,-.02,.17),(.04,.06,.03),tuple(int(c*.92) for c in skin),M=H)
    sc.box((0,-.1,.165),(.1,.012+.05*mouth,.01),(120,50,50) if mouth>.1 else (150,70,60),M=H)
    return M

# ---------------- kitchen ----------------
def kitchen(evening=False):
    sc=Scene(); x0,x1,z0,z1,h=-2.2,2.2,-2.4,2.4,2.7
    wall=(226,205,170) if not evening else (200,150,120)
    room_walls(sc,x0,x1,z0,z1,h,wall,(205,190,160),(190,172,140),holes=(-.5,.9,.9,2.0) if not evening else None)
    window_x(sc,x1+.02,.2,1.45,1.4,1.1,col=(255,240,200) if not evening else (200,110,70))
    # counters along -z wall
    sc.box((0,.45,z0+.35),(3.2,.9,.62),(176,120,80)); sc.box((0,.92,z0+.35),(3.3,.05,.66),(236,232,224))
    for xx in (-1.2,-.4,.4,1.2): sc.box((xx,.45,z0+.04),(.7,.78,.02),(150,96,62))
    sc.box((0,1.95,z0+.2),(3.2,.7,.34),(176,120,80))
    for xx in (-1.2,-.4,.4,1.2): sc.box((xx,1.95,z0+.025),(.7,.62,.02),(150,96,62))
    sc.box((-.2,.96,z0+.38),(.55,.04,.4),(120,130,140)); sc.box((-.2,.97,z0+.38),(.4,.02,.28),(60,64,70))   # sink
    sc.box((1.0,.96,z0+.35),(.5,.04,.5),(40,40,44))  # stove
    for dx in (-.12,.12):
        for dz in (-.12,.12): sc.box((1.0+dx,.99,z0+.35+dz),(.14,.015,.14),(200,70,50),em=.2)
    sc.box((-1.9,.95,z0+.5),(.7,1.9,.7),(226,226,232)); sc.box((-1.9,1.3,z0+.14),(.02,1.0,.02),(130,130,136))
    sc.box((.2,1.02,z0+.28),(.14,.18,.14),(200,90,80)); sc.box((-.7,1.0,z0+.3),(.3,.06,.3),(230,200,120))
    # table (player sits at +z side facing -z... we place table in front of camera)
    tz=-.3
    sc.box((0,.74,tz),(1.5,.06,.9),(190,140,96))
    for dx in (-.68,.68):
        for dz in (-.38,.38): sc.box((dx,.36,tz+dz),(.07,.72,.07),(150,104,68))
    # plates & food
    sc.box((0,.78,tz+.22),(.3,.02,.3),(250,246,240)); sc.box((.0,.8,tz+.22),(.2,.03,.18),(240,200,90))
    sc.box((.4,.78,tz+.15),(.1,.12,.1),(180,220,240)); sc.box((-.4,.8,tz+.2),(.24,.05,.2),(230,170,90))
    sc.box((0,.78,tz-.22),(.3,.02,.3),(250,246,240))
    # chair opposite
    sc.box((0,.5,tz-.75),(.5,.06,.5),(120,84,58)); sc.box((0,.82,tz-1.0),(.5,.7,.05),(120,84,58))
    # pendant lamp
    sc.box((0,2.35,tz),(.02,.7,.02),(40,40,40)); sc.box((0,2.0,tz),(.46,.2,.46),(250,210,140),em=.8)
    sc.light((0,1.9,tz),(1.0,.72,.4) if not evening else (1.2,.6,.28),4.2)
    sc.quad((-.2,1.5,z0+.02),(1,0,0),(0,1,0),.5,.5,clock_tex('9:30',(40,40,40)).convert('RGBA'),em=.0) if False else None
    # fruit bowl, calendar
    sc.quad((1.5,1.55,z0+.02),(1,0,0),(0,1,0),.4,.52,poster('JUNE',(230,226,214),(200,90,80),4),em=.45)
    env=dict(sun_dir=(1,.55,.2),sun_col=(1.6,1.1,.6) if not evening else (1.3,.55,.25),sky=(.3,.24,.2) if not evening else (.22,.14,.12),ground=(.1,.08,.06),
             fog=(.2,.14,.1),fog_d=.02,exp=.85 if not evening else .9,sh_ctr=(0,1,0),sh_rad=4.0)
    return sc,env

# ---------------- park ----------------
def park(low=False):
    sc=Scene(); r=random.Random(11)
    sc.box((0,-.3,0),(80,.6,80),(104,150,70))
    sc.box((0,-.005,0),(2.0,.02,60),(176,150,112))
    for i in range(70):
        x=r.choice([-1,1])*r.uniform(1.6,9); z=r.uniform(-24,6)
        if abs(x)<1.7: continue
        hgt=r.uniform(2.2,3.6); sc.box((x,hgt/2,z),(.32,hgt,.32),(110,76,50))
        for j in range(4):
            w=r.uniform(1.3,2.4)*(1-j*.18); sc.box((x+r.uniform(-.2,.2),hgt+j*.7-.1,z+r.uniform(-.2,.2)),(w,.8,w),(r.randint(60,95),r.randint(135,170),r.randint(60,85)))
    # bench left
    sc.box((-1.8,.45,-3.0),(.5,.06,1.6),(150,100,66)); sc.box((-2.05,.8,-3.0),(.06,.7,1.6),(150,100,66))
    for z in (-3.7,-2.3): sc.box((-1.8,.22,z),(.46,.44,.08),(60,60,66))
    sc.box((2.4,.5,-8),(.5,1.0,.5),(110,110,120)); sc.box((2.4,1.1,-8),(.3,.3,.3),(255,240,180),em=1.)
    env=dict(sun_dir=(-.5,.8,.3),sun_col=(1.7,1.4,1.0) if not low else (1.0,1.0,1.1),sky=(.5,.62,.8),ground=(.2,.24,.14),fog=(.7,.78,.88),fog_d=.035,exp=.95,sh_ctr=(0,1,-4),sh_rad=9.)
    return sc,env
