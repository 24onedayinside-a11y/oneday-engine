"""e3: GPU-less (llvmpipe/EGL) soft-voxel renderer. Boxes with bevel, sun shadow map, point lights,
textured quads (emissive screens), then OpenCV post: DOF, bloom, grade, vignette, grain."""
import numpy as np, moderngl, cv2, math

# ---------- math ----------
def persp(fovy, asp, n, f):
    t = 1/math.tan(math.radians(fovy)/2)
    M = np.zeros((4,4), 'f4'); M[0,0]=t/asp; M[1,1]=t; M[2,2]=(f+n)/(n-f); M[2,3]=2*f*n/(n-f); M[3,2]=-1
    return M
def ortho(r, n, f):
    M = np.eye(4,dtype='f4'); M[0,0]=1/r; M[1,1]=1/r; M[2,2]=-2/(f-n); M[2,3]=-(f+n)/(f-n); return M
def lookat(eye, tgt, up=(0,1,0)):
    eye=np.array(eye,'f4'); f=np.array(tgt,'f4')-eye; f/=np.linalg.norm(f)
    s=np.cross(f,np.array(up,'f4')); s/=np.linalg.norm(s); u=np.cross(s,f)
    M=np.eye(4,dtype='f4'); M[0,:3]=s; M[1,:3]=u; M[2,:3]=-f
    M[:3,3]=-M[:3,:3]@eye; return M
def rx(a): c,s=math.cos(a),math.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]],'f4')
def ry(a): c,s=math.cos(a),math.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]],'f4')
def rz(a): c,s=math.cos(a),math.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]],'f4')
def rot(x=0,y=0,z=0): return ry(y)@rx(x)@rz(z)
def mat(R=None,t=(0,0,0)):
    M=np.eye(4,dtype='f4');
    if R is not None: M[:3,:3]=R
    M[:3,3]=t; return M
def ease(x): x=min(1,max(0,x)); return x*x*(3-2*x)
def lerp(a,b,t): return a+(b-a)*t

# ---------- geometry ----------
_P=[];_N=[];_L=[]
for ax in range(3):
    for sg in (-1,1):
        n=np.zeros(3);n[ax]=sg
        a1,a2=[i for i in range(3) if i!=ax]
        for (u,v) in ((-1,-1),(1,-1),(1,1),(-1,1)):
            p=np.zeros(3);p[ax]=.5*sg;p[a1]=.5*u;p[a2]=.5*v*sg;_P.append(p);_N.append(n)
CP=np.array(_P,'f4'); CN=np.array(_N,'f4')
_I=[]
for f in range(6): b=f*4; _I+= [b,b+1,b+2,b,b+2,b+3]
CI=np.array(_I,'u4')

class Scene:
    def __init__(s): s.c=[];s.s=[];s.col=[];s.em=[];s.R=[]; s.quads=[]; s.lights=[]
    def box(s,c,sz,col,em=0.0,R=None,M=None):
        c=np.array(c,'f4'); R0=np.eye(3,dtype='f4') if R is None else R
        if M is not None: c=M[:3,:3]@c+M[:3,3]; R0=M[:3,:3]@R0
        s.c.append(c); s.s.append(sz); s.col.append(col); s.em.append(em); s.R.append(R0)
    def quad(s,c,right,up,w,h,img,em=1.0,M=None):
        c=np.array(c,'f4'); right=np.array(right,'f4'); up=np.array(up,'f4')
        if M is not None: c=M[:3,:3]@c+M[:3,3]; right=M[:3,:3]@right; up=M[:3,:3]@up
        s.quads.append((c,right,up,w,h,img,em))
    def light(s,pos,col,r): s.lights.append((pos,col,r))
    def extend(s,o):
        s.c+=o.c;s.s+=o.s;s.col+=o.col;s.em+=o.em;s.R+=o.R;s.quads+=o.quads;s.lights+=o.lights
    def arrays(s):
        N=len(s.c)
        if N==0: return np.zeros((0,16),'f4'),np.zeros(0,'u4')
        c=np.array(s.c,'f4'); sz=np.array(s.s,'f4'); col=np.array(s.col,'f4')/255; em=np.array(s.em,'f4'); R=np.array(s.R,'f4')
        loc=CP[None]*sz[:,None,:]                       # (N,24,3)
        pos=np.einsum('nij,nkj->nki',R,loc)+c[:,None,:]
        nrm=np.einsum('nij,kj->nki',R,CN)
        V=np.zeros((N,24,16),'f4')
        V[...,0:3]=pos;V[...,3:6]=nrm;V[...,6:9]=col[:,None,:];V[...,9]=em[:,None];V[...,10:13]=loc;V[...,13:16]=(sz/2)[:,None,:]
        idx=(CI[None]+(np.arange(N,dtype='u4')*24)[:,None]).reshape(-1)
        return V.reshape(-1,16),idx

VS="""#version 330
uniform mat4 uVP; in vec3 in_pos,in_nrm,in_col,in_loc,in_half; in float in_em;
out vec3 vPos,vNrm,vCol,vLoc,vHalf; out float vEm;
void main(){vPos=in_pos;vNrm=in_nrm;vCol=in_col;vLoc=in_loc;vHalf=in_half;vEm=in_em;gl_Position=uVP*vec4(in_pos,1.);}"""
FS="""#version 330
uniform vec3 uSunDir,uSunCol,uSky,uGround,uFog,uEye; uniform float uFogD,uExp,uSpec;
uniform vec3 uPLp[6],uPLc[6]; uniform float uPLr[6]; uniform int uPLn;
uniform sampler2D uShadow; uniform mat4 uLVP; uniform int uShOn;
in vec3 vPos,vNrm,vCol,vLoc,vHalf; in float vEm; out vec4 o;
vec3 aces(vec3 c){return clamp((c*(2.51*c+.03))/(c*(2.43*c+.59)+.14),0.,1.);}
void main(){
 vec3 N=normalize(vNrm); vec3 alb=pow(vCol,vec3(2.2));
 vec3 d=vHalf-abs(vLoc); float mn=min(d.x,min(d.y,d.z)), mx=max(d.x,max(d.y,d.z)); float e=d.x+d.y+d.z-mn-mx;
 float b=smoothstep(0.,.03,e); alb*=.80+.20*b;
 float ao=mix(.55,1.,smoothstep(0.,.7,vPos.y)); ao*=mix(.8,1.,smoothstep(0.,.05,e)*0+b);
 vec3 hemi=mix(uGround,uSky,N.y*.5+.5)*ao;
 vec3 L=normalize(uSunDir); float nl=max(dot(N,L),0.);
 float sh=1.;
 if(uShOn==1){vec4 lp=uLVP*vec4(vPos+N*.02,1.); vec3 pc=lp.xyz/lp.w*.5+.5;
  if(pc.x>0.&&pc.x<1.&&pc.y>0.&&pc.y<1.&&pc.z<1.){float s=0.; vec2 ts=1./vec2(textureSize(uShadow,0));
   for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){float dd=texture(uShadow,pc.xy+vec2(i,j)*ts*1.5).r; s+=(pc.z-.0015>dd)?0.:1.;} sh=s/9.;}}
 vec3 col=alb*(hemi+uSunCol*nl*sh);
 vec3 V=normalize(uEye-vPos); vec3 H=normalize(L+V); col+=uSunCol*pow(max(dot(N,H),0.),40.)*uSpec*sh*nl;
 for(int i=0;i<uPLn;i++){vec3 dv=uPLp[i]-vPos; float dist=length(dv); float at=clamp(1.-dist/uPLr[i],0.,1.); at*=at;
  float nd=max(dot(N,dv/dist),0.); col+=alb*uPLc[i]*nd*at*ao;}
 col+=alb*vEm*3.;
 float fd=1.-exp(-length(uEye-vPos)*uFogD); col=mix(col,pow(uFog,vec3(2.2)),fd);
 col*=uExp; o=vec4(pow(aces(col),vec3(1./2.2)),1.);}"""
QVS="""#version 330
uniform mat4 uVP; in vec3 in_pos; in vec2 in_uv; out vec2 vUV; void main(){vUV=in_uv;gl_Position=uVP*vec4(in_pos,1.);}"""
QFS="""#version 330
uniform sampler2D uTex; uniform float uEm,uExp; in vec2 vUV; out vec4 o;
vec3 aces(vec3 c){return clamp((c*(2.51*c+.03))/(c*(2.43*c+.59)+.14),0.,1.);}
void main(){vec4 t=texture(uTex,vUV); vec3 c=pow(t.rgb,vec3(2.2))*uEm*uExp; o=vec4(pow(aces(c),vec3(1./2.2)),1.);}"""

class Renderer:
    def __init__(s,W,H,sh=2048):
        s.W,s.H=W,H
        import os as _os; _bk=_os.environ.get('GL_BACKEND','egl'); s.ctx=ctx=moderngl.create_standalone_context(backend=_bk) if _bk!='auto' else moderngl.create_standalone_context()
        s.prog=ctx.program(vertex_shader=VS,fragment_shader=FS)
        s.qprog=ctx.program(vertex_shader=QVS,fragment_shader=QFS)
        s.col=ctx.texture((W,H),3,dtype='f1'); s.dep=ctx.depth_texture((W,H)); s.fbo=ctx.framebuffer([s.col],s.dep)
        s.shd=ctx.depth_texture((sh,sh)); s.shd.compare_func=''; s.shd.filter=(moderngl.NEAREST,moderngl.NEAREST)
        s.sfbo=ctx.framebuffer(depth_attachment=s.shd); s.sh=sh
        s.shprog=ctx.program(vertex_shader="#version 330\nuniform mat4 uVP; in vec3 in_pos; void main(){gl_Position=uVP*vec4(in_pos,1.);}",fragment_shader="#version 330\nvoid main(){}")
        s.near,s.far=.04,60.
        s.texc={}
    def _vao(s,sc):
        V,I=sc.arrays()
        if len(I)==0: return None,None,None
        vbo=s.ctx.buffer(V.tobytes()); ibo=s.ctx.buffer(I.tobytes())
        vao=s.ctx.vertex_array(s.prog,[(vbo,'3f 3f 3f 1f 3f 3f','in_pos','in_nrm','in_col','in_em','in_loc','in_half')],ibo)
        # shadow vao uses only pos (stride 16 floats)
        svao=s.ctx.vertex_array(s.shprog,[(vbo,'3f 13x4','in_pos')],ibo)
        return vao,svao,(vbo,ibo)
    def _tex(s,img):
        k=id(img)
        if k in s.texc: return s.texc[k]
        im=np.ascontiguousarray(np.asarray(img.convert('RGBA'))[::-1])
        t=s.ctx.texture(img.size,4,im.tobytes()); t.filter=(moderngl.LINEAR,moderngl.LINEAR); t.build_mipmaps(); t.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        s.texc[k]=(t,img); return s.texc[k]
    def render(s,scenes,view,fov,env,static_cache=None):
        """scenes: list of Scene (merged). env: dict of lighting params. returns rgb u8, linear depth"""
        ctx=s.ctx; sc=Scene()
        for x in scenes: sc.extend(x)
        vao,svao,bufs=s._vao(sc)
        P=persp(fov,s.W/s.H,s.near,s.far); VP=P@view
        # shadow
        sun=np.array(env['sun_dir'],'f4'); sun/=np.linalg.norm(sun)
        ctr=np.array(env.get('sh_ctr',(0,1,0)),'f4'); rad=env.get('sh_rad',6.)
        LV=lookat(ctr+sun*rad*2,ctr); LVP=ortho(rad,.1,rad*4)@LV
        shon=1 if env.get('shadow',True) else 0
        if shon and svao is not None:
            s.sfbo.use(); ctx.clear(depth=1.); ctx.enable(moderngl.DEPTH_TEST); s.shprog['uVP'].write(LVP.T.tobytes()); svao.render()
        s.fbo.use(); ctx.viewport=(0,0,s.W,s.H); ctx.clear(0,0,0,1,depth=1.); ctx.enable(moderngl.DEPTH_TEST)
        p=s.prog; eye=np.linalg.inv(view)[:3,3]
        def U(n,v):
            if n in p: p[n].value=v
        U('uEye',tuple(eye));U('uSunDir',tuple(sun));U('uSunCol',tuple(env['sun_col']));U('uSky',tuple(env['sky']));U('uGround',tuple(env['ground']))
        U('uFog',tuple(env['fog']));U('uFogD',env.get('fog_d',.03));U('uExp',env.get('exp',1.));U('uSpec',env.get('spec',.12));U('uShOn',shon)
        pls=sc.lights[:6]; n=len(pls)
        pp=[(0,0,0)]*6;pc=[(0,0,0)]*6;pr=[1.]*6
        for i,(a,b,c) in enumerate(pls): pp[i]=tuple(a);pc[i]=tuple(b);pr[i]=c
        p['uPLp'].write(np.array(pp,'f4').tobytes());p['uPLc'].write(np.array(pc,'f4').tobytes());p['uPLr'].write(np.array(pr,'f4').tobytes());U('uPLn',n)
        p['uVP'].write(VP.T.astype('f4').tobytes()); p['uLVP'].write(LVP.T.astype('f4').tobytes())
        s.shd.use(0); p['uShadow'].value=0
        if vao is not None: vao.render()
        # quads
        q=s.qprog; q['uVP'].write(VP.T.astype('f4').tobytes()); q['uExp'].value=env.get('exp',1.)
        for (c,r,u,w,h,img,em) in sc.quads:
            pts=np.array([c-r*w/2-u*h/2,c+r*w/2-u*h/2,c+r*w/2+u*h/2,c-r*w/2+u*h/2],'f4'); uv=np.array([[0,0],[1,0],[1,1],[0,1]],'f4')
            vb=ctx.buffer(np.hstack([pts,uv]).tobytes()); ib=ctx.buffer(np.array([0,1,2,0,2,3],'u4').tobytes())
            va=ctx.vertex_array(q,[(vb,'3f 2f','in_pos','in_uv')],ib)
            t,_=s._tex(img); t.use(1); q['uTex'].value=1; q['uEm'].value=em; va.render(); va.release();vb.release();ib.release()
        raw=np.frombuffer(s.col.read(),'u1').reshape(s.H,s.W,3)[::-1]
        d=np.frombuffer(s.dep.read(),'f4').reshape(s.H,s.W)[::-1]
        zn=d*2-1; z=2*s.near*s.far/(s.far+s.near-zn*(s.far-s.near))
        if bufs:
            for b in bufs: b.release()
            vao.release(); svao.release()
        return raw.copy(),z.astype('f4')

# ---------- post ----------
_vig={}
def vignette(W,H,k=.55):
    key=(W,H,k)
    if key not in _vig:
        y,x=np.mgrid[0:H,0:W].astype('f4'); x=(x/W-.5)*2*(W/H)**.0; y=(y/H-.5)*2
        r=np.sqrt((x*.9)**2+(y*.62)**2); v=1-k*np.clip(r-.35,0,1)**1.6
        _vig[key]=np.clip(v,0,1)[...,None].astype('f4')
    return _vig[key]
_noise=None
def post(rgb,z,focus,aperture,bloom=.35,tint=(1,1,1),vig=.55,grain=.035,sky=None,frame=0,blur_all=0.,sat=1.,lift=0.):
    H,W=z.shape; img=rgb.astype('f4')/255
    if sky is not None:
        m=(z>40)[...,None]; img=np.where(m,sky,img)
    # DOF
    coc=np.clip(np.abs(1/np.maximum(z,.05)-1/focus)*aperture,0,1)
    if blur_all>0: coc=np.maximum(coc,blur_all)
    if coc.max()>.02:
        coc=cv2.GaussianBlur(coc,(0,0),3)
        h2=cv2.resize(img,(W//2,H//2),interpolation=cv2.INTER_AREA); b1=cv2.resize(cv2.GaussianBlur(h2,(0,0),3.2),(W,H),interpolation=cv2.INTER_LINEAR)
        q4=cv2.resize(img,(W//4,H//4),interpolation=cv2.INTER_AREA); b2=cv2.resize(cv2.GaussianBlur(q4,(0,0),5.5),(W,H),interpolation=cv2.INTER_LINEAR)
        c=coc[...,None]; w1=np.clip(c*2,0,1); w2=np.clip(c*2-1,0,1)
        img=img+(b1-img)*w1; img=img+(b2-img)*w2
    # bloom
    if bloom>0:
        br=np.clip(img-.62,0,1)*2.6; q=cv2.resize(br,(W//4,H//4),interpolation=cv2.INTER_AREA)
        g=cv2.resize(cv2.GaussianBlur(q,(0,0),7),(W,H),interpolation=cv2.INTER_LINEAR)+cv2.resize(cv2.GaussianBlur(q,(0,0),18),(W,H),interpolation=cv2.INTER_LINEAR)*.8
        img=img+g*bloom
    img=img*np.array(tint,'f4')
    if sat!=1.: l=img.mean(2,keepdims=True); img=l+(img-l)*sat
    img=img+lift
    img=img*vignette(W,H,vig)
    global _noise
    if _noise is None or _noise[0].shape[:2]!=(H//2,W//2):
        rs=np.random.RandomState(7); _noise=[rs.randn(H//2,W//2,1).astype('f4') for _ in range(6)]
    n=cv2.resize(_noise[frame%6][...,0],(W,H),interpolation=cv2.INTER_NEAREST)[...,None]
    img=img+n*grain
    return np.clip(img*255,0,255).astype('u1')
