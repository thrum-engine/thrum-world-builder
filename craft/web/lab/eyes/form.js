// The shape everything around an eye agrees on: the eyeball with its cornea, the tissue in the corners, and how lids swing over them.
// Written twice, as GLSL and as JavaScript, and a third time in thrum_pipeline/sculpt/joint/eyelids.py. The page's check compares the first two.
// Millimetres from the eyeball's centre, in the axes of the resting head. Eye 0 is the character's left, 1 the right.

export const TABLE=96 // samples along each lid line, from the outer corner to the inner

export const formGlsl=about=>{
  const e=about.eye,f=x=>{const s=String(+(+x).toPrecision(9));return /[.e]/.test(s)?s:s+'.'}
  return `
uniform vec4 eyeBall[2];              // centre in the resting body, metres; radius, mm
uniform vec4 eyeA[2],eyeF[2],eyeU[2]; // from inner to outer corner, forward, up; A.w is the size against the measured eye, F.w and U.w the ends of the lids
uniform vec3 eyeWas[2],eyeNow[2];     // where the eye points in the photograph, and now
uniform vec4 eyeSink;                 // for each eye, in radians: how far its outer corner has gone down by now, and the lids beside it toward the nose
uniform vec4 eyeNook[4];uniform vec3 eyePink[24];uniform float eyePinkRead;uniform vec4 eyeNookH; // corners on the flat map with the way into the opening; how far round the ball the lids let go of it before each
uniform highp sampler2D lidNow;       // a row for each lid: share of the way to shut, angle of its edge, how far the face has turned it, how far a blink has shut it
float eyeRamp(float x){x=clamp(x,0.,1.);return x*x*(3.-2.*x);}
float eyeBulge(float th){
  float x=min(1.,th*th/${f(e.end**2)}),y=1.-x;
  return y*y*(${e.bulge.slice().reverse().map(f).reduce((s,c)=>s?`(${s})*x+${c.startsWith('-')?`(${c})`:c}`:c,'')});
}
float eyeBulgeSlope(float th){float h=.004;return (eyeBulge(th+h)-eyeBulge(abs(th-h)))/(2.*h);}
float eyeBroad(float th){return .85*exp(-th*th/.1764);}
float eyeAngle(vec3 d,vec3 g){return acos(clamp(dot(d,g),-1.,1.));}
vec2 eyeChart(int e,vec3 d){float a=acos(clamp(dot(d,eyeF[e].xyz),-1.,1.)),k=a>1e-4?a/max(sin(a),1e-6):1.;return vec2(dot(d,eyeA[e].xyz),dot(d,eyeU[e].xyz))*k*eyeBall[e].w;}
// Height over the ball of a line pulled from it up to a corner. It leaves along a tangent, so nothing bends where it does.
float eyeTaut(float a,float x,float R){return R*(1./cos(max(0.,a-max(x,0.)/R))-1.);}
float eyeCorner(int e,vec3 d){
  vec2 q=eyeChart(e,d);vec4 a=eyeNook[2*e],b=eyeNook[2*e+1];
  vec2 p=q-a.xy,o=q-b.xy;
  float x=dot(p,a.zw),y=p.y*a.z-p.x*a.w,u=dot(o,b.zw),v=o.y*b.z-o.x*b.w,R=eyeBall[e].w;
  return max(eyeTaut(eyeNookH[2*e],x,R)*(1.-eyeRamp((abs(y)-3.)/4.)),eyeTaut(eyeNookH[2*e+1],u,R)*(1.-eyeRamp((abs(v)-3.)/4.)));
}
float eyeWet(int e,vec3 d,vec3 g){return max(eyeA[e].w*eyeBulge(eyeAngle(d,g)),eyeCorner(e,d));}
float eyeSoft(int e,vec3 d,vec3 g){return max(eyeA[e].w*eyeBroad(eyeAngle(d,g)),eyeCorner(e,d));}
vec3 eyeSwing(int e,vec3 v,float a){vec3 K=cross(eyeF[e].xyz,eyeU[e].xyz);float c=cos(a);return v*c+cross(K,v)*sin(a)+K*dot(K,v)*(1.-c);}
// When an eye shuts, its outer corner goes down with the upper lid and the skin beside it moves a little toward the nose. That is why shut lids meet in a nearly level line and
// not in one that turns up at the end. How much: 1 for what lies on the edge, less further out; -1 leads back from a place seen now to the one it was.
vec3 eyeSunk(int e,vec3 d,float much){
  vec2 s=much*(e==0?eyeSink.xy:eyeSink.zw);if(abs(s.x)+abs(s.y)<1e-6)return d;
  float t=(acos(clamp(dot(d,eyeA[e].xyz),-1.,1.))-eyeF[e].w)/(eyeU[e].w-eyeF[e].w),u=clamp(1.-t/.36,0.,1.12),w=(t-.25)/.27;
  return normalize(d-eyeU[e].xyz*s.x*u*u-eyeA[e].xyz*s.y*exp(-w*w));
}
vec3 eyeTip(vec3 a,vec3 b,vec3 v){vec3 w=cross(a,b);return v+cross(w,v)+cross(w,cross(w,v))/(1.+dot(a,b));} // turned as a is into b
// Along the lids (0 outer corner, 1 inner) and angle around the axis between the corners.
vec2 eyePolar(int e,vec3 d){return vec2((acos(clamp(dot(d,eyeA[e].xyz),-1.,1.))-eyeF[e].w)/(eyeU[e].w-eyeF[e].w),atan(dot(d,eyeU[e].xyz),dot(d,eyeF[e].xyz)));}
vec4 lidAt(int lid,float t){float x=clamp(t,0.,1.)*${f(TABLE-1)};int i=min(int(x),${TABLE-2});return mix(texelFetch(lidNow,ivec2(i,lid),0),texelFetch(lidNow,ivec2(i+1,lid),0),x-float(i));}
// How far, in mm, a direction lies inside the opening: below the upper edge, above the lower one.
vec2 lidGap(int e,vec3 d){
  d=eyeSunk(e,d,-1.);
  float c=dot(d,eyeA[e].xyz),s=eyeBall[e].w*sqrt(max(0.,1.-c*c));vec2 p=eyePolar(e,d);
  vec2 g=vec2(lidAt(2*e,p.x).y-p.y,p.y-lidAt(2*e+1,p.x).y)*s;
  float past=max(0.,max(-p.x,p.x-1.))*eyeBall[e].w*(eyeU[e].w-eyeF[e].w);
  return g-past;
}
// Upper lashes stand before the eye like a blind. Four millimetres out they have risen little more than one above the edge they grow from: they set out
// level and turn up only then. So light from a lamp above has to pass them to reach the upper half of the eye.
const float LASH_OUT=4.,LASH_UP=1.2;
uniform float eyePixel; // millimetres to a pixel of the picture
uniform float eyeLash; // the share of light they stop
// The share of light that reaches a point of the eye from a direction: lids 1.4 mm thick, and thinner at the corners, stand in its way, and then the lashes.
float lidLight(int e,vec3 p,vec3 l,float soft){
  vec3 o=normalize(p);float nose=cos(eyeU[e].w),along=(dot(o,eyeA[e].xyz)-nose)/(cos(eyeF[e].w)-nose);
  float r=eyeBall[e].w+1.4-.85*smoothstep(.16,.02,along)-.45*smoothstep(.93,1.,along)+eyeSoft(e,o,eyeNow[e]),b=dot(p,l),q=b*b+r*r-dot(p,p);
  if(q<=0.)return 0.;
  float s=sqrt(q)-b;vec2 g=lidGap(e,normalize(p+s*l));float w=.12+soft*s,lit=smoothstep(-w,w,g.x)*smoothstep(-w,w,g.y);
  if(lit<=0.)return 0.;
  r+=LASH_OUT;s=sqrt(b*b+r*r-dot(p,p))-b;vec3 d=normalize(p+s*l);w=.35+soft*s;float high=mix(LASH_UP,-.2,smoothstep(.16,.03,soft));
  float t=eyePolar(e,d).x*30.,tuft=smoothstep(.30,.75,.5+.5*sin(t*6.+2.2*sin(t*2.3)+1.1*sin(t*11.))); // single tufts show only where little blurs them; none grow at the inner corner
  return lit*(1.-eyeLash*mix(1.,.10+1.5*tuft,smoothstep(.16,.03,soft))*smoothstep(27.5,23.,t)*smoothstep(-high+w,-high-w,lidGap(e,d).x));
}
// The white of the eye goes pink toward the corners, far more so toward the nose, and how far is each eye's own: eyePink holds it for every millimetre from the inner
// corner, read off the portrait.
float eyeFromNose(int e,vec3 d){vec4 a=eyeNook[2*e];return dot(eyeChart(e,d)-a.xy,a.zw);} // millimetres from the inner corner
// How far a place belongs to the wet red corner beside the nose. Light wanders far inside that, and in from the thin lids round it: neither its folds nor the groove
// beside the eyeball are ever as dark as their slope says. Eyeball and tissue ask here both, so that no line shows where one runs into the other.
float eyeByNose(int e,vec3 d){return smoothstep(5.2,3.6,eyeFromNose(e,d));}
float eyeNoseSide(int e,vec3 d){return smoothstep(14.,9.,eyeFromNose(e,d));} // the half of the white toward the nose
float eyeByNoseSeen(float seen,float corner){return mix(seen,mix(.35,1.,seen),corner);}
vec3 eyeBlush(int e,vec3 d,vec3 skin){
  vec2 q=eyeChart(e,d);vec4 a=eyeNook[2*e],b=eyeNook[2*e+1];vec3 hue=skin/max(skin.r,1e-3);
  // The red reaches a little further right under the upper lid, and nowhere is its border straight.
  float n=dot(q-a.xy,a.zw),x=clamp(n-1.*smoothstep(1.3,0.,lidGap(e,d).x)+.42*sin(1.9*q.y+1.4*sin(1.1*q.x+2.*float(e)))+.26*sin(4.3*q.y-2.3*q.x+1.),0.,10.99);int i=int(x);
  vec3 pink=mix(eyePink[12*e+i],eyePink[12*e+i+1],x-float(i));
  if(eyePinkRead<.5)pink=mix(mix(pink,vec3(1.10),.12*smoothstep(2.,4.,x))*vec3(mix(.93,1.,smoothstep(3.,4.5,x)),1.,1.08),vec3(mix(1.22,1.13,smoothstep(4.5,8.,x)),1.,mix(.99,1.055,smoothstep(4.5,8.,x))),smoothstep(4.,5.4,x)); // read between the lids of both eyes of one person in a sharp portrait: hard. Where settle_face.py has set the rows beside the photograph itself, they say all of itly pinker than the rest of the white and a little violet, up to where the red begins
  return mix(pink,vec3(1.),smoothstep(11.,15.,n))*mix(.86*mix(vec3(1.),hue,.62),vec3(1.),eyeRamp((dot(q-b.xy,b.zw)+.2)/4.5));
}
// The share of open sky a point of the eye sees between the lids, which stand this many millimetres higher, and past lashes and brow. The upper lid stands
// further out than the lower one, and the brow above it: read off how fast the white grows light below it in a sharp portrait.
float lidSky(int e,vec3 p,float deep){
  vec2 g=max(lidGap(e,normalize(p)),-1.5);deep*=deep;
  return .25*(1.+g.x/sqrt(g.x*g.x+3.*deep))*(1.+g.y/sqrt(g.y*g.y+deep))*mix(1.-.8*eyeLash,1.-.40*eyeLash,smoothstep(0.,5.,g.x));
}
`}

export const eyeUniforms=T=>({
  eyeBall:{value:[0,1].map(()=>new T.Vector4())},eyeA:{value:[0,1].map(()=>new T.Vector4())},eyeF:{value:[0,1].map(()=>new T.Vector4())},eyeU:{value:[0,1].map(()=>new T.Vector4())},
  eyeWas:{value:[0,1].map(()=>new T.Vector3())},eyeNow:{value:[0,1].map(()=>new T.Vector3())},eyeNook:{value:[0,1,2,3].map(()=>new T.Vector4())},eyeNookH:{value:new T.Vector4()},eyePink:{value:Array.from({length:24},()=>new T.Vector3(1,1,1))},eyePinkRead:{value:0},lidNow:{value:null},eyeSink:{value:new T.Vector4()},
  eyePixel:{value:.05},eyeLash:{value:.6},lampShape:{value:new T.Vector4(.16,.38,1.6,1)},lampUp:{value:new T.Vector3(0,1,0)}})

// Between the two eyes of Ciara, for eyes whose portrait shows too little of the corner.
const PINK=[[.82,.41,.37],[.82,.41,.37],[.84,.45,.38],[.87,.55,.47],[.92,.67,.59],[.96,.78,.72],[.97,.85,.82],[.97,.88,.86],[.97,.88,.86],[.97,.88,.86],[.97,.88,.86],[.97,.88,.86]]
const SINK=[3,1.1] // mm the outer corner goes down when an eye shuts, and the lids beside it toward the nose, for whom nobody has measured it: also in eyelids.py
// v turned as a is into b
export const tip=(a,b,v)=>{const w=cross(a,b),x=cross(w,v),y=cross(w,x),k=1/(1+dot(a,b));return v.map((c,i)=>c+x[i]+y[i]*k)}
const ramp=x=>{x=Math.min(1,Math.max(0,x));return x*x*(3-2*x)}
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x))

// One eye on the CPU.
export class Form{
  constructor(eye,shape){
    Object.assign(this,eye)
    this.shape=shape
    this.R=shape.ball*eye.size
    this.K=cross(eye.F,eye.U)
    this.letGo=eye.nook.map(q=>Math.acos(this.R/(this.R+q[4])))
    this.now=[...eye.gaze]
    this.sunk=[0,0]
  }
  fill(u,e){
    u.eyeBall.value[e].set(...this.centre,this.R)
    u.eyeA.value[e].set(...this.A,this.size)
    u.eyeF.value[e].set(...this.F,this.ends[0])
    u.eyeU.value[e].set(...this.U,this.ends[1])
    u.eyeWas.value[e].set(...this.gaze)
    u.eyeNow.value[e].set(...this.now)
    ;(this.blush??PINK).forEach((c,i)=>u.eyePink.value[12*e+i].set(...c));u.eyePinkRead.value=this.blush_read?1:0
    this.nook.forEach((q,k)=>{u.eyeNook.value[2*e+k].set(q[0],q[1],q[2],q[3]);u.eyeNookH.value.setComponent(2*e+k,this.letGo[k])})
  }
  bulge(th){const x=Math.min(1,(th/this.shape.end)**2);let s=0;for(let k=this.shape.bulge.length-1;k>=0;k--)s=s*x+this.shape.bulge[k];return (1-x)**2*s}
  chart(d){const a=Math.acos(clamp(dot(d,this.F),-1,1)),k=(a>1e-6?a/Math.max(Math.sin(a),1e-9):1)*this.R;return [dot(d,this.A)*k,dot(d,this.U)*k]}
  corner(d){
    const [q0,q1]=this.chart(d),[[x0,y0,wx,wy],[x1,y1,vx,vy]]=this.nook
    const x=(q0-x0)*wx+(q1-y0)*wy,y=(q1-y0)*wx-(q0-x0)*wy,u=(q0-x1)*vx+(q1-y1)*vy,v=(q1-y1)*vx-(q0-x1)*vy
    const taut=(a,x)=>this.R*(1/Math.cos(Math.max(0,a-Math.max(x,0)/this.R))-1)
    return Math.max(taut(this.letGo[0],x)*(1-ramp((Math.abs(y)-3)/4)),taut(this.letGo[1],u)*(1-ramp((Math.abs(v)-3)/4)))
  }
  bare(d,g=this.now){return this.size*this.bulge(Math.acos(clamp(dot(d,g),-1,1)))}
  wet(d,g=this.now){return Math.max(this.bare(d,g),this.corner(d))}
  soft(d,g=this.now){const th=Math.acos(clamp(dot(d,g),-1,1));return Math.max(this.size*.85*Math.exp(-th*th/.1764),this.corner(d))}
  unchart(q){const a=Math.hypot(q[0],q[1])/this.R,k=(a>1e-6?Math.sin(a)/a:1)/this.R,c=Math.cos(a);return [0,1,2].map(i=>c*this.F[i]+k*(q[0]*this.A[i]+q[1]*this.U[i]))}
  swing(v,a){const c=Math.cos(a),s=Math.sin(a),K=this.K,k=dot(K,v)*(1-c),x=cross(K,v);return [0,1,2].map(i=>v[i]*c+x[i]*s+K[i]*k)}
  // The outer corner's share in a blink: as eyeSunk in the shader. By how much for a lid this share of the way down: read in pictures looking up, down and with shut eyes.
  sinkNow(k){k=clamp(k,-.6,1);k*=.62+.38*k*k;const [down,in_]=this.sink??SINK,r=this.R+1.5;return this.sunk=[down*k/r,in_*k/r]}
  sank(d,much){
    const [a,b]=this.sunk;if(!much||Math.abs(a)+Math.abs(b)<1e-6)return d
    const t=(Math.acos(clamp(dot(d,this.A),-1,1))-this.ends[0])/(this.ends[1]-this.ends[0]),u=clamp(1-t/.36,0,1.12),w=(t-.25)/.27,x=much*a*u*u,y=much*b*Math.exp(-w*w)
    const q=[0,1,2].map(i=>d[i]-this.U[i]*x-this.A[i]*y),l=Math.hypot(...q);return q.map(v=>v/l)
  }
  lam(t){return this.ends[0]+(this.ends[1]-this.ends[0])*t}
  place(d){return clamp((Math.acos(clamp(dot(d,this.A),-1,1))-this.ends[0])/(this.ends[1]-this.ends[0]),0,1)}
  angle(d){return Math.atan2(dot(d,this.U),dot(d,this.F))}
  dir(t,phi){const l=this.lam(t),s=Math.sin(l),c=Math.cos(l),a=Math.cos(phi)*s,b=Math.sin(phi)*s;return [0,1,2].map(i=>c*this.A[i]+a*this.F[i]+b*this.U[i])}
}
export {ramp,dot,cross,clamp}
