// Hair of the head, drawn. A few hundred guides are bent into thousands of clumps, and each drawn hair keeps its place in its clump.
// Every frame, on the graphics card: clumps -> how much hair is where -> how much light reaches each clump -> the hairs themselves.

import * as T from 'three'
import {glsl as lightGlsl} from './light.js'

const ROWS=2048
const LIT=2   // light is worked out at every second point of a clump and smoothed between
const WAVE=41 // places along a guide where its waves are kept, as in hair_scalp.py
const HAIR=.000043 // half the width of a hair, metres
const LOOSE=.09,WISPS=1400 // the share of the hairs that stand off from the rest, and the fine short ones along the hairline
const SIZES={desk:{points:73,share:1,grid:112,across:12},phone:{points:25,share:.3,grid:48,across:8}}
// Hairs are drawn at their real width, thinner than a pixel: with four samples a pixel, very many of them come out as one soft mass. From further
// away there are fewer, wider ones, and with fewer points. By how much of the head one pixel covers, in metres.
const LEVELS=[{upTo:3e-4,step:1},{upTo:8e-4,step:2},{upTo:1e9,step:3}]

const quad=`out vec2 at;void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));at=p;gl_Position=vec4(p*2.-1.,0.,1.);}`

// Where things are kept in the textures.
const books=K=>`
const int K=${K},ROWS=${ROWS};
ivec2 spot(int clump,int k){return ivec2(k+K*(clump/ROWS),clump%ROWS);}
const int KL=(K-1)/${LIT}+1;
ivec2 litSpot(int clump,int k){return ivec2(k+KL*(clump/ROWS),clump%ROWS);}
ivec2 page(int clump,int k){return ivec2(k+4*(clump/ROWS),clump%ROWS);}
float chance(float n){return fract(sin(n*12.9898+4.1414)*43758.5453);}`

const bend=K=>`precision highp float;precision highp int;precision highp sampler2D;precision highp sampler3D;
layout(location=0) out vec4 outPlace;layout(location=1) out vec4 outSide;
uniform sampler2D guidePlace,guideSide,guideWall,guideWave,clumpBook;uniform sampler3D headField;uniform mat4 toHead;uniform vec3 fieldLow,fieldSpan;
uniform mat4 toHeadBack;uniform float P,gather,wetAll,time;uniform vec2 waveTall;uniform int clumps;uniform vec3 breath;
${books(K)}
WET
vec2 ride(int g,float u){
  float f=clamp(u,0.,1.)*${WAVE-1}.;int i=int(min(floor(f),${WAVE-2}.));float t=f-float(i);
  vec2 a=texelFetch(guideWave,ivec2(max(i-1,0),g),0).xy,b=texelFetch(guideWave,ivec2(i,g),0).xy,c=texelFetch(guideWave,ivec2(i+1,g),0).xy,e=texelFetch(guideWave,ivec2(min(i+2,${WAVE-1}),g),0).xy;
  return b+.5*t*(c-a+t*(2.*a-5.*b+4.*c-e+t*(3.*(b-c)+e-a)));
}
// Smooth curve through a guide's points with the waves that ride on it; the slope and side of the curve without them.
void run(int g,float u,float full,out vec4 p,out vec3 d,out vec4 s){
  float f=clamp(u,0.,1.)*(P-1.);int i=int(min(floor(f),P-2.)),n=int(P)-1;float t=f-float(i);
  vec4 b=texelFetch(guidePlace,ivec2(i,g),0),c=texelFetch(guidePlace,ivec2(i+1,g),0);
  vec3 a=i>0?texelFetch(guidePlace,ivec2(i-1,g),0).xyz:2.*b.xyz-c.xyz,e=i<n-1?texelFetch(guidePlace,ivec2(i+2,g),0).xyz:2.*c.xyz-b.xyz;
  vec3 q=.5*(c.xyz-a),r=.5*(e-b.xyz),x=2.*(b.xyz-c.xyz)+q+r,y=3.*(c.xyz-b.xyz)-2.*q-r;
  p=vec4(((x*t+y)*t+q)*t+b.xyz,mix(b.w,c.w,t));d=((3.*x*t+2.*y)*t+q);
  s=mix(texelFetch(guideSide,ivec2(i,g),0),texelFetch(guideSide,ivec2(i+1,g),0),t);
  vec3 way=normalize(d),aside=normalize(s.xyz-way*dot(s.xyz,way));
  vec2 w=ride(g,u)*full;
  p.xyz+=aside*w.x+cross(way,aside)*w.y;
}
// The skin beside a guide, as a plane. Only good near the guide, so the three are mixed like the guides themselves, and where they disagree
// (one guide before the shoulder, one behind it) nothing is moved.
vec4 wall(int g,float u){float f=clamp(u,0.,1.)*(P-1.);int i=int(min(floor(f),P-2.));return mix(texelFetch(guideWall,ivec2(i,g),0),texelFetch(guideWall,ivec2(i+1,g),0),f-float(i));}
vec3 clear(vec3 p,vec4 w,float gap){float firm=length(w.xyz);if(firm<.25)return p;w/=firm;return p+w.xyz*clamp(gap-dot(p,w.xyz)+w.w,0.,.012)*smoothstep(.25,.85,firm);}
// Out of head and ears.
vec3 skull(vec3 p,float gap){
  vec3 q=((toHead*vec4(p,1.)).xyz-fieldLow)/fieldSpan,e=.0035/fieldSpan;
  if(any(lessThan(q,vec3(.02)))||any(greaterThan(q,vec3(.98))))return p;
  float d=texture(headField,q).r;
  if(d>=gap)return p;
  vec3 n=vec3(texture(headField,q+vec3(e.x,0.,0.)).r-texture(headField,q-vec3(e.x,0.,0.)).r,texture(headField,q+vec3(0.,e.y,0.)).r-texture(headField,q-vec3(0.,e.y,0.)).r,
    texture(headField,q+vec3(0.,0.,e.z)).r-texture(headField,q-vec3(0.,0.,e.z)).r);
  return p+transpose(mat3(toHead))*n/max(1e-5,length(n))*min(.01,gap-d);
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);
  int k=px.x%K,id=px.y+ROWS*(px.x/K);
  if(id>=clumps){outPlace=vec4(0.);outSide=vec4(0.);return;}
  vec4 A=texelFetch(clumpBook,page(id,0),0),B=texelFetch(clumpBook,page(id,1),0),C=texelFetch(clumpBook,page(id,2),0),D=texelFetch(clumpBook,page(id,3),0);
  float cut=C.w,len=D.w,u=float(k)/float(K-1),v=u*cut,wet=max(wetAll,wetHere(D.xy));
  // Toward the tip a clump leans to its nearest guide: that is what makes locks.
  float g=mix(gather,.96,wet)*smoothstep(.12,.9,u)*smoothstep(.012,.05,len*cut); // stubble stands on its own
  vec3 w=mix(B.xyz,vec3(1.,0.,0.),g);
  vec4 p0,p1,p2,s0,s1,s2;vec3 d0,d1,d2;
  float full=1.-.55*wet;
  run(int(A.x),v,full,p0,d0,s0);run(int(A.y),v,full,p1,d1,s1);run(int(A.z),v,full,p2,d2,s2);
  // Where guides part, one before the shoulder and one behind it, the clump goes with the nearest; between them it would run through the body.
  vec3 r0=texelFetch(guidePlace,ivec2(0,int(A.x)),0).xyz;
  vec2 part=vec2(distance(p0.xyz,p1.xyz)-distance(r0,texelFetch(guidePlace,ivec2(0,int(A.y)),0).xyz),distance(p0.xyz,p2.xyz)-distance(r0,texelFetch(guidePlace,ivec2(0,int(A.z)),0).xyz));
  w.yz*=1.-smoothstep(.015,.045,part);w/=w.x+w.y+w.z;
  vec4 p=w.x*p0+w.y*p1+w.z*p2,s=w.x*s0+w.y*s1+w.z*s2;
  vec3 way=normalize(w.x*d0+w.y*d1+w.z*d2),side=normalize(s.xyz-way*dot(s.xyz,way)),up=cross(way,side);
  vec3 off=C.xyz*.001;
  float keep=1.-g*.8;
  p.xyz+=way*off.x*(1.-smoothstep(0.,.2,u))+(side*off.y+up*off.z)*keep;
  // Each clump also swings a little by itself, an octave below the waves of its lock.
  float r=v*len,own=float(id),free=mix(1.,.45,s.w)*smoothstep(.01,.06,r)*(1.-.6*wet);
  float turn=6.2831853*(r/(.030*(.75+.5*chance(own+5.)))+chance(own+9.));
  p.xyz+=(side*sin(turn)+up*cos(turn*.95+2.))*waveTall.y*.5*free;
  // Along the outline a few locks curl away from the rest.
  float lone=A.w*.001*smoothstep(.1,.8,u)*(1.-.7*wet);
  if(lone>0.){
    vec3 out_=p.xyz-vec3(toHeadBack[3]);out_.y=0.;out_=normalize(out_);
    float round_=6.2831853*(r/(.062+.022*chance(A.x+3.))+chance(A.x+8.));
    p.xyz+=out_*lone*(.45+.55*u+.6*sin(round_))+cross(way,out_)*lone*.75*cos(round_);
  }
  // Small unrest in moving air, larger outside than in the thick of it.
  float gust=length(breath);
  p.xyz+=breath*.0022*u*u*(.3+.7*p.w)*sin(time*(9.+5.*chance(float(id)))+6.28*chance(float(id)+3.)+3.*u)*min(1.,gust);
  float gap=.0022*smoothstep(.004,.016,r);
  if(gap>0.)p.xyz=skull(clear(p.xyz,w.x*wall(int(A.x),v)+w.y*wall(int(A.y),v)+w.z*wall(int(A.z),v),gap),gap);
  outPlace=p;outSide=vec4(side,wet);
}`

// Every second point of every clump leaves its share of hair in the nine cells around it, in the layer above or below by chance: many
// points share a cell, so together they come out as smooth as if each had filled both.
const pourVertex=K=>`precision highp float;precision highp sampler2D;
uniform sampler2D clumpPlace,clumpBook;uniform vec3 hairLow;uniform float hairCell,amount;uniform int hairGrid,hairAcross;
out vec2 mine;out float load;
${books(K)}
void main(){
  int k=2*(gl_VertexID%((K+1)/2)),id=gl_VertexID/((K+1)/2);
  vec3 g=(texelFetch(clumpPlace,spot(id,k),0).xyz-hairLow)/hairCell-.5;
  vec4 D=texelFetch(clumpBook,page(id,3),0);
  float z=floor(g.z+chance(float(gl_VertexID)));
  vec2 f=floor(g.xy+.5);
  load=amount*D.w*texelFetch(clumpBook,page(id,2),0).w/float((K-1)/2);
  bool lost=any(lessThan(f,vec2(1.)))||any(greaterThan(f,vec2(float(hairGrid-2))))||z<0.||z>float(hairGrid-1);
  vec2 tile=vec2(float(int(z)%hairAcross),float(int(z)/hairAcross))*float(hairGrid),size=vec2(float(hairGrid*hairAcross),float(hairGrid*((hairGrid+hairAcross-1)/hairAcross)));
  mine=tile+g.xy+.5;
  gl_Position=lost?vec4(2.,2.,2.,1.):vec4((tile+f+.5)/size*2.-1.,0.,1.);
  gl_PointSize=3.;
}`
const pourFragment=`precision highp float;in vec2 mine;in float load;out vec4 o;void main(){vec2 d=abs(gl_FragCoord.xy-mine),e=max(vec2(0.),1.5-d),w=mix(.75-d*d,.5*e*e,step(.5,d));o=vec4(w.x*w.y*load);}`

export const volumeGlsl=`
uniform highp sampler2D hairVolume;uniform vec3 hairLow;uniform float hairCell;uniform int hairGrid,hairAcross;
// Hairs crossed for each metre travelled here.
float hairAt(vec3 p){
  vec3 g=(p-hairLow)/hairCell-.5;float G=float(hairGrid);
  if(any(lessThan(g,vec3(0.)))||any(greaterThan(g,vec3(G-1.001))))return 0.;
  float z=floor(g.z);vec2 size=vec2(G*float(hairAcross),G*float((hairGrid+hairAcross-1)/hairAcross));
  vec2 a=vec2(float(int(z)%hairAcross),float(int(z)/hairAcross))*G,b=vec2(float((int(z)+1)%hairAcross),float((int(z)+1)/hairAcross))*G;
  return mix(texture(hairVolume,(a+g.xy+.5)/size).r,texture(hairVolume,(b+g.xy+.5)/size).r,g.z-z);
}`

const shade=K=>`precision highp float;precision highp int;precision highp sampler2D;precision highp sampler3D;
layout(location=0) out vec4 outLight;layout(location=1) out vec4 outRoom;layout(location=2) out vec4 outShine;
uniform sampler2D clumpPlace,envMap;uniform sampler3D headField;uniform mat4 toHead;uniform vec3 fieldLow,fieldSpan,keyWay,rimWay,rimLight,roomLight[9],eyeAt,passed;uniform int clumps;uniform float envSize;
#define ENVMAP_TYPE_CUBE_UV
#define CUBEUV_TEXEL_WIDTH (1./(3.*max(exp2(envSize-2.),112.)))
#define CUBEUV_TEXEL_HEIGHT exp2(-envSize)
#define CUBEUV_MAX_MIP (envSize-2.)
#include <common>
#include <cube_uv_reflection_fragment>
${books(K)}
${volumeGlsl}
vec3 roomAt(vec3 n){
  return max(vec3(0.),roomLight[0]+roomLight[1]*n.y+roomLight[2]*n.z+roomLight[3]*n.x+roomLight[4]*n.x*n.y+roomLight[5]*n.y*n.z
    +roomLight[6]*(3.*n.z*n.z-1.)+roomLight[7]*n.x*n.z+roomLight[8]*(n.x*n.x-n.y*n.y));
}
float toSkull(vec3 p){vec3 q=((toHead*vec4(p,1.)).xyz-fieldLow)/fieldSpan;return any(lessThan(q,vec3(0.)))||any(greaterThan(q,vec3(1.)))?.05:texture(headField,q).r;}
// Hairs passed on the way out, and how much of the light the head leaves. A hair in the outermost millimetres is lit in full, and those are the hairs
// one sees; the volume is too coarse to tell them from the ones just below, so it is only asked from a cell further out.
vec2 reach(vec3 p,vec3 l,float jump,float wide,int steps){
  float t=.85*jump,d=jump,tau=0.,open=1.;
  for(int i=0;i<steps;i++){
    vec3 q=p+l*(t+.5*d);
    tau+=hairAt(q)*d;
    open=min(open,.5+toSkull(q)*wide/(t+.5*d));
    t+=d;d*=GROW;
  }
  return vec2(tau,smoothstep(0.,1.,open));
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);
  int k=px.x%KL,id=px.y+ROWS*(px.x/KL);
  if(id>=clumps){outLight=outRoom=outShine=vec4(0.);return;}
  int at=${LIT}*k;
  vec3 p=texelFetch(clumpPlace,spot(id,at),0).xyz,way=normalize(texelFetch(clumpPlace,spot(id,min(at+1,K-1)),0).xyz-texelFetch(clumpPlace,spot(id,max(at-1,0)),0).xyz+1e-9),eye=normalize(eyeAt-p);
  vec2 a=reach(p,keyWay,hairCell,9.,STEPS),b=dot(rimLight,vec3(1.))>0.?reach(p,rimWay,hairCell,9.,STEPS):vec2(0.);
  outLight=vec4(a,b);
  // The room through the hair, from every side. Light that passes many hairs is coloured by all of them: bright copper outside, deep brown inside.
  vec3 sum=vec3(0.),open_=vec3(0.);
  for(int i=0;i<SIDES;i++){
    float y=1.-(float(i)+.5)*2./float(SIDES),s=sqrt(1.-y*y),f=2.39996*float(i)+.7;
    vec3 l=vec3(s*cos(f),y,s*sin(f));
    vec2 c=reach(p,l,hairCell*1.3,4.,4);
    // What comes from behind goes straight on through the outermost hairs.
    float thin=exp(-.5*c.x)*.45;
    vec3 t=exp(-passed*c.x)*c.y;
    sum+=roomAt(l)*t*(1.-thin*dot(l,eye));open_+=t;
  }
  open_/=float(SIDES);
  // Half of all sides are the hair's own mass, and still its outermost hairs together send back as much as thick hair does: what went in comes out.
  outRoom=vec4(sum/float(SIDES)*(1.-pow(1.-min(open_,.999),vec3(3.6)))/max(open_,1e-3),0.);
  // What of the room a hair mirrors: a cone around the hair, seen best on the side of the eye. The scales of the hair tilt the first reflection
  // toward the root; the one from inside, which takes the colour of the hair, comes out on the other side of it.
  float so=dot(eye,way);
  vec3 e=normalize(eye-so*way+1e-6),x=cross(way,e);
  vec3 first=vec3(0.);float second=0.;
  for(int j=-1;j<=1;j++){
    float f=.95*float(j),w=j==0?.4:.3,s1=clamp(-so-.10,-.98,.98),s2=clamp(-so+.21,-.98,.98);
    vec3 o=e*cos(f)+x*sin(f);
    first+=w*textureCubeUV(envMap,way*s1+o*sqrt(1.-s1*s1),.34).rgb;
    second+=w*dot(textureCubeUV(envMap,way*s2+o*sqrt(1.-s2*s2),.5).rgb,vec3(.33));
  }
  vec2 c=reach(p,normalize(e-way*so),hairCell,5.,4);
  outShine=vec4(first,second)*exp(-.5*c.x)*c.y;
}`

const strandVertex=K=>`
#include <common>
attribute vec3 offset;attribute float clump;
uniform highp sampler2D clumpPlace,clumpSide,clumpLight,clumpRoom,clumpShine,clumpBook;
uniform float pixels,thick,tight,grey,seed,gloss;uniform vec2 wander;uniform vec3 keyWay,keyLight,rimWay,rimLight,absorbs;uniform vec4 skullBall;
varying vec4 vLight;
${books(K)}
${lightGlsl}
void main(){
  int id=int(clump+.5),k=int(position.x+.5);
  float n=float(gl_InstanceID)+seed,r0=chance(n),r1=chance(n+11.),r2=chance(n+23.),r3=chance(n+37.);
  vec4 D=texelFetch(clumpBook,page(id,3),0),C=texelFetch(clumpBook,page(id,2),0);
  float fine=D.z,len=D.w*C.w;
  // Hairs of a lock end at different heights, and the first ones at the hairline are short and thin.
  float last=float(K-1)*(1.-.42*r0*r0*r0-.1*r1);
  if(r2<fine*.4)last*=.2+.6*r3;
#ifdef LOOSE
  // Of the hairs that leave the mass, a third are new or broken ones that stand up from it, short; the others part from it somewhere on their way.
  float r4=chance(n+53.),r5=chance(n+71.);
  bool stub=r0<.35;
  last=stub?float(K-1)*clamp((.02+.06*r1)/len,.04,1.):last*(.6+.4*r2);
#endif
#ifdef WISP
  // At the hairline fine short hairs lie as they like, some of them on the forehead and temples.
  float r4=chance(n+53.),r5=chance(n+71.);
  last=float(K-1);len=.008+.026*r1*r1;
#endif
#ifdef LOOSE
  // However short, such a hair has all its points.
  float along_=position.x/float(K-1)*last,part_=fract(along_);
  k=min(int(along_),K-2);
  float end=last,u=along_/float(K-1),s=u*len;
  vec4 p=mix(texelFetch(clumpPlace,spot(id,k),0),texelFetch(clumpPlace,spot(id,k+1),0),part_);
#else
  float end=max(3.,floor(last+.5));
  k=min(k,int(end));
  float along_=float(k),u=along_/float(K-1),s=u*len;
  vec4 p=texelFetch(clumpPlace,spot(id,k),0);
#endif
  // Hairs outside the picture or behind the head need a place but no light.
  gl_Position=projectionMatrix*viewMatrix*vec4(p.xyz,1.);
  vec3 ray=p.xyz-cameraPosition;float pass_=dot(skullBall.xyz-cameraPosition,ray)/dot(ray,ray);vec3 miss=cameraPosition+ray*pass_-skullBall.xyz;
  if(any(greaterThan(abs(gl_Position.xy),vec2(1.15*gl_Position.w)))||(pass_<.97&&pass_>0.&&dot(miss,miss)<skullBall.w*skullBall.w)){vLight=vec4(0.);return;}
  vec4 q=texelFetch(clumpSide,spot(id,k),0);
  vec3 a=texelFetch(clumpPlace,spot(id,max(k-1,0)),0).xyz,b=texelFetch(clumpPlace,spot(id,min(k+1,K-1)),0).xyz;
  vec3 way=normalize(b-a),side=normalize(q.xyz-way*dot(q.xyz,way)),up=cross(way,side);
  float wet=q.w,free=smoothstep(0.,.03,s)*(1.-.8*wet);
  // Place in the clump: the hair starts from its own pore. Toward the tip a few hairs at a time draw together, the clump as a whole only a little.
  vec2 o=offset.yz*.001,few=floor(o/.0012+.5)*.0012;
  float own=length(o)/.0016;
  o=mix(o,few,(.35+.5*wet)*smoothstep(.1,.85,u))*mix(1.,mix(tight,.12,wet),smoothstep(0.,.55,u)*smoothstep(.012,.05,len));
  o+=(vec2(r1,r3)-.5)*fine*(1.-wet)*min(s,.03)*.55;
  // No hair runs quite with its neighbours: that crossing is what makes hair look soft, and breaks its shine into sparks.
  vec2 f=6.2831853/(vec2(.046,.018)*(.7+.6*vec2(r1,r2)))*clamp(.2/len,1.,2.5),h=s*f+6.2831853*vec2(r2,r0),w=wander*free*vec2(.4+1.2*r0,.5+r3);
#ifdef LOOSE
  // Curves of its own, wide ones: a single hair does not turn sharply.
  float from=stub?0.:.8*r1*len,go=smoothstep(from,from+(stub?.04:.08),s),sway=6.2831853/(.06+.07*r4);
  float amp=-log(1.-.96*r3)*(stub?.0026:.0040)*min(1.,len/.12)*(1.-.9*wet)*go;
#endif
  o+=w.x*vec2(sin(h.x),cos(h.x*.93+6.*r1))+w.y*vec2(sin(h.y+1.),cos(h.y*1.07+4.*r3));
  vec2 slope=w.x*f.x*vec2(cos(h.x),-.93*sin(h.x*.93+6.*r1))+w.y*f.y*vec2(cos(h.y+1.),-1.07*sin(h.y*1.07+4.*r3));
  vec3 at=p.xyz+side*o.x+up*o.y+way*offset.x*.001*(1.-smoothstep(0.,.2,u));
  float lift=0.;
#ifdef LOOSE
  vec3 out_=at-skullBall.xyz;out_=normalize(out_-way*dot(out_,way));
  vec3 beside=cross(way,out_);
  vec2 turn=vec2(sway,.83*sway)*(s-from)+6.2831853*vec2(r5,r2);
  lift=amp*(.65+.5*sin(turn.x));
  at+=out_*lift+beside*amp*1.1*sin(turn.y);
  way=normalize(way+out_*amp*.5*sway*cos(turn.x)+beside*amp*.91*sway*cos(turn.y));
#endif
#ifdef WISP
  vec3 pore=texelFetch(clumpPlace,spot(id,0),0).xyz+side*offset.y*.001+up*offset.z*.001+way*offset.x*.001,n_=normalize(pore-skullBall.xyz);
  vec3 along=normalize(way-n_*dot(way,n_)),beside=cross(n_,along),fall=vec3(0.,-1.,0.);fall-=n_*dot(fall,n_);
  float angle=(r4-.5)*(r0<.55?1.1:4.8);
  along=normalize(along*cos(angle)+beside*sin(angle)+fall*.55*r5*(1.-.4*cos(angle)));beside=cross(n_,along);
  float bow=(r2-.5)*2./(.016+.03*r3);
  at=pore+along*s+beside*bow*.5*s*s+n_*((.0006+.0022*r5)*(1.-exp(-s/.005))-s*s/.17-.0004);
  way=normalize(along+beside*bow*s-n_*s/.085);slope=vec2(0.);lift=.004;fine=1.;
#endif
  vec3 run_=normalize(way+side*slope.x+up*slope.y);

  vec4 v=viewMatrix*vec4(at,1.);
  float left=(end-along_)/float(K-1)*len,thin=min(1.,.25+left/.02)*(1.-fine*(.25+.35*r1));
  float r=thick*thin*(.8+.4*r2);
  vec3 across=normalize(cross((viewMatrix*vec4(run_,0.)).xyz,v.xyz));
  float pixel=-v.z/(projectionMatrix[1][1]*pixels*.5);
#if defined(LOOSE)||defined(WISP)
  r*=.8;
  float wide=max(r,.62*pixel),cover=min(1.,1.25*r/wide);
#else
  float wide=max(r,.25*pixel),cover=1.;
#endif
  v.xyz+=across*position.y*wide;
  gl_Position=projectionMatrix*v;

  // Light: what the clump gets, less what the hairs of the clump itself take.
  vec2 lit=(vec2(litSpot(id,0))+vec2(along_/${LIT}.+.5,.5))/vec2(textureSize(clumpLight,0));
  vec4 L=textureLod(clumpLight,lit,0.),R=textureLod(clumpRoom,lit,0.),S=textureLod(clumpShine,lit,0.);
  vec3 eye=normalize(cameraPosition-at);
  // What one hair does differently from the next shows only as far as a pixel can tell them apart; the rest makes the shine wider.
  float crisp=min(1.,2.4*r/pixel);
  float tone=texelFetch(clumpBook,page(id,1),0).w,buried=.5*max(0.,1.-own)+.3*crisp*r1;
  // Hair differs from lock to lock, and hair that has seen more sun is lighter and more golden: on top, and toward the ends. Fine new hair is pale.
  float lock_=texelFetch(clumpBook,page(id,0),0).x,light_=.30*u+.42*(p.w-.45)+.24*(chance(lock_+2.)-.5)+.09*tone+.2*(chance(few.x*9e3+few.y*7e4+float(id))-.5)+crisp*.24*(r1-.5)+.75*fine;
  vec3 sigma=absorbs*exp(-light_*vec3(1.25,1.,.8))*(1.+1.6*wet);
  if(r0>1.-grey)sigma*=.12;
  way=normalize(way+crisp*(side*slope.x+up*slope.y));
  Hair hair=Hair(way,eye,sigma,mix(.026,.012,wet)*(.75+.5*r2)+(1.-crisp*crisp)*.5*dot(slope,slope),.10*(r3-.5),1.-.5*u,mix(gloss,1.7,wet));
  // The first fine hairs at the hairline stand alone on the skin; the volume is too coarse to know.
  float alone=(1.-.75*fine)*exp(-lift/.002);
  buried*=alone;
  Pass m=passing(hair);
  vec3 light=hairDirect(hair,m,keyWay,L.x*.62*alone+buried)*keyLight*L.y;
  if(dot(rimLight,vec3(1.))>0.)light+=hairDirect(hair,m,rimWay,L.z*.62*alone+buried)*rimLight*L.w;
  // The room lights thick hair with the colour of thick hair. On top comes what the hair mirrors of it, plain and once more in its own colour.
  vec3 inside=exp(-m.d*m.d*8.*3.4);
  light+=R.rgb*thickColour(sigma)*(1.2-.6*buried)+(S.rgb*.10*hair.shine+S.a*.075*inside)*(1.1-.5*buried);
  vLight=vec4(light,cover);
}`

// The fewer hairs a pixel can hold, the wider each is drawn.
const strandFragment=`
varying vec4 vLight;
void main(){
  gl_FragColor=vLight;
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`

// A thinner crowd of wider hairs that only casts shadows.
const castVertex=K=>`
#include <common>
attribute vec3 offset;attribute float clump;
uniform highp sampler2D clumpPlace,clumpSide,clumpBook;uniform float castWide,tight;
varying vec2 vDepth;
${books(K)}
void main(){
  int id=int(clump+.5),k=int(position.x+.5);
  vec4 p=texelFetch(clumpPlace,spot(id,k),0),q=texelFetch(clumpSide,spot(id,k),0);
  vec3 a=texelFetch(clumpPlace,spot(id,max(k-1,0)),0).xyz,b=texelFetch(clumpPlace,spot(id,min(k+1,K-1)),0).xyz,way=normalize(b-a),side=q.xyz,up=cross(way,side);
  float u=float(k)/float(K-1);
  vec3 at=p.xyz+(side*offset.y+up*offset.z)*.001*mix(1.,tight,u);
  vec4 v=viewMatrix*vec4(at,1.);
  vec3 w=(viewMatrix*vec4(way,0.)).xyz;
  v.xy+=normalize(vec2(-w.y,w.x)+1e-6)*position.y*castWide*(1.-.6*u*u);
  gl_Position=projectionMatrix*v;
  vDepth=gl_Position.zw;
}`
const castFragment=`
#include <packing>
varying vec2 vDepth;
void main(){gl_FragColor=packDepthToRGBA(.5*vDepth.x/vDepth.y+.5);}`

// Under the hair: less of the room, and less of the main light than the coarse shadow map takes away. In a parting the hair on either side
// stands higher than the gap is wide, which is finer than the volume can tell, so the scalp itself knows that it is scalp.
const under=u=>s=>{
  Object.assign(s.uniforms,{hairVolume:u.hairVolume,hairLow:u.hairLow,hairCell:u.hairCell,hairGrid:u.hairGrid,hairAcross:u.hairAcross,hairOn:u.hairOn,hairKey:u.keyWay,hairThick:u.hairThick,hairHead:u.toHead,partNormal:u.partNormal,partFirst:u.partFirst,skullMiddle:u.skullMiddle})
  s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nattribute vec4 scalp;varying vec4 vScalp;').replace('#include <begin_vertex>','#include <begin_vertex>\nvScalp=scalp;')
  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying vec4 vScalp;uniform vec3 hairKey,hairThick,partNormal,skullMiddle;uniform vec4 partFirst;uniform mat4 hairHead;uniform float hairOn;${volumeGlsl}`).replace('#include <aomap_fragment>',`#include <aomap_fragment>
if(hairOn>.5){
  vec3 hp=cameraPosition-transpose(mat3(viewMatrix))*vViewPosition,hn=inverseTransformDirection(normal,viewMatrix);
  float above=0.,toward=0.;
  for(int i=0;i<3;i++){float d=hairCell*(.6+1.35*float(i));above+=hairAt(hp+hn*d);toward+=hairAt(hp+normalize(hn+hairKey)*d);}
  float room=exp(-.16*1.35*hairCell*above)*mix(1.,.35,vScalp.x),direct=exp(-.22*1.35*hairCell*toward)*mix(1.,.45,vScalp.x),stain=vScalp.x;
  // Only in the parting does skin see the light: a line far finer than the volume.
  if(partFirst.w>0.){
    vec3 r=(hairHead*vec4(hp,1.)).xyz-skullMiddle;
    float turn=atan(dot(r,cross(partNormal,partFirst.xyz)),dot(r,partFirst.xyz)),bare=vScalp.x*(1.-smoothstep(.0012,.0042,abs(dot(r,partNormal))))*smoothstep(-.25,-.02,turn)*(1.-smoothstep(partFirst.w-.12,partFirst.w,turn));
    room=mix(room,.72,bare);direct=mix(direct,.62,bare);stain*=1.-.9*bare;
  }
  // First take off what the photographs left on the skin: stubble and brows. Between hairs too thin to draw, scalp takes on their colour. Light that
  // hair keeps from the skin comes back in part, in the colour of the hair.
  vec3 clean=vScalp.y>0.?vScalp.yzw*(255./127.):vec3(1.),stained=clean*mix(vec3(1.),hairThick/max(diffuseColor.rgb*clean,vec3(.02)),.45*stain),glow=.1+.6*hairThick;
  reflectedLight.indirectDiffuse*=stained*mix(glow,vec3(1.),room);reflectedLight.indirectSpecular*=mix(.04,1.,room)*mix(1.,.3,stain);
  reflectedLight.directDiffuse*=stained*mix(glow,vec3(1.),direct);reflectedLight.directSpecular*=direct*mix(1.,.3,stain);
}`)
}

function ribbon(points,every=1){
  const p=[],index=[]
  let rows=0
  for(let i=0;i<points;i+=every){p.push(i,-1,0,i,1,0);rows++}
  if((points-1)%every){p.push(points-1,-1,0,points-1,1,0);rows++}
  for(let i=0;i<rows-1;i++)index.push(2*i,2*i+1,2*i+2,2*i+2,2*i+1,2*i+3)
  return {p:new T.Float32BufferAttribute(p,3),index}
}

export class LongHair{
  constructor(stage,data,shared,guides){
    this.stage=stage;this.guides=guides
    const about=data.scalp,A=data.arrays,size=this.size=SIZES[stage.tier]??SIZES.desk,K=size.points,n=about.clumps,cols=Math.ceil(n/ROWS),half=T.DataUtils.fromHalfFloat
    // The clump book: four texels a clump.
    const book=new Float32Array(4*4*cols*ROWS),len=A['guide.look'],lookUp=(name,i)=>half(A[name][i])
    for(let c=0;c<n;c++){
      const at=16*cols*(c%ROWS)+16*Math.floor(c/ROWS),g=[0,1,2].map(j=>A['clump.guides'][3*c+j]),w=[0,1,2].map(j=>lookUp('clump.share',3*c+j)),l=[0,1,2,3].map(j=>lookUp('clump.look',4*c+j))
      if(data.version<3)l[2]=0 // had another meaning
      const whole=(about.points-1)*(w[0]*len[2*g[0]]+w[1]*len[2*g[1]]+w[2]*len[2*g[2]])
      book.set([...g,l[2],...w,l[3],...[0,1,2].map(j=>lookUp('clump.offset',3*c+j)),l[0],A['clump.uv'][2*c],A['clump.uv'][2*c+1],l[1],whole],at)
    }
    const bookTexture=new T.DataTexture(book,4*cols,ROWS,T.RGBAFormat,T.FloatType)
    bookTexture.needsUpdate=true
    const target=(points,type,filter,count=2)=>new T.WebGLRenderTarget(points*cols,ROWS,{count,type,format:T.RGBAFormat,minFilter:filter,magFilter:filter,depthBuffer:false,generateMipmaps:false})
    this.shape=target(K,T.FloatType,T.NearestFilter)
    this.lit=target((K-1)/LIT+1,T.HalfFloatType,T.LinearFilter,3)
    this.lit.scissorTest=true
    const G=size.grid,high=Math.ceil(G/size.across)
    this.volume=new T.WebGLRenderTarget(G*size.across,G*high,{type:T.HalfFloatType,format:T.RedFormat,minFilter:T.LinearFilter,magFilter:T.LinearFilter,depthBuffer:false,generateMipmaps:false})
    const f=about.field,field=new T.Data3DTexture(Uint16Array.from(A.field,T.DataUtils.toHalfFloat),...f.count)
    Object.assign(field,{format:T.RedFormat,type:T.HalfFloatType,minFilter:T.LinearFilter,magFilter:T.LinearFilter,unpackAlignment:1,needsUpdate:true})
    const v=value=>({value}),tall=about.waves.height_mm.map(x=>x*.001)
    // The waves of each guide, as they were followed in the picture.
    const waves=new T.DataTexture(Uint16Array.from(A['guide.wave']??new Float32Array(2*WAVE*about.guides),T.DataUtils.toHalfFloat),WAVE,about.guides,T.RGFormat,T.HalfFloatType)
    waves.needsUpdate=true
    const thickOf=a=>Math.exp(-5.888*Math.sqrt(a))
    // Hairs the head really has for each clump, times their thickness: how much shade a clump throws.
    const real=(about.long?110000:120000)/n
    const u=this.uniforms={...shared,guidePlace:v(guides.place),guideSide:v(guides.sides),guideWall:v(guides.walls),guideWave:v(waves),clumpBook:v(bookTexture),clumpPlace:v(this.shape.textures[0]),clumpSide:v(this.shape.textures[1]),
      clumpLight:v(this.lit.textures[0]),clumpRoom:v(this.lit.textures[1]),clumpShine:v(this.lit.textures[2]),envMap:v(null),envSize:v(8),eyeAt:v(new T.Vector3()),hairVolume:v(this.volume.texture),headField:v(field),toHead:v(new T.Matrix4()),toHeadBack:v(new T.Matrix4()),
      fieldLow:v(new T.Vector3(...f.corner).addScalar(-f.cell/2)),fieldSpan:v(new T.Vector3(...f.count).multiplyScalar(f.cell)),
      skullBall:v(new T.Vector4()),skullMiddle:v(new T.Vector3(...about.middle)),partNormal:v(new T.Vector3(...(about.parting?.normal??[1,0,0]))),partFirst:v(new T.Vector4(...(about.parting?.first??[0,1,0]),about.parting?.span??0)),hairLow:v(new T.Vector3()),hairCell:v(.005),hairGrid:v(G),hairAcross:v(size.across),amount:v(0),clumps:v(n),P:v(about.points),
      gather:v(about.long?.34:.45),wetAll:shared.wet,time:v(0),waveTall:v(new T.Vector2(tall[0],tall[1])),
      hairOn:v(1),thick:v(HAIR),wander:v(new T.Vector2(.75*tall[1],.35*tall[2])),tight:v(about.long?.85:.7),gloss:v(.09),grey:v(about.grey??0),absorbs:v(new T.Vector3(...about.absorbs)),
      hairThick:v(new T.Vector3(...about.absorbs.map(thickOf))),passed:v(new T.Vector3(...about.absorbs.map(dimming))),castWide:v(.00105)}
    this.real=real*.00007
    const pass=(fragmentShader,vertexShader=quad,extra={})=>new T.ShaderMaterial({glslVersion:T.GLSL3,uniforms:u,vertexShader:'precision highp float;'+vertexShader,fragmentShader,depthTest:false,depthWrite:false,blending:T.NoBlending,toneMapped:false,...extra})
    const water=stage.water
    const wet=water?.glsl?`${water.glsl}\nfloat wetHere(vec2 q){return wetAt(q).x;}`:'float wetHere(vec2 q){return 0.;}'
    if(water?.uniforms)Object.assign(u,water.uniforms)
    this.bend=pass(bend(K).replace('WET',wet))
    this.pour=pass(pourFragment,pourVertex(K),{blending:T.CustomBlending,blendEquation:T.AddEquation,blendSrc:T.OneFactor,blendDst:T.OneFactor,transparent:true})
    this.shade=pass(shade(K).replaceAll('STEPS',stage.tier==='phone'?'4':'6').replaceAll('SIDES',stage.tier==='phone'?'5':'8').replaceAll('GROW',stage.tier==='phone'?'2.1':'1.7'))
    const empty=(count,Kind=T.Mesh,m)=>{const g=new T.BufferGeometry();g.setDrawRange(0,count);const o=new Kind(g,m);o.frustumCulled=false;return o}
    this.sheet=empty(3)
    this.drops=empty(n*((K+1)/2),T.Points,this.pour)
    this.scene=new T.Scene();this.scene.matrixWorldAutoUpdate=false
    this.camera=new T.Camera()

    // The largest ball inside the head, a little smaller still: what is behind it cannot be seen.
    const {corner,cell,count:N}=f,m=about.middle,q=m.map((x,i)=>Math.round((x-corner[i])/cell)),inside=-A.field[(q[2]*N[1]+q[1])*N[0]+q[0]]
    this.ball={at:new T.Vector3(...m),radius:.88*Math.max(0,inside)}
    const half3=a=>{const b=new T.InstancedBufferAttribute(a,3);b.isFloat16BufferAttribute=true;return b}
    const O=A['strand.offset'],C=A['strand.clump']
    const make=({p,index},offset,clump,material,Kind=T.Mesh)=>{
      const g=new T.InstancedBufferGeometry()
      g.setAttribute('position',p);if(index)g.setIndex(index)
      g.setAttribute('offset',offset);g.setAttribute('clump',clump)
      g.instanceCount=clump.count
      const m=new Kind(g,material)
      m.frustumCulled=false
      stage.scene.add(m)
      return m
    }
    // Three groups by length, longer hairs with more points; each group in every way it can be drawn, on the same data.
    let first=0
    this.parts=[]
    const some_=(first,some)=>[half3(O.subarray(3*first,3*(first+some))),new T.InstancedBufferAttribute(C.subarray(first,first+some),1)]
    const hairs=(shape,first,[offset,clump],extra={})=>make(shape,offset,clump,new T.ShaderMaterial({uniforms:{...u,seed:v(first)},vertexShader:strandVertex(K),fragmentShader:strandFragment,side:T.DoubleSide,...extra}))
    about.groups.forEach((n,i)=>{
      const some=Math.floor(n*size.share)
      if(some>0){
        const data=some_(first,some)
        LEVELS.forEach((l,level)=>{
          const m=hairs(ribbon(K,Math.min(l.step*[1,2,3][i],(K-1)/6)),first,data)
          m.name='Hair of the head '+'ABC'[i]+level
          m.level=level;m.most=some;m.visible=false
          this.parts.push(m)
        })
      }
      first+=n
    })
    this.count=this.parts.reduce((s,m)=>s+(m.level?0:m.most),0)
    this.on=true
    // The hairs that stand off, thinner than anything a pixel can show, are laid over the finished picture.
    const few=Math.round(LOOSE*this.count),pick=new Uint16Array(3*few),of=new Uint16Array(few)
    for(let i=0;i<few;i++){const j=Math.floor((i+.37)*about.strands/few);pick.set(O.subarray(3*j,3*j+3),3*i);of[i]=C[j]}
    this.loose=hairs(ribbon(K,1),70000,[half3(pick),new T.InstancedBufferAttribute(of,1)],{defines:{LOOSE:''},transparent:true,depthWrite:false})
    this.loose.name='Loose hairs';this.loose.renderOrder=5
    const edge=[]
    for(let i=0;i<about.strands;i++)if(half(A['clump.look'][4*C[i]+1])>.35)edge.push(i)
    const thin=Math.min(edge.length,Math.round(WISPS*size.share)),fine=new Uint16Array(3*thin),fineOf=new Uint16Array(thin)
    for(let i=0;i<thin;i++){const j=edge[Math.floor((i+.5)*edge.length/thin)];fine.set(O.subarray(3*j,3*j+3),3*i);fineOf[i]=C[j]}
    this.wisps=hairs(ribbon(K,(K-1)/8),90000,[half3(fine),new T.InstancedBufferAttribute(fineOf,1)],{defines:{WISP:''},transparent:true,depthWrite:false})
    this.wisps.name='Fine hairs of the hairline';this.wisps.renderOrder=6
    // A fair sample of all of them casts the shadow.
    const some=Math.min(5000,this.count>>1),o=new Uint16Array(3*some),c=new Uint16Array(some)
    for(let i=0;i<some;i++){const j=Math.floor(i*about.strands/some);o.set(O.subarray(3*j,3*j+3),3*i);c[i]=C[j]}
    this.caster=make(ribbon(K,(K-1)/12),half3(o),new T.InstancedBufferAttribute(c,1),new T.ShaderMaterial({vertexShader:'void main(){gl_Position=vec4(2.,2.,2.,1.);}',fragmentShader:'void main(){gl_FragColor=vec4(0.);}'}))
    this.caster.name='Shadow of the hair'
    this.caster.castShadow=true
    stage.body.geometry.setAttribute('scalp',new T.BufferAttribute(A['skin.scalp'],4,true))
    this.undo=stage.patch(stage.body,'hair',under(u))
    this.caster.customDepthMaterial=new T.ShaderMaterial({uniforms:u,vertexShader:castVertex(K),fragmentShader:castFragment,side:T.DoubleSide})
  }

  render(object,material,target,clear=false){
    const {renderer}=this.stage
    object.material=material
    this.scene.children[0]=object
    object.parent=this.scene
    renderer.setRenderTarget(target)
    if(clear)renderer.clear(true,false,false)
    renderer.render(this.scene,this.camera)
  }

  step(dt,t){
    const {renderer}=this.stage,{guides,uniforms:u,size}=this
    u.time.value=t
    const room=this.stage.scene.environment
    if(room){u.envMap.value=room;u.envSize.value=Math.log2(room.image?.height??256)}
    u.eyeAt.value.setFromMatrixPosition(this.stage.camera.matrixWorld)
    u.toHead.value.copy(guides.head).invert()
    P.copy(this.ball.at).applyMatrix4(guides.head)
    u.toHeadBack.value.makeTranslation(P.x,P.y,P.z)
    u.skullBall.value.set(P.x,P.y,P.z,this.ball.radius)
    const low=guides.low,high=guides.high,pad=.014,cam=this.stage.camera
    P.set((low.x+high.x)/2,(low.y+high.y)/2,(low.z+high.z)/2)
    this.far(2*Math.max(.05,P.distanceTo(E.setFromMatrixPosition(cam.matrixWorld)))/(cam.projectionMatrix.elements[5]*u.pixels.value))
    // Light changes slowly: half of the clumps one frame, the other half the next, and where the hair is in space only once for both. When
    // frames run late the round takes four.
    const parts=this.stage.tier==='phone'||(this.stage.effort??1)<.75?4:2
    this.turn=this.turn===undefined?-1:(this.turn+1)%parts
    const pours=this.turn<1
    if(pours){
      u.hairCell.value=Math.max(.004,(Math.max(high.x-low.x,high.y-low.y,high.z-low.z)+2*pad)/(size.grid-2))
      u.hairLow.value.set((low.x+high.x)/2,(low.y+high.y)/2,(low.z+high.z)/2).addScalar(-u.hairCell.value*size.grid/2)
      u.amount.value=this.real/u.hairCell.value**3
    }
    const was=renderer.getRenderTarget(),auto=renderer.autoClear,shadow=renderer.shadowMap.autoUpdate,alpha=renderer.getClearAlpha()
    renderer.getClearColor(was_)
    renderer.autoClear=false
    renderer.shadowMap.autoUpdate=false
    renderer.setClearColor(0,0)
    try{
      this.render(this.sheet,this.bend,this.shape)
      if(pours)this.render(this.drops,this.pour,this.volume,true)
      const rows=this.lit.height/parts
      this.lit.scissor.set(0,Math.max(0,this.turn)*rows,this.lit.width,this.turn<0?this.lit.height:rows)
      this.render(this.sheet,this.shade,this.lit)
    }finally{renderer.setRenderTarget(was);renderer.autoClear=auto;renderer.shadowMap.autoUpdate=shadow;renderer.setClearColor(was_,alpha)}
  }

  // Fewer hairs with fewer points when the head is small in the picture. `pixel` is what one covers there, in metres.
  far(pixel){
    const was=this.level??0
    let level=LEVELS.findIndex(l=>pixel<l.upTo)
    if(Math.abs(level-was)===1&&pixel>LEVELS[Math.min(level,was)].upTo*.93&&pixel<LEVELS[Math.min(level,was)].upTo*1.07)level=was
    this.level=level
    const share=Math.max(.06,Math.min(1,HAIR/(.25*pixel))*(this.stage.effort??1))
    for(const m of this.parts){m.visible=this.on&&m.level===level;m.geometry.instanceCount=Math.ceil(m.most*share)}
    this.loose.visible=this.wisps.visible=this.on&&level<2
    this.uniforms.thick.value=HAIR/share**.8
  }

  get drawn(){return this.parts.filter(m=>m.level===this.level)}

  show(on){this.on=on;for(const m of this.parts)m.visible=on&&m.level===this.level;this.caster.visible=on;this.loose.visible=this.wisps.visible=on;this.uniforms.hairOn.value=+on}

  dispose(){
    this.undo?.()
    this.stage.body.geometry.deleteAttribute('scalp')
    for(const m of [...this.parts,this.loose,this.wisps,this.caster]){m.removeFromParent();m.geometry.dispose();m.material.dispose();m.customDepthMaterial?.dispose()}
    for(const m of [this.bend,this.pour,this.shade])m.dispose()
    for(const o of [this.sheet,this.drops])o.geometry.dispose()
    for(const r of [this.shape,this.lit,this.volume])r.dispose()
    this.uniforms.clumpBook.value.dispose();this.uniforms.guideWave.value.dispose();this.uniforms.headField.value.dispose()
  }
}
// How much of each colour is lost for good at every hair that light from all sides passes on its way in: the share a hair swallows, and how much it
// turns light back (diffusion with forward scattering, from the lobes of hair_optics.py at their middle tilt).
const dimming=sigma=>{const t=Math.exp(-1.75*sigma),ahead=.80*t,back=.10+.07*t*t,all=ahead+back;return .6*Math.sqrt(3*(1-all)*(1-(ahead-back)))}
const was_=new T.Color(),P=new T.Vector3(),E=new T.Vector3()
