// Hair of the head, drawn. A few hundred guides are bent into thousands of clumps, and each drawn hair keeps its place in its clump.
// Every frame, on the graphics card: clumps -> how much hair is where -> how much light reaches each clump -> the hairs themselves.

import * as T from 'three'
import {glsl as lightGlsl} from './light.js'

const ROWS=2048
const LIT=2   // light is worked out at every second point of a clump and smoothed between
const WAVE=41 // places along a guide where its waves are kept, as in hair_scalp.py
const HAIR=.000043 // half the width of a hair, metres
const LOOSE=.12 // the share of the hairs that stand off from the rest
const SIZES={desk:{points:73,share:1,grid:176,across:14},phone:{points:25,share:.3,grid:48,across:8}}
// Hairs are drawn at their real width, thinner than a pixel: with four samples a pixel, very many of them come out as one soft mass. From further
// away there are fewer, wider ones, and with fewer points. By how much of the head one pixel covers, in metres.
const LEVELS=[{upTo:4.2e-4,step:1},{upTo:9e-4,step:2},{upTo:1e9,step:3}]

export const quad=`out vec2 at;void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));at=p;gl_Position=vec4(p*2.-1.,0.,1.);}`

// Where things are kept in the textures.
export const books=K=>`
const int K=${K},ROWS=${ROWS};
ivec2 spot(int clump,int k){return ivec2(k+K*(clump/ROWS),clump%ROWS);}
const int KL=(K-1)/${LIT}+1;
ivec2 litSpot(int clump,int k){return ivec2(k+KL*(clump/ROWS),clump%ROWS);}
ivec2 page(int clump,int k){return ivec2(k+7*(clump/ROWS),clump%ROWS);}
float chance(float n){uint h=uint(int(floor(n*16.+.5)));h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;h^=h>>16;return float(h>>8)/16777216.;}`

const bend=K=>`precision highp float;precision highp int;precision highp sampler2D;precision highp sampler3D;
layout(location=0) out vec4 outPlace;layout(location=1) out vec4 outSide;
uniform sampler2D guidePlace,guideStill,guideSide,guideWall,guideWave,clumpBook,outlineFit,frontFit,browFit,earLevel,clumpFill;uniform float filled,frames;uniform vec3 planes[6];uniform float planeCount;uniform float moved;uniform vec4 earLow,earSpan;uniform sampler3D headField;uniform mat4 toHead;uniform vec3 fieldLow,fieldSpan;
uniform mat4 toHeadBack;uniform float P,swell,crown,sheet,arch,loft,inner,gather,locks,layered,wetAll,time,tousle,veil;uniform vec2 waveTall,stir;uniform int clumps;uniform vec3 breath,partNormal,skullMiddle;uniform vec4 partFirst;
${books(K)}
WET
vec2 ride(int g,float u){
  float f=clamp(u,0.,1.)*${WAVE-1}.;int i=int(min(floor(f),${WAVE-2}.));float t=f-float(i);
  vec2 a=texelFetch(guideWave,ivec2(max(i-1,0),g),0).xy,b=texelFetch(guideWave,ivec2(i,g),0).xy,c=texelFetch(guideWave,ivec2(i+1,g),0).xy,e=texelFetch(guideWave,ivec2(min(i+2,${WAVE-1}),g),0).xy;
  return b+.5*t*(c-a+t*(2.*a-5.*b+4.*c-e+t*(3.*(b-c)+e-a)));
}
// Over the crown hair lies smooth, drawn by what hangs from it. Waves begin beside the temples and are full at the jaw.
float down(vec3 p){return mix(crown,1.,1.-smoothstep(-.065,.055,(toHead*vec4(p,1.)).y-skullMiddle.y));}
// Smooth curve through a guide's points with the waves that ride on it; the slope and side of the curve without them.
void run(int g,float u,float full,float gone,out vec4 p,out vec3 d,out vec4 s){
  float f=clamp(u,0.,1.)*(P-1.);int i=int(min(floor(f),P-2.)),n=int(P)-1;float t=f-float(i);
  vec4 b=texelFetch(guidePlace,ivec2(i,g),0),c=texelFetch(guidePlace,ivec2(i+1,g),0);
  vec3 a=i>0?texelFetch(guidePlace,ivec2(i-1,g),0).xyz:2.*b.xyz-c.xyz,e=i<n-1?texelFetch(guidePlace,ivec2(i+2,g),0).xyz:2.*c.xyz-b.xyz;
  vec3 q=.5*(c.xyz-a),r=.5*(e-b.xyz),x=2.*(b.xyz-c.xyz)+q+r,y=3.*(c.xyz-b.xyz)-2.*q-r;
  p=vec4(((x*t+y)*t+q)*t+b.xyz,mix(b.w,c.w,t));d=((3.*x*t+2.*y)*t+q);
  s=mix(texelFetch(guideSide,ivec2(i,g),0),texelFetch(guideSide,ivec2(i+1,g),0),t);
  vec3 way=normalize(d),aside=normalize(s.xyz-way*dot(s.xyz,way));
  // Every lock is restless in its own way: neighbours part, cross and come together again.
  float n_=float(g),a1=6.2831853*(gone/(.040+.022*chance(n_+31.))+chance(n_+47.)),a2=6.2831853*(gone/(.019+.010*chance(n_+59.))+chance(n_+61.));
  vec2 w=ride(g,u)*full+smoothstep(.015,.09,gone)*full*(stir.x*vec2(sin(a1),cos(a1*.93+4.*chance(n_+13.)))+stir.y*vec2(sin(a2),cos(a2*1.05+4.*chance(n_+17.))));
  w*=down(p.xyz);
  // Over forehead and crown it does not lie like a cap: one lock arches over the next, each at its own pace. From behind, where the weight below draws it, it lies smooth.
  if(loft>0.){
    vec3 h_=(toHead*vec4(p.xyz,1.)).xyz-skullMiddle;
    float a3=6.2831853*(gone/(.036+.026*chance(n_+71.))+chance(n_+73.));
    w+=loft*full*smoothstep(-.03,.05,h_.y)*smoothstep(-.06,.02,h_.z)*smoothstep(.008,.03,gone)*vec2(.25*cos(a3),sin(a3));
  }
  p.xyz+=aside*w.x+cross(way,aside)*w.y;
}
vec3 guideAt(int g,float x){int i=int(min(floor(x),P-2.));return mix(texelFetch(guidePlace,ivec2(i,g),0).xyz,texelFetch(guidePlace,ivec2(i+1,g),0).xyz,x-float(i));}
// The skin beside a guide, as a plane. Only good near the guide, so the three are mixed like the guides themselves, and where they disagree
// (one guide before the shoulder, one behind it) nothing is moved.
vec4 wall(int g,float u){float f=clamp(u,0.,1.)*(P-1.);int i=int(min(floor(f),P-2.));return mix(texelFetch(guideWall,ivec2(i,g),0),texelFetch(guideWall,ivec2(i+1,g),0),f-float(i));}
// Eased: a wave that dips into the shoulder flattens on it instead of being bent over an edge.
float eased(float h,float ease){return .5*(sqrt(h*h+ease*ease)-h);}
vec3 clear(vec3 p,vec4 w,float gap,float ease){float firm=length(w.xyz);if(firm<.25)return p;w/=firm;return p+w.xyz*min(.014,eased(dot(p,w.xyz)-w.w-gap,ease))*smoothstep(.25,.85,firm);}
// Out of head and ears.
vec3 skull(vec3 p,float gap,float ease){
  vec3 q=((toHead*vec4(p,1.)).xyz-fieldLow)/fieldSpan,e=.0035/fieldSpan;
  if(any(lessThan(q,vec3(.02)))||any(greaterThan(q,vec3(.98))))return p;
  float d=texture(headField,q).r,push=eased(d-gap,ease);
  if(push<1e-5)return p;
  vec3 n=vec3(texture(headField,q+vec3(e.x,0.,0.)).r-texture(headField,q-vec3(e.x,0.,0.)).r,texture(headField,q+vec3(0.,e.y,0.)).r-texture(headField,q-vec3(0.,e.y,0.)).r,
    texture(headField,q+vec3(0.,0.,e.z)).r-texture(headField,q-vec3(0.,0.,e.z)).r);
  return p+transpose(mat3(toHead))*n/max(1e-5,length(n))*min(.01,push);
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);
  int k=px.x%K,id=px.y+ROWS*(px.x/K);
  if(id>=clumps){outPlace=outSide=vec4(0.);return;}
  vec4 A=texelFetch(clumpBook,page(id,0),0),B=texelFetch(clumpBook,page(id,1),0),C=texelFetch(clumpBook,page(id,2),0),D=texelFetch(clumpBook,page(id,3),0);
  float cut=C.w,len=D.w,u=float(k)/float(K-1),v=u*cut,wet=max(wetAll,wetHere(D.xy));
  // Toward the tip a clump leans to its nearest guide: that is what makes locks.
  float g=max(mix(gather,.96,wet)*smoothstep(.12,.9,u)+.22*(1.-wet)*smoothstep(.6,1.,u),locks*smoothstep(.006,.045,v*len))*smoothstep(.012,.05,len*cut); // stubble stands on its own
  vec4 p0,p1,p2,s0,s1,s2;vec3 d0,d1,d2;
  float full=1.-.55*wet;
  float r=v*len;
  run(int(A.x),v,full,r,p0,d0,s0);
  // Only what one sees lies in locks. Beneath them hair fills the space evenly, or one would look right through between two locks.
  g*=mix(1.,mix(inner,1.,smoothstep(.3,.75,p0.w)),(1.-wet)*smoothstep(.1,.3,len*cut));
  // Nor does all of what one sees: a part joins no lock, hangs evenly between them and veils the gaps.
  g*=mix(1.,.25,step(chance(float(id)+301.),veil)*(1.-wet));
  // Over the crown it lies as one sheet; locks form where it hangs.
  if(crown<.999)g*=mix(sheet,1.,(down(p0.xyz)-crown)/(1.-crown)+wet);
  vec3 w=mix(B.xyz,vec3(1.,0.,0.),g);
  run(int(A.y),v,full,r,p1,d1,s1);run(int(A.z),v,full,r,p2,d2,s2);
  // Where guides part, one before the shoulder and one behind it, the clump goes with the nearest; between them it would run through the body.
  vec3 r0=texelFetch(guidePlace,ivec2(0,int(A.x)),0).xyz;
  vec2 part=vec2(distance(p0.xyz,p1.xyz)-distance(r0,texelFetch(guidePlace,ivec2(0,int(A.y)),0).xyz),distance(p0.xyz,p2.xyz)-distance(r0,texelFetch(guidePlace,ivec2(0,int(A.z)),0).xyz));
  w.yz*=1.-smoothstep(.015,.045,part);w/=w.x+w.y+w.z;
  vec4 p=w.x*p0+w.y*p1+w.z*p2,s=w.x*s0+w.y*s1+w.z*s2;
  vec3 way=normalize(w.x*d0+w.y*d1+w.z*d2),side=normalize(s.xyz-way*dot(s.xyz,way)),up=cross(way,side);
  vec3 off=C.xyz*.001;
  float keep=1.-g*.8;
  p.xyz+=way*off.x*(1.-smoothstep(0.,.2,u))+(side*off.y+up*off.z)*keep;
  // One lock lies a little higher on the head than the next.
  vec3 up_=normalize(p0.xyz-vec3(toHeadBack[3]));
  p.xyz+=up_*layered*(crown<.999?mix(.3,1.,(down(p0.xyz)-crown)/(1.-crown)):1.)*(chance(A.x+77.)-.5)*smoothstep(.008,.05,r)*(1.-smoothstep(.12,.22,r))*(1.-.7*wet)*smoothstep(.05,.12,len*cut);
  // Beside the parting hair stands up from the skin and bends over within a centimetre, which is finer than guides are.
  float rise=texelFetch(clumpBook,page(id,4),0).w,near_=r/.0055;
  if(rise>0.&&near_<9.){
    // Right at the line it goes straight up first, and where the parting runs out, a little past it: there the two sides close over it.
    vec3 h_=(toHead*vec4(r0,1.)).xyz-skullMiddle;
    float turn_=atan(dot(h_,cross(partNormal,partFirst.xyz)),dot(h_,partFirst.xyz)),lean=partFirst.w>0.?mix(.6,1.7,smoothstep(.3,.75,turn_/partFirst.w))*(1.-smoothstep(.006,.014,abs(dot(h_,partNormal))))*step(-.15,turn_)*step(turn_,partFirst.w+.1):0.;
    p.xyz+=(up_-lean*normalize(d0-up_*dot(d0,up_)))*rise*near_*exp(1.-near_)*(1.-.5*wet);
  }
  // Along the forehead it rises into the scalp first, beside the parting straight up, and then bends over to where its guides run.
  vec4 stand=texelFetch(clumpBook,page(id,5),0);
  float turned_=r/max(1e-4,stand.w);
  if(turned_<9.)p.xyz+=transpose(mat3(toHead))*stand.xyz*(arch*turned_*exp(1.-turned_)*(1.-.5*wet));
  // Each clump also swings a little by itself, an octave below the waves of its lock.
  float own=float(id),free=mix(1.,.45,s.w)*smoothstep(.01,.06,r)*(1.-.6*wet)*down(p.xyz);
  float turn=6.2831853*(r/(.030*(.75+.5*chance(own+5.)))+chance(own+9.));
  p.xyz+=(side*sin(turn)+up*cos(turn*.95+2.))*waveTall.y*.5*free;
  float slow=6.2831853*(r/(.058*(.75+.5*chance(own+15.)))+chance(own+19.));
  p.xyz+=(side*sin(slow)*1.2+up*(.5+.6*cos(slow*.9+1.)))*tousle*smoothstep(.006,.05,r)*(1.-.7*wet);
  // On the head wavy hair rises and dips in broad swells that run across it, neighbours together. Each swell catches the light, and the dip behind it lies darker.
  if(swell>0.){
    vec3 h3=(toHead*vec4(r0,1.)).xyz-skullMiddle,h4=(toHead*vec4(p.xyz,1.)).xyz-skullMiddle;
    float on3=smoothstep(-.045,.025,h4.y)*smoothstep(.012,.045,r)*(1.-.8*wet),turn3=r/.052+.55*sin(27.*h3.z+1.7*sin(19.*h3.x)+.6)+.35*sin(41.*h3.x-23.*h3.z+2.)+.10*(chance(A.x+131.)-.5);
    p.xyz+=up_*swell*on3*sin(6.2831853*turn3);
  }
  // Along the outline a few locks curl away from the rest.
  float lone=A.w*.001*smoothstep(.1,.8,u)*(1.-.7*wet);
  if(lone>0.){
    vec3 out_=p.xyz-vec3(toHeadBack[3]);out_.y=0.;out_=normalize(out_);
    float round_=6.2831853*(r/(.105+.045*chance(A.x+3.))+chance(A.x+8.));
    p.xyz+=out_*lone*(.45+.55*u+.6*sin(round_))+cross(way,out_)*lone*.75*cos(round_);
  }
  // Small unrest in moving air, larger outside than in the thick of it.
  float gust=length(breath);
  p.xyz+=breath*.0022*u*u*(.3+.7*p.w)*sin(time*(9.+5.*chance(float(id)))+6.28*chance(float(id)+3.)+3.*u)*min(1.,gust);
  // All that is read in pictures holds for hair at rest. What the wind or a turn of the head has carried off from there goes without it, or it would be laid into the face.
  float at3=clamp(v,0.,1.)*(P-1.);int i3=int(min(floor(at3),P-2.));
  vec4 w3=mix(texelFetch(guideStill,ivec2(i3,int(A.x)),0),texelFetch(guideStill,ivec2(i3+1,int(A.x)),0),at3-float(i3)),n3=mix(texelFetch(guidePlace,ivec2(i3,int(A.x)),0),texelFetch(guidePlace,ivec2(i3+1,int(A.x)),0),at3-float(i3));
  float gone3=w3.w>.5?distance((toHead*vec4(n3.xyz,1.)).xyz,w3.xyz):0.,rests=1.-smoothstep(.008,.032,gone3);
  // What was missing to her outline in the pictures when the hair came to rest, or too much, one picture after the other: away from the skull above its middle, sideways
  // below it. Where there is too much, what lies close to head and neck stays, and the rest moves up to it.
  for(int o_=0;o_<int(planeCount);o_++){
    vec3 plane_=planes[o_],side_=vec3(plane_.x,0.,-plane_.y),q_=(toHead*vec4(p.xyz,1.)).xyz-skullMiddle; // sideways, as seen from where it was taken
    float a_=dot(q_,side_),flat_=max(1e-4,length(vec2(a_,q_.y))),high_=q_.y>0.?atan(abs(a_),q_.y)/3.14159265:.5+min(.5,-q_.y/.30);
    float near2=q_.y>0.?flat_*flat_/max(1e-6,dot(q_,q_)):a_*a_/max(1e-6,dot(q_.xz,q_.xz)),row_=2.*float(o_);
    float fit_=.001*moved*(1.-smoothstep(.015,.060,gone3))*mix(texture(outlineFit,vec2(high_,(row_+1.5)/12.)).r,texture(outlineFit,vec2(high_,(row_+.5)/12.)).r,smoothstep(-.012,.012,a_))*near2*near2*smoothstep(.003,.022,r)*(1.-.6*wet);
    if(fit_<0.)fit_*=smoothstep(0.,.02,texture(headField,clamp((q_+skullMiddle-fieldLow)/fieldSpan,.02,.98)).r)*mix(1.,mix(smoothstep(.055,.115,abs(a_)),1.,smoothstep(-.03,.01,q_.y)),plane_.z);
    p.xyz+=transpose(mat3(toHead))*(q_.y>0.?(side_*a_+vec3(0.,q_.y,0.))/flat_:side_*sign(a_))*fit_;
  }
  // How far in over the forehead and before the temples it comes, seen from the front, was read there too. Hair behind the edge comes along, the further back the less, and
  // each stays rooted where it grows: so it falls loosely over the skin there and arches back. Only hair that runs past the edge makes it; what rises from its root there
  // straight away from the face, as in the middle of a forehead, stays as it is.
  {
    vec3 h5=1000.*((toHead*vec4(p.xyz,1.)).xyz-skullMiddle);
    float r5=max(1.,length(h5.xy)),a5=atan(h5.x,h5.y)/3.8397244+.5;
    if(h5.z>0.&&a5>0.&&a5<1.&&r>.002){
      vec2 F5=texture(browFit,vec2((a5*63.+.5)/64.,.5)).rg;
      vec3 n5=normalize(h5),t5=vec3(h5.xy/r5,0.);t5-=n5*dot(t5,n5);
      p.xyz+=transpose(mat3(toHead))*(t5/max(.3,length(t5)))*(.001*moved*rests*F5.r*smoothstep(.25,.75,1.-pow(dot(normalize(mat3(toHead)*way),normalize(t5)),2.))*smoothstep(.003,.016,r)*exp(-max(0.,r5-F5.g)/20.)*smoothstep(5.,30.,h5.z)*(1.-.6*wet));
    }
  }
  // How far forward it hangs beside the face, and over an ear where hair covers it, was read in the pictures from the sides. What lacks to that at rest is added here too.
  // Down to the ear's lobe only hair that falls from further up makes that edge, its outer layers, and it passes clear of the ear; what grows at the temple goes back below it.
  // In millimetres.
  if(earLow.x<900.){
    vec3 h2=1000.*((toHead*vec4(p.xyz,1.)).xyz-skullMiddle);
    bool left_=h2.x>0.;
    float far2=abs(h2.x),top2=left_?earSpan.x:earSpan.y,low2=left_?earSpan.z:earSpan.w,at2=(top2-h2.y)/155.,root2=1000.*((toHead*vec4(r0,1.)).y-skullMiddle.y)-top2;
    float on2=moved*rests*smoothstep(-.42,.02,at2)*(1.-smoothstep(.85,1.,at2))*smoothstep(22.,36.,far2)*smoothstep(.02,.05,r)*(1.-.6*wet)*mix(1.,smoothstep(.25,.5,p.w)*smoothstep(18.,40.,root2),smoothstep(low2-14.,low2,h2.y));
    if(on2>0.){
      vec2 F=texture(frontFit,vec2((clamp(at2,0.,1.)*31.+.5)/32.,left_?.25:.75)).rg;
      // The edge closes: what hangs a little before it comes back to it, and what lies behind it comes along, the further back the less. Above the lobe, hair far before the
      // edge is on its way back over the ear and goes in below.
      float ahead2=h2.z-F.g,z2=h2.z+on2*(ahead2>0.?mix(F.r-.6*min(ahead2,12.),0.,smoothstep(9.,34.,ahead2)*smoothstep(low2-14.,low2,h2.y)):F.r*exp(ahead2/mix(20.,48.,p.w))),out2=0.;
      vec2 e2=(vec2(z2,h2.y)-(left_?earLow.xy:earLow.zw))/vec2(96.,128.),in2=min(e2,1.-e2);
      if(min(in2.x,in2.y)>0.){
        // The front edge lies on the ear, and the further back the thicker the hair stands on it.
        float back2=max(0.,F.g+F.r-z2);
        out2=texture(earLevel,vec2(e2.x,.5*(e2.y*63.+.5)/64.+(left_?0.:.5))).r+1.5+7.*p.w*p.w+.3*back2-far2;
        out2=on2*smoothstep(0.,.12,min(in2.x,in2.y))*(out2>0.?min(out2,18.):max(out2,-15.)*exp(-back2/16.)*smoothstep(-.02,.10,at2));
      }
      p.xyz+=transpose(mat3(toHead))*vec3((left_?1.:-1.)*out2,0.,z2-h2.z)*.001;
    }
  }
  // How it lies at rest, laid down in directions of its own, so it swings along. These follow the course of its guide over the last few centimetres and not its slope at this one
  // place, or the end of a lock that is thrown about would turn over with every kink.
  if(filled>0.||frames>.5){
    float f8=clamp(v,0.,1.)*(P-1.);
    vec3 along_=normalize(guideAt(int(A.x),f8)-guideAt(int(A.x),max(0.,f8-5.))+way*.012*(1.-smoothstep(1.,5.,f8))),beside_=texelFetch(guideSide,ivec2(int(max(0.,f8-2.5)),int(A.x)),0).xyz;
    beside_=normalize(beside_-along_*dot(beside_,along_));
    if(frames>.5){outPlace=vec4(along_,0.);outSide=vec4(beside_,wet);return;}
    vec3 to_=texelFetch(clumpFill,px,0).xyz*(.001*filled*(1.-.7*wet));
    p.xyz+=along_*to_.x+beside_*to_.y+cross(along_,beside_)*to_.z;
  }
  float gap=.0022*smoothstep(.004,.016,r),far_=smoothstep(.03,.09,r);
  if(gap>0.)p.xyz=skull(clear(p.xyz,w.x*wall(int(A.x),v)+w.y*wall(int(A.y),v)+w.z*wall(int(A.z),v),gap,.006*far_),gap,.0025*far_);
  outPlace=p;outSide=vec4(side,wet);
}`

// Every point of every clump leaves its share of hair in the nine cells around it, in the layer above or below by chance: many points share a cell,
// so together they come out as smooth as if each had filled both. The cells must be finer than a lock, or the dark between locks is lost.
const pourVertex=K=>`precision highp float;precision highp sampler2D;
uniform sampler2D clumpPlace,clumpBook;uniform vec3 hairLow;uniform float hairCell,amount;uniform int hairGrid,hairAcross;
out vec2 mine;out float load;
${books(K)}
void main(){
  int k=gl_VertexID%K,id=gl_VertexID/K;
#ifdef WIDE
  // The same once more in cells four times as large, in tiles at the end that no layer uses.
  float big=4.;
#else
  float big=1.;
#endif
  int G=hairGrid/int(big);
  vec3 g=(texelFetch(clumpPlace,spot(id,k),0).xyz-hairLow)/(hairCell*big)-.5;
  vec4 D=texelFetch(clumpBook,page(id,3),0);
  float z=floor(g.z+chance(float(gl_VertexID)));
  vec2 f=floor(g.xy+.5);
  load=amount/(big*big*big)*D.w*texelFetch(clumpBook,page(id,2),0).w*texelFetch(clumpBook,page(id,6),0).w/float(K-1);
  // The hairs of a lock end at different heights, see their own shader: toward the tips fewer and fewer are left.
  load*=clamp(sqrt(max(0.,.96-float(k)/float(K-1))/.46),.04,1.);
  bool lost=any(lessThan(f,vec2(1.)))||any(greaterThan(f,vec2(float(G-2))))||z<0.||z>float(G-1);
  int layer=int(z);
#ifdef WIDE
  vec2 within=vec2(float(layer%4),float(layer%16/4))*float(G);layer=hairGrid+layer/16;
#else
  vec2 within=vec2(0.);
#endif
  vec2 tile=vec2(float(layer%hairAcross),float(layer/hairAcross))*float(hairGrid)+within,size=vec2(float(hairGrid*hairAcross),float(hairGrid*((hairGrid+hairAcross-1)/hairAcross)));
  mine=tile+g.xy+.5;
  gl_Position=lost?vec4(2.,2.,2.,1.):vec4((tile+f+.5)/size*2.-1.,0.,1.);
  gl_PointSize=3.;
}`
export const pourFragment=`precision highp float;in vec2 mine;in float load;out vec4 o;void main(){vec2 d=abs(gl_FragCoord.xy-mine),e=max(vec2(0.),1.5-d),w=mix(.75-d*d,.5*e*e,step(.5,d));o=vec4(w.x*w.y*load);}`

export const volumeGlsl=`
uniform highp sampler2D hairVolume;uniform vec3 hairLow;uniform float hairCell;uniform int hairGrid,hairAcross;
// Hairs crossed for each metre travelled here.
float hairAt(vec3 p){
  vec3 g=(p-hairLow)/hairCell-.5;float G=float(hairGrid);
  if(any(lessThan(g,vec3(0.)))||any(greaterThan(g,vec3(G-1.001))))return 0.;
  float z=floor(g.z);vec2 size=vec2(G*float(hairAcross),G*float((hairGrid+hairAcross-1)/hairAcross));
  vec2 a=vec2(float(int(z)%hairAcross),float(int(z)/hairAcross))*G,b=vec2(float((int(z)+1)%hairAcross),float((int(z)+1)/hairAcross))*G;
  return mix(texture(hairVolume,(a+g.xy+.5)/size).r,texture(hairVolume,(b+g.xy+.5)/size).r,g.z-z);
}
// The same from cells four times as large: for samples that stand further apart than a lock is thick, or it would show as a row of spots.
vec2 hairTile(int z,float G){int t=hairGrid+z/16;return vec2(float(t%hairAcross),float(t/hairAcross))*float(hairGrid)+vec2(float(z%4),float(z%16/4))*G;}
float hairWide(vec3 p){
  if(hairGrid<100)return hairAt(p);
  float G=float(hairGrid/4);vec3 g=(p-hairLow)/(4.*hairCell)-.5;
  if(any(lessThan(g,vec3(0.)))||any(greaterThan(g,vec3(G-1.001))))return 0.;
  float z=floor(g.z);vec2 size=vec2(float(hairGrid*hairAcross),float(hairGrid*((hairGrid+hairAcross-1)/hairAcross)));
  return mix(texture(hairVolume,(hairTile(int(z),G)+g.xy+.5)/size).r,texture(hairVolume,(hairTile(int(z)+1,G)+g.xy+.5)/size).r,g.z-z);
}`

export const shade=K=>`precision highp float;precision highp int;precision highp sampler2D;precision highp sampler3D;
layout(location=0) out vec4 outLight;layout(location=1) out vec4 outRoom;layout(location=2) out vec4 outShine;
uniform sampler2D clumpPlace,envMap;uniform sampler3D headField;uniform mat4 toHead;uniform vec3 fieldLow,fieldSpan,keyWay,rimWay,rimLight,roomLight[9],eyeAt,passed;uniform int clumps;uniform float envSize,tail,hidden,hollow,itself;uniform vec3 skullMiddle;uniform vec4 barFrom[4];uniform vec3 barTo[4];uniform float soft;
#define ENVMAP_TYPE_CUBE_UV
#define CUBEUV_TEXEL_WIDTH (1./(3.*max(exp2(envSize-2.),112.)))
#define CUBEUV_TEXEL_HEIGHT exp2(-envSize)
#define CUBEUV_MAX_MIP (envSize-2.)
#include <common>
#include <cube_uv_reflection_fragment>
${books(K)}
${volumeGlsl}
uniform vec2 roomRound; // cosine and sine of how far the room has been turned since it was painted
vec3 roomFrom(vec3 d){return vec3(d.x*roomRound.x-d.z*roomRound.y,d.y,d.x*roomRound.y+d.z*roomRound.x);}
vec3 roomAt(vec3 n){
  return max(vec3(0.),roomLight[0]+roomLight[1]*n.y+roomLight[2]*n.z+roomLight[3]*n.x+roomLight[4]*n.x*n.y+roomLight[5]*n.y*n.z
    +roomLight[6]*(3.*n.z*n.z-1.)+roomLight[7]*n.x*n.z+roomLight[8]*(n.x*n.x-n.y*n.y));
}
float toSkull(vec3 p){vec3 q=((toHead*vec4(p,1.)).xyz-fieldLow)/fieldSpan;return any(lessThan(q,vec3(0.)))||any(greaterThan(q,vec3(1.)))?.05:texture(headField,q).r;}
// Neck, shoulders and trunk are four round bars, somewhat fatter than she is. That does for the light. What hides hair from the eye has to lie well inside her.
float toBody(vec3 p,float slim){
  float d=toSkull(p);
  for(int i=0;i<4;i++){vec3 a=p-barFrom[i].xyz,b=barTo[i]-barFrom[i].xyz;d=min(d,length(a-b*clamp(dot(a,b)/max(1e-6,dot(b,b)),0.,1.))-slim*barFrom[i].w);}
  return d;
}
float toBody(vec3 p){return toBody(p,1.);}
// Hairs passed on the way out, and how much of the light the head leaves. A hair in the outermost millimetres is lit in full, and those are the hairs
// one sees; the volume is too coarse to tell them from the ones just below, so it is only asked from a cell further out.
vec2 reach(vec3 p,vec3 l,float jump,float wide,int steps){
  float t=.85*jump,d=jump,tau=0.,open=1.,on=min(0.,toBody(p)-.002);
  for(int i=0;i<steps;i++){
    vec3 q=p+l*(t+.5*d);
    tau+=(d>.009?hairWide(q):hairAt(q))*d;
    open=min(open,.5+(toBody(q)-on)*wide/(t+.5*d));
    t+=d;d*=GROW;
  }
  // The head and shoulders reach further than hair needs to be asked for.
  if(t<.12){t*=1.35;open=min(open,.5+(toBody(p+l*t)-on)*wide/t);t*=1.45;open=min(open,.5+(toBody(p+l*t)-on)*wide/t);}
  return vec2(tau,smoothstep(0.,1.,open));
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);
  int k=px.x%KL,id=px.y+ROWS*(px.x/KL);
  if(id>=clumps){outLight=outRoom=outShine=vec4(0.);return;}
  int at=${LIT}*k;
  vec3 p=texelFetch(clumpPlace,spot(id,at),0).xyz,way=normalize(texelFetch(clumpPlace,spot(id,min(at+1,K-1)),0).xyz-texelFetch(clumpPlace,spot(id,max(at-1,0)),0).xyz+1e-9),eye=normalize(eyeAt-p);
  // A broad lamp, like a window, reaches into the depth from some of its parts and not from others, so it is asked in three places. How far it
  // reaches to each side, as a share of its distance, is the uniform soft.
  vec3 kx=normalize(cross(keyWay,vec3(.31,.87,.38))),ky=cross(keyWay,kx);
  vec2 a=vec2(0.);
  int asks=soft>.1?KEYS:1;
  for(int i=0;i<asks;i++){
    float f=6.2831853*(float(i)+.25)/float(asks);
    vec3 l=asks>1?normalize(keyWay+.62*soft*(kx*cos(f)+ky*sin(f))):keyWay;
    vec2 c=reach(p,l,hairCell*1.2,asks>1?.9/soft:9.,STEPS);
    a+=vec2(c.y*exp(-.5*c.x),c.y);
  }
  a=vec2(-2.*log(max(1e-6,a.x/max(1e-4,a.y))),a.y/float(asks));
  vec2 b=dot(rimLight,vec3(1.))>0.?reach(p,rimWay,hairCell*1.2,9.,STEPS):vec2(0.);
  // The room through the hair, from every side. Light that passes many hairs is coloured by all of them: bright copper outside, deep brown inside.
  vec3 sum=vec3(0.),open_=vec3(0.),toward_=vec3(0.);
  float own_=itself*smoothstep(-.07,.03,(toHead*vec4(p,1.)).y-skullMiddle.y); // where it lies in one layer on the head; what hangs is thicker than the blur
  for(int i=0;i<SIDES;i++){
    float y=1.-(float(i)+.5)*2./float(SIDES),s=sqrt(1.-y*y),f=2.39996*float(i)+.7;
    vec3 l=vec3(s*cos(f),y,s*sin(f));
    vec2 c=reach(p,l,hairCell*1.3,4.,REACH);
    // What comes from behind goes straight on through the outermost hairs.
    float thin=exp(-.5*c.x)*.45;
    // The volume blurs the outside of the mass, so the first few hairs it counts are partly the clump itself, and would redden light that has passed nothing yet.
    c.x*=c.x/(c.x+own_+1e-4);
    // Most of it is lost at an even pace. A part goes from hair to hair nearly straight on and gets far deeper, which is why the depth of red hair is dark red and not black.
    vec3 t=mix(exp(-passed*c.x),exp(-.25*passed*c.x),tail)*c.y;
    sum+=roomAt(l)*t*(1.-thin*dot(l,eye));open_+=t;toward_+=t.g*l;
  }
  open_/=float(SIDES);toward_*=3./float(SIDES);
  // Hair beside the neck lies in a nook: the neck on one side, the jaw above, the shoulder below and more hair in front, all closer than the steps above can feel.
  vec3 n0=p-barFrom[0].xyz,n1=barTo[0]-barFrom[0].xyz;
  float nook=mix(hollow,1.,smoothstep(0.,.045,length(n0-n1*clamp(dot(n0,n1)/max(1e-6,dot(n1,n1)),0.,1.))-barFrom[0].w));
  sum*=nook;a.y*=nook;
  // Half of all sides are the hair's own mass, and still its outermost hairs together send back as much as thick hair does: what went in comes out.
  // So up to that half light counts twice, and no more than twice in a hollow.
  vec3 twice=2.*open_;
  // And how far the eye sees it: hairs deep in the mass or behind the head need not be drawn at all. In even steps, since one thin dense sheet of hair
  // caught by a long step would count as a whole bundle and leave a hole.
  vec2 seen=vec2(0.,1.);
  float on_=min(0.,toBody(p,.55)-.002),t_=hairCell;
  for(int i=0;i<9;i++){vec3 q=p+eye*t_;if(i<7)seen.x+=hairAt(q)*1.2*hairCell;seen.y=min(seen.y,.5+(toBody(q,.55)-on_)*12./t_);t_+=(i<6?1.2:5.)*hairCell;}
  seen.y=smoothstep(0.,1.,seen.y);
  // And how much hair lies behind it, up to the body if there is one: a hair with nothing behind is a single line before the wall or the skin.
  float behind=0.,body_=0.,b_=0.;
  for(int i=0;i<6;i++){
    float d=i<3?.003:.012;vec3 q=p-eye*(b_+.5*d);b_+=d;
    if(toBody(q)<-.001){body_=1.;break;}
    behind+=(i<3?hairAt(q):hairWide(q))*d;
  }
  // What the body keeps from the second lamp counts as hair before it, so there is room for how much hair lies before this clump.
  outLight=vec4(a,b.x+24.*(1.-b.y),seen.x);
  outRoom=vec4(sum/float(SIDES)*2./sqrt(sqrt(1.+twice*twice*twice*twice)),seen.y*exp(-.12*seen.x)<hidden?-1.:min(30.,behind)+32.*body_);
  // What of the room a hair mirrors: a cone around the hair, seen best on the side of the eye. The scales of the hair tilt the first reflection
  // toward the root; the one from inside, which takes the colour of the hair, comes out on the other side of it.
  float so=dot(eye,way);
  vec3 e=normalize(eye-so*way+1e-6),x=cross(way,e);
  vec3 first=vec3(0.);float second=0.,s1=clamp(-so-.10,-.98,.98),s2=clamp(-so+.21,-.98,.98);
  // The plain reflection comes from all round the hair in equal parts: what a round fibre throws back less of at a flat angle, it mirrors more strongly. So hair on
  // top of the head shows the bright wall behind it, which no lobe around the eye would find. How open each side is has just been asked.
  for(int j=-2;j<=2;j++){
    float f=1.2*float(j);
    vec3 from_=way*s1+(e*cos(f)+x*sin(f))*sqrt(1.-s1*s1);
    first+=.2*textureCubeUV(envMap,roomFrom(from_),.34).rgb*clamp(open_.g+dot(toward_,from_),0.,1.);
  }
  for(int j=-1;j<=1;j++){
    float f=.95*float(j);
    second+=(j==0?.4:.3)*dot(textureCubeUV(envMap,roomFrom(way*s2+(e*cos(f)+x*sin(f))*sqrt(1.-s2*s2)),.5).rgb,vec3(.33));
  }
  vec3 back_=normalize(e-way*so);
  vec2 c=reach(p,back_,hairCell,5.,4);
  // In a hollow there is nothing to mirror.
  float clear_=exp(-c.x*(.4+.05*c.x))*c.y*smoothstep(.04,.42,open_.g);
  outShine=vec4(first*sqrt(clear_),second*clear_);
}`

const strandVertex=K=>`
#include <common>
attribute vec3 offset;attribute float clump;
#ifdef WISP
attribute vec4 lean,curl;
#endif
uniform highp sampler2D clumpPlace,clumpSide,clumpLight,clumpRoom,clumpShine,clumpBook;
uniform float pixels,thick,tight,grey,seed,stride,gloss,strength,bright,astray,hidden,soft,deep,stands,bunch,relief,sunk,fly,through,golden,silver,rooted,rootWay,parted,pale,lets,stubs,tidy,braid,single_,many_,swells;uniform vec2 young,endsAt;uniform float sunned,closes,loosened,thinned,edging;uniform vec3 lined,hangs;uniform vec4 veils;uniform float tufts;uniform highp sampler2D clumpLock;uniform vec4 earSpan;uniform vec3 breaks;uniform vec4 weaves,combs,fibres;uniform mat4 toHead;uniform vec3 skullMiddle;uniform float valley,strays,glowing,strand,even,fades;uniform vec4 follows;uniform float varied,white,layers,airy,veiled,runs,own_light,usual;uniform vec3 partNormal;uniform vec4 partFirst;uniform vec2 parting;uniform vec2 wander;uniform vec3 keyWay,keyLight,rimWay,rimLight,absorbs,passed,skinColour;uniform vec4 skullBall;
centroid varying vec4 vLight;
${books(K)}
${lightGlsl}
uniform float sparse,others;
${volumeGlsl}
#ifndef WISP
// Hair lies in locks: each round on its back and dark at its edges, drawn together a little, and one goes over the next and under the one after. K_: number of the lock, how far to the side of its
// middle in half widths, half its width; n_: away from the head; on_: how much of it.
void relief_(vec3 K_,vec3 n_,float on_,float s,float len,vec3 off_,float packed,vec4 combs_,vec4 fibres_,inout vec3 at,inout vec3 way,inout float shift_,inout vec3 top_,inout float lies_,inout float edge_,inout float lower_,inout float cave_){
  vec3 a_=normalize(cross(n_,way));
  float across_=K_.y+dot(off_,a_)/max(.002,.8*K_.z),ridge=1.-min(1.,across_*across_),pace=6.2831853/(.055+.045*chance(K_.x+203.)),turn_=s*pace+6.2831853*chance(K_.x+207.);
  at+=on_*(n_*((ridge-.5)*combs_.x+.5*sin(turn_)*combs_.y)*mix(.5,1.,packed)+a_*(cos(turn_)*combs_.z-clamp(across_,-1.2,1.2)*.8*K_.z*combs_.w));
  float climb=.5*cos(turn_)*combs_.y*pace;
  way=normalize(way+on_*(n_*climb-a_*sin(turn_)*combs_.z*pace));
  // The shine sits where the hair has a certain slope, so on a lock that climbs it sits further on; and the back of a lock faces another part of the room than its sides.
  shift_+=on_*climb*.09/len*float(K-1);
  top_+=on_*normalize(n_+on_*(a_*(2.*clamp(across_,-1.,1.)*combs_.x/max(.002,.8*K_.z))-way*climb));
  float e_=on_*(1.-ridge),l_=on_*(.5-.5*sin(turn_));lies_+=on_;edge_+=e_;lower_+=l_;
  // Within a lock the same again, three millimetres wide and with shorter turns: the strands one sees.
  float many=max(1.,floor(K_.z/.0016+.5)),pos_=min(.5*(clamp(across_,-1.,1.)+1.)*many,many-.001),here_=2.*fract(pos_)-1.,own_=K_.x*17.+floor(pos_);
  float pace2=6.2831853/(.034+.028*chance(own_+211.)),turn2=s*pace2+6.2831853*chance(own_+217.),turn3=turn2*.87+6.2831853*chance(own_+223.);
#ifndef LOOSE
  at+=on_*(n_*((.4-here_*here_)*fibres_.x+.5*sin(turn2)*fibres_.y)*mix(.5,1.,packed)+a_*cos(turn3)*fibres_.z);
  way=normalize(way+on_*pace2*(n_*.5*cos(turn2)*fibres_.y-a_*.87*sin(turn3)*fibres_.z));
  shift_+=on_*.5*cos(turn2)*fibres_.y*pace2*.09/len*float(K-1);
#endif
  cave_+=valley*(e_*e_+.35*l_)+fibres_.w*on_*(here_*here_*here_*here_+.6*(.5-.5*sin(turn2)));
}
#endif
// The light of the room at a place along a clump and how much hair the eye still meets behind it. The texture keeps two marks with that number: 32 more where the body is behind, and less than
// nothing where a place is out of sight. They must not be mixed like the light: halfway from the face to the wall a hair would count for one in thick hair and be left out, and its next
// piece ran sideways into the middle of its lock.
vec4 roomOf(int id,float x,out float skin){
  x/=float(${LIT});int i=int(floor(x)),last_=(K-1)/${LIT};float f=x-float(i);
  vec4 a=texelFetch(clumpRoom,litSpot(id,i),0),b=texelFetch(clumpRoom,litSpot(id,min(i+1,last_)),0);
  skin=0.;
  if(a.w<-.3){if(b.w<-.3||f<.01)return a;a=b;}else if(b.w<-.3)b=a;
  float s0=step(31.,a.w),s1=step(31.,b.w);skin=f<.5?s0:s1;a.w-=32.*s0;b.w-=32.*s1;
  return mix(a,b,f);
}
// A smooth curve through the points of a clump, and where it goes there. Points further apart than hair is bent would show as corners.
void curve(int id,float x,out vec4 p,out vec3 d){
  int i=int(min(floor(x),float(K-2)));float t=x-float(i);
  vec4 b=texelFetch(clumpPlace,spot(id,i),0),c=texelFetch(clumpPlace,spot(id,i+1),0),a=i>0?texelFetch(clumpPlace,spot(id,i-1),0):2.*b-c,e=i<K-2?texelFetch(clumpPlace,spot(id,i+2),0):2.*c-b;
  vec4 q=.5*(c-a),r=.5*(e-b),m=2.*(b-c)+q+r,n=3.*(c-b)-2.*q-r;
  p=((m*t+n)*t+q)*t+b;d=((3.*m*t+2.*n)*t+q).xyz;
}
void main(){
  int id=int(clump+.5),k=int(position.x+.5);
  vec2 place_=offset.yz;float n=float(gl_InstanceID)+seed;
#if !defined(LOOSE)&&!defined(WISP)
  // A head has twice as many hairs as are drawn at once. Where a picture is the mean of several, each of them draws other hairs of the same clumps, and all together come out as fine as they are.
  if(others>0.){n+=1013.*others;float a_=2.39996*others;place_=mat2(cos(a_),sin(a_),-sin(a_),cos(a_))*place_;}
#endif
  float r0=chance(n),r1=chance(n+11.),r2=chance(n+23.),r3=chance(n+37.),r4s=chance(n+179.);
  // Straight hair stands off from the rest hair by hair, curly hair in tufts of a few hairs.
  vec2 cell_=floor(place_/2.6+.5);float tuft_=cell_.x*8.4+cell_.y*60.+float(id)*1.7;bool one_=r4s<tufts;
  float free_=chance((one_?tuft_:n)+241.),free2_=chance((one_?tuft_:n)+251.),free3_=one_?chance(tuft_+261.):r4s,free4_=one_?chance(tuft_+271.):r2;
  vec4 D=texelFetch(clumpBook,page(id,3),0),C=texelFetch(clumpBook,page(id,2),0);
  float fine=D.z,len=D.w*C.w;
  // Two kinds of hairline. Over the forehead hairs stand out of the skin one by one, dark against it, each its own way; at the temples, down to the ears, they lie flat, fine and
  // pale, the way all are combed.
  float ahead_=smoothstep(12.,42.,1000.*((toHead*vec4(texelFetch(clumpPlace,spot(id,0),0).xyz,1.)).y-skullMiddle.y)-.5*(earSpan.x+earSpan.y));
  // Hairs of a lock end at different heights, and the first ones at the hairline are short and thin.
  float last=float(K-1)*(1.-endsAt.x*r0*r0-endsAt.y*r1);
  if(r2<fine*lined.x)last*=.2+.6*r3;
#ifdef LOOSE
  // Of the hairs that leave the mass, a third are new or broken ones that stand up from it, short; the others part from it somewhere on their way.
  float r4=chance(n+53.),r5=chance(n+71.),r6_=chance(n+103.);
  bool stub=r0<.35;
  last=stub?float(K-1)*clamp((.02+.06*r1)/len,.04,1.):last*(.6+.4*r2);
#endif
#ifdef WISP
  // Fine short hairs, worked out in the build: they keep their place on the head, whatever becomes of the long ones around them.
  float r4=chance(n+53.),r5=chance(n+71.);
  last=float(K-1);len=lean.x*.001;ahead_=curl.w;
#endif
#ifdef LOOSE
  // However short, such a hair has all its points. It lies on a smooth curve past every third point of its clump: by itself it makes wide arcs only.
  float along_=position.x/float(K-1)*last,part_=along_/3.;
  k=min(int(along_),K-2);
  int j=min(int(part_),(K-1)/3-1)*3;part_-=float(j/3);
  float end=last,u=along_/float(K-1),s=u*len;
  vec4 c1=texelFetch(clumpPlace,spot(id,j),0),c2=texelFetch(clumpPlace,spot(id,j+3),0),c0=j>0?texelFetch(clumpPlace,spot(id,j-3),0):2.*c1-c2,c3=j+6<K?texelFetch(clumpPlace,spot(id,j+6),0):2.*c2-c1;
  float q1=1.-part_,q2=part_*part_;
  vec4 p=(q1*q1*q1*c0+(4.-6.*q2+3.*q2*part_)*c1+(1.+3.*(part_+q2-q2*part_))*c2+q2*part_*c3)/6.;
#endif
#ifndef LOOSE
  float end=max(3.,last),along_=min(position.x,end),u=along_/float(K-1),s=u*len;
  k=int(along_+.5);
#endif
#ifdef RIM
  // Most points are in thick hair, where the soft edge has nothing to draw: known at once.
  {float skin0;vec4 R0=roomOf(id,along_,skin0);vec2 lit_0=(vec2(litSpot(id,0))+vec2(along_/${LIT}.+.5,.5))/vec2(textureSize(clumpLight,0));
  if(R0.w<-.3?free_>=veils.x&&max(roomOf(id,max(0.,along_-1.5*stride),skin0).w,roomOf(id,min(float(K-1),along_+1.5*stride),skin0).w)<-.3:textureLod(clumpLight,lit_0,0.).w+R0.w>1.7*sparse*(free_<veils.x?20.:1.)){
    gl_Position=projectionMatrix*viewMatrix*vec4(texelFetch(clumpPlace,spot(id,k),0).xyz,1.);vLight=vec4(0.);return;}}
#endif
  // Some hairs change over to another lock on their way down, and that is what holds a head of hair together to the eye.
  float over=0.;int other=id;
#if !defined(LOOSE)&&!defined(WISP)
  float r6=chance(n+83.),r7=chance(n+89.);
  if(r6<astray){other=int(texelFetch(clumpBook,page(id,4),0)[r6<.5*astray?0:1]+.5);over=smoothstep(.12+.4*r7,.45+.5*r7,u)*(.4+.6*chance(n+97.))*(r6<.35*astray?1.:1.-smoothstep(.5,.8,u));}
#endif
#ifdef WISP
  mat3 head_=transpose(mat3(toHead));
  vec3 pore=texelFetch(clumpPlace,spot(id,0),0).xyz+head_*(offset*.001),n_=normalize(pore-skullBall.xyz),e1_=normalize(cross(head_[0],n_)),d_=cos(curl.x)*e1_+sin(curl.x)*cross(n_,e1_);
  vec4 p=vec4(pore,0.);
#elif !defined(LOOSE)
  vec4 p;vec3 d_;
  curve(id,along_,p,d_);
  if(over>0.){vec4 p2;vec3 d2;curve(other,along_,p2,d2);p=mix(p,p2,over);d_=mix(d_,d2,over);}
#endif
  // Hairs outside the picture or behind the head need a place but no light. One that stands off its lock may be in sight where the lock is not.
  gl_Position=projectionMatrix*viewMatrix*vec4(p.xyz,1.);
  vec3 ray=p.xyz-cameraPosition;float pass_=dot(skullBall.xyz-cameraPosition,ray)/dot(ray,ray);vec3 miss=cameraPosition+ray*pass_-skullBall.xyz;float ball_=max(0.,skullBall.w-(free_<veils.x?veils.z:0.));
  if(any(greaterThan(abs(gl_Position.xy),vec2(1.15*gl_Position.w)))||(pass_<.97&&pass_>0.&&dot(miss,miss)<ball_*ball_)){vLight=vec4(0.);return;}
#ifndef WISP
  vec2 lit=(vec2(litSpot(id,0))+vec2(along_/${LIT}.+.5,.5))/vec2(textureSize(clumpLight,0));
  float skin_;vec4 L=textureLod(clumpLight,lit,0.),R=roomOf(id,along_,skin_);
  if(R.w<-.3){
    // Out of sight. But the next point of this hair may be in sight, and the piece between them must not fade to black.
    float step_=stride/float(${LIT})/float(textureSize(clumpRoom,0).x);
    if(free_>=veils.x&&max(textureLod(clumpRoom,lit-vec2(step_*min(1.,along_/stride),0.),0.).w,textureLod(clumpRoom,lit+vec2(step_*min(1.,(float(K-1)-along_)/stride),0.),0.).w)<-.3){vLight=vec4(0.);return;}
    R.w=0.;
  }
  // All the hair there is on the way from the eye through this one, and whether the body is behind it.
  float total=L.w+R.w,stand_=0.,calm_=1.;
#ifndef LOOSE
  // The body of hair does not end at a line: some hairs of its outermost locks stand off, most of them a little and few of them far, and what is behind shows between them.
  if(free_<veils.x)stand_=min(veils.z,-log(1.-.98*free2_)*veils.y)*smoothstep(.015,.07,s)*smoothstep(.35,.7,p.w)*(.65+.35*sin(6.2831853*(s/(.10+.08*free3_)+free4_)))*(1.-over)*mix(1.,.3,smoothstep(-.045,.045,(toHead*vec4(p.xyz,1.)).y-skullMiddle.y));
  stand_*=1.-.85*smoothstep(20.,60.,total);
  total*=exp(-stand_/.0025);
  // And where few are left they run side by side: what crosses a narrow gap cuts it into dots.
  calm_=mix(veils.w,1.,smoothstep(8.,26.,total));
#endif
  float lone=1.-smoothstep(1.,6.,total);
#endif
#ifdef RIM
  // The soft edge draws only where the eye meets few hairs: what it covers, below, fades out with them. What covers nothing keeps its place, or the last piece before it would point to the middle of the lock.
#endif
  int k0=int(along_);
  vec4 q=mix(texelFetch(clumpSide,spot(id,k0),0),texelFetch(clumpSide,spot(id,min(k0+1,K-1)),0),along_-float(k0));
#ifdef LOOSE
  vec3 d_=(-q1*q1*c0+(3.*q2-4.*part_)*c1+(1.+2.*part_-3.*q2)*c2+q2*c3).xyz;
#endif
  vec3 way=normalize(d_),side=normalize(q.xyz-way*dot(q.xyz,way)),up=cross(way,side);
  float wet=q.w,free=smoothstep(0.,.03,s)*(1.-.8*wet);
  // Where the eye meets only a layer or two, bundles would leave holes between them.
#if defined(LOOSE)||defined(WISP)
  float packed=1.;
#else
  float packed=smoothstep(5.,22.,total);
#endif
  // Place in the clump: the hair starts from its own pore. Toward the tip a few hairs at a time draw together, the clump as a whole only a little.
  vec2 o=mix(offset.yz,place_,smoothstep(.003,.02,s))*.001,few=floor(o/.0012+.5)*.0012,lump_=.0026*cell_;
  float own=length(o)/.0016;
  float bundle=chance(few.x*7e3+few.y*5e4+float(id)*1.7);
  // One strand goes over the next and dives under the one after. How high each clump lies among its neighbours, 0 to 1, changes slowly on its way, and how it tilts with that.
  float over_=6.2831853*(s/(.042+.050*chance(float(id)+171.))+chance(float(id)+173.)),weave=.5+.5*sin(over_),tilt=cos(over_);
  // On the head the hairs of a clump draw together into one strand soon after they leave the skin: a millimetre wide, closed, with a dark gap to the next.
  float onHead=smoothstep(-.06,.02,(toHead*vec4(p.xyz,1.)).y-skullMiddle.y)*(1.-wet),alone_=fine*ahead_*exp(-s*s/.0005),drawn_=onHead*smoothstep(.002,.014,s)*mix(.5,1.,packed)*(1.-alone_);
#if !defined(LOOSE)&&!defined(WISP)
  // Where a curl stands before the wall its hairs draw together into tufts, and one sees the wall between them.
  o=mix(o,lump_,step(r4s,tufts)*.9*(1.-smoothstep(20.,60.,total))*smoothstep(.012,.045,s)*(1.-fine));
#endif
  o=mix(o,few,max((.35+.5*wet)*smoothstep(.1,.85,u),bunch*smoothstep(.006,.03,s)*packed*(1.-alone_))*(1.-.8*drawn_))*mix(1.,strand,drawn_)*mix(1.,mix(tight,.12,wet)*(1.-.45*(1.-wet)*smoothstep(.6,1.,u)),smoothstep(0.,.55,u)*smoothstep(.012,.05,len));
  o+=(vec2(r1,r3)-.5)*fine*(1.-wet)*(mix(.4,.25,ahead_)*min(s,.03)+loosened*ahead_*s*exp(-s/.018));
  // No hair runs quite with its neighbours: that crossing is what makes hair look soft, and breaks its shine into sparks.
  vec2 f=6.2831853/(vec2(.046,.018)*(.7+.6*vec2(r1,r2)))*clamp(.2/len,1.,2.5),h=s*f+6.2831853*vec2(r2,r0),w=wander*free*vec2((.4+1.2*r0)*(r3>.85?strays*(1.+1.4*smoothstep(.09,.2,s)):1.),.5+r3)*(1.-.6*smoothstep(.45,.95,u)); // and side by side toward the ends
#ifndef WISP
  w*=calm_;
#endif
#ifdef LOOSE
  // Curves of its own, wide ones: a single hair does not turn sharply.
  bool flies=!stub&&r5>.9&&p.w>.55;
  float from=stub?0.:(flies?.35:.8)*r1*len,go=smoothstep(from,from+(stub?.04:.08),s),sway=6.2831853/(.06+.07*r4);
  float amp=min(flies?(.003+.009*r3)*fly*smoothstep(from,from+.09,s):-log(1.-.96*r3)*(stub?stubs:.0040*(1.+airy*smoothstep(.08,.20,s)))*min(1.,len/.12)*(1.-.9*wet)*go,.4*texelFetch(clumpBook,page(id,4),0).z);
#endif
  vec2 bf=6.2831853/(vec2(.052,.034)*(.75+.5*bundle)),bh=s*bf+6.2831853*vec2(bundle*7.,bundle*13.);
  float ba=braid*free*(1.-.5*smoothstep(.6,1.,u))*min(1.,len/.1);
#ifndef WISP
  ba*=calm_;
#endif
  o+=ba*vec2(sin(bh.x),cos(bh.y));
  o+=w.x*vec2(sin(h.x),cos(h.x*.93+6.*r1))+w.y*vec2(sin(h.y+1.),cos(h.y*1.07+4.*r3));
  vec2 slope=w.x*f.x*vec2(cos(h.x),-.93*sin(h.x*.93+6.*r1))+w.y*f.y*vec2(cos(h.y+1.),-1.07*sin(h.y*1.07+4.*r3));
  vec2 turned=ba*vec2(bf.x*cos(bh.x),-bf.y*sin(bh.y));
  vec3 at=p.xyz+side*o.x+up*o.y+way*offset.x*.001*(1.-smoothstep(0.,.2,u));
  // Where it lies on the head, hair lies in locks: each round on its back and dark at its edges, drawn together a little, and one goes over the next and under the one after.
  float edge_=0.,lower_=0.,shift_=0.,cave_=0.,lies_=0.;vec3 top_=vec3(0.);
#ifndef WISP
  if(combs.x+valley>0.){
    // Over the head by the locks it is combed in, from the ears down by those it hangs in.
    float high_y=(toHead*vec4(p.xyz,1.)).y-skullMiddle.y,below_=hangs.x*(1.-smoothstep(-.07,.02,high_y))*(1.-wet)*(1.-over),on_=smoothstep(.0015,.011,s)*smoothstep(-.07,.02,high_y)*(1.-wet)*(1.-over);
    vec3 K_=texelFetch(clumpBook,page(id,6),0).xyz;
    if(K_.z>0.&&on_>0.)relief_(K_,normalize(p.xyz-skullBall.xyz),on_,s,len,side*o.x+up*o.y,packed,combs,fibres,at,way,shift_,top_,lies_,edge_,lower_,cave_);
    if(below_>0.){
      vec3 L_=texelFetch(clumpLock,ivec2(id/ROWS,id%ROWS),0).xyz,n_=p.xyz-skullBall.xyz;n_.y=0.;
      if(L_.z>0.)relief_(L_,normalize(n_),below_,s,len,side*o.x+up*o.y,packed,combs*vec4(hangs.y,hangs.y,.6,hangs.z),fibres,at,way,shift_,top_,lies_,edge_,lower_,cave_);
    }
  }
#endif
  float lift=0.;
#if !defined(LOOSE)&&!defined(WISP)
  // Inside the mass one bundle stands higher than the next. At the outline that would leave a row of holes to the wall, so there only downward.
  at+=normalize(at-skullBall.xyz)*((bundle-mix(1.,.5,packed))*relief+(weave-mix(1.,.5,packed))*weaves.x)*smoothstep(.006,.03,s)*(1.-wet)*mix(.35,1.,packed);
  if(stand_>0.){
    // Away from the head and across its own way. Where a hair runs straight out of the head there is no such side: it would jump from one to the other.
    vec3 off3=normalize(at-skullBall.xyz),away_=off3-way*dot(off3,way);at+=away_/max(.6,length(away_))*stand_*(1.-.8*wet);
  }
#endif
#ifdef LOOSE
  vec3 out_=at-skullBall.xyz;out_=normalize(out_-way*dot(out_,way));
  vec3 beside=cross(way,out_);
  vec2 turn=vec2(sway,.83*sway)*(s-from)+6.2831853*vec2(r5,r2);
  lift=amp*(.65+.5*sin(turn.x));
  float off_way=(r6_-.5)*.6,gone_=exp(-max(0.,s-from)/.045),drift=off_way*.045*(1.-gone_)*go;
  at+=out_*lift+beside*(amp*1.1*sin(turn.y)+drift);
  way=normalize(way+out_*amp*.5*sway*cos(turn.x)+beside*(amp*.91*sway*cos(turn.y)+off_way*gone_*go));
  // It has left the mass that its clump belongs to.
  vec3 ray_=normalize(cameraPosition-at);
  lone=max(lone,exp(-.014*(hairAt(at-ray_*.006)+hairAt(at-ray_*.018))));
#endif
#ifdef WISP
  vec3 beside=cross(n_,d_);
  float arc=curl.y*s,up_=curl.z*.001;
  at=pore+(d_*sin(arc)+beside*(1.-cos(arc)))/curl.y+n_*(up_*(1.-exp(-s/.004))-lean.z*s-lean.y*s*s-.0003);
  way=normalize(d_*cos(arc)+beside*sin(arc)+n_*(up_*exp(-s/.004)/.004-lean.z-2.*lean.y*s));slope=vec2(0.);lift=.004;fine=1.;
#endif
#ifndef WISP
  way=normalize(way+side*turned.x+up*turned.y);
#endif
  vec3 run_=normalize(way+side*slope.x+up*slope.y);

  vec4 v=viewMatrix*vec4(at,1.);
  // Within the pack one hair lies on top and in the light, the next below it and in the shade, and each comes up and dives again on its way. The volume cannot tell them
  // apart, so each has its own height there: it moves that far toward the eye and gives up as much light as the hairs above it take.
  float high_=1.;
#ifndef WISP
  high_=clamp(.5+.42*(2.*chance(n+167.)-1.)+.24*sin(6.2831853*(s/(runs*(.7+.6*r4s))+r2)),0.,1.);
  high_=mix(1.,high_,free*(1.-lone));
#ifdef LOOSE
  // What stands off is not below anything, nor does it lie in the valley between two locks. Half of the shade of its place stays with it: with all of it the loose hairs are dark
  // scratches, with none light ones, and with half the finest pattern is as strong as on photographs, on the side of the lamp and on the other.
  float among_=max(.5,exp(-lift/.0012));high_=mix(1.,high_,among_);cave_*=among_;
#endif
  v.xyz*=1.+.0018*(high_-1.)/min(-.1,v.z);
#endif
  float left=(end-along_)/float(K-1)*len,thin=min(1.,.25+left/.02)*(1.-fine*lined.y*(.42+.58*r1));
  // The hairs along the hairline do not all start at full width in one row.
  thin*=mix(1.,smoothstep(-.125*lined.z,lined.z,s),smoothstep(.25,.75,fine));
  // Elsewhere a hair comes up from below the others: it does not begin on top of them with a blunt end.
  thin*=mix(1.,smoothstep(.1,1.,s/(.012*(.4+1.2*r3))),(1.-smoothstep(.25,.75,fine))*step(.03,len));
#ifdef WISP
  thin=min(1.,.15+left/.007)*mix(.45,1.,smoothstep(0.,.005,s));
#endif
  float r=thick*thin*(.8+.4*r2);
  vec3 across=normalize(cross((viewMatrix*vec4(run_,0.)).xyz,v.xyz));
  float pixel=-v.z/(projectionMatrix[1][1]*pixels*.5);
#if defined(LOOSE)||defined(WISP)
#ifdef LOOSE
  r*=flies?1.35:.9;
#else
  r=lean.w*.0005*thin*young.x;
#endif
  float wide=max(r,.62*pixel),cover=min(1.,1.15*r/wide);
#else
  float stands_=mix(stands,1.,smoothstep(.2,.7,fine));
#ifdef RIM
  // Every hair is a pixel wide and covers as much of it as it is thick, and since each drawn one stands for several, as much as all of them.
  float wide=max(r,.5*pixel),cover=min(1.,stands_*r/wide)*(1.-smoothstep(1.1,1.7,total/sparse));
#else
  // Where hair is dense, thousands of lines at their own width come out as one soft mass. Where the eye meets only a few, at the outline and between locks, the same lines would break
  // up into dots, so those are drawn by themselves, softly, after everything else.
  float wide=max(r,.25*pixel),cover=1.;
  if(total<sparse*(.5+r1))wide=0.;
#endif
  // Half of the hairs a head has are drawn. Deep in the mass, where only the dark between others shows, the ones that are drawn stand for the rest.
  wide*=1.+deep*smoothstep(closes,3.*closes+3.,L.w);
#endif
#ifndef WISP
  // Of the hairs that lie alone on the skin further from their root, over an ear or the forehead, a few are enough.
  if(skin_*lone*step(.012,s)>.6&&chance(n+151.)<tidy)wide=0.;
  // Seen along its length the smallest wave of a hair becomes a scribble. What lies behind such a bundle is the same bundle, seen from the side again.
  wide*=1.-step(.01,tidy)*smoothstep(.9,.97,abs(dot(normalize(d_),normalize(cameraPosition-at))));
#endif
#if !defined(LOOSE)&&!defined(WISP)
  // Toward the very edge there are fewer of them, and what stands there are the short ones.
  wide*=step(thinned*ahead_*smoothstep(.45,1.,fine),chance(n+191.));
#endif
  v.xyz+=across*position.y*wide;
  gl_Position=projectionMatrix*v;

  // Light: what the clump gets, less what the hairs of the clump itself take. A fine short hair never leaves the root of its clump.
#ifdef WISP
  along_=min(1.5,s/(D.w*C.w)*float(K-1));u=0.;
  vec2 lit=(vec2(litSpot(id,0))+vec2(along_/${LIT}.+.5,.5))/vec2(textureSize(clumpLight,0));
  vec4 L=textureLod(clumpLight,lit,0.),R=textureLod(clumpRoom,lit,0.);
  float skin_=1.,lone=0.,total=40.;
#endif
  // No two bundles of a lock mirror the same: each is turned a little and meets the light at another place of the wave. That breaks the bands into many thin lights.
  float turn1=chance(few.x*5.1e3+few.y*8.3e4+float(id)*2.31)-.5,turn2=chance(few.x*7.7e3+few.y*3.1e4+float(id)*1.13)-.5,turn3=chance(texelFetch(clumpBook,page(id,0),0).x*1.7+5.)-.5;
  float at_=clamp(along_+shift_+breaks.x*(turn1+.2*(r3-.5)+.5*turn3+.5*tilt)*(1.-.7*wet),0.,float(K-1));
  vec4 S=textureLod(clumpShine,(vec2(litSpot(id,0))+vec2(at_/${LIT}.+.5,.5))/vec2(textureSize(clumpShine,0)),0.)*mix(1.,exp(breaks.z*(turn2+.15*(r2-.5))+weaves.z*tilt),1.-wet);
  if(over>0.){
    vec2 there=(vec2(litSpot(other,0))+vec2(along_/${LIT}.+.5,.5))/vec2(textureSize(clumpLight,0));
    L=mix(L,textureLod(clumpLight,there,0.),over);R=mix(R,textureLod(clumpRoom,there,0.),over);S=mix(S,textureLod(clumpShine,there,0.),over);
  }
#ifdef WISP
  // It stands on the skin and gets the light the skin gets there, not what reaches the root of the clump it belongs to.
  float above=0.,toward=0.;
  vec3 to_=normalize(keyWay+.25*n_);
  for(int i=0;i<3;i++)above+=.004*hairAt(at+n_*.004*(.7+float(i)));
  for(int i=0;i<4;i++)toward+=.0048*hairAt(at+to_*.0048*(.7+float(i)));
  R.rgb=roomAt(n_)*exp(-.6*passed*above);L.xy=vec2(toward,smoothstep(-.05,.3,dot(n_,keyWay)));
#endif
#if !defined(WISP)
  // Nor does a single hair over an ear or a temple lie in the shade of the lock it left. What shades it there is only what hangs above it.
  float bare_=skin_*smoothstep(.6,.95,lone)*smoothstep(.004,.02,s);
  if(bare_>.05){
    vec3 n_=normalize(at-skullBall.xyz),to_=normalize(keyWay+.25*n_);float above=0.,toward=0.;
    for(int i=0;i<3;i++){above+=.004*hairAt(at+n_*.004*(1.+float(i)));toward+=.006*hairAt(at+to_*.006*(1.+float(i)));}
    R.rgb=mix(R.rgb,max(R.rgb,roomAt(n_)*exp(-.5*passed*above)),bare_);L.xy=mix(L.xy,vec2(min(L.x,toward),max(L.y,smoothstep(-.05,.3,dot(n_,keyWay)))),bare_);
  }
  // The light was worked out for the middle of the clump. In thick hair a strand two millimetres further out has several hairs less above it, and those are the ones one sees;
  // two millimetres further in it lies in the dark.
  vec3 outward_=normalize(at-skullBall.xyz),stands_out=(at-p.xyz)*(1.-over)*(1.-bare_);
#ifdef LOOSE
  // A hair that has left its lock is lit where it is, and only by what still hangs above it there. With the light of the middle of the lock it left it would be a dark scratch over bright hair.
  {
    vec3 to_=normalize(keyWay+.25*outward_);float above=0.,toward=0.;
    for(int i=0;i<3;i++){above+=.004*hairAt(at+outward_*.004*(.7+float(i)));toward+=.005*hairAt(at+to_*.005*(.7+float(i)));}
    float own_=min(1.,length(stands_out)/.003);
    R.rgb=mix(R.rgb,max(R.rgb,roomAt(outward_)*exp(-.6*passed*above)),own_);L.x=mix(L.x,min(L.x,toward),own_);stands_out*=1.-own_;
  }
#endif
  float dense_=min(own_light*hairAt(at),3000.);
  L.x=max(0.,L.x-dense_*clamp(dot(stands_out,keyWay),-.004,.004));
  R.rgb=min(R.rgb*exp(clamp(.6*passed*dense_*clamp(dot(stands_out,outward_),-.004,.004),vec3(-1.6),vec3(1.6))),max(R.rgb,roomAt(outward_)));
#endif
  vec3 eye=normalize(cameraPosition-at);
  // What one hair does differently from the next shows only as far as a pixel can tell them apart; the rest makes the shine wider.
  float crisp=min(1.,2.4*r/pixel);
  float r4_=.4*chance(float(id)+181.)+.6*chance(few.x*3.3e3+few.y*6.1e4+float(id)*.77); // a few strands lie so that they mirror the light plainly, most do not
  float tone=texelFetch(clumpBook,page(id,1),0).w,buried=sunk*(1.-bundle)*smoothstep(.006,.03,s)*crisp; // the lower of two bundles lies in the shade of the other
#ifdef LOOSE
  buried*=max(.5,exp(-lift/.0012));
#endif
#if !defined(LOOSE)&&!defined(WISP)
  cave_=(cave_+weaves.y*(1.-weave)*smoothstep(.006,.03,s)*(1.-wet))*packed;cave_=cave_/(1.+.2*cave_)-even*lies_*packed;
#endif
  vec3 off_=normalize(at-skullBall.xyz);
  // Hair differs from lock to lock, and hair that has seen more sun is lighter and more golden: on top, and toward the ends. Fine new hair is pale.
  float lock_=texelFetch(clumpBook,page(id,0),0).x,light_=.16+sunned*(fades*(u-.45)+.36*(p.w-.45)+.13*(chance(lock_+2.)-.5)+.06*tone)+varied*(chance(few.x*9e3+few.y*7e4+float(id))+.6*r0-.8)+bright*smoothstep(.8,1.,mix(r1,chance(few.x*4.7e3+few.y*2.9e4+float(id)*3.1),.75))+
#ifdef WISP
    .2;
#else
    pale*fine*exp(-s/.02);
#endif

  vec3 sigma=absorbs*exp(-light_*vec3(1.25,1.,.8))*(1.+1.6*wet);
  if(r0>1.-grey)sigma*=.12;
  way=normalize(way+crisp*(side*slope.x+up*slope.y)+breaks.y*(side*turn2+up*turn1)*(1.-.7*wet));
  Hair hair=Hair(way,eye,sigma*single_,mix(.026,.012,wet)*(.75+.5*r2)+(1.-crisp*crisp)*.5*dot(slope,slope)+.2*soft*soft,.05*(r3-.5)+.08*turn1,1.-.5*u,mix(gloss,1.7,wet));
  // The first fine hairs at the hairline stand alone on the skin; the volume is too coarse to know.
  float alone=(1.-.75*fine*exp(-s/.012))*exp(-lift/.002);
  Pass m=passing(hair);
  // The volume blurs the outside of the mass, so the first few hairs it counts are partly the hair itself.
  vec2 deep_=L.xz*(.5+.04*L.xz)*alone;
  vec3 light=hairDirect(hair,m,keyWay,deep_.x+buried)*keyLight*L.y;
#ifndef WISP
  if(dot(top_,top_)>.5){
    light*=pow(clamp((.4+max(0.,dot(top_,keyWay)))/(.4+max(0.,dot(off_,keyWay))),.45,1.7),swells);
    R.rgb*=pow(clamp(roomAt(top_)/max(vec3(1e-3),roomAt(off_)),vec3(.5),vec3(1.7)),vec3(swells));
  }
#endif
  if(dot(rimLight,vec3(1.))>0.)light+=hairDirect(hair,m,rimWay,deep_.y+buried)*rimLight;
  // The room lights thick hair with the colour of thick hair. On top comes what the hair mirrors of it, plain and once more in its own colour.
  vec3 inside=exp(-m.d*m.d*8.*3.4);
  // A single hair over bare skin has no thick hair behind it: it lets through what the skin throws back, once coloured. That is why hairs at the edge
  // look warm, not dark.
  float near_=max(veiled*fine*exp(-s/.05)*(1.-over),.8*lone*skin_);
#ifdef WISP
  near_=.85*exp(-s/.05);
  float crossed_=mix(1.,.6,ahead_);
#else
  float crossed_=1.;
#endif

  vec3 thick_=R.rgb*thickColour(sigma*many_)*exp(-.55*buried)*strength,
    // Beside the hairline the skin itself is lit, and hair over it with it, however much hair arches above.
    thin_=skinColour*(m.ahead*lets*crossed_+.03)*(mix(R.rgb,roomAt(off_)*.85,max(.6*fine,.7*lone))+keyLight*L.y*exp(-.6*L.x*(1.-max(.6*fine,.8*lone)))*max(0.,dot(off_,keyWay))*.3183);
  light=light*(1.-mix(.4,.7,1.-crossed_)*near_)+mix(thick_,thin_,near_)+S.a*golden*inside*exp(-1.3*buried);
  // Dry hair never shows as a white line: its scales and the hairs beside it mix what it mirrors with its own colour. In the lightest places of the portraits a quarter is white.
  vec3 plain_=S.rgb*silver*(1.-.5*u+wet)*mix(1.,3.*r4_*r4_,weaves.w)*exp(-1.3*buried);
  light+=plain_;
  // So of all the white there is in what comes back, from lamp and room alike, only a share stays white; the rest has met other hairs and has their colour.
  vec3 own_=thickColour(sigma*many_);float pure_=own_.b/max(1e-4,own_.g),white_=max(0.,light.b-pure_*light.g)/max(.05,1.-pure_),kept_=white_/(1.+(1.-wet)*white_/max(1e-5,white*light.g));
  light+=(white_-kept_)*(own_/max(1e-4,own_.g)-1.);
  // Between two strands one looks into the shade, and what comes back from there has passed other hairs: darker and redder. The volume knows only the mean of
  // both, so the back of a strand gains what the gap beside it loses.
  light*=exp(-mix(vec3(passed.x),passed,.6)*(cave_+layers*(.75-high_)*step(high_,.999)));
#ifndef LOOSE
  // Close to the skin a hair stands among all the others that leave it there, finer than the volume can tell. Only the first few of a hairline stand free,
  // and beside a parting light falls in from above.
  // What reaches it has passed those others, so it is not only darker but redder. A hair that lies alone on the skin has none beside it.
  float roots_=rooted*(texelFetch(clumpBook,page(id,4),0).w>0.?mix(.4,mix(parted,1.,smoothstep(.12,.45,D.z)),smoothstep(.0,.25,D.z)):1.)*exp(-s/rootWay)*(1.+edging*smoothstep(.15,.7,D.z)*ahead_);
  // Hairs that start at a parting lean away from it on both sides and stand open to the light from above: the parting is the lightest line on a head.
  if(partFirst.w>0.){
    vec3 h_=(toHead*vec4(texelFetch(clumpPlace,spot(id,0),0).xyz,1.)).xyz-skullMiddle;float turn_=atan(dot(h_,cross(partNormal,partFirst.xyz)),dot(h_,partFirst.xyz));
    roots_*=1.-parting.x*(1.-smoothstep(.004,parting.y,abs(dot(h_,partNormal))))*smoothstep(-.12,.02,turn_)*(1.-smoothstep(partFirst.w,partFirst.w+.15,turn_));
  }
#ifdef WISP
  roots_*=mix(.35,young.y,ahead_);
#else
  roots_*=1.-.92*lone*skin_;
#endif
  light*=exp(-mix(vec3(passed.x),passed,.7)*roots_);
#endif
  // Red hair before a bright wall is not a dark line: it lets the wall through in its own colour. Not where more hair stands behind it.
  light+=pow(m.ahead,vec3(1.+glowing*total))*through*roomAt(-eye)*(1.-smoothstep(2.,9.,total))*(1.-skin_);
  // Hair in the shade is redder, since its light has passed other hairs on the way, most of them finer than the volume can tell apart; what lies in the light is paler. With
  // which powers of the brightness is measured in the portraits, and here goes what is lacking to them. Compared with the light there is, so that dusk does not redden it.
  float lit_=light.g/max(1e-5,usual*dot(roomLight[0]+.3183*keyLight+.3183*rimLight,vec3(.3333)));
  // Beyond what the pictures show of it, in the deepest shade and the brightest light, it stays as it is there.
  lit_=log(max(lit_,1e-4));lit_=follows.w*tanh(max(lit_,0.)/follows.w)-follows.z*tanh(max(-lit_,0.)/follows.z);light.rb*=exp(lit_*follows.xy);
  vLight=vec4(light,cover);
}`

const strandFragment=`
centroid varying vec4 vLight;
void main(){
  gl_FragColor=vLight;
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`

// A thinner crowd of wider hairs that only casts shadows, and only where it hangs free. Hair that lies on the head shades the skin beside it through
// the volume, softly and in its own colour, which no shadow map can.
const castVertex=K=>`
#include <common>
attribute vec3 offset;attribute float clump;
uniform highp sampler2D clumpPlace,clumpSide,clumpBook;uniform highp sampler3D headField;uniform mat4 toHead;uniform vec3 fieldLow,fieldSpan;uniform float castWide,tight;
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
  vec3 h=((toHead*vec4(p.xyz,1.)).xyz-fieldLow)/fieldSpan;
  float clear_=any(lessThan(h,vec3(0.)))||any(greaterThan(h,vec3(1.)))?.05:texture(headField,h).r;
  v.xy+=normalize(vec2(-w.y,w.x)+1e-6)*position.y*castWide*(1.-.6*u*u)*(1.-smoothstep(.66,.97,u))*smoothstep(.018,.026,clear_); // toward the tips light comes through
  gl_Position=projectionMatrix*v;
  vDepth=gl_Position.zw;
}`
// The lens blurs what is far away, by the depth of the picture. Hairs laid over it softly leave none, so after them broad bands along the locks, which nobody sees, say how near they are.
const markVertex=K=>`
uniform highp sampler2D clumpPlace;uniform float clumps;uniform vec4 veils;uniform mat4 toHead;uniform vec3 skullMiddle;
${books(K)}
void main(){
  int id=gl_InstanceID,k=int(position.x+.5);
  vec4 p_=texelFetch(clumpPlace,spot(id,k),0);vec3 p=p_.xyz,a=texelFetch(clumpPlace,spot(id,max(k-1,0)),0).xyz,b=texelFetch(clumpPlace,spot(id,min(k+1,K-1)),0).xyz;
  vec4 v=viewMatrix*vec4(p,1.);vec3 w=(viewMatrix*vec4(b-a,0.)).xyz;
  // As far as the hairs of the outermost locks stand off (stand_, above), or the lens would blur those like the wall behind them.
  v.xy+=normalize(vec2(-w.y,w.x)+1e-6)*position.y*(mix(.004,.007,smoothstep(.1,.35,p_.w))+veils.z*smoothstep(.35,.7,p_.w)*mix(1.,.3,smoothstep(-.045,.045,(toHead*vec4(p,1.)).y-skullMiddle.y)));v.xyz*=1.+.004/max(.1,-v.z);
  gl_Position=projectionMatrix*v;
}`
export const castFragment=`
#include <packing>
varying vec2 vDepth;
void main(){gl_FragColor=packDepthToRGBA(.5*vDepth.x/vDepth.y+.5);}`

// Under the hair: less of the room, and less of the main light than the coarse shadow map takes away. In a parting the hair on either side
// stands higher than the gap is wide, which is finer than the volume can tell, so the scalp itself knows that it is scalp.
const under=u=>s=>{
  Object.assign(s.uniforms,{hairVolume:u.hairVolume,hairLow:u.hairLow,hairCell:u.hairCell,hairGrid:u.hairGrid,hairAcross:u.hairAcross,hairOn:u.hairOn,hairKey:u.keyWay,hairThick:u.hairThick,hairStain:u.hairStain,hairPassed:u.passed,hairHead:u.toHead,hairRoom:u.roomLight,partNormal:u.partNormal,partFirst:u.partFirst,skullMiddle:u.skullMiddle})
  s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>
attribute vec4 scalp;centroid varying vec4 vScalp;`).replace('#include <begin_vertex>','#include <begin_vertex>\nvScalp=scalp;')

  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
centroid varying vec4 vScalp;uniform vec3 hairKey,hairThick,hairPassed,partNormal,skullMiddle,hairStain;uniform vec4 partFirst;uniform mat4 hairHead;uniform float hairOn;uniform vec3 hairRoom[9];${volumeGlsl}
vec3 hairRoomAt(vec3 n){
  return max(vec3(.004),hairRoom[0]+hairRoom[1]*n.y+hairRoom[2]*n.z+hairRoom[3]*n.x+hairRoom[4]*n.x*n.y+hairRoom[5]*n.y*n.z+hairRoom[6]*(3.*n.z*n.z-1.)+hairRoom[7]*n.x*n.z+hairRoom[8]*(n.x*n.x-n.y*n.y));
}`).replace('#include <aomap_fragment>',`#include <aomap_fragment>
if(hairOn>.5){
  vec3 hairPast=mix(vec3(dot(hairPassed,vec3(.3333))),hairPassed,.3);
  vec3 hp=cameraPosition-transpose(mat3(viewMatrix))*vViewPosition,hn=inverseTransformDirection(normal,viewMatrix);
  float above=0.,toward=0.,cell_=max(hairCell,.004),stain=vScalp.x,on_=smoothstep(.02,.6,stain),mirror_=1.;vec3 around_=vec3(1.);
  if(on_>0.){
    for(int i=0;i<4;i++)above+=.75*hairAt(hp+hn*cell_*(.5+float(i)));
    // Toward the light as far as hair stands off the head.
    float d=.6,w=1.;
    for(int i=0;i<5;i++){toward+=hairAt(hp+(hn*.35+hairKey*d)*cell_)*w;d+=.5*w;w*=1.4;d+=.5*w;}
  }
  if(on_<1.){
    // On neck, cheek and shoulders hair hangs in locks a centimetre or five away. The lamp is broad, so a lock's shade is the wider the further off it hangs.
    float near_=.007*(hairWide(hp+hn*.015)+hairWide(hp+hn*.024)),far_=.013*(hairWide(hp+hairKey*.0365)+hairWide(hp+hairKey*.0495)),close_=hairWide(hp+hairKey*.0235);
    if(near_+close_+hairWide(hp+hn*.006)>0.){
      // Close by, each point of a lock is a blot of its own in the volume, five millimetres from the next. Averaged over just that length, the way hair falls along the
      // skin here, they join into one soft streak.
      vec3 fall_=vec3(0.,-1.,0.)+hn*hn.y;fall_*=.00125/max(.2,length(fall_));
      for(int i=0;i<3;i++){
        vec3 from_=hp+hn*(.0012+.0025*float(i));
        near_+=.000625*1.33*(hairAt(from_-1.5*fall_)+hairAt(from_-.5*fall_)+hairAt(from_+.5*fall_)+hairAt(from_+1.5*fall_));
        from_=hp+hn*.00125+hairKey*(.0025+.0053*float(i));
        far_+=.0032*(hairAt(from_-1.2*fall_)+hairAt(from_+1.2*fall_));
      }
      far_+=.011*close_;
    }
    // The room is not equally bright all round, and hair beside or behind a place keeps out what would come from there: the low sky from the side of a neck, the wall behind
    // from an ear. So ask along the skin's own way and four others, each for as much as it would bring.
    vec3 a_=normalize(abs(hn.y)<.9?cross(hn,vec3(0.,1.,0.)):cross(hn,vec3(1.,0.,0.))),b_=cross(hn,a_),in_=2.*hairRoomAt(hn),all_=in_;
    around_=in_*exp(-.425*hairPast*near_);
    for(int i=0;i<4;i++){
      float f_=1.5707963*float(i)+.785;
      vec3 d_=hn*.62+(a_*cos(f_)+b_*sin(f_))*.785;
      float hairs_=.016*hairWide(hp+d_*.024);
      if(hairs_>0.||near_>0.)hairs_+=.012*hairWide(hp+d_*.011)+.020*hairWide(hp+d_*.042);
      in_=hairRoomAt(d_);all_+=in_;around_+=in_*exp(-.42*hairPast*hairs_);
    }
    around_/=all_;
    // What shines toward the eye at a grazing angle comes from behind.
    vec3 m_=reflect(normalize(hp-cameraPosition),hn);
    mirror_=exp(-.42*hairPassed.g*(.014*hairWide(hp+m_*.012)+.026*hairWide(hp+m_*.030)));
    toward=mix(far_*.5/cell_,toward,on_); // the shadow map takes the other half away
  }
  // What gets through a few hairs has their colour: beside the hairline skin glows, it does not turn grey.
  vec3 among=mix(vec3(1.),exp(-1.8*hairPassed),stain*hairStain.x),room=mix(around_,exp(-.42*hairPassed*1.35*cell_*above),on_)*among,direct=exp(-.60*mix(hairPast,hairPassed,on_)*cell_*toward)*among;
  // Only in the parting does skin see the light: a line far finer than the volume.
  if(partFirst.w>0.){
    vec3 r=(hairHead*vec4(hp,1.)).xyz-skullMiddle;
    float turn=atan(dot(r,cross(partNormal,partFirst.xyz)),dot(r,partFirst.xyz)),bare=vScalp.x*(1.-smoothstep(.0004,.0030,abs(dot(r,partNormal))))*smoothstep(-.25,-.02,turn)*(1.-smoothstep(partFirst.w-.12,partFirst.w,turn));
    room=mix(room,vec3(.78,.66,.58),bare);direct=mix(direct,vec3(.68,.57,.50),bare);stain*=1.-.7*bare;
  }
  // First take off what the photographs left on the skin: stubble and brows. Between hairs too thin to draw, scalp takes on their colour. Light that
  // hair keeps from the skin comes back in part, a little in the colour of the hair: nearly grey, because the film's curve makes any shade warmer by itself.
  vec3 clean=vScalp.y>0.?vScalp.yzw*(255./127.):vec3(1.),shade_=mix(vec3(.18,.17,.163),.1+.6*mix(vec3(dot(hairThick,vec3(.3333))),hairThick,.5),on_),stained=clean*mix(vec3(1.),hairThick/max(diffuseColor.rgb*clean,vec3(.02)),.45*stain*hairStain.y),glow=shade_*hairStain.z;
  reflectedLight.indirectDiffuse*=stained*mix(glow,vec3(1.),room);reflectedLight.indirectSpecular*=mix(.04,1.,mix(mirror_,room.g,on_))*mix(1.,.3,stain);
  reflectedLight.directDiffuse*=stained*mix(glow,vec3(1.),direct);reflectedLight.directSpecular*=direct.g*mix(1.,.3,stain);
}`)
}

// Places along a hair, in points of its clump: close together where it leaves the skin and where it curls, further apart in the smooth part between.
const places=(points,step)=>{
  const out=[0],a=.055*points,b=.38*points
  for(let x=0;x<points-1;){x=Math.min(points-1,x+step*(x<a||x>=b?.67:.95));if(points-1-x<.3*step)x=points-1;out.push(x)}
  return out
}
// A strip along the points of a clump: every so many of them, or `finer` steps from each to the next, or at given places.
export function ribbon(points,every=1,finer=1){
  const p=[],index=[]
  let rows=0
  if(Array.isArray(every)){for(const i of every)p.push(i,-1,0,i,1,0);rows=every.length}
  else{
    for(let i=0;i<points;i+=every/finer){p.push(i,-1,0,i,1,0);rows++;if(i===points-1)break}
    if((points-1)%every){p.push(points-1,-1,0,points-1,1,0);rows++}
  }
  for(let i=0;i<rows-1;i++)index.push(2*i,2*i+1,2*i+2,2*i+2,2*i+1,2*i+3)
  return {p:new T.Float32BufferAttribute(p,3),index}
}

export class LongHair{
  constructor(stage,data,shared,guides){
    this.stage=stage;this.guides=guides
    const about=data.scalp,A=data.arrays,size=this.size=SIZES[stage.tier]??SIZES.desk,K=size.points,n=about.clumps,cols=Math.ceil(n/ROWS),half=T.DataUtils.fromHalfFloat
    // The clump book: seven texels a clump.
    const other=A['clump.other'],book=new Float32Array(4*7*cols*ROWS),len=A['guide.look'],lookUp=(name,i)=>half(A[name][i])
    // How many of its hairs a clump has: few of them grow at the hairline.
    const own=new Float32Array(n);for(const c of A['strand.clump'])own[c]++
    const usual=Float32Array.from(own).sort()[n>>1]
    for(let c=0;c<n;c++){
      const at=28*cols*(c%ROWS)+28*Math.floor(c/ROWS),g=[0,1,2].map(j=>A['clump.guides'][3*c+j]),w=[0,1,2].map(j=>lookUp('clump.share',3*c+j)),l=[0,1,2,3].map(j=>lookUp('clump.look',4*c+j))
      if(data.version<3)l[2]=0 // had another meaning
      const whole=(about.points-1)*(w[0]*len[2*g[0]]+w[1]*len[2*g[1]]+w[2]*len[2*g[2]])
      book.set([...g,l[2],...w,l[3],...[0,1,2].map(j=>lookUp('clump.offset',3*c+j)),l[0],A['clump.uv'][2*c],A['clump.uv'][2*c+1],l[1],whole,other?.[2*c]??c,other?.[2*c+1]??c,(A['clump.calm']?.[c]??255)*1e-4,(A['clump.rise']?.[c]??0)*5e-5,...[0,1,2,3].map(j=>A['clump.arch']?.001*lookUp('clump.arch',4*c+j):0),...[0,1,2].map(j=>A['clump.lock']?(j===2?.001:1)*lookUp('clump.lock',3*c+j):0),Math.min(1,own[c]/(.8*usual))],at)
    }
    // The locks it hangs in (lay.mjs): number, how far to the side of its middle, half its width.
    const hangs=new Float32Array(4*cols*ROWS);if(A['rest.lock'])for(let c=0;c<n;c++)hangs.set([0,1,2].map(a=>(a===2?.001:1)*half(A['rest.lock'][3*c+a])),4*(cols*(c%ROWS)+Math.floor(c/ROWS)))
    const hung=new T.DataTexture(hangs,cols,ROWS,T.RGBAFormat,T.FloatType);hung.needsUpdate=true
    const bookTexture=new T.DataTexture(book,7*cols,ROWS,T.RGBAFormat,T.FloatType)
    bookTexture.needsUpdate=true
    const target=(points,type,filter,count=2)=>new T.WebGLRenderTarget(points*cols,ROWS,{count,type,format:T.RGBAFormat,minFilter:filter,magFilter:filter,depthBuffer:false,generateMipmaps:false})
    this.shape=target(K,T.FloatType,T.NearestFilter)
    this.lit=target((K-1)/LIT+1,T.HalfFloatType,T.LinearFilter,3)
    this.lit.scissorTest=true
    const G=size.grid,high=Math.ceil(G/size.across)
    this.volume=new T.WebGLRenderTarget(G*size.across,G*high,{type:T.HalfFloatType,format:T.RedFormat,minFilter:T.LinearFilter,magFilter:T.LinearFilter,depthBuffer:false,generateMipmaps:false})
    const f=about.field,field=new T.Data3DTexture(Uint16Array.from(A.field,T.DataUtils.toHalfFloat),...f.count)
    Object.assign(field,{format:T.RedFormat,type:T.HalfFloatType,minFilter:T.LinearFilter,magFilter:T.LinearFilter,unpackAlignment:1,needsUpdate:true})
    const v=value=>({value}),tall=about.waves.height_mm.map(x=>x*.001),curly=Math.min(1,1.15*(about.curls??0))
    // The waves of each guide, as they were followed in the picture.
    const waves=new T.DataTexture(Uint16Array.from(A['guide.wave']??new Float32Array(2*WAVE*about.guides),T.DataUtils.toHalfFloat),WAVE,about.guides,T.RGFormat,T.HalfFloatType)
    waves.needsUpdate=true
    // Where the outline of the hair lies in her pictures, from the front, from the side and from between, and how far ours is moved to meet it.
    const plain=(data,w,h,format)=>Object.assign(new T.DataTexture(data,w,h,format,T.FloatType),{minFilter:T.LinearFilter,magFilter:T.LinearFilter,needsUpdate:true})
    const outlineFit=plain(new Float32Array(768),64,12,T.RedFormat)
    this.outlines=[[about.portrait_from,'fit.outline',0],[about.side_from,'fit.side',0],...(about.turned_from??[]).map((from,i)=>[from,'fit.turned',128*i])].filter(([from,name])=>from&&A[name]).slice(0,6)
      .map(([from,name,at])=>({...from,middle:about.middle,want:Float32Array.from({length:128},(_,i)=>lookUp(name,at+i)),round:Math.atan2(from.toward[0],from.toward[2])})).filter(o=>o.want.some(x=>x>0))
    const planes=Array.from({length:6},(_,i)=>{const o=this.outlines[i];return o?new T.Vector3(Math.cos(o.round),Math.sin(o.round),Math.abs(Math.sin(o.round))>.9?0:1):new T.Vector3(1,0,1)})
    const ears=A['fit.front']&&about.ears
    this.brow=A['fit.brow']&&Float32Array.from({length:64},(_,i)=>lookUp('fit.brow',i))
    this.fore=ears&&{...ears,want:Float32Array.from({length:64},(_,i)=>lookUp('fit.front',i))}
    const browFit=plain(new Float32Array(128),64,1,T.RGFormat),frontFit=plain(new Float32Array(128),32,2,T.RGFormat),earLevel=ears?plain(Float32Array.from({length:6144},(_,i)=>lookUp('fit.ear',i)),48,128,T.RedFormat):plain(new Float32Array(1),1,1,T.RedFormat)
    // Hairs the head really has for each clump, times their thickness: how much shade a clump throws.
    const real=(about.long?110000:120000)/n
    const still=this.still=new T.DataTexture(new Float32Array(4*guides.place.image.width*guides.place.image.height),guides.place.image.width,guides.place.image.height,T.RGBAFormat,T.FloatType)
    const u=this.uniforms={...shared,guidePlace:v(guides.place),guideStill:v(still),guideSide:v(guides.sides),guideWall:v(guides.walls),guideWave:v(waves),outlineFit:v(outlineFit),planes:v(planes),planeCount:v(this.outlines.length),frontFit:v(frontFit),browFit:v(browFit),earLevel:v(earLevel),earLow:v(new T.Vector4(...(ears?ears.low.flat():[999,0,0,0]))),earSpan:v(new T.Vector4(...(ears?[...ears.top,...ears.bottom]:[0,0,0,0]))),moved:v(1),clumpBook:v(bookTexture),clumpFill:v(this.filling=Object.assign(new T.DataTexture(new Uint16Array(4*this.shape.width*this.shape.height),this.shape.width,this.shape.height,T.RGBAFormat,T.HalfFloatType),{needsUpdate:true})),filled:v(0),frames:v(0),clumpPlace:v(this.shape.textures[0]),clumpSide:v(this.shape.textures[1]),
      clumpLight:v(this.lit.textures[0]),clumpRoom:v(this.lit.textures[1]),clumpShine:v(this.lit.textures[2]),envMap:v(null),envSize:v(8),eyeAt:v(new T.Vector3()),hairVolume:v(this.volume.texture),headField:v(field),toHead:v(new T.Matrix4()),toHeadBack:v(new T.Matrix4()),
      fieldLow:v(new T.Vector3(...f.corner).addScalar(-f.cell/2)),fieldSpan:v(new T.Vector3(...f.count).multiplyScalar(f.cell)),
      skullBall:v(new T.Vector4()),barFrom:v([0,1,2,3].map(()=>new T.Vector4(0,-9,0,0))),barTo:v([0,1,2,3].map(()=>new T.Vector3(0,-9,0))),soft:v(.3),skullMiddle:v(new T.Vector3(...about.middle)),partNormal:v(new T.Vector3(...(about.parting?.normal??[1,0,0]))),partFirst:v(new T.Vector4(...(about.parting?.first??[0,1,0]),about.parting?.span??0)),hairLow:v(new T.Vector3()),hairCell:v(.005),hairGrid:v(G),hairAcross:v(size.across),amount:v(0),clumps:v(n),P:v(about.points),
      others:v(0),sets:v(1),sparse:v(14),bunch:v(about.long?.55:0),relief:v(about.long?.0016:0),sunk:v(about.long?.32:0),fly:v(1),through:v(.065),tail:v(.4),hollow:v(about.long?.65+.75*(about.curls??0):1),swells:v(1-.73*(about.curls??0)),itself:v(about.long?2.5:0.),golden:v(.0133),silver:v(.02),rooted:v(about.long?5-4*curly:0),rootWay:v(.021),parted:v(.35),pale:v(0),lets:v(.3),stubs:v(.0065),young:v(new T.Vector2(1,.2)),endsAt:v(new T.Vector2(.46-.34*curly,.1-.05*curly)),sunned:v(.37),closes:v(1.5),loosened:v(2.5),thinned:v(0),lined:v(new T.Vector3(.15,.3,.005)),veils:v(about.long?new T.Vector4(.35+.35*curly,.0022+.0088*curly,.010+.014*curly,.35-.05*curly):new T.Vector4(0,.002,.01,1)),edging:v(0),tufts:v(about.long?.95*curly:0),breaks:v(new T.Vector3(14,.22-.12*curly,.9-.6*curly)),combs:v(about.long?new T.Vector4(.0025,.004,.0025,.25).multiplyScalar(1-curly):new T.Vector4()),hangs:v(new T.Vector3(A['rest.lock']?1:0,.8,0)),clumpLock:v(hung),valley:v(about.long?1.32:0),fibres:v(about.long?new T.Vector4(.0004,.0007,.0003,1.6):new T.Vector4()),strays:v((about.long?1.2:1)*(1+.6*(about.curls??0))),glowing:v(.15),fades:v(.3),varied:v(.12),layers:v(about.long?.25:0),airy:v(1.3),veiled:v(0),runs:v(.075),own_light:v(.22),usual:v(0.519*thickOf(about.absorbs[1])),white:v(.072),follows:v(about.hue_follows?new T.Vector4(Math.max(-.4,Math.min(.1,about.hue_follows[0]+.20)),Math.max(-.1,Math.min(.4,about.hue_follows[1]-.075)),...(about.hue_range??[1.2,.8]).map(x=>Math.max(.2,x))):new T.Vector4(0,0,1,1)),even:v(.645),parting:v(new T.Vector2(.5,.011)),strand:v(about.long?.36:1),weaves:v(new T.Vector4(about.long?.0004:0,about.long?.16-.06*curly:0,about.long?.35-.25*curly:0,.8-.5*curly)),tidy:v(about.long?.8:0),braid:v(about.long?.0002:0),single_:v(1.2),many_:v(.88),crown:v(about.long?.35:1),swell:v(about.long?.35*tall[0]:0),sheet:v(.5),arch:v(1),loft:v(about.long?.0018:0),inner:v(about.long?.5:1),veil:v(about.long?.5:0),gather:v(about.long?.3:.45),locks:v(about.long?.08:0),layered:v(about.long?.004:0),wetAll:shared.wet,time:v(0),waveTall:v(new T.Vector2(tall[0],tall[1])),
      hairOn:v(1),thick:v(HAIR),wander:v(new T.Vector2(.26*tall[1],.12*tall[2])),tight:v(about.long?.85+.5*curly:.7),gloss:v(.0486),strength:v(1.41),bright:v(.3),astray:v(other?.05:0),hidden:v(.002),deep:v(about.long?1.8:0),stands:v(Math.min(3,Math.max(1,(about.long?110000:120000)/about.strands))),tousle:v(.05*tall[1]),stir:v(new T.Vector2(.5*tall[1],.5*tall[2])),grey:v(about.grey??0),absorbs:v(new T.Vector3(...about.absorbs)),
      hairThick:v(new T.Vector3(...about.absorbs.map(thickOf))),hairStain:v(new T.Vector3(.25,.1,1)),passed:v(new T.Vector3(...about.absorbs.map(x=>.977*dimming(x)))),castWide:v(.00105)}
    // What the pictures say of this head's shine and order (hair_shine.py), in place of the usual.
    for(const [k,x] of Object.entries(about.look??{}))if(u[k]){const q=u[k].value;q?.fromArray?q.fromArray(x):u[k].value=x}
    this.real=real*.00007
    // Hair that was laid beforehand (hair_rest.py): its places at rest come with it, and nothing is measured or moved any more once it hangs.
    this.kept=!!A['rest.moved']&&!new URLSearchParams(location.search).has('hairraw')
    if(this.kept){
      const J=data.rest.points,from=A['rest.moved'],to=this.filling.image.data,wide=this.shape.width,at=(c,j,a)=>half(from[3*(c*J+Math.max(0,Math.min(J-1,j)))+a]),pack=T.DataUtils.toHalfFloat
      for(let c=0;c<n;c++){
        book[28*cols*(c%ROWS)+28*Math.floor(c/ROWS)+11]=half(A['rest.cut'][c])
        for(let k=0;k<K;k++){
          const x=k*(J-1)/(K-1),j=Math.min(J-2,Math.floor(x)),f=x-j,i=4*(Math.floor(c/ROWS)*K+k+(c%ROWS)*wide)
          for(let a=0;a<3;a++){const o=at(c,j-1,a),p=at(c,j,a),q=at(c,j+1,a),r=at(c,j+2,a);to[i+a]=pack(p+.5*f*(q-o+f*(2*o-5*p+4*q-r+f*(3*(p-q)+r-o))))}
        }
      }
      Object.assign(u.filled,{value:1});u.moved.value=u.planeCount.value=0
    }
    const pass=(fragmentShader,vertexShader=quad,extra={})=>new T.ShaderMaterial({glslVersion:T.GLSL3,uniforms:u,vertexShader:'precision highp float;'+vertexShader,fragmentShader,depthTest:false,depthWrite:false,blending:T.NoBlending,toneMapped:false,...extra})
    const water=stage.water
    const wet=water?.glsl?`${water.glsl}\nfloat wetHere(vec2 q){return wetAt(q).x;}`:'float wetHere(vec2 q){return 0.;}'
    if(water?.uniforms)Object.assign(u,water.uniforms)
    this.bend=pass(bend(K).replace('WET',wet))
    this.pour=pass(pourFragment,pourVertex(K),{blending:T.CustomBlending,blendEquation:T.AddEquation,blendSrc:T.OneFactor,blendDst:T.OneFactor,transparent:true})
    this.pourWide=G>100?pass(pourFragment,'\n#define WIDE\n'+pourVertex(K),{blending:T.CustomBlending,blendEquation:T.AddEquation,blendSrc:T.OneFactor,blendDst:T.OneFactor,transparent:true}):null
    this.shade=pass(shade(K).replaceAll('STEPS',stage.tier==='phone'?'4':'7').replaceAll('REACH',stage.tier==='phone'?'5':'6').replaceAll('KEYS',stage.tier==='phone'?'1':'3').replaceAll('SIDES',stage.tier==='phone'?'5':'8').replaceAll('GROW',stage.tier==='phone'?'2.1':'1.7'))
    const empty=(count,Kind=T.Mesh,m)=>{const g=new T.BufferGeometry();g.setDrawRange(0,count);const o=new Kind(g,m);o.frustumCulled=false;return o}
    this.sheet=empty(3)
    this.drops=empty(n*K,T.Points,this.pour)
    this.scene=new T.Scene();this.scene.matrixWorldAutoUpdate=false
    this.bars=(about.bars??[]).slice(0,4).map(([a,b,r])=>[stage.bone(a),stage.bone(b),r])
    if(this.bars.length===3)this.bars.push([stage.bone('Neck'),stage.bone('Hips'),1.7*this.bars[1][2]])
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
    const hairs=(shape,first,[offset,clump],extra={},stride=1)=>make(shape,offset,clump,new T.ShaderMaterial({uniforms:{...u,seed:v(first),stride:v(stride)},vertexShader:strandVertex(K),fragmentShader:strandFragment,side:T.DoubleSide,...extra}))
    about.groups.forEach((n,i)=>{
      const some=Math.floor(n*size.share)
      if(some>0){
        const data=some_(first,some)
        LEVELS.forEach((l,level)=>{
          const step=Math.min(l.step*[1,1,2][i],(K-1)/6),m=hairs(ribbon(K,places(K,step)),first,data,{},step)
          m.name='Hair of the head '+'ABC'[i]+level
          m.level=level;m.most=some;m.visible=false
          const {p:q_,index:i_}=ribbon(K,places(K,step)),g_=new T.InstancedBufferGeometry();g_.setAttribute('position',q_);g_.setIndex(i_);for(const k_ of ['offset','clump'])g_.setAttribute(k_,m.geometry.attributes[k_]);g_.instanceCount=some
          m.rim=new T.Mesh(g_,new T.ShaderMaterial({uniforms:{...m.material.uniforms,stride:v(step)},vertexShader:strandVertex(K),fragmentShader:strandFragment,side:T.DoubleSide,defines:{RIM:''},transparent:true,depthWrite:false}))
          m.rim.name='Soft edge '+'ABC'[i]+level;m.rim.frustumCulled=false;m.rim.visible=false;m.rim.renderOrder=4;stage.scene.add(m.rim)
          this.parts.push(m)
        })
      }
      first+=n
    })
    // A picture drawn many times over shows the same hairs every time. Four sets of them laid over each other were mist: strands stood out half as much as hers, and less than on the page in motion.
    stage.lens?.turns.push(this.changeSet=i=>{u.others.value=i%u.sets.value})
    this.few=4;this.stands=2 // for `fit`: clumps that make a mass, and millimetres by which hairs stand outside their clump
    this.sparse=14 // hairs on the way from the eye to the wall, below which one sees single ones
    for(const m of this.parts)m.onBeforeRender=(_,scene,camera)=>this.recheck(camera)
    this.count=this.parts.reduce((s,m)=>s+(m.level?0:m.most),0)
    this.on=true
    {const g=new T.InstancedBufferGeometry(),{p,index}=ribbon(K,3);g.setAttribute('position',p);g.setIndex(index);g.instanceCount=n
      this.mark=new T.Mesh(g,new T.ShaderMaterial({uniforms:u,vertexShader:markVertex(K),fragmentShader:'void main(){gl_FragColor=vec4(0.);}',side:T.DoubleSide,transparent:true,colorWrite:false}))
      this.mark.name='How near the edge of the hair is';this.mark.frustumCulled=false;this.mark.renderOrder=8;stage.scene.add(this.mark)}
    // The hairs that stand off, thinner than anything a pixel can show, are laid over the finished picture.
    const few=Math.round(LOOSE*this.count),pick=new Uint16Array(3*few),of=new Uint16Array(few)
    // Taken from what lies on top, since nobody sees them further down.
    const rank=A['guide.rank'],P_=about.points,high_=c=>{const g=A['clump.guides'][3*c];let r=0;for(let k=1;k<P_;k++)r+=half(rank[2*(g*P_+k)]);return r/(P_-1)},top=Array.from({length:n},(_,c)=>high_(c)>.45),upper=[]
    for(let j=0;j<about.strands;j++)if(top[C[j]])upper.push(j)
    if(upper.length<few)for(let j=0;j<about.strands;j++)upper.push(j)
    for(let i=0;i<few;i++){const j=upper[Math.floor((i+.37)*upper.length/few)];pick.set(O.subarray(3*j,3*j+3),3*i);of[i]=C[j]}
    this.loose=hairs(ribbon(K,1,2),70000,[half3(pick),new T.InstancedBufferAttribute(of,1)],{defines:{LOOSE:''},transparent:true})
    this.loose.name='Loose hairs';this.loose.renderOrder=5
    // Single hairs laid over curls by the thousand hide every one of them, and what is left is a mat. Curly hair stands off in tufts of its own, at its outline.
    this.curls=(about.curls??0)>.5;this.loose.visible=!this.curls
    const all=A['wisp.clump'].length,thin=Math.round(all*size.share),fine=new Uint16Array(3*thin),fineOf=new Uint16Array(thin),turned=[new Uint16Array(4*thin),new Uint16Array(4*thin)]
    for(let i=0;i<thin;i++){const j=Math.floor((i+.5)*all/thin);fine.set(A['wisp.offset'].subarray(3*j,3*j+3),3*i);fineOf[i]=A['wisp.clump'][j];['wisp.lean','wisp.curl'].forEach((name,w)=>turned[w].set(A[name].subarray(4*j,4*j+4),4*i))}
    this.wisps=hairs(ribbon(K,(K-1)/12),90000,[half3(fine),new T.InstancedBufferAttribute(fineOf,1)],{defines:{WISP:''},transparent:true,depthWrite:false})
    for(const [w,name] of ['lean','curl'].entries()){const a=new T.InstancedBufferAttribute(turned[w],4);a.isFloat16BufferAttribute=true;this.wisps.geometry.setAttribute(name,a)}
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

  // The colour of one hair, and all that follows from it (hair_shine.py turns it to find hers).
  dye(absorbs){
    const u=this.uniforms;u.absorbs.value.set(...absorbs);u.hairThick.value.set(...absorbs.map(thickOf));u.passed.value.set(...absorbs.map(x=>.977*dimming(x)));u.usual.value=.519*thickOf(absorbs[1])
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

  // Where all points of the clumps are now.
  async places(){
    const {shape,stage:{renderer}}=this,all=new Float32Array(4*shape.width*shape.height),gl=renderer.getContext()
    const read=renderer.readRenderTargetPixelsAsync(shape,0,0,shape.width,shape.height,all,undefined,0)
    // three leaves its buffer bound while it waits, and whoever else reads pixels meanwhile, the room's light for one, would get nothing.
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null)
    await read
    return all
  }

  // Where every point of every lock is, in millimetres as seen from the middle of the head, and which way each lock goes there.
  async laid(every){
    const {shape,stage:{renderer},uniforms:u,size:{points:K}}=this,gl=renderer.getContext(),n=u.clumps.value,cols=shape.width/K,e=u.toHead.value.clone().elements,J=(K-1)/every+1
    const read=at=>{const all=new Float32Array(4*shape.width*shape.height),done=renderer.readRenderTargetPixelsAsync(shape,0,0,shape.width,shape.height,all,undefined,at);gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);return done.then(()=>all)}
    const all=read(0),was=renderer.getRenderTarget(),auto=renderer.autoClear
    renderer.autoClear=false;u.frames.value=1
    try{this.render(this.sheet,this.bend,shape)}finally{u.frames.value=0;renderer.setRenderTarget(was);renderer.autoClear=auto}
    const [P_,W_,S_]=await Promise.all([all,read(0),read(1)]),spot=(c,k)=>4*((Math.floor(c/ROWS)*K+k)+(c%ROWS)*shape.width)
    const place=new Float32Array(3*n*J),load=new Float32Array(n*J),along=new Float32Array(n*J),m=u.skullMiddle.value,book=u.clumpBook.value.image.data
    for(let c=0;c<n;c++){
      const at=28*cols*(c%ROWS)+28*Math.floor(c/ROWS),long=book[at+11]*book[at+15],own=book[at+27]
      for(let j=0;j<J;j++){
        const i=spot(c,every*j),x=P_[i],y=P_[i+1],z=P_[i+2],q=c*J+j,t=j/(J-1)
        place[3*q]=1e3*(e[0]*x+e[4]*y+e[8]*z+e[12]-m.x);place[3*q+1]=1e3*(e[1]*x+e[5]*y+e[9]*z+e[13]-m.y);place[3*q+2]=1e3*(e[2]*x+e[6]*y+e[10]*z+e[14]-m.z)
        load[q]=long*own*Math.min(1,Math.sqrt(Math.max(0,.96-t)/.46));along[q]=1e3*t*long
      }
    }
    const field=u.headField.value.image,low=u.fieldLow.value,span=u.fieldSpan.value,half=T.DataUtils.fromHalfFloat,{width:X_,height:Y_,depth:Z_}=field,raw=this.rawField??=Float32Array.from(field.data,half)
    const skin=(x,y,z)=>{
      const a=Math.max(0,Math.min(X_-1.001,(.001*x+m.x-low.x)/span.x*X_-.5)),b=Math.max(0,Math.min(Y_-1.001,(.001*y+m.y-low.y)/span.y*Y_-.5)),c=Math.max(0,Math.min(Z_-1.001,(.001*z+m.z-low.z)/span.z*Z_-.5))
      const p=Math.floor(a),q=Math.floor(b),r=Math.floor(c),f=a-p,g=b-q,h=c-r,o=(r*Y_+q)*X_+p,A=X_,B=X_*Y_
      return 1e3*(((raw[o]*(1-f)+raw[o+1]*f)*(1-g)+(raw[o+A]*(1-f)+raw[o+A+1]*f)*g)*(1-h)+((raw[o+B]*(1-f)+raw[o+B+1]*f)*(1-g)+(raw[o+B+A]*(1-f)+raw[o+B+A+1]*f)*g)*h)
    }
    // Moves each point by so much from where it is now, for good.
    const move=moved=>{
      const data=this.filling.image.data,to=T.DataUtils.toHalfFloat;let sum=0,most=0
      for(let c=0;c<n;c++)for(let k=0;k<K;k++){
        const j=Math.min(J-2,Math.floor(k/every)),f=k/every-j,q=3*(c*J+j),v=[0,1,2].map(a=>{const p=moved[q+a],r=moved[q+3+a],o_=j>0?moved[q-3+a]:p,s=j<J-2?moved[q+6+a]:r;return p+.5*f*(r-o_+f*(2*o_-5*p+4*r-s+f*(3*(p-r)+s-o_)))})
        const x=e[0]*v[0]+e[1]*v[1]+e[2]*v[2],y=e[4]*v[0]+e[5]*v[1]+e[6]*v[2],z=e[8]*v[0]+e[9]*v[1]+e[10]*v[2],i=spot(c,k),w=[W_[i],W_[i+1],W_[i+2]],s=[S_[i],S_[i+1],S_[i+2]],h=[w[1]*s[2]-w[2]*s[1],w[2]*s[0]-w[0]*s[2],w[0]*s[1]-w[1]*s[0]]
        data[i]=to(half(data[i])+x*w[0]+y*w[1]+z*w[2]);data[i+1]=to(half(data[i+1])+x*s[0]+y*s[1]+z*s[2]);data[i+2]=to(half(data[i+2])+x*h[0]+y*h[1]+z*h[2])
        const far=Math.hypot(...v);sum+=far;if(far>most)most=far
      }
      this.filling.needsUpdate=true;u.filled.value=1
      return {mean:+(sum/n/K).toFixed(2),most:+most.toFixed(1)}
    }
    // Hair keeps clear of an ear that is bare in the pictures, as seen from the side.
    const E_=this.lines?.ears,map=E_&&this.lines.map.subarray(E_.at),[wide,tall]=E_?.count??[0,0]
    const bare=(x,y,z)=>{
      const a=Math.max(0,Math.min(wide-1.001,(.001*z+m.z-E_.corner[0])/E_.cell-.5)),b=Math.max(0,Math.min(tall-1.001,(.001*y+m.y-E_.corner[1])/E_.cell-.5)),i=Math.floor(a),j=Math.floor(b),f=a-i,g=b-j,o=(x>0?0:wide*tall)+j*wide+i
      return (map[o]*(1-f)+map[o+1]*f)*(1-g)+(map[o+wide]*(1-f)+map[o+wide+1]*f)*g
    }
    const away=E_?(x,y,z)=>{
      const far=Math.abs(x);if(far<45)return null
      const d=bare(x,y,z);if(d>=1.5)return null
      const p=bare(x,y+2,z)-bare(x,y-2,z),q=bare(x,y,z+2)-bare(x,y,z-2),l=Math.hypot(p,q)||1,k=Math.min(6,1.5-d)*Math.min(1,(far-45)/10)/l
      return [0,p*k,q*k]
    }:null
    // A step in the space of the head, along, beside and above the lock at one of these points.
    const ways=(q,v)=>{
      const i=spot(Math.floor(q/J),every*(q%J)),x=e[0]*v[0]+e[1]*v[1]+e[2]*v[2],y=e[4]*v[0]+e[5]*v[1]+e[6]*v[2],z=e[8]*v[0]+e[9]*v[1]+e[10]*v[2],w=[W_[i],W_[i+1],W_[i+2]],s=[S_[i],S_[i+1],S_[i+2]]
      return [x*w[0]+y*w[1]+z*w[2],x*s[0]+y*s[1]+z*s[2],x*(w[1]*s[2]-w[2]*s[1])+y*(w[2]*s[0]-w[0]*s[2])+z*(w[0]*s[1]-w[1]*s[0])]
    }
    return {place,load,along,skin,move,away,ways,count:n,points:J}
  }

  // Spreads crowded locks into the gaps beside them where they hang, see fill.js.
  async fill(o={}){
    const {fill}=await import('./fill.js'),L=await this.laid(3),u=this.uniforms,m=u.skullMiddle.value,ease=(a,b,x)=>{const t=Math.max(0,Math.min(1,(x-a)/(b-a)));return t*t*(3-2*t)},t0=performance.now()
    // On the head it moves from a centimetre past its root on, and beside a parting not at all.
    const N_=u.partNormal.value,on=o.head!==false,free=L.along.map((s,q)=>{
      const y=L.place[3*q+1],high=ease(-25,15,y),part=u.partFirst.value.w>0&&y>0?1-Math.exp(-(((L.place[3*q]*N_.x+y*N_.y+L.place[3*q+2]*N_.z)/16)**2)):1
      return ((1-high)*ease(35,90,s)+(on?high*ease(10,45,s)*part*(1-ease(85,105,y)):0))
    })
    // How far the skin beneath a place is scalp, from what its points say.
    const scalp=this.stage.body.geometry.attributes.scalp,at=this.stage.body.geometry.attributes.position,cells=new Map(),key=(x,y,z)=>((Math.round(x/6)+64)*128+Math.round(y/6)+64)*128+Math.round(z/6)+64
    if(on)for(let i=0;i<at.count;i++){
      const x=1e3*(at.getX(i)-m.x),y=1e3*(at.getY(i)-m.y),z=1e3*(at.getZ(i)-m.z);if(Math.abs(x)>130||Math.abs(y)>160||Math.abs(z)>150)continue
      const k=key(x,y,z),c=cells.get(k)??[0,0];c[0]+=scalp.getX(i);c[1]++;cells.set(k,c)
    }
    const hairy=on?(x,y,z)=>{
      const h=L.skin(x,y,z);let p=L.skin(x+4,y,z)-L.skin(x-4,y,z),q=L.skin(x,y+4,z)-L.skin(x,y-4,z),r=L.skin(x,y,z+4)-L.skin(x,y,z-4);const l=Math.hypot(p,q,r)||1,a=x-p/l*h,b=y-q/l*h,c=z-r/l*h
      let sum=0,n=0;for(let i=-1;i<2;i++)for(let j=-1;j<2;j++)for(let k=-1;k<2;k++){const g=cells.get(key(a+6*i,b+6*j,c+6*k));if(g){const w=i||j||k?.3:1;sum+=w*g[0]/g[1];n+=w}}
      return n?sum/n:0
    }:null
    // The neck, somewhat slimmer than the light takes it for.
    const h=v=>{const p=v.clone().applyMatrix4(u.toHead.value).sub(m).multiplyScalar(1e3);return [p.x,p.y,p.z]},b0=u.barFrom.value[0],a=h(new T.Vector3(b0.x,b0.y,b0.z)),b=h(u.barTo.value[0]),r=950*b0.w,d=[b[0]-a[0],b[1]-a[1],b[2]-a[2]],l=d[0]**2+d[1]**2+d[2]**2
    const solid=(x,y,z)=>{const q=[x-a[0],y-a[1],z-a[2]],t=Math.max(0,Math.min(1,(q[0]*d[0]+q[1]*d[1]+q[2]*d[2])/l));return Math.hypot(q[0]-t*d[0],q[1]-t*d[1],q[2]-t*d[2])<r||L.skin(x,y,z)<1}
    const R=this.lines?.room,deep=R&&o.measured!==false?(x,y,z)=>{
      const [A,B,C]=R.count,a=(.001*x+m.x-R.corner[0])/R.cell,b=(.001*y+m.y-R.corner[1])/R.cell,c=(.001*z+m.z-R.corner[2])/R.cell
      if(!(a>=0&&b>=0&&c>=0&&a<A-1&&b<B-1&&c<C-1))return -30
      const p=Math.floor(a),q=Math.floor(b),r=Math.floor(c),f=a-p,g=b-q,h=c-r,i=(r*B+q)*A+p,d=R.data,n=A*B
      return .5*(((d[i]*(1-f)+d[i+1]*f)*(1-g)+(d[i+A]*(1-f)+d[i+A+1]*f)*g)*(1-h)+((d[i+n]*(1-f)+d[i+n+1]*f)*(1-g)+(d[i+n+A]*(1-f)+d[i+n+A+1]*f)*g)*h)
    }:null
    return this.spread={...L.move(fill({...L,free,solid,deep,hairy,floor:R?1e3*(R.corner[1]+R.cell*R.lowest-m.y)+12:-1e9,below:Math.min(u.earSpan.value.z,u.earSpan.value.w)-4,...o}).moved),ms:Math.round(performance.now()-t0)}
  }

  // All of it, one after the other. `between` lets the page take a few steps, so that what was moved is seen by the next.
  async compose(between,steps=[['follow',{rounds:4}],['fill',{rounds:24}],['follow',{rounds:3}],['fill',{rounds:10}],['comb'],['fit'],['follow',{rounds:2,reach:30}],['fill',{rounds:6}],['fit']]){
    const out=[]
    for(const [k,o] of steps){const r=await this[k](o);await between();out.push(r?k+' '+JSON.stringify(r):k+' '+this.lacked?.map(x=>x.toFixed(1)))}
    return out
  }

  // What all of this came to, to be kept with the hair (hair_rest.py): where each lock was cut, and how far its points lie from where the guides alone would put them.
  async found(every=2){
    const u=this.uniforms,{stage:{renderer},size:{points:K}}=this,n=u.clumps.value,cols=this.shape.width/K,book=u.clumpBook.value.image.data,J=(K-1)/every+1,half=T.DataUtils.fromHalfFloat
    const place=(await this.laid(every)).place,was=[u.moved.value,u.filled.value],target=renderer.getRenderTarget(),auto=renderer.autoClear
    u.moved.value=u.filled.value=0;renderer.autoClear=false
    try{this.render(this.sheet,this.bend,this.shape)}finally{renderer.setRenderTarget(target);renderer.autoClear=auto}
    const L=await this.laid(every);[u.moved.value,u.filled.value]=was
    const out=new Float32Array(3+n+3*n*J);out.set([n,J,every])
    for(let c=0;c<n;c++){const v=book[28*cols*(c%ROWS)+28*Math.floor(c/ROWS)+11];out[3+c]=book instanceof Uint16Array?half(v):v}
    for(let i=0;i<n*J;i++)out.set(L.ways(i,[0,1,2].map(a=>place[3*i+a]-L.place[3*i+a])),3+n+3*i)
    return out
  }

  // Lays the hair along the strokes of the pictures, see fill.js.
  async follow(o={}){
    const {follow}=await import('./fill.js'),L=await this.laid(2),m=this.uniforms.skullMiddle.value,t0=performance.now(),{moved,report}=follow({...L,...this.lines,middle:[m.x,m.y,m.z],...o})
    return this.followed={...L.move(moved),report,ms:Math.round(performance.now()-t0)}
  }

  // Lays the hair of the head in layers, see fill.js.
  async comb(o={}){
    const {layer}=await import('./fill.js'),L=await this.laid(1),u=this.uniforms,ease=(a,b,x)=>{const t=Math.max(0,Math.min(1,(x-a)/(b-a)));return t*t*(3-2*t)},t0=performance.now(),N_=u.partNormal.value,F=u.partFirst.value,G=N_.clone().cross(new T.Vector3(F.x,F.y,F.z))
    const {deep=.7,wide=5,from=-18,to=14}=o,on=L.along.map((_,q)=>ease(from,to,L.place[3*q+1]))
    const bare=(x,y,z)=>{
      if(!(F.w>0))return 1
      const turn=Math.atan2(x*G.x+y*G.y+z*G.z,x*F.x+y*F.y+z*F.z);if(turn<-.3||turn>F.w+.25)return 1
      return 1-deep*Math.exp(-Math.abs(x*N_.x+y*N_.y+z*N_.z)/wide)*ease(-.3,-.1,turn)*(1-ease(F.w-.1,F.w+.25,turn))
    }
    return this.combed={...L.move(layer({...L,on,bare,...o})),ms:Math.round(performance.now()-t0)}
  }

  // Lays the outline of the hair on the one in the portrait, seen from where the portrait was taken: how much is missing in each direction, or too much. Done when the
  // hair has come to rest, since only there it hangs on what she wears.
  async fit(){
    if(!this.outlines.length)return
    const e=this.uniforms.toHead.value.clone().elements
    // Where the guides hang at rest, as seen from the head.
    const now_=this.guides.place.image.data,still=this.still.image.data
    if(!still[3])for(let i=0;i<still.length;i+=4){const x=now_[i],y=now_[i+1],z=now_[i+2];still[i]=e[0]*x+e[4]*y+e[8]*z+e[12];still[i+1]=e[1]*x+e[5]*y+e[9]*z+e[13];still[i+2]=e[2]*x+e[6]*y+e[10]*z+e[14];still[i+3]=1}
    this.still.needsUpdate=true
    const all=await this.places(),{shape,size:{points:K}}=this,n=this.uniforms.clumps.value,cols=shape.width/K
    const parts=[],goal=this.uniforms.outlineFit.value.image.data.slice(),now=goal.slice()
    // The k-th largest of many.
    const kth=(a,k)=>{const best=new Float32Array(k);for(const x of a)if(x>best[0]){let i=1;while(i<k&&best[i]<x){best[i-1]=best[i];i++}best[i-1]=x}return best[0]}
    // What one picture asks for moves the hair in the others too, all of it on top of the head: each does its share.
    const share=(o,j)=>1/this.outlines.reduce((t,q)=>{const c=Math.cos(q.round-o.round)**2,a=Math.PI/2*j/31;return t+(j<32?Math.sin(a)**2*c+Math.cos(a)**2:c)**2.5},0)
    this.lacked=[]
    for(const [index,o] of this.outlines.entries()){
      const dot=(a,x,y,z)=>a[0]*x+a[1]*y+a[2]*z,see=(x,y,z)=>{x-=o.centre[0];y-=o.centre[1];z-=o.centre[2];const m=1/(1-o.near*dot(o.toward,x,y,z));return [m*dot(o.right,x,y,z),m*dot(o.up,x,y,z),m]}
      const mid=see(...o.middle),most=[0,1].map(()=>Array.from({length:64},()=>new Float32Array(n)))
      for(let c=0;c<n;c++)for(let k=2;k<K;k+=2){
        const i=4*((Math.floor(c/ROWS)*K+k)+(c%ROWS)*shape.width),x=all[i],y=all[i+1],z=all[i+2]
        const v=see(e[0]*x+e[4]*y+e[8]*z+e[12],e[1]*x+e[5]*y+e[9]*z+e[13],e[2]*x+e[6]*y+e[10]*z+e[14]),a=1e3*(v[0]-mid[0])/mid[2],b=1e3*(v[1]-mid[1])/mid[2],row=most[a>0?0:1]
        if(b>0){const at=Math.atan2(Math.abs(a),b)*180/Math.PI/90*31,far=Math.hypot(a,b);for(const j of [Math.floor(at),Math.ceil(at)])if(j<32&&far>row[j][c])row[j][c]=far}
        if(b<4){const at=-b/150*31,far=Math.abs(a);for(const j of [Math.floor(at),Math.ceil(at)])if(j>=0&&j<32&&far>row[32+j][c])row[32+j][c]=far}
      }
      // One mass begins where a few clumps lie side by side. The hairs stand a little outside the middle of theirs.
      const have=most.map(row=>row.map(far=>kth(far,this.few)+this.stands)),told=(s,j)=>o.want[64*s+j]>0,lack=have.map((h,s)=>h.map((x,j)=>told(s,j)?o.want[64*s+j]-x:0))
      const calm=a=>a.map((_,j)=>{const r=j<12?1:3;let sum=0;for(let i=-r;i<=r;i++)sum+=a[Math.min(63,Math.max(0,j+i))];return sum/(2*r+1)})
      lack.forEach((a,s)=>calm(a.map((x,j)=>Math.max(-24,Math.min(12,x*share(o,j)+now[128*index+64*s+j])))).forEach((x,j)=>goal[128*index+64*s+j]=x))
      this.lacked.push(...lack.map((a,s)=>Math.sqrt(a.reduce((t,x)=>t+x*x,0)/Math.max(1,a.filter((_,j)=>told(s,j)).length))))
    }
    parts.push({fit:this.uniforms.outlineFit.value,from:now,goal})
    for(const part of [this.forward(all),this.overBrow(all)])if(part)parts.push(part)
    this.fitting={parts,done:0}
  }

  // The same for how far it comes in over the forehead, by direction from ear to ear over the top.
  overBrow(all,closed=7){
    const want=this.brow
    if(!want)return null
    const {shape,size:{points:K}}=this,n=this.uniforms.clumps.value,cols=shape.width/K,e=this.uniforms.toHead.value.elements,m=this.uniforms.skullMiddle.value,now=this.uniforms.browFit.value.image.data
    const least=Array.from({length:64},()=>new Float32Array(n).fill(999)),roots=Array.from({length:64},()=>[])
    for(let c=0;c<n;c++){
      const i=4*(Math.floor(c/ROWS)*K+(c%ROWS)*shape.width),x=all[i],y=all[i+1],z=all[i+2],a=1e3*(e[0]*x+e[4]*y+e[8]*z+e[12]-m.x),b=1e3*(e[1]*x+e[5]*y+e[9]*z+e[13]-m.y),d=1e3*(e[2]*x+e[6]*y+e[10]*z+e[14]-m.z),j=(Math.atan2(a,b)/3.8397244+.5)*63
      if(d>0)for(const q of [Math.floor(j),Math.ceil(j)])if(q>=0&&q<64)roots[q].push(Math.hypot(a,b))
    }
    const grows=roots.map(q=>q.length>3?q.sort((a,b)=>a-b)[2]:999)
    for(let c=0;c<n;c++)for(let k=1;k<K;k++){
      const i=4*((Math.floor(c/ROWS)*K+k)+(c%ROWS)*shape.width),x=all[i],y=all[i+1],z=all[i+2]
      const a=1e3*(e[0]*x+e[4]*y+e[8]*z+e[12]-m.x),b=1e3*(e[1]*x+e[5]*y+e[9]*z+e[13]-m.y),d=1e3*(e[2]*x+e[6]*y+e[10]*z+e[14]-m.z),j=Math.round((Math.atan2(a,b)/3.8397244+.5)*63)
      if(j<0||j>63||d<0)continue
      const r=Math.hypot(a,b);if(r>=least[j][c])continue
      // Which way it runs, seen from the front: past the edge, or away from it.
      const h=k<K-1?i+4:i,q=i-4,u=all[h]-all[q],v=all[h+1]-all[q+1],w=all[h+2]-all[q+2],s=e[0]*u+e[4]*v+e[8]*w,t=e[1]*u+e[5]*v+e[9]*w,f=e[2]*u+e[6]*v+e[10]*w
      if((s*a+t*b)**2/r/r<.5*(s*s+t*t+f*f))least[j][c]=r
    }
    const have=least.map(q=>q.sort()[closed]),lack=have.map((r,j)=>want[j]>0&&r<900?want[j]-r+1.5:null),known=lack.map((v,j)=>v===null?-1:j).filter(j=>j>=0)
    if(known.length<20)return null
    const at=(a,j)=>a[known.reduce((b,q)=>Math.abs(q-j)<Math.abs(b-j)?q:b)],soft=(a,j)=>[-2,-1,0,1,2].reduce((t,q)=>t+at(a,Math.max(0,Math.min(63,j+q)))/5,0),goal=new Float32Array(128)
    for(let j=0;j<64;j++){goal[2*j]=Math.max(want[j]>0?Math.min(0,want[j]-grows[j])-1:0,-16,Math.min(3,now[2*j]+soft(lack,j)));goal[2*j+1]=soft(have,j)-now[2*j]}
    this.lackedBrow=Math.sqrt(known.reduce((t,j)=>t+lack[j]**2,0)/known.length)
    return {fit:this.uniforms.browFit.value,from:now.slice(),goal}
  }

  // The same for how far forward it hangs beside the face, by height. The edge is where so many clumps lie side by side that one no longer sees through.
  forward(all,closed=26){
    const f=this.fore
    if(!f)return null
    const {shape,size:{points:K}}=this,n=this.uniforms.clumps.value,cols=shape.width/K,e=this.uniforms.toHead.value.elements,m=this.uniforms.skullMiddle.value,now=this.uniforms.frontFit.value.image.data
    const lead=[0,1].map(()=>Array.from({length:32},()=>new Float32Array(n).fill(-999))),high=i=>1e3*(e[1]*all[i]+e[5]*all[i+1]+e[9]*all[i+2]+e[13]-m.y)
    for(let c=0;c<n;c++){
      const root=high(4*(Math.floor(c/ROWS)*K+(c%ROWS)*shape.width))
      for(let k=2;k<K;k++){
        const i=4*((Math.floor(c/ROWS)*K+k)+(c%ROWS)*shape.width),x=all[i],y=all[i+1],z=all[i+2]
        const a=1e3*(e[0]*x+e[4]*y+e[8]*z+e[12]-m.x);if(Math.abs(a)<30)continue
        const s=a>0?0:1,b=high(i),j=Math.round((f.top[s]-b)/5)
        if(j<0||j>31||(b>f.bottom[s]-7&&(all[i+3]<.4||root<f.top[s]+30)))continue
        const d=1e3*(e[2]*x+e[6]*y+e[10]*z+e[14]-m.z);if(d>lead[s][j][c])lead[s][j][c]=d
      }
    }
    const goal=new Float32Array(128),off=[]
    lead.forEach((row,s)=>{
      const front=row.map(q=>q.sort()[n-closed]),lack=front.map((x,j)=>x>-900&&f.want[32*s+j]>-900?f.want[32*s+j]-x-2:null),known=lack.map((x,j)=>x===null?-1:j).filter(j=>j>=0)
      if(known.length<5)return
      const at=(a,j)=>a[known.reduce((b,q)=>Math.abs(q-j)<Math.abs(b-j)?q:b)],soft=(a,j)=>[-2,-1,0,1,2].reduce((t,q)=>t+at(a,Math.max(0,Math.min(31,j+q)))/5,0)
      for(let j=0;j<32;j++){const was=now[2*(32*s+j)];goal[2*(32*s+j)]=Math.max(-10,Math.min(32,was+soft(lack,j)));goal[2*(32*s+j)+1]=soft(front,j)-was}
      off.push(Math.sqrt(known.reduce((t,j)=>t+lack[j]**2,0)/known.length))
    })
    this.lackedFore=off
    return {fit:this.uniforms.frontFit.value,from:now.slice(),goal}
  }

  // A clump that goes on by itself where its neighbours have ended hangs there like a wire, or makes a hoop. Once the hair has come to rest on what she
  // wears, each is cut a little after the place where it is left alone, here more, there less: the ends stay open and uneven.
  async trim(far=.012){
    const {shape,size:{points:K}}=this,n=this.uniforms.clumps.value,cols=shape.width/K,from=(K-1)>>1,every=Math.max(1,Math.round((K-1)/24))
    const all=await this.places()
    const ks=[];for(let k=K-1;k>=from;k-=every)ks.unshift(k)
    const m=ks.length,X=new Float32Array(3*n*m),ends=new Int16Array(n).fill(m),cells=new Map(),key=(x,y,z)=>((Math.floor(x/far)+512)*1024+Math.floor(y/far)+512)*1024+Math.floor(z/far)+512
    for(let c=0;c<n;c++)for(let j=0;j<m;j++){
      const i=4*((Math.floor(c/ROWS)*K+ks[j])+(c%ROWS)*shape.width),o=3*(c*m+j);X[o]=all[i];X[o+1]=all[i+1];X[o+2]=all[i+2]
      const q=key(X[o],X[o+1],X[o+2]);let g=cells.get(q);if(!g)cells.set(q,g=[]);g.push(c,j)
    }
    const seen=new Int32Array(n).fill(-1);let round=0
    const others=(c,j,enough)=>{
      const o=3*(c*m+j),x=X[o],y=X[o+1],z=X[o+2],mark=round++;let count=0
      for(let a=-1;a<2;a++)for(let b=-1;b<2;b++)for(let d=-1;d<2;d++){
        const g=cells.get(key(x+a*far,y+b*far,z+d*far));if(!g)continue
        for(let i=0;i<g.length;i+=2){
          const e=g[i];if(e===c||seen[e]===mark||g[i+1]>=ends[e])continue
          const f=3*(e*m+g[i+1]);if((X[f]-x)**2+(X[f+1]-y)**2+(X[f+2]-z)**2<far*far){seen[e]=mark;if(++count>=enough)return count}
        }
      }
      return count
    }
    const usual=[];for(let c=0;c<n;c+=13)usual.push(others(c,m-1,1e9));usual.sort((a,b)=>a-b)
    const enough=Math.max(3,usual[usual.length>>1]/16),book=this.uniforms.clumpBook.value,cut=new Map()
    // Who loses company loses it for the neighbours too, so a few times over.
    for(let pass=0;pass<4;pass++){
      let changed=0
      const now=ends.slice()
      for(let c=0;c<n;c++)for(let j=0;j<ends[c];j++)if(others(c,j,enough)<enough&&(j+1>=ends[c]||others(c,j+1,enough)<enough)){now[c]=Math.max(1,j);changed++;break}
      ends.set(now)
      if(!changed)break
    }
    for(let c=0;c<n;c++)if(ends[c]<m){
      const at=28*cols*(c%ROWS)+28*Math.floor(c/ROWS),long=book.image.data[at+11]*book.image.data[at+15],r=(n=>{let h=Math.floor(n*16+.5)>>>0;h^=h>>>16;h=Math.imul(h,0x7feb352d);h^=h>>>15;h=Math.imul(h,0x846ca68b);h^=h>>>16;return (h>>>8)/16777216})(c)
      const share=Math.min(1,ks[ends[c]-1]/(K-1)+(.003+.015*r*r)/Math.max(.02,long));if(share<1)cut.set(at+11,[book.image.data[at+11],share])
    }
    this.cutting={cut,done:0,book}
    this.cutAlone=cut.size
  }

  step(dt,t){
    const {renderer}=this.stage,{guides,uniforms:u,size}=this
    this.ran=(this.ran??0)+dt
    // Once at rest: the outline, once more because what is moved is pushed out of head and shoulders again, then the ends.
    if(this.stage.tier!=='phone'&&!this.busy&&!this.fitting&&!this.cutting){
      const next=this.kept?null:[[.6,()=>this.fit()],[.5,()=>this.fit()],[.5,()=>this.fit()],[.5,()=>this.trim()]][this.rested??=0]
      if(next&&this.ran>next[0]){this.rested++;this.busy=next[1]().catch(e=>console.warn('The hair was not laid on its portrait: '+e.message)).finally(()=>{this.busy=null})}
    }
    if(this.fitting){
      const f=this.fitting;f.done=Math.min(1,f.done+dt/.25)
      for(const {fit,from,goal} of f.parts){for(let i=0;i<from.length;i++)fit.image.data[i]=from[i]+(goal[i]-from[i])*f.done;fit.needsUpdate=true}
      if(f.done>=1)this.fitting=null
    }
    if(this.cutting){
      const c=this.cutting;c.done=Math.min(1,c.done+dt/.4)
      for(const [i,[was,share]] of c.cut)c.book.image.data[i]=was*(1-(1-share)*c.done)
      c.book.needsUpdate=true
      if(c.done>=1)this.cutting=null
    }
    u.time.value=t
    const room=this.stage.scene.environment
    if(room){u.envMap.value=room;u.envSize.value=Math.log2(room.image?.height??256)}
    u.eyeAt.value.setFromMatrixPosition(this.stage.camera.matrixWorld)
    // `wide` is how soft the shadow of the lamp is; a window counts five, the sun one.
    u.soft.value=Math.min(.8,.08*(this.stage.light?.now?.key?.wide??5))
    u.toHead.value.copy(guides.head).invert()
    P.copy(this.ball.at).applyMatrix4(guides.head)
    u.toHeadBack.value.makeTranslation(P.x,P.y,P.z)
    u.skullBall.value.set(P.x,P.y,P.z,this.ball.radius)
    this.bars.forEach(([a,b,r],i)=>{
      P.setFromMatrixPosition(a.matrixWorld);u.barTo.value[i].setFromMatrixPosition(b.matrixWorld)
      // The trunk is far wider than the neck. It begins so low that its round end does not reach up beside the neck, or hair there would count as inside her.
      if(i===3)P.lerp(u.barTo.value[i],Math.min(.6,r/Math.max(.01,P.distanceTo(u.barTo.value[i]))))
      u.barFrom.value[i].set(P.x,P.y,P.z,r)
    })
    const held=!this.own?.carriers,low=guides.low,high=guides.high,pad=held?.014:.03,cam=this.stage.camera // `held`: by the locks of this file, and not by wisps of its own (carry.js)
    P.set((low.x+high.x)/2,(low.y+high.y)/2,(low.z+high.z)/2)
    this.far(2*Math.max(.05,P.distanceTo(E.setFromMatrixPosition(cam.matrixWorld)))/(cam.projectionMatrix.elements[5]*u.pixels.value))
    // Light changes slowly: half of the clumps one frame, the other half the next, and where the hair is in space only once for both. When
    // frames run late the round takes four.
    const parts=this.stage.tier==='phone'||(this.stage.effort??1)<.75?4:2
    this.turn=this.turn===undefined?-1:(this.turn+1)%parts
    const pours=this.turn<1
    if(pours){
      u.hairCell.value=Math.max(size.grid>100?.0025:.004,(Math.max(high.x-low.x,high.y-low.y,high.z-low.z)+2*pad)/(size.grid-2))
      u.hairLow.value.set((low.x+high.x)/2,(low.y+high.y)/2,(low.z+high.z)/2).addScalar(-u.hairCell.value*size.grid/2)
      u.amount.value=this.real/u.hairCell.value**3
    }
    const was=renderer.getRenderTarget(),auto=renderer.autoClear,shadow=renderer.shadowMap.autoUpdate,alpha=renderer.getClearAlpha()
    renderer.getClearColor(was_)
    renderer.autoClear=false
    renderer.shadowMap.autoUpdate=false
    renderer.setClearColor(0,0)
    try{
      if(held)this.render(this.sheet,this.bend,this.shape)
      this.own?.places()
      if(pours&&this.own)this.own.pours()
      else if(pours){this.render(this.drops,this.pour,this.volume,true);if(this.pourWide)this.render(this.drops,this.pourWide,this.volume)}
      const rows=this.lit.height/parts
      this.lit.scissor.set(0,Math.max(0,this.turn)*rows,this.lit.width,this.turn<0?this.lit.height:rows)
      if(held)this.render(this.sheet,this.shade,this.lit)
      if(pours)this.own?.lights() // in the frame that says where hair is, or hair would stand beside its own shade
    }finally{renderer.setRenderTarget(was);renderer.autoClear=auto;renderer.shadowMap.autoUpdate=shadow;renderer.setClearColor(was_,alpha)}
  }

  // Hair behind the head is left out, as seen from where the camera was at the last step. When it has been put somewhere else since then, at a cut, that is worked
  // out again before the picture is drawn, or a part of the head would be bald for one frame.
  recheck(camera){
    const {renderer}=this.stage,u=this.uniforms
    if(camera!==this.stage.camera||this.checking||!this.on)return
    E.setFromMatrixPosition(camera.matrixWorld)
    if(E.distanceTo(u.eyeAt.value)<.04*E.distanceTo(P.set(u.skullBall.value.x,u.skullBall.value.y,u.skullBall.value.z)))return
    this.checking=true
    u.eyeAt.value.copy(E)
    const was=renderer.getRenderTarget(),auto=renderer.autoClear,shadow=renderer.shadowMap.autoUpdate
    renderer.autoClear=false
    renderer.shadowMap.autoUpdate=false
    try{this.lit.scissor.set(0,0,this.lit.width,this.lit.height);if(!this.own?.carriers)this.render(this.sheet,this.shade,this.lit);this.own?.lights()}
    finally{renderer.setRenderTarget(was);renderer.autoClear=auto;renderer.shadowMap.autoUpdate=shadow;this.checking=false}
  }

  // Fewer hairs with fewer points when the head is small in the picture. `pixel` is what one covers there, in metres.
  far(pixel){
    const was=this.level??0
    let level=LEVELS.findIndex(l=>pixel<l.upTo)
    if(Math.abs(level-was)===1&&pixel>LEVELS[Math.min(level,was)].upTo*.93&&pixel<LEVELS[Math.min(level,was)].upTo*1.07)level=was
    this.level=level
    const share=Math.max(.06,Math.min(1,HAIR/(.25*pixel))*(this.stage.effort??1))
    this.own?.far(Math.max(.06,Math.min(1,HAIR/(.25*pixel))*(this.stage.effort??1)))
    for(const m of this.parts){m.visible=m.rim.visible=this.on&&!this.own&&m.level===level;m.geometry.instanceCount=m.rim.geometry.instanceCount=Math.ceil(m.most*share)}
    this.loose.visible=this.wisps.visible=this.on&&!this.own&&level<2;if(this.curls)this.loose.visible=false;this.mark.visible=this.on&&!this.own
    this.uniforms.sparse.value=this.sparse
    this.loose.geometry.instanceCount=Math.ceil(this.loose.geometry.attributes.clump.count*Math.min(1,1.4*share))
    this.uniforms.thick.value=HAIR/share**.8
  }

  get drawn(){return this.parts.filter(m=>m.level===this.level)}

  show(on){this.on=on;const all=on&&!this.own;for(const m of this.parts)m.visible=m.rim.visible=all&&m.level===this.level;this.caster.visible=on;this.loose.visible=all&&!this.curls;this.wisps.visible=this.mark.visible=all;this.own?.show(on);this.uniforms.hairOn.value=+on}

  dispose(){
    this.undo?.();this.own?.dispose();const q=this.stage.lens?.turns;if(q?.includes(this.changeSet))q.splice(q.indexOf(this.changeSet),1)
    this.stage.body.geometry.deleteAttribute('scalp')
    for(const m of [...this.parts,...this.parts.map(m=>m.rim),this.mark,this.loose,this.wisps,this.caster]){m.removeFromParent();m.geometry.dispose();m.material.dispose();m.customDepthMaterial?.dispose()}
    for(const m of [this.bend,this.pour,this.pourWide,this.shade])m?.dispose()
    for(const o of [this.sheet,this.drops])o.geometry.dispose()
    for(const r of [this.shape,this.lit,this.volume])r.dispose()
    for(const k of ["clumpBook","clumpLock","guideWave","guideStill","outlineFit","frontFit","browFit","earLevel"])this.uniforms[k].value.dispose();this.uniforms.headField.value.dispose()
  }
}
// How much of each colour is lost for good at every hair that light from all sides passes on its way in: the share a hair swallows, and how much it
// turns light back (diffusion with forward scattering, from the lobes of hair_optics.py at their middle tilt).
// What thick hair gives back of the light, by what one hair absorbs.
const thickOf=a=>Math.exp(-5.888*Math.sqrt(a))
const dimming=sigma=>{const t=Math.exp(-1.75*sigma),ahead=.80*t,back=.10+.07*t*t,all=ahead+back;return Math.sqrt(3*(1-all)*(1-(ahead-back)))}
const was_=new T.Color(),P=new T.Vector3(),E=new T.Vector3()
