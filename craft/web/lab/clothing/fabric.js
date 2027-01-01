// How cloth looks. Every drawn point knows its place on the flat piece it was cut from, in metres, so loops, twill and stitches have
// their true size on any body. The card mixes each drawn point from up to eight simulated ones.

import {softShadow} from '../shadow.js'
import {lookOf,tables} from './looks.js'
import {BROAD,CRUMPLE,GENTLE,PRINT,SLOPE,STEEP,TILE,makeWeave} from './weave.js'

// Skin and underwear that cloth covers for certain count as this much further from the eye, so that cloth wins where they cross. Metres.
const BEHIND=.04
export const SINK=.012 // and this much they really step back
const further=by=>`\n{vec4 q=projectionMatrix*vec4(mvPosition.xyz*(1.+(${by})/length(mvPosition.xyz)),1.);gl_Position.z=q.z/q.w*gl_Position.w;}`

const mixing=side=>`
attribute uvec4 mixA,mixB;attribute vec4 shareA,shareB,panel,lines;attribute vec3 board;attribute uvec2 inner;attribute vec2 lip;
uniform highp sampler2D clothAt,clothFace;uniform float laid;
vec4 clothTake(highp sampler2D m,uint i){return texelFetch(m,ivec2(int(i)%${side},int(i)/${side}),0);}
void clothPlace(out vec3 P,out vec3 N,out vec2 more){
  vec4 p=vec4(0.),n=vec4(0.);
  for(int k=0;k<4;k++){
    p+=clothTake(clothAt,mixA[k])*shareA[k]+clothTake(clothAt,mixB[k])*shareB[k];
    n+=clothTake(clothFace,mixA[k])*shareA[k]+clothTake(clothFace,mixB[k])*shareB[k];
  }
  P=p.xyz;N=normalize(n.xyz);more=vec2(p.w,n.w);
  if(lip.y>0.){ // an open edge is rolled over: from the outside round to the inside, and back to the cloth
    vec3 out_=P-.5*(clothTake(clothAt,inner.x).xyz+clothTake(clothAt,inner.y).xyz);out_=normalize(out_-N*dot(out_,N));
    vec3 round_=N*cos(lip.x)+out_*sin(lip.x);
    P+=(1.-laid)*(lip.x>3.2?-.0035*out_-.0003*N:.5*lip.y*(round_-N));N=lip.x>3.2?-N:round_;more.y=0.;
  }
  if(laid>0.){ // piece by piece, back to the table
    float go=smoothstep(0.,1.,clamp(laid*1.7-.7*fract(panel.w*.37),0.,1.));
    P=mix(P,board,go)+vec3(0.,.05,.22)*sin(3.14159*go);
    N=normalize(mix(N,vec3(0.,0.,1.),go));
    more.y*=1.-go;
  }
}`

// Cloth that is worn like a second skin: each point hangs on four points of the skin, or eight. The soft body's textures say how each of those has moved and turned.
const following=(sway,wide)=>`
attribute vec4 panel,lines,wornOn,wornSlack${wide?',wornOver,wornOver2':''};attribute vec3 wornUp;attribute float wornIn;varying vec3 vSlack;
uniform highp sampler2D softCarry,softTurn;uniform float softOn;
${sway?'attribute vec4 wornNode,wornSway;uniform sampler2D fleshShift;uniform float fleshWidth,fleshOn;':''}
vec3 wornSpin(vec4 q,vec3 v){return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
void wornHang(float on,vec3 rest,inout vec3 at,inout vec4 q,inout float area,inout float all){
  float w=mod(on,256.);if(w<.5)return;
  int side=textureSize(softCarry,0).x,k=int(floor(on/256.)+.5);ivec2 c=ivec2(k%side,k/side);vec4 t=texelFetch(softTurn,c,0),a=texelFetch(softCarry,c,0);
  at+=w*(a.xyz+wornSpin(t,rest));q+=dot(q,t)<0.?-w*t:w*t;area+=w*floor(a.w)/1024.;all+=w; // skin area against rest, as the soft body says it
}
void wornPlace(inout vec3 P,inout vec3 N,vec3 rest,vec3 way,mat3 turn){
  vec3 up=normalize(turn*wornUp);float area=1.;
  if(softOn>.5){
    area=0.;vec3 at=vec3(0.);vec4 q=vec4(0.);float all=0.;
    for(int i=0;i<4;i++)wornHang(wornOn[i],rest,at,q,area,all);
    P=at/all;area/=all;
    ${wide?`// Stretched cloth goes straight over a crease, so it follows the skin all round it. But where the skin close by comes out further than that, the cloth lies on it.
    float more=0.;at=vec3(0.);q=vec4(0.);all=0.;
    for(int i=0;i<4;i++){wornHang(wornOver[i],rest,at,q,more,all);wornHang(wornOver2[i],rest,at,q,more,all);}
    at/=all;q/=max(length(q),1e-6);up=wornSpin(q,wornUp);P=at+up*max(0.,dot(P-at,up));`:'q/=max(length(q),1e-6);up=wornSpin(q,wornUp);'}
    N=wornSpin(q,way);
  }
  ${sway?'else if(fleshOn>.5)for(int i=0;i<4;i++){int k=int(wornNode[i]+.5),side=int(fleshWidth+.5);P+=wornSway[i]*texelFetch(fleshShift,ivec2(k%side,k/side),0).xyz;}':''}
  N=normalize(N);P-=up*wornIn;
  // What the piece has too much of, and what the skin under it lost since: see \`slack\` in under.py. Third: how far the cloth is stretched, as a share of its area.
  vSlack=vec3(wornSlack.xy*(max(0.,wornSlack.z)*.10+max(0.,1.-area)*wornSlack.w),area*(1.+max(0.,-wornSlack.z)*.60)-1.);
}`

// How the cloth is squeezed where this point is, as clothPlace mixes it: which way, and how much. Either way round means the same, so what goes to
// the fragments is twice the angle from straight up. Two neighbours that lead opposite ways then agree.
// The fourth number is the hem that hangs over this place, if there is one: whole millimetres from 60 under it upwards, and a fraction of 40 mm of height.
const squeezed=side=>`
uniform highp sampler2D clothCrease;varying vec2 vCrease,vHem;
vec2 clothHem(float w){return w<1.?vec2(.06,0.):vec2(floor(w)*.001-.06,fract(w)*.04);}
vec2 clothSqueezed(vec3 N){
  vec3 first=clothTake(clothCrease,mixA[0]).xyz,sum=vec3(0.);vHem=vec2(0.);
  for(int k=0;k<4;k++){
    vec4 a=clothTake(clothCrease,mixA[k]),b=clothTake(clothCrease,mixB[k]);
    sum+=a.xyz*(dot(a.xyz,first)<0.?-shareA[k]:shareA[k])+b.xyz*(dot(b.xyz,first)<0.?-shareB[k]:shareB[k]);
    vHem+=clothHem(a.w)*shareA[k]+clothHem(b.w)*shareB[k];
  }
  float much=length(sum);if(much<1e-4||laid>0.||lip.y>0.)return vec2(0.);
  vec3 up=normalize(vec3(0.,1.,0.)-N*N.y+1e-4),over=cross(N,up);float c=dot(sum,up)/much,s=dot(sum,over)/much,l=max(c*c+s*s,1e-4);
  return much*vec2(c*c-s*s,2.*c*s)/l;
}`

// The share of the sky a sheet takes from a place beneath it: x metres outside its edge, which stands y metres high. Further in it stays as it is a
// little way under the edge: what is seen there is seen from below, where some light comes from too.
const HIDDEN=`float hemHides(vec2 at){float h=max(at.y,.0025),x=max(at.x,-.4*h);return .5*(1.-x/sqrt(x*x+h*h))*(1.-smoothstep(.030,.044,x));}`

// The same for the skin beside a hem, for the body's own material: the hem of the clothes, and that of the underwear, which lies on the skin and is as
// high as it is thick. It comes as a vertex attribute, because that shader has no texture left to give: the body reads all 16 a stage may have.
// Zero is a place with no hem near, so a mesh without the attribute has no shade.
export const hemShade=(on,[under,over,high])=>s=>{
  s.uniforms.hemOn=on
  s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nattribute vec4 clothHem;varying vec3 vHem;')
    .replace('#include <project_vertex>','#include <project_vertex>'+further(`${BEHIND.toFixed(3)}*clothHem.w`))
    .replace('#include <begin_vertex>',`#include <begin_vertex>\nvHem=vec3(${(over-under).toFixed(3)}-${over.toFixed(3)}*clothHem.x,${high.toFixed(3)}*clothHem.y,${(over-under).toFixed(3)}-${over.toFixed(3)}*clothHem.z);`)
  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>\nuniform float hemOn;varying vec3 vHem;${HIDDEN}`)
    .replace('#include <aomap_fragment>',`#include <aomap_fragment>
{float hides=max(hemOn*hemHides(vHem.xy),hemHides(vec2(vHem.z,.0025)));reflectedLight.indirectDiffuse*=1.-.92*hides;reflectedLight.indirectSpecular*=1.-hides;}`)
}

// Light on the far side of a sheet comes through it. How much follows from how much it throws back: this is the usual sum for a dyed sheet that would
// pass .27 of the light if it were white (Kubelka and Munk), and a little more that finds its way between the threads. Where two layers lie on each
// other, as in hems, seams and the collar, a quarter of that is left, so those show as dark lines against the light.
const through=`
#if defined(CLOTH_FINE)&&NUM_DIR_LIGHTS>0
{ // the first light is the one that throws shadows
  float behind=max(0.,-dot(normal,directionalLights[0].direction));
  if(behind>0.&&clothView<.5&&fine>.5){
#if defined(USE_SHADOWMAP)&&NUM_DIR_LIGHT_SHADOWS>0
    behind*=receiveShadow?getShadow(directionalShadowMap[0],directionalLightShadows[0].shadowMapSize,directionalLightShadows[0].shadowIntensity,0.,directionalLightShadows[0].shadowRadius,vThrough):1.;
#endif
    float hem=rows.y>0.?smoothstep(clothTurned+.001,clothTurned-.001,vLines.z):0.,seam=smoothstep(.0100,.0065,vLines.x);
    behind*=1.-smoothstep(.05,.20,vMore.y); // in a tight fold two more layers lie before it
    vec3 passes=(2.0*pow(yarn,vec3(4.))+.02*sqrt(yarn))*made.x*mix(1.,.25,max(hem,seam));
    reflectedLight.directDiffuse+=RECIPROCAL_PI*directionalLights[0].color*behind*passes;
  }
}
#endif`

const look=fabrics=>`
varying vec4 vPanel,vLines;varying vec2 vMore;
uniform mediump sampler2DArray clothWeave;uniform sampler2D clothBroad;
uniform vec3 dye[${fabrics}];uniform vec4 clothWove[${fabrics}],clothLook[${fabrics}],clothMade[${fabrics}],clothRows[${fabrics}];uniform vec4 clothInk[${fabrics}];uniform float clothView,clothTurned,shaded;
#ifdef CLOTH_WORN
varying vec3 vSlack;
#endif
float clothHash(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float clothNoise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(clothHash(i),clothHash(i+vec2(1.,0.)),f.x),mix(clothHash(i+vec2(0.,1.)),clothHash(i+vec2(1.,1.)),f.x),f.y);}
// A row of stitches at distance l from an edge that along runs with. x: on the thread, y: in the groove it pulls.
vec2 clothStitch(float d,float along,float l,float blur){float e=abs(d-l),q=.0008*.0008;
  return vec2(smoothstep(.00045+blur,.00025,e)*smoothstep(0.,.0003+blur,(.5-abs(fract(along/.0029)-.5)-.12)*.0029),sqrt(q/(q+blur*blur))*exp(-e*e/(q+blur*blur)));}
// All the rows there are. l: distance to the nearest seam, along it, to the hem, along that; or 2 less the distance to the edge of a neckband.
// rows: where they run, as in looks.js. flat_: half the width of a flat seam, whose thread goes to and fro across it.
vec2 clothSewn(vec4 l,vec4 rows,float flat_,float blur){
  vec2 s=vec2(0.);
  if(l.z>1.9){if(rows.z>0.)s=clothStitch(2.-l.z,l.w,rows.z,blur);}
  else{if(rows.x>0.)s=clothStitch(l.z,l.w,clothTurned-rows.x,blur);if(rows.y>0.)s=max(s,clothStitch(l.z,l.w,clothTurned-rows.y,blur));}
  if(rows.w>0.)s=max(s,clothStitch(l.x,l.y,rows.w,blur));
  if(flat_>0.&&l.x<flat_){
    float a=abs(fract(l.y/.0017+.5*l.x/flat_)-.5)*.0017,seen=sqrt(6e-8/(6e-8+blur*blur));
    s=max(s,seen*vec2(smoothstep(.00036,.00016,a),smoothstep(.00030,.00070,a))*smoothstep(flat_,flat_-.0003,l.x));
  }
  return s;
}
// How far the thread pulls a seam in, which is not everywhere the same: .6 to 1.4.
float clothTuck(vec4 l){return .6+.8*clothNoise(vec2(l.y/.0065,3.7));}
// What sewing does to the surface, in metres. The weave itself is in the textures.
float clothRelief(vec4 l,vec2 sewn,vec4 rows,vec4 made,float blur){
  float d=l.x,h=0.;
  if(made.z>0.)h=.00028*smoothstep(made.z+.0006,made.z-.0004,d)-.00012*sewn.y+.00012*sewn.x-.00022*exp(-d*d/(1.2e-7+blur*blur)); // a flat seam: a low ridge under its thread, and a line where the edges meet
  else{
    float flap=rows.z>0.&&l.z>1.9?rows.z+.0012:.0100; // beside a neckband it ends at the stitches that hold it down
    h=.00030*smoothstep(flap,.35*flap,d)-.0008*clothTuck(l)*exp(-d*d/(.0019*.0019+blur*blur))-.00030*sewn.y+.00018*sewn.x; // allowance folded under a seam, the seam, the stitches
    if(rows.z>0.&&l.z>1.9){float t=clamp((2.-l.z)/rows.z,0.,1.);h+=.0010*pow(4.*t*(1.-t),.75);}                                              // under a neckband the seam is stitched down, and stands up as a cord
    h+=.0014*exp(-d/.008)*(clothNoise(vec2(l.y/.0075,d/.03))-.5);                                     // thread pulls: puckers, gone within a finger's breadth
    h*=made.y;                                                                                       // cloth worn stretched is flatter
  }
  if(rows.y>0.){
    h+=.00035*smoothstep(clothTurned+.001,clothTurned-.001,l.z);                                     // a hem is two layers thick
    float by=l.z>1.9?abs(2.-l.z-.0045):abs(l.z-clothTurned+.0045);
    h+=.0008*made.y*exp(-by/.006)*(clothNoise(vec2(l.w/.0075,by/.02+9.))-.5);
  }
  return h;
}
#ifdef CLOTH_FINE
varying vec2 vCrease,vHem;
${HIDDEN}
#endif
#ifdef CLOTH_WAVES
uniform sampler2D clothCrumple;
// Wrinkles finer than the simulated points can fold: their slope along the piece, and in z how high this bit lies, 0 to 1.
// Cloth that lost the share k of its length to waves is as steep as twice the root of k, whatever their size. The waves lie still in the cloth:
// there are six pictures of them, one for each 30 degrees, and what changes is how much of each is seen.
vec3 clothWaves(float turn,float k,vec2 piece,vec2 ux,vec2 uy,float fineness){
  float i=floor(turn),t=turn-i;
  vec3 sum=vec3(0.);
  for(float n=0.;n<2.;n++){
    float m=mod(i+n,6.),w=n<.5?cos(1.5708*t):sin(1.5708*t),r=m*.52359878;vec2 x=vec2(cos(r),sin(r)),y=vec2(-x.y,x.x);
    float size=${(1/CRUMPLE).toFixed(4)}*(mod(m,2.)<.5?1.:.76)*fineness;vec2 p=vec2(dot(piece,x),dot(piece,y))*size+vec2(.37,.61)*m+vPanel.w*vec2(.23,.41);
    vec4 s=textureGrad(clothCrumple,p,vec2(dot(ux,x),dot(ux,y))*size,vec2(dot(uy,x),dot(uy,y))*size); // the card cannot tell by itself where the next picture point has another turn
    vec2 g=(s.rg-.5)*${(2*STEEP).toFixed(2)};
    sum+=w*vec3(x*g.x+y*g.y,s.b-.5);
  }
  return vec3(sum.xy*2.*sqrt(k),.5+sum.z*sqrt(k*10.));
}
#ifdef CLOTH_WORN
// Cloth that lies on the body: its piece says which way. It cannot stand off as far as cloth that hangs, so half of what is too much is pressed flat.
vec3 clothWrinkles(vec3 at,vec3 N,vec2 piece,vec4 ink){
  float much=length(vSlack.xy),k=.5*clamp(much-ink.w,0.,.10);
  vec2 ux=dFdx(piece),uy=dFdy(piece);
  return k>0.?clothWaves(mod(atan(vSlack.y,vSlack.x)/3.14159265*3.+12.,6.),k,piece,ux,uy,ink.y):vec3(0.,0.,.5);
}
#else
vec3 clothWrinkles(vec3 at,vec3 N,vec2 piece,vec4 ink){
  float much=length(vCrease),k=clamp(much-ink.w,0.,.10);
  vec3 px=dFdx(at),py=dFdy(at);vec2 ux=dFdx(piece),uy=dFdy(piece);
  // Clothes that have been worn never lie quite flat again: long shallow creases, this way here and that way a hand's breadth on.
  vec3 lived=ink.z>0.?clothWaves(5.999*clothNoise(piece*6.+vPanel.w*vec2(3.1,1.7)),ink.z,piece,ux,uy,.36*ink.y):vec3(0.,0.,.5);lived.z=mix(.5,lived.z,.5);
  if(k<=0.)return lived;
  vec2 cs=vCrease/much;vec3 up=(viewMatrix*vec4(0.,1.,0.,0.)).xyz;up=normalize(up-N*dot(up,N)+1e-4);
  vec3 way=up*sqrt(max(0.,.5+.5*cs.x))+cross(N,up)*sqrt(max(0.,.5-.5*cs.x))*(cs.y<0.?-1.:1.);
  float a=dot(px,px),b=dot(px,py),d=dot(py,py),e=dot(way,px),f=dot(way,py);
  vec2 q=ux*(e*d-f*b)+uy*(f*a-e*b);
  return clothWaves(mod(atan(q.y,q.x)/3.14159265*6.+12.,6.),k,piece,ux,uy,ink.y)+lived-vec3(0.,0.,.5);
}
#endif
#endif
vec3 clothHeat(float t){t=clamp(t,0.,1.)*4.;vec3 a=vec3(.05,.09,.42),b=vec3(.06,.34,.62),c=vec3(.42,.43,.40),d=vec3(.78,.47,.08),e=vec3(.62,.05,.03);
  return t<1.?mix(a,b,t):t<2.?mix(b,c,t-1.):t<3.?mix(c,d,t-2.):mix(d,e,t-3.);}
vec3 clothBump(vec3 at,vec3 N,vec2 d,float face){
  vec3 sx=dFdx(at),sy=dFdy(at),r1=cross(sy,N),r2=cross(N,sx);float det=dot(sx,r1)*face;
  return normalize(abs(det)*N-sign(det)*(d.x*r1+d.y*r2));
}`

// names: the fabrics these clothes are made of. looks: what some of them look like in this set, see `lookOf`. at, face and crease: what the solver says of its points; clothes that only follow the skin have none.
export function makeFabric(T,{renderer,side,tier,at,face,crease,names,looks}){
  const of=names.map(n=>lookOf(n,looks?.[n])),weaves=[...new Set(of.flatMap(l=>[l.weave,l.print??[]].flat()))],printed=of.some(l=>l.print),woven=makeWeave(T,renderer,tier,weaves),uniforms={...tables(T,of,weaves,TILE),clothWeave:{value:woven.weave},clothBroad:{value:woven.broad},clothAt:{value:at},clothFace:{value:face},clothCrease:{value:crease},clothCrumple:{value:woven.crumple},fine:{value:1},laid:{value:0},clothView:{value:0},shaded:{value:1},clothTurned:{value:.0235}}
  // Outside and inside are drawn one after the other. The points fold no finer than they lie, so a tight fold runs through itself, and drawn together
  // its two sides would flicker through each other. `back` puts a side that many metres further away in depth, and leaves it where it is in the picture.
  // Not beside a neckband, where one looks in at the inside and what is worn below lies close behind it; `lines.z` counts down from 2 there.
  // `worn`: a garment that follows the skin instead, with uniforms of its own.
  const drawn=(side_,back,worn)=>{
  const material=tier==='phone'?new T.MeshStandardMaterial({color:'#fff',roughness:.88,side:side_}):
    new T.MeshPhysicalMaterial({color:'#fff',roughness:.88,side:side_,ior:1.45,specularIntensity:worn?.5:.28,sheen:1,sheenRoughness:worn?.55:.45,sheenColor:new T.Color('#fff')})
  material.onBeforeCompile=s=>{
    const fine=crease&&!worn,waves=woven.crumple&&(fine||worn)
    s.fragmentShader=softShadow(s.fragmentShader)
    if(printed)s.fragmentShader='#define CLOTH_PRINT\n'+s.fragmentShader
    if(side_===T.BackSide)s.fragmentShader='#define CLOTH_INSIDE\n'+s.fragmentShader // three.js turns gl_FrontFacing round for such a material
    Object.assign(s.uniforms,uniforms,{clothBack:back},worn?.uniforms)
    s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>\n${fine?'#define CLOTH_FINE\nvarying vec4 vThrough;\n':''}uniform float clothBack;varying vec4 vPanel,vLines;varying vec2 vMore;${worn?following(worn.sway,worn.wide):mixing(side)}${fine?squeezed(side):''}`)
    if(worn)s.vertexShader=s.vertexShader.replace('#include <skinnormal_vertex>',`#include <skinnormal_vertex>
mat4 clothM=boneMatX*skinWeight.x+boneMatY*skinWeight.y+boneMatZ*skinWeight.z+boneMatW*skinWeight.w;
vec3 clothP=(bindMatrixInverse*(clothM*(bindMatrix*vec4(position,1.)))).xyz;
wornPlace(clothP,objectNormal,position,normal,mat3(clothM));vPanel=panel;vLines=lines;vMore=vec2(0.,clamp(wornIn*${(1/SINK).toFixed(1)},0.,1.));`)
      .replace('#include <skinning_vertex>','')
    s.vertexShader=s.vertexShader
      .replace('#include <beginnormal_vertex>',worn?'#include <beginnormal_vertex>':'vec3 clothP,objectNormal;clothPlace(clothP,objectNormal,vMore);vPanel=panel;vLines=lines;'+(fine?'vCrease=clothSqueezed(objectNormal);':''))
      .replace('#include <begin_vertex>','vec3 transformed=clothP;')
      .replace('#include <project_vertex>','#include <project_vertex>'+further(worn?`clothBack+${BEHIND.toFixed(3)}*min(1.,wornIn*${(1/SINK).toFixed(1)})`:side_===T.BackSide?'clothBack*(1.-smoothstep(1.955,1.985,lines.z))':'clothBack'))
      // Shadows are looked up a little outside the cloth, or at a grazing light its own threads would shade it in steps.
      .replace('#include <shadowmap_vertex>',`#ifdef USE_SHADOWMAP
#if defined(CLOTH_FINE)&&NUM_DIR_LIGHT_SHADOWS>0 // and for the light behind it from 12 mm nearer to the lamp, on the other side
vThrough=directionalShadowMatrix[0]*worldPosition;
vThrough.z-=.012*length(vec3(directionalShadowMatrix[0][0].z,directionalShadowMatrix[0][1].z,directionalShadowMatrix[0][2].z));
#endif
worldPosition.xyz+=inverseTransformDirection(transformedNormal,viewMatrix)*.005;
#endif
#include <shadowmap_vertex>`)
    s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>\n${worn?'#define CLOTH_WORN\n':''}${waves?'#define CLOTH_WAVES\nuniform float fine;\n':''}${fine?'#define CLOTH_FINE\nvarying vec4 vThrough;\n':''}${look(names.length)}`)
      .replace('#include <color_fragment>',`#include <color_fragment>
  int dyed=int(vPanel.z+.5);vec4 wove=clothWove[dyed],looks=clothLook[dyed],made=clothMade[dyed],rows=clothRows[dyed];
  vec2 px=fwidth(vPanel.xy);float blur=max(px.x,px.y);
  vec4 near=texture(clothWeave,vec3(vPanel.xy*wove.y,wove.x),.4),far=texture(clothBroad,vPanel.xy*${(1/BROAD).toFixed(4)}+vPanel.w*vec2(.37,.61));
  near.b*=.5/textureLod(clothWeave,vec3(0.,0.,wove.x),12.).b; // so that the dye is the cloth's mean colour, from near as from far
  // A picture cannot hold a pattern finer than two pixels. The card's own averaging lets a little through as false stripes, so it ends before.
  near=mix(vec4(.5),near,1.-smoothstep(.26,.44,length(px)*.8/wove.z));
  vec2 sewn=clothSewn(vLines,rows,made.z,blur);
  // Between a neckband and the stitches that hold its seam down the cloth is drawn smooth over three more layers.
  float cord=rows.z>0.&&vLines.z>1.9?clamp((2.-vLines.z)/rows.z,0.,1.):0.;
  cord=made.y*smoothstep(0.,.25,cord)*smoothstep(1.,.75,cord);near=mix(near,vec4(.5,.5,.53,.5),.6*cord);
  // Where another seam or another hem becomes the nearer one, the way along it jumps, and relief measured across the jump would be a row of dots.
  float runs=step(max(fwidth(vLines.y),fwidth(vLines.w)),3.*blur+1e-6);
  float relief=clothRelief(vLines,sewn,rows,made,blur);
  vec2 slope=(near.rg-.5)*${(2*SLOPE).toFixed(3)}*wove.w+(far.rg-.5)*${(2*GENTLE).toFixed(3)}*looks.y;
#ifdef CLOTH_WAVES
  vec3 small=clothWrinkles(-vViewPosition,normalize(vNormal)*(gl_FrontFacing?1.:-1.),vPanel.xy,clothInk[dyed]);
  slope+=small.xy*fine*made.w;small.z=mix(.5,small.z,made.w);
#endif
  vec3 ground=dye[dyed];
#ifdef CLOTH_PRINT
  {vec2 inks=clothInk[dyed].xy;vec4 ink=texture(clothWeave,vec3(vPanel.xy*${(1/PRINT).toFixed(4)}+vPanel.w*vec2(.31,.53),max(inks.x,0.)),-.4)*step(0.,inks.x);ground=ground*(1.-ink.a)+ink.rgb;}
#endif
  vec3 yarn=ground*near.b*2.*mix(1.,far.b*2.,looks.x)*(1.+.10*(far.a-.5));
  // Little light at the bottom of a seam, and little beside a thread. A seam is a shallow groove two to three millimetres wide; a dark line would be a cut.
  yarn*=1.-(made.z>0.?.35*sqrt(1.6e-7/(1.6e-7+blur*blur))*exp(-vLines.x*vLines.x/(1.6e-7+blur*blur)):.36*min(1.,made.y)*clothTuck(vLines)*sqrt(1.7e-6/(1.7e-6+blur*blur))*exp(-vLines.x*vLines.x/(1.7e-6+blur*blur)));
  // Edges and ridges are where cloth wears first, in the wash and against everything it touches.
  {float edge=vLines.z>1.9?2.-vLines.z:vLines.z,soft=1.4e-3+blur,rub=exp(-edge/soft)+(rows.y>0.?.6*exp(-abs(edge-clothTurned)/soft):0.);yarn*=1.+made.w*.13*min(1.,rub)*(.4+1.2*clothNoise(vec2(vLines.w/.0050,edge/.004+5.)))*1.4e-3/soft;}
#ifdef CLOTH_WAVES
  yarn*=1.+.13*fine*(2.*small.z-1.); // less light gets down between two wrinkles than to their tops
#endif
  yarn*=1.-min(1.,made.y)*(.34*sewn.y-(vLines.z>1.9?.10:.42)*sewn.x*(1.-smoothstep(.0004,.0014,blur)));
#ifdef CLOTH_WORN
  float taut=clothInk[dyed].z*smoothstep(.12,.50,vSlack.z); // knitted cloth opens up where it is stretched: it is lighter there, and smoother
  yarn=mix(yarn,yarn*1.5+.012,taut);
#endif
  float soaked=clothView>.5?0.:smoothstep(.10,.55,vMore.x+(clothNoise(vPanel.xy*420.)-.5)*.16*step(.01,vMore.x));
  yarn*=mix(1.,.46,soaked); // water between the fibres takes about half the light
#ifdef CLOTH_INSIDE
  // Little of the room's light finds its way in between cloth and body. But an inside seen far from every opening belongs to a deep fold that runs through itself, at the
  // groin or in an armpit. There it has to look like the outside, or the fold gets a black slit.
  float inwards=1.-smoothstep(.05,.10,vLines.z)*step(vLines.z,1.9);
  yarn*=1.-.18*inwards;
  if(vLines.z>1.9)yarn*=.42; // a neckband and the shirt below it lie a few millimetres from the neck: looking in from above one sees little more than their shade
#endif
  if(clothView>.5){ // cloth that hardly presses is half see-through, so that a band under a shirt shows
    yarn=clothHeat(vMore.x);
    if(fract(52.9829189*fract(dot(floor(gl_FragCoord.xy),vec2(.06711056,.00583715))))>.38+.62*smoothstep(.04,.22,vMore.x))discard;
  }
  diffuseColor.rgb=yarn;`)
      .replace('#include <roughnessmap_fragment>','#include <roughnessmap_fragment>\nroughnessFactor=mix(looks.w,min(looks.w,.56),soaked);\n#ifdef CLOTH_WORN\n  roughnessFactor-=.18*taut;\n#endif')
      .replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
  normal=clothBump(-vViewPosition,normal,vec2(runs*dFdx(relief)+dot(slope,dFdx(vPanel.xy)),runs*dFdy(relief)+dot(slope,dFdy(vPanel.xy)))*(1.-.25*soaked),faceDirection);
  // At the tip of a sharp fold the points' mean direction may lead away from the eye. Nothing that is seen faces away.
  {vec3 eye=normalize(vViewPosition);float to=dot(normal,eye);if(to<.08)normal=normalize(normal+eye*(.08-to));}`)
      // A tight fold runs through itself, and the lens that opens there lies in the fold's own shadow: a black slash as if the cloth were cut. A real one closes. So the
      // lamp's shadow ends where a fold gets tight, and what darkens it is only how little of the room it sees. It ends as well where the light only grazes the cloth: a
      // shadow's picture cannot tell there whether the cloth stands in its own way, and draws patches with steps for edges.
      .replace('#include <lights_fragment_begin>',worn?'#include <lights_fragment_begin>':`#ifdef CLOTH_INSIDE
float clothShut=1.-inwards;
#else
float clothShut=smoothstep(.10,.28,vMore.y);
#endif
#if NUM_DIR_LIGHTS>0
clothShut=max(clothShut,smoothstep(.34,.12,dot(normalize(vNormal)*faceDirection,directionalLights[0].direction)));
#endif
#define getShadow(a,b,c,d,e,f) mix(getShadow(a,b,c,d,e,f),1.,clothShut)
#include <lights_fragment_begin>
#undef getShadow`)
      .replace('#include <lights_physical_fragment>',`#include <lights_physical_fragment>
#ifdef USE_SHEEN
  material.sheenColor=mix(yarn,vec3(1.),.25)*looks.z*(1.-soaked);
#ifndef CLOTH_WORN
  material.sheenColor*=1.-smoothstep(.03,.18,vMore.y); // the fuzz glows on an edge, not at the bottom of a fold
#endif
#endif`)
      // Light from the room does not reach the bottom of a fold.
      .replace('#include <aomap_fragment>',`${through}
#include <aomap_fragment>
#ifdef CLOTH_WORN
  float shade=1.-.92*vMore.y; // nor under another garment
#else
  float shade=1.-.42*smoothstep(0.,.34,vMore.y); // less than such a hollow would really have, for the reason given at clothShut
#endif
#ifdef CLOTH_INSIDE
  shade*=1.-.5*shaded*inwards;
#endif
#ifdef CLOTH_FINE
  shade*=1.-.92*shaded*hemHides(vHem)*(1.-smoothstep(.010,.028,vHem.y)); // one that swings far off throws no shade near by; its lamp's shadow is enough
#endif
  reflectedLight.indirectDiffuse*=shade;reflectedLight.indirectSpecular*=shade;`)
  }
  material.customProgramCacheKey=()=>(worn?`worn ${tier} ${worn.sway} ${worn.wide}`:`cloth ${side} ${tier} ${!!crease}`)+` ${names.length} ${printed}`
  return material
  }
  // within: the inside of a garment, pushed back by so many metres.
  const front={value:-.0015},material=drawn(T.FrontSide,front),linings=[],within=back=>{const m=drawn(T.BackSide,{value:back});linings.push(m);return m}
  material.shadowSide=T.DoubleSide // a sheet throws its shadow whichever way it faces; three.js would only take the far side
  const depth=new T.MeshDepthMaterial({depthPacking:T.RGBADepthPacking,side:T.DoubleSide})
  depth.onBeforeCompile=s=>{
    Object.assign(s.uniforms,uniforms)
    s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>\n${mixing(side)}`).replace('#include <begin_vertex>','vec3 transformed,clothN;vec2 clothMore;clothPlace(transformed,clothN,clothMore);')
  }
  depth.customProgramCacheKey=()=>`cloth shadow ${side}`
  // own: the uniforms it follows the skin by. hem: how wide its openings are turned over, in metres.
  const worn=(own,{hem,sway,wide=false})=>drawn(T.FrontSide,front,{sway,wide,uniforms:{...own,clothTurned:{value:hem}}})
  return {names,material,within,depth,uniforms,worn,dispose(){for(const m of [material,depth,woven,...linings])m.dispose()}}
}

// One garment as three.js draws it. fabrics: for each its `lip`, how thick an open edge is. names: as given to makeFabric.
const ROLL=[0,.9,1.9,3.14159,4] // round the edge, in turns of the lip; the last goes back to the cloth
export function makeGarment(T,arrays,garment,parts,fabrics,names){
  const g=new T.BufferGeometry(),get=k=>arrays[`${garment.name}.${k}`],own=get('part').length,edge=get('lip'),n=own+edge.length*ROLL.length
  // The drawn points, and after them those of the lips, which are the edge's own over again.
  const from=new Uint32Array(n);for(let i=0;i<own;i++)from[i]=i
  ROLL.forEach((_,r)=>edge.forEach((v,k)=>{from[own+r*edge.length+k]=v}))
  const pick=(a,wide,o,count)=>{const out=new a.constructor(count*n);for(let i=0;i<n;i++)for(let k=0;k<count;k++)out[count*i+k]=a[wide*from[i]+o+k];return out}
  const whole=(name,a,count)=>{const b=new T.Uint16BufferAttribute(a,count);b.gpuType=T.IntType;g.setAttribute(name,b)}
  const uv=pick(get('uv'),2,0,2),part=pick(get('part'),1,0,1)
  whole('mixA',pick(get('mix'),8,0,4),4);whole('mixB',pick(get('mix'),8,4,4),4)
  g.setAttribute('shareA',new T.Uint16BufferAttribute(pick(get('share'),8,0,4),4,true))
  g.setAttribute('shareB',new T.Uint16BufferAttribute(pick(get('share'),8,4,4),4,true))
  const panel=new Float32Array(4*n),lip=new Float32Array(2*n),inner=new Uint16Array(2*n),within=get('lipIn')
  for(let i=0;i<n;i++){panel[4*i]=uv[2*i];panel[4*i+1]=uv[2*i+1];panel[4*i+2]=names.indexOf(parts[part[i]].fabric);panel[4*i+3]=part[i]}
  ROLL.forEach((turn,r)=>{for(let k=0;k<edge.length;k++){const i=own+r*edge.length+k;lip[2*i]=turn;lip[2*i+1]=fabrics[parts[part[i]].fabric].lip;inner[2*i]=within[2*k];inner[2*i+1]=within[2*k+1]}})
  g.setAttribute('panel',new T.BufferAttribute(panel,4))
  g.setAttribute('lines',new T.BufferAttribute(pick(get('lines'),4,0,4),4))
  g.setAttribute('lip',new T.BufferAttribute(lip,2));whole('inner',inner,2)
  g.setAttribute('board',new T.BufferAttribute(new Float32Array(3*n),3))
  g.setAttribute('position',new T.BufferAttribute(new Float32Array(3*n),3)) // three.js counts by it
  g.setAttribute('normal',g.attributes.position)                             // and shades every triangle flat if there is none; the card works both out
  const index=[...get('index')],ends=get('lipEnds')
  for(let r=0;r+1<ROLL.length;r++)for(let e=0;e<ends.length;e+=2){const a=own+r*edge.length+ends[e],b=own+r*edge.length+ends[e+1],c=a+edge.length,d=b+edge.length;index.push(c,d,b,c,b,a)}
  g.setIndex(new T.BufferAttribute(new Uint32Array(index),1))
  g.boundingSphere=new T.Sphere(new T.Vector3(0,1,0),3)
  return {geometry:g,uv,part,count:n}
}

// The pieces side by side, as on the cutting table: shirt on one side of the wearer, shorts on the other. Drawn smaller if they would reach the floor.
export function layOut(made,at,side){
  const {uv,part,geometry,count}=made,B=geometry.attributes.board,pieces=[]
  for(let i=0;i<count;i++){const p=pieces[part[i]]??={u:[1e9,-1e9],v:[1e9,-1e9]};p.u[0]=Math.min(p.u[0],uv[2*i]);p.u[1]=Math.max(p.u[1],uv[2*i]);p.v[0]=Math.min(p.v[0],uv[2*i+1]);p.v[1]=Math.max(p.v[1],uv[2*i+1])}
  const gap=.03,most=.62,order=pieces.map((_,k)=>k).sort((a,b)=>(pieces[b].v[1]-pieces[b].v[0])-(pieces[a].v[1]-pieces[a].v[0]))
  let x=0,y=0,row=0
  for(const k of order){
    const p=pieces[k],w=p.u[1]-p.u[0],h=p.v[1]-p.v[0]
    if(x>0&&x+w>most){x=0;y+=row+gap;row=0}
    p.x=x;p.y=y;x+=w+gap;row=Math.max(row,h)
  }
  const k=Math.min(1,(at.y-.06)/(y+row))
  for(let i=0;i<count;i++){const p=pieces[part[i]],x=p.x+uv[2*i]-p.u[0];B.setXYZ(i,side*(at.x+k*(side>0?x:most-x)),at.y-k*(p.y+p.v[1]-uv[2*i+1]),at.z)}
  B.needsUpdate=true
}
