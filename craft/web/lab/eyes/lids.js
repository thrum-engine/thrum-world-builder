// Lids that close on the eyeball. A fine strip of lid stands in for the body's own triangles around each eye and wears the body's material, so
// whatever changes the skin changes the lids too. Every point of it is turned about the line between the corners of the eye and then set at its own
// height over the wet surface, so a lid rides over the cornea and never sinks into the eye. Data: thrum_pipeline/sculpt/joint/eyelids.py.

import * as T from 'three'
import {Form,TABLE,eyeUniforms,formGlsl,ramp,tip} from './form.js'
import {open} from './pack.js'

const VERSION=9 // of the files this reads; the same number stands in eyelids.py
const PACK=128,TEXELS=8 // vertices in one row of the data picture, texels for each
export const ROOTS=64 // samples along each lid for whatever grows there
const BEYOND=[.1,.2] // the line of the lashes runs on past the outer corner by this share of 30 mm: also in lashes.py. The second where the data says where on the skin that is
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x))
// The front edge of the sculpted lids, as places in `front`: along the upper lid from the inner corner, and along the lower one from the outer.
const UPPER=[1,2,3,4,5,6,7,8],LOWER=[17,16,15,14,13,12,11,10]

// Throws, with what to do about it, if there is nothing, or something this code or this body cannot use. Better no new lids than a hole in the face.
export async function loadLids(id,name=id,body=null){
  const base=body?.userData?.lidSource??`/lab/eyes/${id}/lids`,make=`Make them with: python -m thrum_pipeline.sculpt.joint.eyes_make ${id}`,none=new Error(`${name} has no eyes of this kind yet. ${make}`)
  const [a,b]=await Promise.all([fetch(base+'.json',{cache:'no-cache'}),fetch(base+'.bin',{cache:'no-cache'})]).catch(()=>{throw none})
  if(!a.ok||!b.ok||/html/.test(a.headers.get('content-type')??''))throw none
  const about=await a.json()
  if(about.version!==VERSION)throw new Error(`The lids of ${name} were written by version ${about.version??'1'} of eyelids.py, and this page reads version ${VERSION}. ${make}`)
  const P=body?.geometry.attributes.position
  if(P){
    let far=0
    for(const [v,x,y,z] of about.fit)far=Math.max(far,v<P.count?Math.hypot(P.getX(v)-x,P.getY(v)-y,P.getZ(v)-z)*1000:99)
    if(!(far<.3))throw new Error(`${name} was sculpted again after these lids were made: the skin around them has moved by ${far.toFixed(1)} mm. ${make}`)
  }
  const out={about,...await open(await b.arrayBuffer(),about.arrays)},n=about.vertices,{lid}=out,position=out.position=new Float32Array(3*n)
  if(lid.length!==32*n||out.normal.length!==3*n)throw new Error(`The lids of ${name} are damaged. ${make}`)
  for(let i=0;i<n;i++){const c=about.eyes[lid[32*i+19]>>1].centre;for(let k=0;k<3;k++)position[3*i+k]=c[k]+lid[32*i+k]*.001}
  return out
}

// Under the lower lashes lies a soft roll of skin, bounded by the first fold of the lid. At rest one sees a trace of it; when the lid rises in a smile it swells. How high it
// stands, in millimetres, and how that changes with the way down, for a place this far from the edge. `low`: how far the fold lies from there, and how much of it there is now.
const rollGlsl=`
vec2 lidRoll(float a,vec2 low){
  float w=low.x-.7,x=clamp((a-.7)/w,0.,1.),y=x*(1.-x),v=(a-low.x)/.7,e=exp(-v*v);
  return low.y*vec2(11.*y*y-.28*e,22.*y*(1.-2.*x)/w+.80*v*e);
}`
const UNDER=t=>{const x=[0,.3,.6,.85,1],y=[7,6.4,5.6,4.4,3.3];let i=0;while(i<3&&t>x[i+1])i++;return y[i]+(y[i+1]-y[i])*(t-x[i])/(x[i+1]-x[i])} // where nobody has measured it: also in eyelids.py

const pars=about=>`
attribute float _eye_lid;           // 1 + its place among the lid's vertices; 0 on the body itself
uniform highp sampler2D lidData;    // eight texels for each vertex of the lids
uniform highp sampler2D lidCarry;   // how far expressions move the body vertices the lids hang on, when no one has that in a shader already
int lidStrip=-1,lidBody=0;          // place among the lid's vertices, or -1; the body vertex this one stands for
vec3 lidPlace,lidNormal,lidTangent;
${formGlsl(about)}
${rollGlsl}
vec2 lidLow(int lid,float t){return lid%2==1?lidAt(6+lid/2,t).xy:vec2(6.,0.);}
vec4 lidTexel(int k){return texelFetch(lidData,ivec2((lidStrip%${PACK})*${TEXELS}+k,lidStrip/${PACK}),0);}
// What the brow does to the fold over an upper lid: its own turn, the millimetres of lid that show more for it, and how far the skin tucked away behind it is used up.
vec4 lidBrow(int lid,float t){return lid%2==0?lidAt(4+lid/2,t):vec4(0.);}
vec3 eyeSoftSlope(int e,vec3 d,vec3 g){ // how the lid tilts where the cornea lifts it
  float th=eyeAngle(d,g);vec3 a=d*dot(d,g)-g;float l=length(a);
  return l<1e-4?vec3(0.):a/l*(-2.*th/.1764*eyeBroad(th)*eyeA[e].w/eyeBall[e].w);
}
void lidSolve(vec3 rest,vec3 restNormal,vec3 restTangent){
  vec4 a=lidTexel(0),b=lidTexel(1),c=lidTexel(2),m=lidTexel(4),who=lidTexel(5),w=lidTexel(6),x=lidTexel(7);
  int lid=int(m.w+.5),e=lid>>1;ivec4 at=ivec4(who+.5);
  vec3 shift=LID_FACE(at.x)*w.x,tilt=LID_TILT(at.x)*w.x;
  if(w.y>0.){shift+=LID_FACE(at.y)*w.y;tilt+=LID_TILT(at.y)*w.y;}
  if(w.z>0.){shift+=LID_FACE(at.z)*w.z;tilt+=LID_TILT(at.z)*w.z;}
  if(w.w>0.){shift+=LID_FACE(at.w)*w.w;tilt+=LID_TILT(at.w)*w.w;}
  if(c.z<-50.){lidPlace=rest+shift;lidNormal=normalize(restNormal+tilt);lidTangent=restTangent;return;} // shared with the body
  vec4 way=lidAt(lid,c.w),brow=lidBrow(lid,c.w);float over=(m.w-float(lid))/.45,flat_=brow.z*over;
  float R=eyeBall[e].w,k=way.x,turn=a.w*way.w+x.y*way.z*(1.-over)+brow.x*over*c.y,held=min(c.x+c.y,1.);vec3 g=eyeNow[e];
  vec3 d0=a.xyz/length(a.xyz),swung=eyeSwing(e,d0,turn),d=eyeSunk(e,swung,eyeRamp(1.-max(m.x,0.)/8.5));
  float on=c.x>1.5?eyeA[e].w*eyeBulge(eyeAngle(d,g)):c.x*eyeWet(e,d,g); // the innermost row lies on the eyeball alone
  vec3 p=d*(R+x.w+b.w*max(clamp(k,-.6,1.2),flat_)+on+c.y*eyeSoft(e,d,g))+shift*1000.*(1.-held);
  if(c.z>0.){float q=length(p);d=p/q;p=d*max(q,R+eyeWet(e,d,g)+c.z);}
  lidPlace=eyeBall[e].xyz+p*.001;
  vec3 n=normalize(mix(restNormal,b.xyz,max(smoothstep(0.,.45,k),flat_))); // a fold smooths out as soon as the lid begins to come down
  lidNormal=normalize(eyeTip(swung,d,eyeSwing(e,n,turn))-c.y*(eyeSoftSlope(e,d,g)-eyeSoftSlope(e,d,eyeWas[e]))+tilt*(1.-held));
  lidTangent=eyeTip(swung,d,eyeSwing(e,restTangent,turn));
  if(lid%2==1&&m.x>.7)lidPlace+=lidNormal*lidRoll(m.x,lidLow(lid,c.w)).x*.001;
}`

const varyings=`varying vec4 vLid;varying vec4 vLidMore;varying vec4 vLidUp;varying vec3 vLidFront;varying vec2 vBrow;varying vec3 vLidLow;varying float vLidHigh;` // mm from the edge, mm below the rim of the fold, how much of the painted skin to leave out, on the lids 1 and how much of a fold there is; clean skin, how near the lids are, which lid: 1 the upper, 0 the lower, half and half at the corners; the way up and share of the way to shut; light on the front of the fold, how much of a crease there is, and mm along the lid

const paint=`
// what light is left of each colour where fine hairs of the brows lie on the skin, as its root. Shine, and light that wanders in through the skin from beside, fill a stain up again, most in red: measured with browparts.py
${rollGlsl}
float lidWet=0.;uniform vec3 lidRimRead;uniform float eyePixel,lashLine,eyeLash,lidTear,lidCrease; // how dark the roots of the lashes make the lid's edge
// Under the fold of the upper lid it is dark: how much sky is left at this distance below it. Where lids meet or lashes stand, too.
float lidOpen(){
  float mm=vLidFront.z-40.*floor(vLidFront.z/40.),lashed=smoothstep(26.5,20.,mm); // no lashes beside the inner corner
  // Skin tucked away under a fold is dark, also where little of a crease shows; but not at its ends, where fold and lid run into one another.
  float edge=max(vLid.x,0.),tuck=clamp(vLid.w-1.,0.,1.),d=vLid.y>25.?vLid.y:max(vLid.y*pow(max(tuck,.35),.6),-.28),held=mix(smoothstep(.15,1.,tuck),1.,smoothstep(-.12,0.,d))*mix(.25,1.,smoothstep(0.,5.,mm)); // where it runs out it grows weaker, not thinner
  float o=mix(1.,(.5+.5*d/sqrt(d*d+.12))*mix(1.,vLidFront.x,.7),held*max(smoothstep(0.,.9,vLidFront.y),smoothstep(-.02,-.25,d)*clamp(1.5*tuck,0.,1.)*smoothstep(.35,.85,vLidFront.y)));
  o*=1.-.60*smoothstep(.55,1.,vLidMore.z)*exp(-edge/.4);
  // A row of lashes stands before the skin they grow from and keeps light off it, most right at their roots.
  o*=1.-(.55*max(2.*vLidMore.w-1.,0.)*exp(-pow(edge/1.4,1.4))*lashed+.32*max(1.-2.*vLidMore.w,0.)*smoothstep(.2,1.5,edge)*exp(-pow(edge/4.4,2.))*smoothstep(0.,3.,mm)*smoothstep(28.,14.,mm))*eyeLash/.6; // the lower ones hang down over the cheek
  float under=(vLid.x-vLidLow.x)/.6;o*=1.-.34*vLidLow.y*exp(-under*under);
  // Where lid and fold touch, a thin line gets next to no light.
  float line=(d+.22)/.18;o*=1.-.38*vLidFront.y*held*exp(-line*line); // never pow() of a number that may be negative: Apple forgives it, other cards do not
  // The upper lid and its lashes hang over the rim of the lower one, the nearer the corners the closer.
  float high=max(vLidHigh,0.);o*=mix(1.,min(1.,1.07*high/sqrt(high*high+9.)),max(1.-2.*vLidMore.w,0.)*smoothstep(2.2,.4,edge));
  return max(o,.30); // even there light comes through the thin skin on both sides
}
// The rim of the lower lid has the eyeball on one side and lashes above it. The rim of the upper one looks down. Behind its row of lashes it is dark, but the thin
// lid lets light through from the front, so it is a deep red-brown and not black.
float lidHash(float x){return fract(sin(x*127.1)*43758.5453);}
vec3 lidUnder(){float mm=vLidFront.z-40.*floor(vLidFront.z/40.);
  // From the front one looks at the upper edge through the roots of the lashes: dark, uneven stripes a few to the millimetre.
  float a=mm*3.6+.7*vLid.x,root=smoothstep(.25,.85,mix(lidHash(floor(a)),lidHash(floor(a)+1.),smoothstep(0.,1.,fract(a)))),front=max(2.*vLidMore.w-1.,0.)*smoothstep(2.,8.,mm)*smoothstep(27.,21.,mm)*smoothstep(.72,.94,vLidLow.z);
  return (1.-.5*root*front*smoothstep(-.9,-.3,vLid.x)*smoothstep(1.3,.3,vLid.x))*mix(vec3(1.),mix(vec3(1.05),mix(vec3(.72,.62,.62),vec3(.36,.35,.42),smoothstep(1.,9.,mm)*smoothstep(26.,18.,mm)*smoothstep(.72,.94,vLidLow.z)*smoothstep(.95,.6,dot(normalize(vNormal),normalize(vViewPosition)))),max(2.*vLidMore.w-1.,0.)),smoothstep(1.0,.15,vLid.x))*mix(vec3(1.),vec3(.60,.50,.49),smoothstep(3.,9.,mm)*smoothstep(-.6,-1.4,vLid.x))
  // From the side of the nose one sees the rim of the far eye's upper lid by the temple. Daylight comes in there past the last lashes, so it is a greyish pink. Read off both far eyes of two portraits.
  *mix(vec3(1.),vec3(1.8,3.9,4.7),step(.5,1.-mod(floor(vLidFront.z/40.),2.))*smoothstep(8.,2.5,mm)*smoothstep(.05,-.25,vLid.x)*smoothstep(.30,.62,dot(normalize(vNormal),normalize(vViewPosition))));} // and the inside of a lid sees next to nothing but the eye
// And whether a lamp gets past the fold.
float lidPast(vec3 l,vec3 n){
  if(vLidMore.w<.5||vLid.y>25.)return 1.;
  float up=dot(l,normalize(vLidUp.xyz)),out_=max(dot(l,n),0.),d=vLid.y;
  float s=up<=0.?smoothstep(-1.6,-.2,d):smoothstep(.7,1.5,max(d,0.)*out_/up+.35*smoothstep(-.4,.4,d));
  return mix(s,1.,max(smoothstep(1.7,1.,vLid.w),max(smoothstep(.5,.95,vLidUp.w),smoothstep(8.,25.,d))));
}
// The wet rim has next to no pigment. Measured on two people beside their own skin: hardly lighter than fair skin, but pinker, the more so the darker the skin is.
vec3 lidRim(vec3 skin){return mix(vec3(.466,.316,.304),skin*vec3(.84,.83,.87),.62)*mix(vec3(1.),vec3(.965,.955,1.04),max(1.-2.*vLidMore.w,0.));}
// The finest creases of a lid run along it, and still finer ones cross them. In millimetres, for places in millimetres along the lid and up from its edge.
float lidChance(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float lidNoise(vec2 p){vec2 i=floor(p),f=p-i;f*=f*(3.-2.*f);return mix(mix(lidChance(i),lidChance(i+vec2(1.,0.)),f.x),mix(lidChance(i+vec2(0.,1.)),lidChance(i+1.),f.x),f.y);}
float lidCreases(vec2 q){
  q.y+=.5*lidNoise(q*vec2(.35,.5));
  float a=lidNoise(q*vec2(.45,2.3)),b=lidNoise(vec2(q.x*1.5+q.y*1.1,q.y*3.6-q.x*.35)),c=lidNoise(vec2(q.x*4.6-q.y*2.,q.y*4.8+q.x*1.3));
  return .042*(1.-abs(2.*a-1.))+.024*(1.-abs(2.*b-1.))+.010*c;
}
void lidWas(const in IncidentLight L,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){RE_Direct(L,P,N,V,C,m,o);}
void lidDirect(const in IncidentLight L,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){
  IncidentLight M=L;
  if(vLid.w>.5)M.color*=lidPast(L.direction,normalize(vNormal));
  lidWas(M,P,N,V,C,m,o);
}
#undef RE_Direct
#define RE_Direct lidDirect
`

// The skin study's maps hold what the photograph painted on the lids: lashes, creases, shadow. Its own reading of them is led to plain skin nearby.
const reading=`
vec4 skinRead(){
  vec4 p=skinReadThere();
  // Under a brow too the maps are darker and browner than skin is: what the hair of the photograph left in them. The skin a centimetre higher stands in for it, but not in maps made without
  // brows: there it only left a pale rim along the lower edge of the brow.
  if(all(lessThan(abs(vBrow-.5),vec2(.5)))){
    float hair=smoothstep(.985,.93,texture(browStain,vBrow).g*sqrt(browTop))*browBare*(1.-LID_CLEAN);
    if(hair>0.){vec3 q=textureLod(skinPigment,vec3(vSkinUv-vec2(0.,.0146),0.),3.).rgb;p.rg=mix(p.rg,q.rg,hair);if(skinFairRange>0.)skinFair=mix(skinFair,(q.b-128./255.)*skinFairRange,hair);}
  }
  if(vLid.w>.5&&vLid.z>0.){
    vec4 q=vec4(textureLod(skinPigment,vec3(vLidMore.xy,0.),3.).rg,0.,128./255.);
    // The skin of a lid is the thinnest there is: less pigment, and a little more blood right beside the edge. Read between the lashes of a portrait.
    float upper=max(2.*vLidMore.w-1.,0.)*smoothstep(32.,22.,vLid.y)*smoothstep(8.,3.4,vLid.x); // not on the skin over the fold, and without a step where the lid comes out from under it
    float lower=max(1.-2.*vLidMore.w,0.)*smoothstep(6.,3.,vLid.x);q.xy*=mix(vec2(1.),vec2(.92,1.05),upper)*mix(vec2(1.),vec2(.95,1.),lower);q.y+=mix(.04*smoothstep(1.8,.4,vLid.x),-.012*smoothstep(2.6,1.2,vLid.x),max(1.-2.*vLidMore.w,0.));
    // And how blue: between lashes the photograph is bluer than skin. That made the lids violet, with a step at the fold.
    // How light a place is beside its pigments is read there too, from much further around: at the lids that map holds the lashes and their shade.
    // Maps made without lashes show the lid itself, and nothing has to stand in for it.
    float led=vLid.z*(1.-LID_CLEAN);p=mix(p,q,led);LID_ROSY if(skinFairRange>0.)skinFair=mix(skinFair,(1.-upper)*.6*(textureLod(skinPigment,vec3(vLidMore.xy,0.),5.).b-128./255.)*skinFairRange,led);
    if(led>.5LID_FINE)skinInFace=0.;
  }
  return p;
}`
const READS=/vec4 skinRead\(\)\{[\s\S]*?\n\}/ // their function, from its name to the brace that closes it

// Puts the lids into a material's shader. It runs after everybody else's change but the water's, so it can see what they brought.
// `tell` hears whether this version of the shader can move a body vertex with the face.
function edit(about,uniforms,lit,tell){
  return s=>{
    Object.assign(s.uniforms,uniforms)
    let v=s.vertexShader
    const face=/vec3 faceAt\(int/.test(v),tilts=/vec3 faceTurnAt\(int/.test(v)
    tell?.(face)
    v=v.replaceAll('gl_VertexID','lidBody')
    v=v.replace('void main() {',`${pars(about).replaceAll('LID_FACE',face?'faceAt':'lidCarried').replaceAll('LID_TILT',tilts?'faceTurnAt':'lidCarriedTilt').replace('void lidSolve',`
vec3 lidCarried(int i){return texelFetch(lidCarry,ivec2(i%64,i/64),0).xyz;}
vec3 lidCarriedTilt(int i){return texelFetch(lidCarry,ivec2(i%64,32+i/64),0).xyz;}
void lidSolve`)}
${lit?varyings+'uniform vec4 browBox;':''}
void main() {
lidStrip=int(_eye_lid+.5)-1;lidBody=gl_VertexID;
if(lidStrip>=0)lidBody=int(lidTexel(7).x+.5);`)
    v=v.replace('#include <skinbase_vertex>',lit?`
#ifdef USE_TANGENT
  if(lidStrip>=0){lidSolve(position,normal,tangent.xyz);objectNormal=lidNormal;objectTangent=lidTangent;}
#else
  if(lidStrip>=0){lidSolve(position,normal,vec3(1.,0.,0.));objectNormal=lidNormal;}
#endif
#include <skinbase_vertex>`:`
if(lidStrip>=0)lidSolve(position,normal,vec3(1.,0.,0.));
#include <skinbase_vertex>`)
      .replace('#include <skinning_vertex>','if(lidStrip>=0)transformed=lidPlace;\n#include <skinning_vertex>')
    if(lit)v=v.replace('#include <fog_vertex>',`#include <fog_vertex>
vBrow=(uv-browBox.xy)/browBox.zw;
vLid=vec4(20.,40.,0.,0.);vLidMore=vec4(uv,0.,0.);vLidUp=vec4(0.,1.,0.,0.);vLidFront=vec3(1.,0.,0.);vLidHigh=9.;vLidLow=vec3(6.,0.,0.);
if(lidStrip>=0){
  vec4 c=lidTexel(2),q=lidTexel(3),m=lidTexel(4);int lid=int(m.w+.5),e=lid>>1;vec4 brow=lidBrow(lid,c.w);float k=max(lidAt(lid,c.w).x,brow.z);
  float fold=lidTexel(7).z,mark=floor(fold+.02); // twentieths of a crease, and behind the point nine tenths of a fold
  vLid=vec4(m.x,mix(m.y,m.z,clamp(lidAt(lid,c.w).x,0.,1.))+brow.y*(1.-(m.w-float(lid))/.45),q.w,1.+max(fold-mark,0.)/.9);
  vLidHigh=eyeBall[e].w*sin(mix(eyeF[e].w,eyeU[e].w,c.w))*(lidAt(2*e,c.w).y-lidAt(2*e+1,c.w).y); // how far the lids stand apart here, in millimetres
  vLidMore=vec4(q.xy,1.-smoothstep(0.,1.4,vLidHigh),(lid%2==0?1.:-1.)*.5*smoothstep(.0,.05,c.w)*smoothstep(1.,.80,c.w)+.5);
  vLidLow=vec3(lidLow(lid,c.w),0.);vLidUp.w=k;vLidFront=vec3(mix(q.z,1.,clamp(k,0.,1.)),mark*.05*(1.-.62*max(brow.z,smoothstep(.1,.6,k))),c.w*30.+40.*float(lid));
  #ifdef USE_SKINNING
  vLidUp.xyz=normalMatrix*(mat3(skinMatrix)*cross(cross(eyeF[e].xyz,eyeU[e].xyz),lidNormal));
  vLidLow.z=dot(normalize(-mvPosition.xyz),normalize(normalMatrix*(mat3(skinMatrix)*eyeF[e].xyz))); // 1 where one looks the eye in the face
  #endif
}`)
    s.vertexShader=v
    if(!lit)return
    let f=s.fragmentShader
    const theirs=/skinPigment/.test(f),own=/float skinByLight=/.test(f)&&/skinHas=0\./.test(f),grown=READS.test(f)&&/sampler2DArray skinPigment;/.test(f),clay=/uniform float clay/.test(f)?'clay':'0.'
    f=f.replace('#include <common>','#include <common>\nuniform float browBare,browTop;uniform vec3 browDepth;uniform sampler2D browStain;\n'+varyings)
    if(grown)f=f.replace(READS,m=>m.replace('skinRead(','skinReadThere(')+'\n'+reading.replace('LID_ROSY',/float skinRosyRange;|,skinRosyRange;/.test(f)?'skinRosy*=1.-led;':'').replaceAll('LID_CLEAN',/uniform float skinClean;/.test(f)?'skinClean':'0.').replace('LID_FINE',/uniform vec4 skinFace;/.test(f)?'&&skinFace.w<1.5':''))
    else if(theirs)console.warn('The skin reads its maps in a new way, so the lids show what the photograph painted on them. See READS in web/lab/eyes/lids.js')
    f=f.replace('void main() {',paint+'\nvoid main() {')
      .replace('#include <map_fragment>',`#include <map_fragment>
if(vLid.w>.5&&${clay}<.5){
${grown?'':`  #ifdef USE_MAP
  diffuseColor.rgb=mix(diffuseColor.rgb,textureLod(map,vLidMore.xy,3.).rgb*mix(vec3(1.),mix(vec3(.94,.82,.85),vec3(.88,.70,.73),smoothstep(3.5,.4,vLid.x)),max(2.*vLidMore.w-1.,0.))*mix(vec3(1.),vec3(.96,.90,.91),max(1.-2.*vLidMore.w,0.)*smoothstep(3.,.4,vLid.x)),vLid.z);
  #endif`}
  // The edge: skin, then the pale rim, then the red inside of the lid. Skin and rim meet unevenly, between the roots of the lashes.
  float uneven=lidNoise(vec2(vLidFront.z*.9,vLid.x*1.6+9.))*1.3+lidNoise(vec2(vLidFront.z*2.9,vLid.x*3.1))*.7-1.;
  vec3 rim=lidRim(diffuseColor.rgb)*(1.-.05*uneven)*mix(vec3(1.),lidRimRead,max(1.-2.*vLidMore.w,0.)); // the lower one as this person's own portrait has it
  rim*=mix(vec3(1.),vec3(.98,.92,.93),max(smoothstep(24.5,28.5,vLidFront.z-40.*floor(vLidFront.z/40.)),.6*smoothstep(3.,.5,vLidFront.z-40.*floor(vLidFront.z/40.)))); // redder toward the corners
  rim*=mix(vec3(1.),vec3(.80,.76,.75),smoothstep(2.8,.5,vLidFront.z-40.*floor(vLidFront.z/40.))); // the outer one lies in the shade of the upper lid and its lashes
  rim*=mix(vec3(1.),vec3(.96,.62,.52),max(2.*vLidMore.w-1.,0.)*smoothstep(.1,-.3,vLid.x)); // the edge of the upper lid looks down: only from the side does one see it, wet and red
  float ragged=lidNoise(vec2(vLidFront.z*.8,7.))*.7+lidNoise(vec2(vLidFront.z*2.7,3.))*.4-.5;
  // Skin runs over the front of the lower rim, further toward the nose, where next to nothing of the pink is left to see.
  float across=max(1.-2.*vLidMore.w,0.),back=across*(.25+.30*smoothstep(9.,20.,vLidFront.z-40.*floor(vLidFront.z/40.)));
  diffuseColor.rgb=mix(mix(diffuseColor.rgb,rim,smoothstep(.75,-.45,vLid.x+.10*uneven+.7*ragged+back)),rim*vec3(.95,.80,.78),smoothstep(-.45,-1.5,vLid.x));
  // The roots of the lashes: a dark line above the eye, closely set and in tufts, and a faint one below.
  float tuft=lidNoise(vec2(vLidFront.z*2.6,vLid.x*.4))*.7+lidNoise(vec2(vLidFront.z*7.,3.))*.45;
  float above=max(2.*vLidMore.w-1.,0.),below=max(1.-2.*vLidMore.w,0.);
  diffuseColor.rgb*=mix(vec3(1.),vec3(.32,.25,.215),lashLine*(above*smoothstep(26.,20.,vLidFront.z-40.*floor(vLidFront.z/40.))*smoothstep(-.40,.05,vLid.x)*smoothstep(.85+.80*tuft,.15,vLid.x)+below*.14*smoothstep(-.3,.45,vLid.x)*smoothstep(1.25+.3*tuft,.5,vLid.x)));
  ${grown?'skinFuzz*=smoothstep(0.,.6,vLid.x);':''}
  lidWet=max(smoothstep(.22,-.05,vLid.x),across*smoothstep(.85,.40,vLid.x)*smoothstep(.50,.72,lidNoise(vec2(vLidFront.z*1.7,vLid.x*2.2+3.))))*smoothstep(0.,.35,abs(vLidMore.w-.5))*smoothstep(.6,2.2,vLidFront.z-40.*floor(vLidFront.z/40.)); // tears run out between the roots of the lower lashes in drops; nobody's skin is wet beyond the corners
}
if(${clay}<.5&&all(lessThan(abs(vBrow-.5),vec2(.5))))diffuseColor.rgb*=pow(texture(browStain,vBrow).rgb,browDepth)*browTop; // brows, and where face_traced.py has read them the lids too
// Where the lid goes in under its fold a photograph has a thin dark line. Shade alone leaves it pale, since light comes through the skin on both sides. How dark it is, settle_face.py reads from her own.
if(${clay}<.5&&lidCrease>0.&&vLidMore.w>.5&&vLid.w>1.){float over=step(39.,vLid.y),far=mix(max(vLid.y,0.)/.21,(vLid.y-40.)/.14,over);diffuseColor.rgb*=pow(vec3(.53,.41,.33),vec3(lidCrease*exp(-far*far)*smoothstep(0.,.6,vLid.w-1.)));}`)
      .replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
if(vLid.w>.5)roughnessFactor*=mix(1.,.86,max(2.*vLidMore.w-1.,0.)*smoothstep(-.2,.8,vLid.y)*smoothstep(10.,6.,vLid.x)*smoothstep(26.,17.,vLidFront.z-40.*floor(vLidFront.z/40.))); // lids are the smoothest and oiliest skin of the face
roughnessFactor=mix(roughnessFactor,mix(.30,.20,max(1.-2.*vLidMore.w,0.)),lidWet);`)
      .replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
if(vLid.w>.5){
  normal=normalize(mix(normal,nonPerturbedNormal,max(vLid.z${own?'*(1.-skinHas*skinByLight)':''},lidWet)));
  if(vLidLow.y>0.)normal=normalize(normal+lidRoll(vLid.x,vLidLow.xy).y*normalize(vLidUp.xyz));
  if(vLid.y>=40.&&vLidMore.w>.5){float over=(vLid.y-40.85)/.55;normal=normalize(normal+.055*2.*over/.55*exp(-over*over)*vLidFront.y*normalize(vLidUp.xyz));} // the skin over the fold hangs over it a little
  vec3 sx=-dFdx(vViewPosition)*1000.,sy=-dFdy(vViewPosition)*1000.;float fine=lidCreases(vec2(vLidFront.z,vLid.x)),fx=dFdx(fine),fy=dFdy(fine);
  float step_=max(length(sx),length(sy));
  fine=1.1*vLid.z${own?'*(1.-skinHas*skinByLight)':''}*mix(1.,.25,smoothstep(8.,25.,vLid.y))*(1.-lidWet)*smoothstep(.22,.05,step_)*(1.-.45*clamp(vLidUp.w,0.,1.))*smoothstep(4.,2.,length(vec2(dFdx(vLidFront.z),dFdy(vLidFront.z)))/step_); // none where one lid's places run into the other's
  float beads=max(1.-2.*vLidMore.w,0.)*smoothstep(-1.,-.3,vLid.x)*smoothstep(1.6,.6,vLid.x)*smoothstep(.16,.05,step_);
  float bead=beads*(.12*lidNoise(vec2(vLidFront.z*1.15,vLid.x*1.1+5.))+.075*lidNoise(vec2(vLidFront.z*3.3,vLid.x*2.3)));
  fx=fx*fine+dFdx(bead);fy=fy*fine+dFdy(bead);
  vec3 r1=cross(sy,normal),r2=cross(normal,sx);float det=dot(sx,r1);
  normal=normalize(max(abs(det),1e-9)*normal-sign(det)*(fx*r1+fy*r2));
}`)
      .replace('#include <aomap_fragment>',`#include <aomap_fragment>
if(vLid.w>.5){
  float open=lidOpen();
  vec3 beneath=lidUnder(),deep=pow(vec3(open),mix(mix(vec3(.74,.89,1.),vec3(.50,.84,1.),smoothstep(.1,-.3,vLid.x)),vec3(.90,.88,.84),max(1.-2.*vLidMore.w,0.)))*beneath; // what light is left there has been through skin
  reflectedLight.directDiffuse*=mix(vec3(1.),deep,${grown?'.92':'.6'});reflectedLight.indirectDiffuse*=deep;float under=min(beneath.g,1.);under*=under; // seen edge-on, a rim that looks down mirrors what is under it, and that is dark
  vec3 half_=vec3(1.)-vec3(.34,.44,.48)*max(1.-2.*vLidMore.w,0.)*smoothstep(1.2,-.1,vLid.x); // the rim of the lower lid has the eyeball in half its sky, and the upper lid with its lashes in much of the rest
  reflectedLight.indirectDiffuse*=half_;float glint=lidWet*max(1.-2.*vLidMore.w,0.); // tears lie on the lower rim in patches
  reflectedLight.directSpecular*=open*mix(1.-.55*lidWet,lidTear*mix(2.4*smoothstep(.42,.80,lidNoise(vec2(vLidFront.z*2.1,vLid.x*2.6+3.))),.35,smoothstep(.08,.22,eyePixel)),glint)*under;reflectedLight.indirectSpecular*=open*open*under*half_.g;
  // In the corners the edges are seen end on, where skin mirrors most, but what they would mirror is the other lid.
  float nook=1.-.93*(1.-smoothstep(.2,.5,abs(vLidMore.w-.5)))*smoothstep(1.3,.3,vLid.x);nook*=1.-.55*max(2.*vLidMore.w-1.,0.)*smoothstep(17.,25.,vLidFront.z-40.*floor(vLidFront.z/40.))*smoothstep(12.,7.,vLid.x); // beside the root of the nose a lid hardly shines: it has nose and brow before it
  nook*=1.-.96*step(.5,1.-mod(floor(vLidFront.z/40.),2.))*smoothstep(9.,4.,vLidFront.z-40.*floor(vLidFront.z/40.))*smoothstep(.35,-.05,vLid.x); // and the rim of the upper lid by the temple lies behind the last lashes
  reflectedLight.directSpecular*=nook;reflectedLight.indirectSpecular*=nook;
  // From afar a pixel holds many bends of the edge at once, and one that happens to shine must not speak for all.
  vec3 most=(reflectedLight.directDiffuse+reflectedLight.indirectDiffuse)*mix(4.,mix(.25,4.,smoothstep(1.2,2.4,vLid.x)),smoothstep(.08,.22,eyePixel));
  reflectedLight.directSpecular=min(reflectedLight.directSpecular,most);reflectedLight.indirectSpecular=min(reflectedLight.indirectSpecular,most);
}`)
    s.fragmentShader=f
  }
}

export class Lids{
  constructor(stage,data){
    const {about}=data,{body,skeleton}=stage,G=body.geometry,n=about.vertices
    Object.assign(this,{stage,data,about,n,eyes:about.eyes.map(e=>new Form(e,about.eye))})
    const {lid}=data,w=PACK*TEXELS,h=Math.ceil(n/PACK),store=this.store=new Float32Array(4*w*h)
    store.set(lid)
    // The outermost row is the body's own vertices, taken from the body as it was loaded, so there is nothing to see through.
    const P=G.attributes.position,N=G.attributes.normal,U=G.attributes.uv,position=data.position.slice(),normal=data.normal.slice(),uv=data.uv.slice()
    for(let i=0;i<n;i++)if(lid[32*i+10]<-50){
      const v=lid[32*i+28]
      for(let c=0;c<3;c++){position[3*i+c]=P.getComponent(v,c);normal[3*i+c]=N.getComponent(v,c)}
      for(let c=0;c<2;c++)uv[2*i+c]=U.getComponent(v,c)
    }
    this.listed=new Float32Array(4*n)
    for(let i=0;i<n;i++)for(let k=0;k<4;k++)this.listed[4*i+k]=lid[32*i+20+k]
    const picture=(a,w,h)=>{const t=new T.DataTexture(a,w,h,T.RGBAFormat,T.FloatType);t.needsUpdate=true;return t}
    this.lidData=picture(store,w,h)
    this.now=new Float32Array(4*8*TABLE) // a row for each lid, one for each upper lid's fold, and one for the fold below each lower lid
    this.lidNow=picture(this.now,TABLE,8)
    for(const e of this.eyes){
      const q=e.under,has=q?.at?.length>1,take=(a,t)=>{const x=t*(a.length-1),j=Math.min(a.length-2,x|0);return a[j]*(1-x+j)+a[j+1]*(x-j)}
      e.low=Float64Array.from({length:TABLE},(_,k)=>has?take(q.at,k/(TABLE-1)):UNDER(k/(TABLE-1)))
      e.faint=Float64Array.from({length:TABLE},(_,k)=>.10+.22*(has?take(q.shows,k/(TABLE-1)):.3)) // so much of the roll is there at rest
    }
    this.carry=new Float32Array(4*64*64)
    this.lidCarry=picture(this.carry,64,64)
    this.uniforms={...eyeUniforms(T),browStain:{value:null},browBox:{value:new T.Vector4(9,9,1,1)},lashLine:{value:.38},lidTear:{value:1},lidRimRead:{value:new T.Vector3(...(about.rim??[1,1,1]))},lidCrease:{value:about.crease??0},browBare:{value:1},browTop:{value:1},browDepth:{value:new T.Vector3(2,2,2)},lidData:{value:this.lidData},lidCarry:{value:this.lidCarry}}
    this.uniforms.lidNow.value=this.lidNow
    this.own(false)

    const geo=new T.BufferGeometry(),head=skeleton.bones.findIndex(b=>b.name==='Head'),J=new Uint8Array(4*n),W=new Float32Array(4*n),id=new Float32Array(n)
    for(let i=0;i<n;i++){J[4*i]=head;W[4*i]=1;id[i]=i+1}
    for(const [k,a,c] of [['position',position,3],['normal',normal,3],['uv',uv,2],['skinIndex',J,4],['skinWeight',W,4],['_eye_lid',id,1],['_flesh_node',new Uint8Array(4*n),4],['_flesh_weight',new Uint8Array(4*n),4]])geo.setAttribute(k,new T.BufferAttribute(a,c))
    if(G.attributes.tangent){
      // Which way is up in the picture of the relief, the body says: packs made before 30 December 2026 hold it upside down.
      const t=data.tangent.slice(),up=G.attributes.tangent
      for(let i=0;i<n;i++)t[4*i+3]=up.getW(lid[32*i+28])
      geo.setAttribute('tangent',new T.BufferAttribute(t,4))
    }
    geo.setIndex(new T.BufferAttribute(data.index,1))
    const mesh=this.mesh=new T.SkinnedMesh(geo,body.material)
    // It always wears what the body wears, also while another module draws the body with a material of its own.
    Object.defineProperty(mesh,'material',{configurable:true,get:()=>body.material,set(){}})
    Object.defineProperty(mesh,'customDepthMaterial',{configurable:true,get:()=>body.customDepthMaterial,set(){}})
    Object.defineProperty(mesh,'visible',{configurable:true,get:()=>body.visible&&this.shown,set:v=>{this.shown=v}})
    this.shown=true
    mesh.name='Lids'
    mesh.userData.from=Uint32Array.from({length:n},(_,i)=>lid[32*i+28]) // the body vertex each one stands for: the stage lends it that one's other values
    mesh.layers=body.layers
    mesh.frustumCulled=false
    mesh.castShadow=mesh.receiveShadow=true
    mesh.position.copy(body.position);mesh.quaternion.copy(body.quaternion);mesh.scale.copy(body.scale)
    mesh.bind(skeleton,body.bindMatrix)
    mesh.bindMode=body.bindMode
    body.parent.add(mesh)

    // Body vertices strictly inside what the strip replaces: -1 beside those that stay, -2 further in.
    const marks=new Float32Array(P.count),I=G.index.array
    for(const v of data.inner)marks[v]=-2
    for(let i=0;i<I.length;i+=3){const a=I[i],b=I[i+1],c=I[i+2];if((marks[a]||marks[b]||marks[c])&&!(marks[a]&&marks[b]&&marks[c]))for(const v of [a,b,c])if(marks[v])marks[v]=-1}
    G.setAttribute('_eye_lid',new T.BufferAttribute(marks,1))
    // The body gives up the triangles the strip stands in for: it is drawn from a list without them. A discard would cost every pixel of the body its
    // early depth test, and corners sent nowhere in the vertex shader are every card's own guess. Shadows keep the outermost ring, so that no light
    // gets in at the rim. The whole list is back in place between drawings, because others look things up in it.
    const whole=G.index,without=least=>{const out=new I.constructor(I.length);let n=0;for(let i=0;i<I.length;i+=3)if(Math.min(marks[I[i]],marks[I[i+1]],marks[I[i+2]])>least)for(let k=0;k<3;k++)out[n++]=I[i+k];return new T.BufferAttribute(out.slice(0,n),1)}
    const swap=(k,list)=>{const was=body[k];body[k]=function(...a){was.apply(this,a);G.index=list};return ()=>{body[k]=was}}
    const back=[swap('onBeforeRender',without(-.5)),swap('onAfterRender',whole),swap('onBeforeShadow',without(-1.5)),swap('onAfterShadow',whole)]

    stage.shaders?.claim('eyes',pars(about),paint,reading)
    // Every version of the skin's shader, and whether it has the moving face in it. A shader made earlier is used again without being made anew, so
    // the answer is kept. Who brought the face does not matter: the expressions feature, or the copy of it that mouth runs without it.
    this.known=new Map()
    this.undo=[...back,()=>{G.index=whole},stage.patch(body.material,'lids',edit(about,this.uniforms,true,face=>this.known.set(body.material.customProgramCacheKey(),face))),stage.patch(body.customDepthMaterial,'lids',edit(about,this.uniforms,false))]

    const MEET=this.meet=about.eye.meet // share of the opening that the lower lid closes
    this.way=about.eye.way
    // ---- the places on the sculpted lid edge that tell what an expression does
    this.d=[0,0,0]
    for(const e of this.eyes){
      const at=v=>[0,1,2].map(c=>(P.getComponent(v,c)-e.centre[c])*1000),polar=p=>{const l=Math.hypot(...p),d=p.map(x=>x/l);return [e.place(d),e.angle(d)]}
      e.marks=[UPPER,LOWER].map(list=>list.map(j=>{const v=e.front[j],p=at(v),[t,a]=polar(p);return {v,p,t,a}}).sort((a,b)=>a.t-b.t))
      e.polar=polar
      e.above=e.fold.ids.map(v=>{const p=at(v),[t,a]=polar(p);return {v,p,t,a}}).sort((a,b)=>a.t-b.t)
      e.meet0=e.upper.map((u,i)=>e.lower[i]+MEET*(u-e.lower[i]))
      e.shut=0      // 0 as the face has the lids, 1 closed
      e.open=1      // how much of the resting opening is left
      e.wide=0      // set by hand: above 0 wider, below 0 narrower, in shares of the opening
    }
    this.blinks=['BlinkLeft','BlinkRight','BlinkArcLeft','BlinkArcRight'].filter(k=>k in (body.morphTargetDictionary??{}))
    this.follow=true
    // For hair: along each lid (0, 1 upper and lower of the left eye, 2, 3 of the right) from 3 mm past the outer corner to the inner, three rows of ROOTS places:
    // where a lash grows, in the world, with its place along the lid; the way along the lid; the way out of the skin.
    this.roots=new Float32Array(4*ROOTS*12)
    this.rootMap=picture(this.roots,ROOTS,12)
    this.rows()
    this.time=-1
  }

  // Which list the carriers count in: the body's vertices, for a face that lives on the graphics card, or the short list filled here.
  own(face){
    this.face=face
    const {store,listed,n,data}=this
    for(let i=0;i<n;i++)for(let k=0;k<4;k++)store[32*i+20+k]=face?data.carriers[listed[4*i+k]]:listed[4*i+k]
    this.lidData.needsUpdate=true
  }

  // Vertices of the strip that lie on the line where lashes grow, for each lid by their place along it.
  rows(){
    const {columns,rows,edge}=this.about,{store}=this,per=columns*rows
    this.line=[]
    let first=0
    for(let e=0;e<2;e++){
      const list=[[],[]]
      for(let c=0;c<columns;c++){const i=first+c*rows+edge-2,lid=store[32*i+19]&1;list[lid].push({i,t:store[32*i+11]})}
      for(const l of list){l.sort((a,b)=>a.t-b.t);this.line.push(l)}
      first+=per
      while(first<this.n&&store[32*first+10]<-50)first++
      if(!e)this.second=first // where the right eye's points begin // the loop of body vertices that follows
    }
  }

  // How far the face has moved a body vertex at rest, whoever moves it.
  shift(v,d=this.d){
    const {surface}=this.stage
    d[0]=d[1]=d[2]=0
    for(const [k,a] of this.bend){d[0]+=k*a[3*v];d[1]+=k*a[3*v+1];d[2]+=k*a[3*v+2]}
    surface.face?.(v,d)
    return d
  }

  // How far the face has turned a row of places about the line between the corners, at every place of the table. Lid edges end in the corners, which stay.
  turned(e,list,ends){
    const xs=ends?[0]:[],ys=ends?[0]:[],out=new Float64Array(TABLE)
    for(const m of list){
      const s=this.shift(m.v),q=e.polar([m.p[0]+1000*s[0],m.p[1]+1000*s[1],m.p[2]+1000*s[2]])
      if(xs.length&&m.t<=xs.at(-1)+.004||ends&&m.t>.996)continue
      xs.push(m.t);ys.push(q[1]-m.a)
    }
    if(ends){xs.push(1);ys.push(0)}else{xs.unshift(-1);ys.unshift(ys[0]);xs.push(2);ys.push(ys.at(-1))}
    for(let k=0,j=0;k<TABLE;k++){const t=k/(TABLE-1);while(j<xs.length-2&&t>xs[j+1])j++;const u=clamp((t-xs[j])/(xs[j+1]-xs[j]));out[k]=ys[j]+(ys[j+1]-ys[j])*u*u*(3-2*u)}
    return out
  }

  // Once a frame, or earlier in it if something that grows on the lids asks first.
  solve(){
    const {stage,uniforms,now,meet:MEET,way:WAY}=this,{body}=stage
    const here=this.known.get(body.material.customProgramCacheKey())??!!stage.surface.face
    if(here!==this.face)this.own(here)
    for(const k of this.blinks)stage.apply(k,0)
    // What is left of the first build's expressions, without its blinks.
    const I=body.morphTargetInfluences??[],D=body.geometry.morphAttributes.position??[],Q=body.geometry.morphAttributes.normal??[]
    this.bend=[];const turn=[]
    for(let i=0;i<I.length;i++)if(I[i]&&D[i]){this.bend.push([I[i],D[i].array]);if(Q[i])turn.push([I[i],Q[i].array])}
    const bends=this.bend.length>0||!!stage.surface.face
    if(!here&&(bends||this.bent)){
      const {carriers}=this.data,{carry}=this,d=this.d
      carriers.forEach((v,i)=>{
        this.shift(v)
        carry[4*i]=d[0];carry[4*i+1]=d[1];carry[4*i+2]=d[2]
        d[0]=d[1]=d[2]=0
        for(const [k,a] of turn){d[0]+=k*a[3*v];d[1]+=k*a[3*v+1];d[2]+=k*a[3*v+2]}
        const o=4*(64*32+i);carry[o]=d[0];carry[o+1]=d[1];carry[o+2]=d[2]
      })
      this.lidCarry.needsUpdate=true
      this.bent=bends
    }
    this.eyes.forEach((e,i)=>{
      e.fill(uniforms,i)
      const tilt=Math.asin(clamp(e.now[1],-1,1))-Math.asin(clamp(e.gaze[1],-1,1))
      const move=[e.marks[0],e.marks[1],e.above].map((list,low)=>{
        const out=this.turned(e,list,low<2)
        // Lids go along with the eye: the upper one nearly all the way, its fold a little, the lower one mostly when looking down.
        if(!here&&this.follow){const f=[tilt<0?.80:.70,tilt<0?.42:.14,.25][low];for(let k=0;k<TABLE;k++)out[k]+=f*tilt*Math.sin(Math.PI*k/(TABLE-1))**.8}
        for(let pass=0;pass<3;pass++){let last=out[0];for(let k=1;k<TABLE-1;k++){const v=out[k];out[k]=.25*last+.5*v+.25*out[k+1];last=v}}
        return out
      })
      let most=0,had=0,risen=0,places=0
      for(let k=0;k<TABLE;k++){
        const u0=e.upper[k],l0=e.lower[k],gap=u0-l0
        let U=u0+move[0][k]+.55*e.wide*gap,L=l0+move[1][k]-.45*e.wide*gap
        if(U<L){const m=L+MEET*(U-L);U=L=m}
        // A blink takes a lid its own whole way, which the strip knows to the hundredth of a millimetre. What the face does to it is an angle beside
        // that. As a share of the way it would be no use at the corners, where there is hardly any way.
        const M=L+MEET*(U-L),s=e.shut,m0=e.meet0[k],A=4*(2*i*TABLE+k),B=4*((2*i+1)*TABLE+k),up=(U-u0)*(1-s)+(M-m0)*s,down=(L-l0)*(1-s)+(M-m0)*s
        U+=(M-U)*s;L+=(M-L)*s
        now[A]=s+up/Math.min(m0-u0,-WAY);now[A+1]=U;now[A+2]=up;now[A+3]=s
        now[B]=s+down/Math.max(m0-l0,WAY);now[B+1]=L;now[B+2]=down;now[B+3]=s
        // The fold goes with the brow, and the lid below it with its edge: between them more lid comes out, or less is left. It never comes down as far as the edge.
        const mm=e.R*Math.sin(e.lam(k/(TABLE-1))),{show,tuck}=e.fold,rise=Math.max(move[2][k],up-.75*show[k]/mm),more=(rise-up)*mm,C=4*((4+i)*TABLE+k)
        now[C]=rise;now[C+1]=more;now[C+2]=ramp((more-tuck[k]+.6)/1.4)
        most=Math.max(most,U-L);had=Math.max(had,gap)
        if(k>.25*TABLE&&k<.75*TABLE){risen+=down*mm;places++}
      }
      const [down_,in_]=e.sinkNow(now[4*(2*i*TABLE+(TABLE>>1))]),sink=uniforms.eyeSink.value;if(i){sink.z=down_;sink.w=in_}else{sink.x=down_;sink.y=in_}
      // The muscle round the eye lifts the lower lid and bunches the skin below it in one go: the higher it stands, the rounder the roll.
      const roll=e.roll=ramp(risen/places/1.8)
      for(let k=0;k<TABLE;k++){const t=k/(TABLE-1),o=4*((6+i)*TABLE+k);now[o]=e.low[k];now[o+1]=(e.faint[k]+(1-e.faint[k])*roll)*ramp((t-.02)/.25)*ramp((.97-t)/.16)}
      e.open=most/had
    })
    this.lidNow.needsUpdate=true
    this.time=stage.time
  }

  // The same sum as the shader's, for one vertex of the strip: millimetres from its eye's centre, in the resting head. Also gives the normal.
  at(i,p=[0,0,0],n=null){
    const {store:S,now,data}=this,o=32*i,lid=S[o+19]|0,e=this.eyes[lid>>1]
    let sx=0,sy=0,sz=0
    const held=Math.min(1,S[o+8]+S[o+9])
    if(held<1&&(this.bend?.length||this.stage.surface.face))for(let k=0;k<4;k++){const w=S[o+24+k];if(w>0){const d=this.shift(data.carriers[this.listed[4*i+k]]);sx+=w*d[0];sy+=w*d[1];sz+=w*d[2]}}
    if(S[o+10]<-50){for(let c=0;c<3;c++)p[c]=S[o+c]+1000*[sx,sy,sz][c];if(n)for(let c=0;c<3;c++)n[c]=data.normal[3*i+c];return p}
    const x=clamp(S[o+11])*(TABLE-1),q=Math.min(TABLE-2,x|0),got=(c,l=lid)=>now[4*(l*TABLE+q)+c]*(1-x+q)+now[4*(l*TABLE+q+1)+c]*(x-q),k=got(0),over=(S[o+19]-lid)/.45,brow=c=>over>0?got(c,4+(lid>>1)):0,flat=brow(2)*over
    const turn=S[o+3]*got(3)+S[o+29]*got(2)*(1-over)+brow(0)*over*S[o+9]
    const r=Math.hypot(S[o],S[o+1],S[o+2])
    const swung=e.swing([S[o]/r,S[o+1]/r,S[o+2]/r],turn);let d=e.sank(swung,ramp(1-Math.max(S[o+16],0)/8.5));const sank=d
    const z=e.R+S[o+31]+S[o+7]*Math.max(clamp(k,-.6,1.2),flat)+(S[o+8]>1.5?e.bare(d):S[o+8]*e.wet(d))+S[o+9]*e.soft(d),f=1000*(1-held)
    p[0]=d[0]*z+sx*f;p[1]=d[1]*z+sy*f;p[2]=d[2]*z+sz*f
    if(S[o+10]>0){const l=Math.hypot(...p);d=p.map(v=>v/l);const m=Math.max(l,e.R+e.wet(d)+S[o+10]);for(let c=0;c<3;c++)p[c]=d[c]*m}
    if(n){const u=Math.max(clamp(k),flat),v=tip(swung,sank,e.swing([0,1,2].map(c=>data.normal[3*i+c]*(1-u)+S[o+4+c]*u),turn)),l=Math.hypot(...v)||1;for(let c=0;c<3;c++)n[c]=v[c]/l}
    return p
  }

  // Lash roots in the world. `rest` turns resting-body places into world ones.
  grow(rest){
    const {roots,line,eyes}=this,p=[0,0,0],n=[0,0,0],V=this.V??=new T.Vector3(),tmp=[]
    line.forEach((list,lid)=>{
      const e=eyes[lid>>1],beyond=BEYOND[e.tail?.length?1:0],at=list.map(({i,t})=>{this.at(i,p,n);return {t,p:[...p],n:[...n]}})
      // Past the outer corner the line of the upper lashes lies on the skin, on points of this strip, so it goes along with a blink.
      const tail=lid&1?null:e.tail?.map((q,k)=>{const s={t:-(k+1)*e.tail_step/30,p:[0,0,0],n:[0,0,0]};for(let c=0;c<3;c++){this.at(q[c]+(lid>>1?this.second:0),p,n);for(let a=0;a<3;a++){s.p[a]+=q[3+c]*p[a];s.n[a]+=q[3+c]*n[a]}}return s})
      tmp.length=0
      const o=at[0];let f=1;while(f<at.length-1&&at[f].t<.07)f++
      const w=clamp((.07-at[f-1].t)/Math.max(1e-6,at[f].t-at[f-1].t)),ahead=o.p.map((v,c)=>at[f-1].p[c]+(at[f].p[c]-at[f-1].p[c])*w-v),len=Math.hypot(...ahead)||1
      for(let k=0,j=0;k<ROOTS;k++){
        const t=k/(ROOTS-1)*(1+beyond)-beyond,past=30*Math.max(-t,0);while(j<at.length-2&&t>at[j+1].t)j++
        if(t<0&&tail?.length){
          let i=0;while(i<tail.length-1&&t<tail[i].t)i++
          const b=tail[i],a=i?tail[i-1]:o,u=clamp((t-a.t)/(b.t-a.t));tmp.push({t,p:a.p.map((v,c)=>v+(b.p[c]-v)*u),n:a.n.map((v,c)=>v+(b.n[c]-v)*u)});continue
        }
        const a=at[j],b=at[j+1],u=clamp((t-a.t)/Math.max(1e-6,b.t-a.t))
        tmp.push({t,p:a.p.map((v,c)=>v+(b.p[c]-v)*u-past*ahead[c]/len-past*past/28*o.n[c]),n:a.n.map((v,c)=>v+(b.n[c]-v)*u)})
      }
      const base=4*ROOTS*3*lid
      tmp.forEach((q,k)=>{
        const a=tmp[Math.max(0,k-1)].p,b=tmp[Math.min(ROOTS-1,k+1)].p
        V.set(...q.p.map((v,c)=>e.centre[c]+.001*v)).applyMatrix4(rest);roots.set([V.x,V.y,V.z,q.t],base+4*k)
        V.set(b[0]-a[0],b[1]-a[1],b[2]-a[2]).transformDirection(rest);roots.set([V.x,V.y,V.z,0],base+4*(ROOTS+k))
        V.set(...q.n).transformDirection(rest);roots.set([V.x,V.y,V.z,0],base+4*(2*ROOTS+k))
      })
    })
    this.rootMap.needsUpdate=true
  }

  dispose(){
    this.undo.forEach(f=>f())
    this.stage.body.geometry.deleteAttribute('_eye_lid')
    this.mesh.removeFromParent()
    this.mesh.geometry.dispose()
    for(const t of [this.lidData,this.lidNow,this.lidCarry,this.rootMap])t.dispose()
  }
}
export {ramp}
