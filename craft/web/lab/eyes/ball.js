// The eyeball. One closed surface with the cornea standing out of it; everything behind that surface is worked out per pixel: the line of sight bends
// where it enters, meets the relief of the iris about three millimetres deeper, and the light that lit it there was gathered by the same lens.
// Lids stand in the way of light and of reflections, so the white darkens towards them and the shine ends where they begin.
// Lengths in the shader are millimetres on one measured eye; a character's own size scales the whole. Data: thrum_pipeline/sculpt/joint/irises.py.

import * as T from 'three'
import {formGlsl} from './form.js'
import {every,grids} from './levels.js'
import {mirrorGlsl} from './mirror.js'
import {layers} from './pack.js'

const HOME='/lab/eyes/',VERSION=2 // of the files that irises.py writes
let shared=null // the white and the table of focused light are the same for everybody

export async function loadLooks(id,name=id){
  const make=`Make them with: python -m thrum_pipeline.sculpt.joint.eyes_make ${id}`,none=new Error(`The irises of ${name} have not been made yet. ${make}`)
  const get=async(url,kind)=>{const r=await fetch(url,{cache:'no-cache'}).catch(()=>null);if(!r?.ok||/html/.test(r.headers.get('content-type')??''))throw none;return r[kind]()}
  const about=await get(`${HOME}${id}/iris.json`,'json')
  if(about.version!==VERSION)throw new Error(`The irises of ${name} were written by version ${about.version??'1'} of irises.py, and this page reads version ${VERSION}. ${make}`)
  shared??=Promise.all([get(HOME+'white.webp','blob').then(b=>layers(b)),get(HOME+'light.bin','arrayBuffer')]).catch(e=>{shared=null;throw e})
  const [iris,[white,light]]=await Promise.all([get(`${HOME}${id}/iris.webp`,'blob').then(b=>layers(b)),shared])
  return {about,iris,white,light:new Uint16Array(light)}
}

// What the lamp of each place looks like from where the person stands: half its width and height as sines, how much brighter than its light says it is
// shown, because a camera burns such spots out, and whether bars divide it. Its brightness is its light spread over that size.
export const LAMPS={Window:[.17,.36,1.5,1],Shade:[.62,.34,1,0],Sun:[.022,.022,.5,-1],Evening:[.03,.03,.5,-1],Studio:[.20,.20,1.5,-1],Flame:[.014,.035,1,-1],Photograph:[.28,.29,2.7,0]} // bars: 1 a window's, -1 for round ones
// The stage's shadow map knows the lids too, but here they are worked out finer than any map. So what stands within six millimetres of the eye is left to that.
export const farShadow=T=>T.ShaderChunk.lights_fragment_begin.replaceAll(/directionalLightShadow\.shadowBias/g,'(directionalLightShadow.shadowBias-.0014)')
// three.js takes five samples of a shadow and turns them by a noise, which close up shows as a grain of dots wherever a shadow is soft. Sixteen that stand
// still are as smooth as the eye itself. An eyeball covers so few pixels that they cost nothing to speak of.
export const calmShadow=(T,f)=>f.replace('#include <shadowmap_pars_fragment>',T.ShaderChunk.shadowmap_pars_fragment.replace(/float phi = interleavedGradientNoise\( gl_FragCoord\.xy \) \* PI2;\s*shadow = \([\s\S]*?\) \* 0\.2;/,'shadow=0.;for(int i=0;i<16;i++)shadow+=texture(shadowMap,vec3(shadowCoord.xy+vogelDiskSample(i,16,0.)*radius,shadowCoord.z));shadow*=.0625;'))
export const lampGlsl=`
uniform vec4 lampShape;uniform vec3 lampUp; // the last in the camera's own axes
float eyeLamp(vec3 r,vec3 l,float blur){
  if(dot(r,l)<=0.)return 0.;
  vec3 x=normalize(cross(lampUp,l)),y=cross(l,x);vec2 q=vec2(dot(r,x),dot(r,y)),h=lampShape.xy,e=vec2(.010+blur)+(abs(lampShape.w)<.5?.30:.10)*h; // a sky or a softbox has no sharp rim
  vec2 k=smoothstep(h+e,h-e,abs(q));float bar=.012+.7*blur;
  if(lampShape.w<0.)k=vec2(smoothstep(1.+e.x/h.x,1.-e.x/h.x,length(q/h)),1.27);
  float glass=1.-.85*max(lampShape.w,0.)*(1.-smoothstep(.3*bar,1.6*bar,min(abs(q.x),abs(abs(q.y)-.33*h.y)))*(1.-.8*smoothstep(.02,.10,blur)));
  return lampShape.z*k.x*k.y*(1.15-.4*dot(q/h,q/h)*.5)*mix(glass,1.,smoothstep(.02,.10,blur))/(4.*(h.x+.5*blur)*(h.y+.5*blur));
}
// Lids and cheek below, where the lamp falls on them, shine back into the shade of the upper lid. l in the head's axes.
float eyeBounce(vec3 l){return .30*max(0.,dot(l,vec3(0.,.30,.954)));}
float eyeFresnel(float c){c=1.-clamp(c,0.,1.);float q=c*c;return .025+.975*q*q*c;}
`

// How much of the lamp's own light, and of the light from all around, white and iris give back, against what the bare shapes would. Fitted to 26 places on both eyes in three
// portraits: beside the skin around it an iris changes little with the side the lamp stands on, for the cornea gathers light from everywhere; the white changes more.
export const EYE_SHARES='const vec2 WHITE_SHARE=vec2(1.07,.90),INNER_SHARE=vec2(.93,.53),NOSE_SHARE=vec2(1.25,.82),IRIS_SHARE=vec2(.45,1.35);\n'

// The white beside the colour that the picture of it has. Read in both eyes of a sharp portrait, on the side of the lamp and in the shade; the tissue in the corners has it too.
export const EYE_WHITE='\nconst vec3 EYE_WHITE=vec3(.51,.455,.465),EYE_WRAP=vec3(.36,.30,.27),EYE_SHADE=vec3(.55);\n' // its colour; how far light goes round inside it; what light of all colours the lids let through onto it

const pars=about=>`
varying vec3 vEye,vHead;
uniform int eyeSide;uniform float eyeMirror; // which eye; -1 turns the picture of the white round for the right one
uniform mat3 eyeSpin,eyeSight;               // the eye's own axes to the head's; the camera's to the head's
uniform float eyePupil,eyeVeins,eyeDeep,irisOld;uniform vec3 eyeHole;uniform vec2 irisOwn; // radius of the pupil; how much the veins show; relief of the iris; an older file; how far the texture of her own iris reaches, or 0 for a drawn one
uniform sampler2D irisMap,irisRamp,whiteMap;uniform highp sampler3D lightMap;
uniform vec3 whiteColour,lidColour;uniform vec2 eyeOver; // what the upper lid and its lashes take from iris and white right under them, more than the lamps here lose there: read off this person's portrait
${formGlsl(about)}
${lampGlsl}
${mirrorGlsl}
vec3 eyeWhite,eyeIris,irisAt,irisN,eyeWetN;float eyeClear,eyeRough,eyeSpread;
const float ROOT=5.95;
// Close-ups are taken with a lamp right before the eye. Beside a lit cheek both parts are darker; this much is left of them in the master portrait.
${EYE_WHITE}${EYE_SHARES}const vec3 IRIS=vec3(.59,.55,.565);
vec4 irisPick(vec2 q,float r,float lod){return textureLod(irisMap,vec2(atan(q.y,q.x*eyeMirror)/6.28318,clamp((r-eyePupil)/(ROOT-eyePupil),.002,.998)),lod);}
void eyeLook(vec3 toEye){
  vec3 V=transpose(eyeSpin)*(eyeSight*toEye),P=vEye;
  float R=length(P);vec3 d=P/R;float c=clamp(d.z,-1.,1.),th=acos(c),s=max(sin(th),1e-4),rs=length(P.xy);
  vec3 N=normalize(d-(d*c-vec3(0.,0.,1.))/s*(eyeBulgeSlope(th)/R));
  float pixel=max(length(dFdx(P)),length(dFdy(P)));
  // ---- the white
  vec2 q=P.xy/max(rs,1e-4)*th*11.6*vec2(eyeMirror,1.);
  vec4 w=texture(whiteMap,q/36.+.5);
  vec3 white=whiteColour*EYE_WHITE*(.90+.20*w.b);
  white*=mix(vec3(1.),vec3(1.,.95,.86),.35*smoothstep(.55,.9,w.b));
  float vein=eyeVeins*mix(.35,1.,smoothstep(3.,9.,eyeFromNose(eyeSide,normalize(vHead)))); // beside the nose the pink is all one sees of them
  white*=mix(vec3(1.),vec3(.95,.78,.75),clamp(textureLod(whiteMap,q/36.+.5,4.5).g*1.3*vein,0.,.6)); // blood too fine to see as vessels makes it uneven
  white*=mix(vec3(1.),vec3(.95,.62,.58),clamp(w.g*.32*vein,0.,1.));
  white*=mix(vec3(1.),vec3(.80,.27,.22),clamp(w.r*.33*vein,0.,1.));
  white*=eyeBlush(eyeSide,normalize(vHead),lidColour);
  vec2 gap=lidGap(eyeSide,normalize(vHead));
  white*=mix(vec3(1.),mix(vec3(1.06,.88,.84),vec3(1.18,1.10,1.08),eyeNoseSide(eyeSide,normalize(vHead))),exp(-max(gap.y,0.)/.75)); // the red rim of the lower lid shines on it
  // ---- the seam between white and clear is not sharp: the clear part runs out over a millimetre, greyer on the way
  float ragged=textureLod(whiteMap,q/15.+.5,3.).b-.5,edge=rs+.2*ragged;
  white=mix(white,whiteColour*mix(vec3(.52,.54,.55),vec3(.60,.51,.55),eyeNoseSide(eyeSide,normalize(vHead))),.55*smoothstep(7.1,6.,edge)*step(0.,d.z));
  eyeClear=smoothstep(6.42,5.42,edge)*step(0.,d.z);
  float over=exp(-max(gap.x,0.)/2.4);
  eyeWhite=white*(1.-eyeOver.y*over);
  // ---- through the cornea
  irisAt=vec3(P.xy,9.35);irisN=vec3(0.,0.,1.);eyeIris=vec3(0.);
  if(eyeClear>0.){
    vec3 T=refract(-V,N,1./1.336),Q=P;float z=9.38,r=rs;vec4 m=vec4(.5);
    float lod=log2(max(1.,pixel*max(163./max(rs,1.2),256./(ROOT-eyePupil))));
    for(int i=0;i<4;i++){
      Q=P+T*((P.z-z)/max(-T.z,.12));r=length(Q.xy);
      m=irisPick(Q.xy,r,lod);
      z=9.25+.25*clamp(1.-r/ROOT,0.,1.)+(m.g-.55)*eyeDeep*smoothstep(-.02,.06,r-eyePupil);
    }
    irisAt=Q;
    float rho=(r-eyePupil)/(ROOT-eyePupil),soft=max(irisOwn.x>0.?.048:.026,pixel/(ROOT-eyePupil));
    vec2 out_=Q.xy/max(r,1e-3),turn=vec2(-out_.y,out_.x);
    float e=.035*exp2(lod),hr=(irisPick(Q.xy+out_*e,r+e,lod).g-m.g)/e,ha=(irisPick(Q.xy+turn*e,r,lod).g-m.g)/e;
    irisN=normalize(vec3(-(out_*hr+turn*ha)*eyeDeep*1.6,1.));
    float u=clamp(rho+(irisOwn.x>0.?0.:1.)*(m.b-.5)*mix(.85,.50,irisOld)*smoothstep(0.,.16,rho)*(1.-rho),0.,1.);u=u*47./48.+.5/48.;
    vec3 bright=texture(irisRamp,vec2(u,.25)).rgb,dark=texture(irisRamp,vec2(u,.75)).rgb;
    // Read beside a sharp portrait: single fibres stand out less than right before a lens, patches of them half a millimetre wide about twice as much as those.
    float fleck=irisPick(Q.xy,r,max(lod,4.)).r,f=.5+(m.r-fleck)*(.40-.10*smoothstep(.45,1.,rho)-.18*smoothstep(.42,.12,rho))+(fleck-.5)*(.74-.10*smoothstep(.45,1.,rho)-.36*smoothstep(.42,.12,rho));
    if(irisOld>.5)f=mix(m.r,.5,.64+.14*smoothstep(.45,1.,rho)+.24*smoothstep(.42,.12,rho));
    vec3 iris=dark*pow(max(bright/max(dark,vec3(1e-3)),vec3(1.)),vec3(.56*f+.24))*(1.-.12*m.a);
    // Her own, unrolled from a close-up: how each place stands out against the mean of its ring, and which way its colour strays.
    if(irisOwn.x>0.)iris=dark*exp((m.r-.5)*irisOwn.x+vec3((m.b-.5)*irisOwn.y,0.,(m.a-.5)*irisOwn.y));
    iris*=mix(1.,irisOwn.x>0.?.80:.55,smoothstep(.050,-.005,rho+.02*(m.r-.5)));                       // the dark frill round the pupil
    iris*=irisOld>.5?vec3(mix(1.,.68,smoothstep(.70,1.02,rho+.05*ragged))):IRIS*(1.+.24*smoothstep(.50,.80,rho+.05*ragged))*mix(vec3(1.),vec3(.66,.66,.74),smoothstep(.62,.84,rho+.05*ragged)); // the lens of the cornea and the relief leave the rim darker than its colour says; read in five portraits
    // Light goes round inside the cornea, so the shade of the upper lid on the iris is wide and soft, and that of the lower one faint.
    iris*=(1.+.55*exp(-pow(max(gap.x,0.)/1.25,2.)))*(1.+.16*exp(-pow(max(gap.y,0.)/1.5,2.)));
    // Its edge is a soft frill of some sixty small folds, no two alike. Even ones would look like a saw.
    float at=atan(Q.y,Q.x),hole=smoothstep(soft,-soft,rho-.0020*sin(at*61.+2.2*sin(at*7.))-.0035*sin(at*19.+1.7*sin(at*5.+1.))-.0020*sin(at*37.+1.3*sin(at*11.)));
    eyeIris=mix(iris,eyeHole*(1.-.9*irisOld),hole);
    // Looking in from the side, the line of sight can pass the root of the iris: there is only dark tissue there.
    eyeIris=mix(eyeIris,whiteColour*vec3(.10,.085,.08),smoothstep(1.,1.12,rho));
    eyeIris*=1.-eyeOver.x*over;
  }
  // ---- the film of tears: glassy over the cornea, faintly uneven over the white
  float up=.07;vec2 g=vec2(texture(whiteMap,(q+vec2(up,0.))/36.+.5).a,texture(whiteMap,(q+vec2(0.,up))/36.+.5).a)-w.a;
  vec3 ax=normalize(vec3(eyeMirror*d.z,0.,-d.x*eyeMirror)),ay=cross(d,vec3(d.z,0.,-d.x)/max(length(vec2(d.x,d.z)),1e-3));
  N=normalize(N-(ax*g.x+ay*g.y)*.55*(1.-eyeClear)*(1.-smoothstep(.04,.25,pixel)));
  eyeWetN=transpose(eyeSight)*(eyeSpin*N);
  eyeRough=mix(.045,.004,eyeClear);
  vec3 r=reflect(-toEye,eyeWetN);eyeSpread=.5*max(length(dFdx(r)),length(dFdy(r)));
}
void eyeDirect(const in IncidentLight L,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){
  vec3 lh=normalize(eyeSight*L.direction),le=transpose(eyeSpin)*lh;
  // The white: light wanders for millimetres inside it, so it goes round to the shaded side. Read off both eyes of a portrait with one lamp.
  // The half toward the nose was fitted to 6,000 places on both eyes, one toward the lamp and one turned away from it: less light goes round there, and the shade of the lids is soft.
  float inner=eyeNoseSide(eyeSide,normalize(vHead)),corner=eyeByNose(eyeSide,normalize(vHead)),seen=eyeClear<1.?eyeByNoseSeen(lidLight(eyeSide,vHead,lh,mix(.30,.95,inner)),corner):0.,d=dot(normalize(N+.7*corner*(transpose(eyeSight)*eyeF[eyeSide].xyz)),L.direction);
  vec3 w=mix(mix(EYE_WRAP,vec3(.28,.24,.22),inner),vec3(.34,.33,.33),corner),white=mix(mix(WHITE_SHARE.x,INNER_SHARE.x,inner),NOSE_SHARE.x,corner)*clamp((d+w)/((1.+w)*(1.+w)),0.,1.)*seen;
  // The iris: what the lens of the cornea throws on this spot, over its relief.
  vec3 iris=vec3(0.);
  if(eyeClear>0.){
    float a=acos(clamp(le.z,-1.,1.));vec2 way=le.xy/max(length(le.xy),1e-4);
    vec2 at=vec2(dot(irisAt.xy,way),dot(irisAt.xy,vec2(-way.y,way.x)))/12.4+.5;
    float glow=texture(lightMap,vec3(at,(min(a/1.8326,1.)*15.+.5)/16.)).r*smoothstep(1.83,1.7,a);
    vec3 in_=-refract(-le,normalize(vec3(le.xy*.35,1.)),1./1.336);
    float relief=clamp(dot(irisN,in_)/max(in_.z,.25),.5,1.5);
    vec3 gate=eyeSpin*(irisAt+in_*3.3);
    iris=vec3(mix(IRIS_SHARE.x,1.,irisOld)*glow*relief*lidLight(eyeSide,normalize(gate)*length(vHead),lh,.50));
  }
  vec3 back=lidColour*eyeBounce(lh);
  o.directDiffuse+=RECIPROCAL_PI*L.color*mix((white+back*(1.-seen))*eyeWhite,(iris+.9*back)*eyeIris,eyeClear);
  vec3 r=reflect(-V,eyeWetN);float lamp=eyeRoomIs.x>.5?0.:eyeLamp(r,L.direction,eyeRough+eyeSpread); // a photographed place has its lamp in it
  if(lamp>0.)o.directSpecular+=L.color*eyeFresnel(dot(eyeWetN,V))*lamp*lidLight(eyeSide,vHead,normalize(eyeSight*r),.045);
}
void eyeNothing(const in vec3 e,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){}
void eyeNoShine(const in vec3 r,const in vec3 e,const in vec3 c,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){}
#undef RE_Direct
#define RE_Direct eyeDirect
#undef RE_IndirectDiffuse
#define RE_IndirectDiffuse eyeNothing
#undef RE_IndirectSpecular
#define RE_IndirectSpecular eyeNoShine
`

// Light from all around, dimmed and coloured by the lids.
const around=`
#ifdef ENVMAP_TYPE_CUBE_UV
{
  float inner=eyeNoseSide(eyeSide,normalize(vHead)),corner=eyeByNose(eyeSide,normalize(vHead)),sky=lidSky(eyeSide,vHead,mix(2.,.45,inner));
  vec3 e=getIBLIrradiance(normal),axis=transpose(eyeSight)*(eyeSpin*vec3(0.,0.,1.)),deep=getIBLIrradiance(normalize(axis));
  vec3 white=mix(mix(WHITE_SHARE.y,INNER_SHARE.y,inner),NOSE_SHARE.y*.84,corner)*e*(sky+(1.-sky)*mix(lidColour,EYE_SHADE,.5+.15*inner)*mix(.8,mix(.9,1.05,corner),inner)),iris=deep*.9*mix(IRIS_SHARE.y,1.,irisOld)*(sky+(1.-sky)*lidColour*.8)*(.55+.45*irisN.z);
  reflectedLight.indirectDiffuse+=RECIPROCAL_PI*mix(white*eyeWhite,iris*eyeIris,eyeClear);
  vec3 V=geometryViewDir,r=reflect(-V,eyeWetN);
  float open=lidLight(eyeSide,vHead,normalize(eyeSight*r),.10);
  // What stands right before a face is darker than its surroundings are on the whole: a camera, whoever holds it, the wearer's own cheeks and brow. Without
  // that a pupil mirrors an even room as grey. Bright things in the picture of the room keep their full light.
  vec3 room,LUMA=vec3(.3,.6,.1);
  if(eyeRoomIs.x>.5)room=eyeRoomAt(r,eyeRough+eyeSpread);else room=getIBLRadiance(V,eyeWetN,eyeRough+.02);
  room*=mix(.12,1.,smoothstep(.95,2.5,dot(room,LUMA)*PI/max(dot(e,LUMA),1e-4)));room=mix(room,eyeWall.rgb,eyeBehind(r));room*=mix(.25,1.,smoothstep(-.5,.05,(eyeSight*r).y)); // from below come only her own cheeks
  reflectedLight.indirectSpecular+=eyeFresnel(dot(eyeWetN,V))*mix(lidColour*e*RECIPROCAL_PI*.25,room,open);
}
#endif`

function shell(shape){ // rows close together over the cornea and its rim
  const rows=[...Array.from({length:34},(_,i)=>i/34*.62),...Array.from({length:26},(_,i)=>.62+(i/25)**1.25*1.62)],around=112
  const bulge=th=>{const x=Math.min(1,(th/shape.end)**2);let s=0;for(let k=shape.bulge.length-1;k>=0;k--)s=s*x+shape.bulge[k];return (1-x)**2*s}
  const p=[],n=[]
  rows.forEach((th,i)=>{for(let k=0;k<=around;k++){
    const a=k/around*2*Math.PI,r=shape.ball+bulge(th),h=.002,slope=(bulge(th+h)-bulge(Math.abs(th-h)))/(2*h)/r,s=Math.sin(th),c=Math.cos(th),x=Math.cos(a),y=Math.sin(a)
    p.push(r*s*x,r*s*y,r*c)
    const N=[s*x-slope*c*x,s*y-slope*c*y,c+slope*s],l=Math.hypot(...N);n.push(N[0]/l,N[1]/l,N[2]/l)
  }})
  const g=new T.BufferGeometry()
  const {index,levels}=grids(around+1,[[1,1,1000],[2,2,40],[4,4,8]].map(([a,b,px])=>({sheets:[every(rows.length,a)],columns:every(around+1,b),px})))
  g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('normal',new T.Float32BufferAttribute(n,3));g.setIndex(index)
  return {g,levels}
}

export class Ball{
  constructor(form,side,about,lidUniforms,own){
    Object.assign(this,{form,side})
    const m=this.material=new T.MeshPhysicalMaterial({color:'#fff',roughness:.2,metalness:0,ior:1.376})
    const u=this.uniforms={eyeSide:{value:side},eyeMirror:{value:side?-1:1},eyeSpin:{value:new T.Matrix3()},eyeSight:{value:new T.Matrix3()},eyePupil:{value:2},eyeVeins:{value:.75},eyeOver:{value:new T.Vector2()},eyeDeep:{value:.26},...own}
    m.onBeforeCompile=s=>{
      Object.assign(s.uniforms,lidUniforms,u)
      s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nvarying vec3 vEye,vHead;uniform mat3 eyeSpin;uniform float eyeSize;')
        .replace('#include <begin_vertex>','#include <begin_vertex>\nvEye=position;vHead=eyeSpin*position*eyeSize;')
      s.uniforms.eyeSize={value:form.size}
      s.fragmentShader=calmShadow(T,s.fragmentShader).replace('void main() {',pars(about)+'\nvoid main() {')
        .replace('#include <normal_fragment_maps>','eyeLook(normalize(vViewPosition));\nnormal=normalize(mix(normal,eyeWetN,.5));')
        .replace('#include <aomap_fragment>',around).replace('#include <lights_fragment_begin>',farShadow(T))
    }
    m.customProgramCacheKey=()=>'eyeball-70'
    const {g,levels}=shell(about.eye),mesh=this.mesh=new T.Mesh(g,m)
    this.levels=levels
    mesh.name=side?'Eyeball right':'Eyeball left'
    mesh.frustumCulled=false
    mesh.receiveShadow=true
    mesh.position.set(...form.centre)
    mesh.scale.setScalar(form.size*.001)
    this.rest=new T.Quaternion().setFromUnitVectors(new T.Vector3(0,0,1),new T.Vector3(...form.gaze))
    this.was=new T.Vector3(...form.gaze);this.now=new T.Vector3();this.q=new T.Quaternion()
  }
  // Turn to where the form says the eye points. The shortest way round from the resting gaze keeps the eye from rolling (Listing's law).
  aim(){
    this.mesh.quaternion.copy(this.q.setFromUnitVectors(this.was,this.now.set(...this.form.now))).multiply(this.rest)
    this.uniforms.eyeSpin.value.setFromMatrix4((this.M??=new T.Matrix4()).makeRotationFromQuaternion(this.mesh.quaternion))
  }
  dispose(){this.mesh.removeFromParent();this.mesh.geometry.dispose();this.material.dispose()}
}

export function lookTextures(looks,tier){
  const {about,iris,white,light}=looks,tex=(t,o)=>Object.assign(t,{colorSpace:T.NoColorSpace,flipY:false,needsUpdate:true,...o}),mip={minFilter:T.LinearMipmapLinearFilter,magFilter:T.LinearFilter,generateMipmaps:true,anisotropy:tier==='phone'?2:8}
  const half=T.DataUtils.toHalfFloat,n=about.fibre.length,ramp=new Uint16Array(4*2*n)
  ;[about.fibre,about.gap].forEach((list,j)=>list.forEach((c,i)=>{const o=4*(j*n+i);for(let k=0;k<3;k++)ramp[o+k]=half(c[k]);ramp[o+3]=half(1)}))
  const side=Math.sqrt(white.length/4),[nx,ny,nt]=about.light,smooth={minFilter:T.LinearFilter,magFilter:T.LinearFilter}
  return {
    irisMap:{value:tex(new T.DataTexture(iris,...about.size),{...mip,wrapS:T.RepeatWrapping})},
    irisRamp:{value:tex(new T.DataTexture(ramp,n,2,T.RGBAFormat,T.HalfFloatType),smooth)},
    whiteMap:{value:tex(new T.DataTexture(white,side,side),{...mip,wrapS:T.RepeatWrapping,wrapT:T.RepeatWrapping})},
    lightMap:{value:tex(new T.Data3DTexture(light,nx,ny,nt),{...smooth,format:T.RedFormat,type:T.HalfFloatType,unpackAlignment:1})}
  }
}
