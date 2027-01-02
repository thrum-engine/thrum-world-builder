// What is wet beside the eyeball: the pink tissue in both corners, which does not turn with the eye, and the line of tears that climbs a third
// of a millimetre up from the edge of each lid and goes wherever that edge goes.

import * as T from 'three'
import {TABLE,formGlsl} from './form.js'
import {calmShadow,farShadow,lampGlsl,EYE_WHITE,EYE_SHARES} from './ball.js'
import {mirrorGlsl} from './mirror.js'
import {every,grids} from './levels.js'

// Light under the lids, for anything that stands still in the resting head.
const underLids=(about,side,own,body)=>s=>{
  Object.assign(s.uniforms,own,{eyeSide:{value:side}})
  s.vertexShader=body.vertex(s.vertexShader.replace('#include <common>',`#include <common>\nvarying vec3 vHead;uniform int eyeSide;\n${formGlsl(about)}`))
  s.fragmentShader=body.fragment(calmShadow(T,s.fragmentShader).replace('void main() {',`varying vec3 vHead;uniform int eyeSide;uniform mat3 eyeSight;uniform vec3 lidColour;
${formGlsl(about)}
${lampGlsl}
${mirrorGlsl}
${body.pars}
void main() {`)).replace('#include <lights_fragment_begin>',farShadow(T).replace('directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap[ i ]',m=>'wetLamp=directLight.color;'+m))
}

const tissue={
  vertex:v=>v.replace('#include <common>','#include <common>\nvarying vec2 vPink;').replace('#include <begin_vertex>','#include <begin_vertex>\nvPink=uv;vHead=(position-eyeBall[eyeSide].xyz)*1000.;'),
  pars:`
${EYE_WHITE}${EYE_SHARES}varying vec2 vPink;uniform vec3 whiteColour;uniform sampler2D whiteMap;
float wetSpread=0.,wetCalm=1.;vec3 wetLamp=vec3(0.); // the lamp's light where nothing stands before it
float tissueChance(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float tissueNoise(vec2 p){vec2 i=floor(p),f=p-i;f*=f*(3.-2.*f);return mix(mix(tissueChance(i),tissueChance(i+vec2(1.,0.)),f.x),mix(tissueChance(i+vec2(0.,1.)),tissueChance(i+1.),f.x),f.y);}
// Little domes, some places empty: each has every slope on it, so in any light each has one glint. In cells; as high as they are wide.
float tissueKnobs(vec2 p){
  vec2 i=floor(p);float h=0.;
  for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++){vec2 c=i+vec2(a,b);float z=tissueChance(c+3.1);if(z<.50)continue;
    vec2 q=p-c-.5-.6*(vec2(tissueChance(c+17.),tissueChance(c+41.))-.5);float r=.28+.26*z,k=max(1.-dot(q,q)/(r*r),0.);h=max(h,r*k*k);}
  return h;
}
// Along the corner in millimetres from its tip: the caruncle, much like the skin; a pink groove; the fold beside it; then the white of the eye. At the
// outer corner the white runs on nearly to the tip.
// It covers the eyeball where it has come off it, and in any case before the eyeball's horizon, or one would look past both into the head.
float tissueCover(){
  float rise=length(vHead)-eyeBall[eyeSide].w;vec3 on=normalize(eyeSight*-vViewPosition);float b=dot(vHead,on),left=b*b-dot(vHead,vHead)+eyeBall[eyeSide].w*eyeBall[eyeSide].w;
  return max(smoothstep(0.,.7,rise),smoothstep(34.,6.,left)*smoothstep(.0,.03,rise));
}
// Millimetres from the tip as the red counts them: it runs further along the upper lid than along the lower one.
float tissueRed(vec2 gap){return vPink.x-2.2*smoothstep(3.2,0.,gap.x)+2.4*smoothstep(3.2,0.,gap.y);}
vec3 tissueColour(){
  vec3 d=normalize(vHead),white=EYE_WHITE*whiteColour*eyeBlush(eyeSide,d,lidColour);float rise=smoothstep(.02,.40,length(vHead)-eyeBall[eyeSide].w);
  if(vPink.x>25.){float u=vPink.x-50.;return mix(white,white*vec3(1.,.70,.64),rise*smoothstep(1.7,.2,u+.35*abs(vPink.y)));}
  vec2 gap=lidGap(eyeSide,d);float u=tissueRed(gap),v=vPink.y,fold=3.2+.13*v*v,groove=(u-2.6-.1*v*v)/.7;
  // Deep red all through, with hardly a line between its parts: in a portrait one sees a dark wedge with glints in it.
  // Its colour is the white's own there, which is read off the portrait from the corner outward.
  vec3 c=white*mix(vec3(1.),vec3(.92,.80,.79),exp(-groove*groove));
  c*=vec3(.94,.86,.79)*mix(vec3(1.),vec3(.90,.82,.80),smoothstep(1.6,-.1,vPink.x))*mix(vec3(1.),vec3(.80,.68,.67),smoothstep(1.9,.2,gap.x)); // darkest at the very tip and in the depth under the upper lid
  // Two or three folds of it stand up beside the eyeball, pink on their backs, deep red between.
  float bend=.13*v*v+.35*tissueNoise(vPink*vec2(.9,.7)),ridge=sin(6.28318*(u-bend)/1.15+2.*tissueNoise(vPink*vec2(.5,1.1)+4.)),part=smoothstep(1.4,2.4,vPink.x)*smoothstep(5.6,4.2,vPink.x);
  c*=mix(vec3(1.),mix(vec3(.90,.82,.82),vec3(1.07,1.10,1.09),smoothstep(-.9,.9,ridge)),part); // soft: beside sharp portraits of two people hard ones looked like a wound
  // The knob in the middle is as light as a lip. From the front the lids leave little of it to see, from the side it is what one sees of the corner.
  vec2 knob=(vPink-vec2(2.4,-.35))/vec2(1.15,.75);c*=mix(vec3(1.),vec3(1.16,1.42,1.42),exp(-dot(knob,knob)));
  return mix(white,c,smoothstep(fold+2.4,fold-1.6,u));
}
vec3 tissueFront(){return transpose(eyeSight)*eyeF[eyeSide].xyz;}
void tissueDirect(const in IncidentLight L,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){
  vec3 lh=normalize(eyeSight*L.direction),w=mix(EYE_WRAP,vec3(.34,.33,.33),step(vPink.x,25.));float corner=eyeByNose(eyeSide,normalize(vHead)),d=dot(normalize(N+.7*corner*tissueFront()),L.direction);
  float seen=eyeByNoseSeen(lidLight(eyeSide,vHead,lh,mix(.2,.95,corner)),corner);
  o.directDiffuse+=RECIPROCAL_PI*L.color*m.diffuseColor*(mix(1.,NOSE_SHARE.x,corner)*clamp((d+w)/((1.+w)*(1.+w)),0.,1.)*seen+lidColour*eyeBounce(lh)*(1.-seen));
  vec3 r=reflect(-V,N);float lamp=eyeRoomIs.x>.5?0.:eyeLamp(r,L.direction,.03+wetSpread);
  // A window is wide: from the corner of an eye some of it is seen past nose and lid, and every wet knob that faces it shows it, small and sharp, also in the shade.
  if(lamp>0.)o.directSpecular+=mix(.85*wetCalm,.95,corner)*mix(L.color,max(L.color,.8*wetLamp),corner)*eyeFresnel(dot(N,V))*lamp*mix(1.,lidLight(eyeSide,vHead,normalize(eyeSight*r),.06),mix(.7,.4,corner));
}
#undef RE_Direct
#define RE_Direct tissueDirect
`,
  fragment:f=>f.replace('#include <map_fragment>','diffuseColor.rgb=tissueColour();diffuseColor.a=tissueCover();')
    // Fine unevenness, in the shading only, so that lids slide over it.
    .replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
{
  // Where it comes off the eyeball it has the eyeball's slope, so that no line shows between them.
  normal=normalize(mix(transpose(eyeSight)*normalize(vHead),normal,smoothstep(0.,1.6,length(vHead)-eyeBall[eyeSide].w)*mix(.5,.15,step(25.,vPink.x))));
  // Seen from the side the groove beside the eyeball lies turned away behind it. Wet folds fill it there, and they have the light that comes from the front.
  {vec3 to=normalize(vViewPosition);normal=normalize(mix(normal,normalize(tissueFront()+to),smoothstep(.45,-.05,dot(normal,to))*step(vPink.x,25.)));}
  vec3 sx=-dFdx(vViewPosition)*1000.,sy=-dFdy(vViewPosition)*1000.;float px=max(length(sx),length(sy));
  // Small wet knobs, half a millimetre across, each with a glint of its own: that, more than its colour, is how one knows the corner of an eye.
  float bumpy=smoothstep(6.4,5.2,vPink.x)*smoothstep(1.2,2.,vPink.x)*smoothstep(2.1,1.3,abs(vPink.y))*smoothstep(.16,.05,px);
  // Under them lies the knob they sit on, three millimetres across: it faces every way, so in any light some of it shines.
  // It stands out toward the front, whichever way the tissue round it slopes.
  vec2 knob=(vPink-vec2(2.6,-.1))/vec2(1.75,1.2);float stands=exp(-.5*dot(knob,knob))*step(vPink.x,25.);
  normal=normalize(mix(normal,tissueFront(),max(.85*stands,.75*smoothstep(6.4,3.6,vPink.x)*smoothstep(3.4,1.6,abs(vPink.y)))));
  float h=bumpy*(.43*tissueKnobs(vPink/1.05)+.05*tissueNoise(vPink*1.25+7.))+.10*tissueNoise(vPink*1.55+7.)*smoothstep(2.4,1.4,vPink.x)*smoothstep(.16,.05,px)+1.1*exp(-dot(knob,knob))*smoothstep(.22,.08,px),hx=dFdx(h),hy=dFdy(h);
  vec3 r1=cross(sy,normal),r2=cross(normal,sx);float det=dot(sx,r1);
  normal=normalize(abs(det)*normal-sign(det)*(hx*r1+hy*r2));
  vec3 r=reflect(-normalize(vViewPosition),normal);float far=smoothstep(.10,.30,eyePixel),outer=step(25.,vPink.x);
  wetSpread=.40*max(length(dFdx(r)),length(dFdy(r)))+.12*far+.015*(1.-outer);wetCalm=mix(1.,.25,outer)*mix(1.,.55,far); // the outer corner lies behind lashes and hardly glints, and from afar neither does
}`)
    .replace('#include <aomap_fragment>',`{
  float corner=eyeByNose(eyeSide,normalize(vHead)),sky=lidSky(eyeSide,vHead,mix(2.,.45,corner));vec3 r=reflect(-geometryViewDir,normal);
  reflectedLight.indirectDiffuse*=mix(1.2,NOSE_SHARE.y,corner)*(sky+(1.-sky)*mix(lidColour,EYE_SHADE,.5)*mix(.8,1.05,corner)); // what the sky does not light, lids and eyeball beside it do; at the outer corner as on the white itself
  float past=lidLight(eyeSide,vHead,normalize(eyeSight*r),.2);
  if(eyeRoomIs.x>.5)reflectedLight.indirectSpecular=eyeFresnel(dot(normal,geometryViewDir))*eyeRoomAt(r,.02+wetSpread)*mix(1.,past,mix(.8,.35,corner))*mix(1.,1.2,corner)*wetCalm; // the film of tears lies thick in the folds
  else reflectedLight.indirectSpecular=reflectedLight.indirectSpecular*.5*past*wetCalm+eyeFresnel(dot(normal,geometryViewDir))*eyeWall.rgb*eyeBehind(r)*past*wetCalm;
  // Each of these glints is narrower than a hair: a camera blurs it over the pink round it, and what would be a white dot comes out as a light spot.
  #ifdef ENVMAP_TYPE_CUBE_UV
  {vec3 shine=reflectedLight.directSpecular+reflectedLight.indirectSpecular;float most=.4*RECIPROCAL_PI*dot(getIBLIrradiance(normalize(transpose(eyeSight)*normalize(vHead))),vec3(.3,.5,.2));
  float calm=mix(1.,1./(1.+dot(shine,vec3(.3,.5,.2))/max(most,1e-4)),corner);reflectedLight.directSpecular*=calm;reflectedLight.indirectSpecular*=calm;}
  #endif
}`)
}

const tears={
  vertex:v=>v.replace('#include <common>','#include <common>\nattribute vec4 _line;vec3 linePlace,lineOut;varying float vThick,vShine;')
    .replace('#include <beginnormal_vertex>',`{
  int lid=int(_line.z+.5),e=lid>>1;float t=_line.x,f=_line.y,low=(lid&1)==1?1.:-1.,R=eyeBall[e].w;
  float lam=mix(eyeF[e].w,eyeU[e].w,t),s=sin(lam),open=R*s*(lidAt(2*e,t).y-lidAt(2*e+1,t).y);
  // It runs out where the lids leave the eyeball for the inner corner.
  vThick=smoothstep(.02,.10,t)*smoothstep(.86,.66,t);
  float far=smoothstep(.10,.30,eyePixel); // from where a pixel is wider than the line, it is one even, soft light: single glints would come out as dots
  vShine=(low>0.?.80:.04)*mix(.74+.26*smoothstep(-.6,.7,sin(t*41.+3.*sin(t*17.))),.80,far); // uneven, and the upper one stands in the shade of its own lid and lashes
  float h=min(low>0.?.22:.2,.42*max(open,0.))*vThick,wide=max(h,min(1.3*eyePixel,.30*max(open,0.))*step(.001,h));
  vShine*=h/max(wide,1e-4)*mix(1.,.5,far);h=wide;
  float x=_line.w*min(1.,1.4*max(open,0.))+h*(1.-sin(f)),a=lidAt(lid,t).y+low*x/(R*s);
  vec3 A=eyeA[e].xyz,F=eyeF[e].xyz,U=eyeU[e].xyz,g=eyeNow[e],d=eyeSunk(e,cos(lam)*A+s*(cos(a)*F+sin(a)*U),1.),up=normalize(cross(cross(F,U),d));
  float th=eyeAngle(d,g);vec3 n=normalize(d-(d*dot(d,g)-g)/max(sin(th),1e-3)*eyeA[e].w*eyeBulgeSlope(th)/R);
  vHead=d*(R+eyeWet(e,d,g)+.008)+n*h*(1.-cos(f));
  linePlace=eyeBall[e].xyz+vHead*.001;lineOut=normalize(n*cos(f)+low*up*sin(f));
}
#include <beginnormal_vertex>
objectNormal=lineOut;`).replace('#include <begin_vertex>','vec3 transformed=linePlace;'),
  pars:`
varying float vThick,vShine;uniform vec3 whiteColour;uniform float tearOwn; // the last: how bright the thread of tears is on this person, against the portrait it was first read in
float wetSpread=0.;vec3 wetLamp=vec3(0.);
// The film is no polished groove. The lid's edge, oil and the roots of the lashes bend it to and fro, more along the lid than across, so a lamp shows in it over a centimetre of its
// length instead of a few millimetres, as one bright thread. A camera burns that out like any mirrored lamp. Read under both eyes of a sharp portrait.
const vec2 TEAR_WAVES=vec2(.22,.16);const float TEAR_BRIGHT=1.;
float tearLamp(vec3 r,vec3 l,float blur){
  if(dot(r,l)<=0.)return 0.;
  vec3 x=normalize(cross(lampUp,l)),y=cross(l,x);vec2 h=lampShape.xy,q=abs(vec2(dot(r,x),dot(r,y))),w=h+TEAR_WAVES,e=vec2(.05+blur)+.45*TEAR_WAVES;
  vec2 k=smoothstep(w+e,w-e,q);return TEAR_BRIGHT*lampShape.z*k.x*k.y/(4.*(h.x+.5*blur)*(h.y+.5*blur));
}
void tearDirect(const in IncidentLight L,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){
  vec3 r=reflect(-V,N),h=normalize(eyeSight*r);float lamp=eyeRoomIs.x>.5?0.:tearLamp(r,L.direction,.03+wetSpread);
  if(lamp>0.){
    // As bright all along as such a thread is in a photograph, whichever way the lid runs to the lamp: what is brighter still burns out.
    vec3 shine=tearOwn*vThick*vShine*L.color*min(eyeFresnel(dot(N,V)),.22)*lamp*lidLight(eyeSide,vHead,h,.08)*smoothstep(-.1,.1,dot(normalize(vHead),h));
    o.directSpecular+=2.*shine/(1.+dot(shine,vec3(.3,.5,.2))/max(.157*dot(L.color,vec3(.3,.5,.2)),1e-4));
  }
}
#undef RE_Direct
#define RE_Direct tearDirect
`,
  fragment:f=>f.replace('#include <normal_fragment_maps>','#include <normal_fragment_maps>\n{vec3 r=reflect(-normalize(vViewPosition),normal);wetSpread=.4*max(length(dFdx(r)),length(dFdy(r)))+.25*smoothstep(.10,.30,eyePixel);}')
    .replace('#include <aomap_fragment>',`{
  // Half of what the curve of the tears mirrors is the eyeball itself.
  vec3 V=geometryViewDir,r=reflect(-V,normal),h=normalize(eyeSight*r);float out_=smoothstep(-.1,.1,dot(normalize(vHead),h));
  reflectedLight.indirectDiffuse=vec3(0.);
  #ifdef ENVMAP_TYPE_CUBE_UV
  vec3 room;if(eyeRoomIs.x>.5){ // the lamp stands in the picture of the place: the brightest of what the waves show one after another
    vec3 side=normalize(cross(transpose(eyeSight)*vec3(0.,1.,0.),r));room=vec3(0.);for(int i=-3;i<=3;i++){float f=float(i)/3.;room=max(room,eyeRoomAt(normalize(r+side*f*2.*TEAR_WAVES.x),.05+.4*TEAR_WAVES.y+wetSpread)*(1.-.35*f*f));}room*=TEAR_BRIGHT;}else room=mix(.18*getIBLRadiance(V,normal,.1),.6*eyeWall.rgb,eyeBehind(r));
  reflectedLight.indirectSpecular=.7*tearOwn*vThick*vShine*min(eyeFresnel(dot(normal,V)),.35)*mix(.18*whiteColour*getIBLIrradiance(normalize(transpose(eyeSight)*vHead))*RECIPROCAL_PI*lidSky(eyeSide,vHead,1.),room*lidLight(eyeSide,vHead,h,.12),out_);
  #endif
}`)
}

export class Wet{
  constructor(forms,data,uniforms){
    const {about}=data
    this.meshes=[]
    this.levels=[] // for each mesh
    const all=new T.BufferAttribute(data.pink_position,3),out=new T.BufferAttribute(data.pink_normal,3),at=new T.BufferAttribute(data.pink_uv,2),index=new T.BufferAttribute(data.pink_index,1)
    forms.forEach((e,side)=>{
      const own={...uniforms,lidColour:{value:new T.Vector3(...e.skin)}}
      const g=new T.BufferGeometry()
      g.setAttribute('position',all);g.setAttribute('normal',out);g.setAttribute('uv',at);g.setIndex(index)
      const m=new T.MeshPhysicalMaterial({roughness:.22,metalness:0,ior:1.376,side:T.DoubleSide,transparent:true})
      m.defines={...m.defines,USE_UV:''}
      m.onBeforeCompile=underLids(about,side,own,tissue)
      m.customProgramCacheKey=()=>'eye-tissue-58'
      const mesh=new T.Mesh(g,m)
      mesh.name=side?'Eye corners right':'Eye corners left'
      mesh.renderOrder=1 // thins out onto the eyeball, which is drawn before it
      this.meshes.push(mesh)
      this.levels.push(about.pink[side].map((l,i)=>[...l,i?6:1000]))

      // The line of tears along both lids: a quarter of a circle, hollow side out, between the eyeball and the lid's edge.
      const L=[],along=110,across=7
      for(const low of [0,1])for(let i=0;i<=along;i++)for(let j=0;j<=across;j++)L.push(.012+.976*i/along,j/across*Math.PI/2,2*side+low,low?0:-.32)
      const {index:li,levels}=grids(across+1,[[1,[0,1,2,3,4,5,6,7],1000],[2,[0,2,4,7],14],[5,[0,3,7],5]].map(([s,columns,px])=>{const r=every(along+1,s);return {sheets:[r,r.map(i=>i+along+1)],columns,px}}))
      const tg=new T.BufferGeometry(),empty=()=>new T.Float32BufferAttribute(new Float32Array(L.length/4*3),3)
      tg.setAttribute('position',empty());tg.setAttribute('normal',empty());tg.setAttribute('_line',new T.Float32BufferAttribute(L,4));tg.setIndex(li)
      const tm=new T.MeshPhysicalMaterial({color:'#000',roughness:.1,ior:1.336,transparent:true,opacity:.04,depthWrite:false,side:T.DoubleSide,blending:T.CustomBlending,blendSrc:T.OneFactor,blendDst:T.OneMinusSrcAlphaFactor})
      tm.onBeforeCompile=underLids(about,side,own,tears)
      tm.customProgramCacheKey=()=>'eye-tears-34'
      const line=new T.Mesh(tg,tm)
      line.name=side?'Tear line right':'Tear line left'
      line.renderOrder=2
      this.meshes.push(line)
      this.levels.push(levels)
    })
    for(const m of this.meshes){m.frustumCulled=false;m.receiveShadow=!/Tear/.test(m.name)}
  }
  dispose(){for(const m of this.meshes){m.removeFromParent();m.geometry.dispose();m.material.dispose()}}
}
