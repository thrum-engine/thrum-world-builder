// A plain painted suit, so that no page shows an unclothed figure. Its hems are measured from this body's own joints and skin weights:
// sleeveless, up to the base of the neck and a third of the way down the thigh. Under real clothes its paint stays, 2 cm inside the hems,
// because people pull at clothes.
// Characters with base underwear of their own (basewear.py) need none of that: here it only gets its colour, and suitKept holds it on.
import {softShadowWhere} from './shadow.js'

export const SUIT_PARS='uniform float suit,suitCut,suitKept;varying float vSuit;varying vec3 vStageRest;'
// The cloth stands a little off the skin, which gives the hem an edge. Cut to size (suit() in playground.py) it also spans the hollows of the body.
export const SUIT_MOVE=`vSuit=own.y;vStageRest=position;
  if(suit>0.&&suitKept<.5&&own.y>-.003){
    if(suitCut>.5){transformed+=turn*texelFetch(stageCloth,cell,0).xyz*suit;bend+=turn*texelFetch(stageCloth,cell+ivec2(STAGE_SIDE,0),0).xyz*suit*smoothstep(0.,.004,own.y);}
    else transformed+=facing*.0014*suit*smoothstep(0.,.004,own.y);
  }`

// Metres inside the nearest hem, per vertex; below zero is bare skin.
export function hems({position,skinIndex,skinWeight},names,pivots){
  const n=position.length/3,out=new Float32Array(n),at=k=>pivots[names.indexOf(k)]
  const arm=names.map(k=>/(Arm|ForeArm|Hand)/.test(k)),neck=names.map(k=>/(Neck|Head|Eye|Jaw)/.test(k)),leg=names.map(k=>/(UpLeg|Leg|Foot|Toe)/.test(k))
  const thigh=['Left','Right'].map(s=>{const a=at(s+'UpLeg'),b=at(s+'Leg'),d=[b[0]-a[0],b[1]-a[1],b[2]-a[2]],l=Math.hypot(...d);return {a,d:d.map(v=>v/l),l}})
  const nape=at('Neck')
  for(let v=0;v<n;v++){
    let A=0,N=0,L=0
    for(let k=4*v;k<4*v+4;k++){const j=skinIndex[k],w=skinWeight[k];if(arm[j])A+=w;if(neck[j])N+=w;if(leg[j])L+=w}
    const x=position[3*v],y=position[3*v+1],z=position[3*v+2]
    let s=Math.min((.42-A)*.12,(.3-N)*.1)
    // A round neckline: a ball around the base of the neck is left bare.
    s=Math.min(s,Math.hypot(x-nape[0],(y-nape[1])*.95,z-nape[2])-.088)
    if(L>.02||y<thigh[0].a[1]){
      const g=x>0===thigh[0].a[0]>0?thigh[0]:thigh[1],t=(x-g.a[0])*g.d[0]+(y-g.a[1])*g.d[1]+(z-g.a[2])*g.d[2]
      s=Math.min(s,.36*g.l-t)
    }
    out[v]=s
  }
  return out
}

// Nobody may ever be shown without it. True if every place that belongs to the trunk, from 13 cm below the base of the neck down, lies inside the hems.
export function covers(inside,{position,skinIndex,skinWeight},names,pivots){
  if(inside?.length!==position.length/3)return false
  const trunk=names.map(k=>/^(Hips|Spine\d?)$/.test(k)),top=pivots[names.indexOf('Neck')][1]-.13
  let seen=0
  for(let v=0;v<inside.length;v++){
    if(position[3*v+1]>top)continue
    let w=0
    for(let k=4*v;k<4*v+4;k++)if(trunk[skinIndex[k]])w+=skinWeight[k]
    if(w<.6)continue
    seen++
    if(!(inside[v]>0))return false
  }
  return seen>1000
}

// The last resort, for a body on which the hems come out wrong: everything but head, hands and feet.
export function wrap({position,skinIndex,skinWeight},names){
  const bare=names.map(k=>/(Neck|Head|Eye|Jaw|Hand|Foot|Toe)/.test(k)),out=new Float32Array(position.length/3)
  for(let v=0;v<out.length;v++){let w=0;for(let k=4*v;k<4*v+4;k++)if(bare[skinIndex[k]])w+=skinWeight[k];out[v]=(.5-w)*.1}
  return out
}

// Fine ribbed knit, measured in the resting body. It goes in after everything that colours the skin.
export const suitEdit=uniforms=>s=>{
  s.uniforms.suit=uniforms.suit
  s.uniforms.suitKept=uniforms.suitKept
  s.uniforms.suitTop=uniforms.suitTop
  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
uniform float suit,suitKept,suitTop;varying float vSuit;varying vec3 vStageRest;float cloth=0.;
// Area of this pixel on the positive side of a straight edge. Projecting
// a square onto the hem normal gives a trapezoid, or a box for an axis-aligned hem.
float suitCoverage(float d, vec2 span){
  float a=max(max(span.x,span.y),1e-7), b=min(span.x,span.y);
  float end=max(.5*(a+b)-abs(d),0.), ramp=min(end,b);
  float tail=(end-ramp+.5*ramp*ramp/max(b,1e-7))/a;
  return d<0.?tail:1.-tail;
}`)
    .replace('#include <color_fragment>',`vec2 hemSpan=abs(vec2(dFdx(vSuit),dFdy(vSuit)));
float knitPhase=dot(vStageRest.xz,vec2(3800.,1500.));
vec2 knitSpan=abs(vec2(dFdx(knitPhase),dFdy(knitPhase)));
float knitFocus=1.-smoothstep(.0004,.0012,length(fwidth(vStageRest)));
cloth=max(max(suit,suitKept)*suitCoverage(vSuit,hemSpan),smoothstep(.019,.021,vSuit))*(1.-smoothstep(-.0015,.0015,vStageRest.y-suitTop)); // suitTop: a dress may leave the shoulders bare (stage.shoulders)
if(cloth>0.){
  // Integrate both sides of the thread even when it is narrower than one pixel.
  float band=suitCoverage(.008-vSuit,hemSpan);
  float thread=suitCoverage(vSuit-.0074,hemSpan)-suitCoverage(vSuit-.0086,hemSpan);
  float rib=.5+.5*sin(knitPhase)*(1.-smoothstep(1.5707963,3.1415927,max(knitSpan.x,knitSpan.y)));
  vec3 yarn=mix(vec3(.043,.047,.055),vec3(.235,.228,.220),suitKept)*(1.+.35*band*(1.-.75*suitKept))*mix(1.,.72+.4*rib,knitFocus*(1.-band));
  yarn*=1.-.45*thread;
  diffuseColor.rgb=mix(diffuseColor.rgb,yarn,cloth);
}
#include <color_fragment>`)
    .replace('#include <metalnessmap_fragment>',`roughnessFactor=mix(roughnessFactor,.92,cloth);
#include <metalnessmap_fragment>`)
    // Cloth hides what the skin's fine relief shows.
    .replace('#include <clearcoat_normal_fragment_begin>',`normal=normalize(mix(normal,nonPerturbedNormal,cloth));
#include <clearcoat_normal_fragment_begin>`)
  s.fragmentShader=softShadowWhere(s.fragmentShader,'cloth+abs(dFdx(cloth))+abs(dFdy(cloth))>0.') // the shade of hair and chin on cloth is as wide as on the skin beside it
}
