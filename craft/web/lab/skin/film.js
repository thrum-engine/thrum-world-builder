// The film curve everything is shown through: that of the camera our people's photographs come from. thrum_pipeline/sculpt/joint/film.py is the same curve for the tools
// that read those photographs; change both or neither (tests/test_joint_film.py holds them together).
// Every colour goes through it by itself, as in a camera. That is most of what makes skin look photographed: where it is brightly lit red is squeezed before green and blue,
// so it goes pale, and in the shade it keeps more and more of its colour. A curve that leaves hues alone gives the same orange in light and shade, as a painted doll has.
// Measured on 1,800 freckles in five pictures: a freckle takes the same share of light from every lamp, so how much darker it is shown at each brightness is the slope there.
// Why not three.js's own: AgX takes about 40% of the colour out of light skin, Neutral up to 4% off every picture to cancel reflections, and on very dark skin reflection
// is most of what there is to see.
// Call `camera` before the first picture is drawn, then set renderer.toneMapping to what it returns.

const A=.70,B=.727,P=.70 // shown = exp(A - B light^-P); middle grey, .18, is shown as it is
const TOE=.1,STEEP=2.1 // darker than this it goes on as a plain power
const SOFT=.9 // lighter than this it rolls off, and only a wall in full light becomes white
const MOST=Math.exp(A),ROLL=(MOST-SOFT)/(1-SOFT),LOW=((A-Math.log(TOE))/B)**(-1/P)

const asked=new URLSearchParams(globalThis.location?.search??''),old=asked.get('film')==='old' // ?film=old: the curve before 30 December 2026, 1.35 all the way and hues kept

const f=x=>x.toFixed(6),GLSL=old?`vec3 CustomToneMapping(vec3 c){
  c=.18*pow(max(c*toneMappingExposure,vec3(0.))/.18,vec3(1.35));
  float p=max(c.r,max(c.g,c.b)),s=.7;
  if(p<s)return c;
  float d=1.-s,q=1.-d*d/(p+d-s);
  return mix(c*(q/p),vec3(q),1.-1./(.15*(p-q)+1.));
}`:`vec3 CustomToneMapping(vec3 c){
  c=max(c*toneMappingExposure,vec3(1e-6));
  vec3 y=mix(${f(TOE)}*pow(c/${f(LOW)},vec3(${f(STEEP)})),exp(${f(A)}-${f(B)}*pow(c,vec3(-${f(P)}))),step(${f(LOW)},c));
  return mix(y,1.-${f(1-SOFT)}*pow(clamp((${f(MOST)}-y)/${f(MOST-SOFT)},1e-6,1.),vec3(${f(ROLL)})),step(${f(SOFT)},y));
}`

export function camera(T){
  const at='vec3 CustomToneMapping( vec3 color ) { return color; }',chunk=T.ShaderChunk.tonemapping_pars_fragment
  if(chunk.includes(at))T.ShaderChunk.tonemapping_pars_fragment=chunk.replace(at,GLSL)
  return T.CustomToneMapping
}

// How bright a picture shows this much light, and how much light it was that a picture shows as this: [red, green, blue], linear numbers, 1 is white.
// Only amounts of light say what share of it something keeps or lets through.
export function shown(c){
  const e=c.map(v=>Math.max(v,1e-9))
  if(old){const y=e.map(v=>.18*(v/.18)**1.35),p=Math.max(...y);if(p<.7)return y;const q=1-.09/(p-.4),k=1-1/(.15*(p-q)+1);return y.map(v=>v*q/p*(1-k)+q*k)}
  return e.map(v=>{const y=v<LOW?TOE*(v/LOW)**STEEP:Math.exp(A-B*v**-P);return y<SOFT?y:1-(1-SOFT)*Math.max(0,(MOST-y)/(MOST-SOFT))**ROLL})
}
export function unfilm(c,most=.9925){
  if(old){const q=Math.max(...c,1e-6),p=q<.7?q:.09/Math.max(1-q,.02)+.4;return c.map(v=>.18*(Math.max(v,1e-5)*p/q/.18)**(1/1.35))}
  return c.map(v=>{const q=Math.min(Math.max(v,1e-7),most),y=q<SOFT?q:MOST-(MOST-SOFT)*((1-q)/(1-SOFT))**(1/ROLL);return y<TOE?LOW*(y/TOE)**(1/STEEP):((A-Math.log(y))/B)**(-1/P)})
}
