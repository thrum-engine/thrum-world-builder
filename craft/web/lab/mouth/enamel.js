// What teeth, gums and tongue look like. A tooth is not paint on a shape: light goes in, wanders a millimetre or more and comes out again, so a crown is
// shaded far more evenly than its form, warmer where the dentine lies close under the enamel, and clear and greyish at the biting edge, where there
// is none behind it. On top lies a film of spit, which mirrors the room and gathers in a small rounded seam along the gum.

import * as T from 'three'

// One finer step for a mesh whose points lie on a smooth surface: a new point on every edge, bent out to where the normals at its ends say the surface
// runs. A lamp mirrored in a tooth then has a round edge instead of a corner at every point.
// Colour relative to the pair of central incisors. The fourth byte is the
// anatomical number on new, fitted casts. Legacy files use a shade index.
export function crownTint(tone,about){
  const rgb=new Float32Array(tone.length/4*3),table=about?.enamel_chart
  if(!table)return rgb
  const centre=about.enamel
  for(let i=3,j=0;i<tone.length;i+=4,j+=3){
    const row=table[tone[i]]??centre
    for(let k=0;k<3;k++)rgb[j+k]=row[k]/centre[k]
  }
  return rgb
}

// A held smile or film may only reveal the upper pair. Reuse its
// measurement when the lower pair is hidden. Early casts without a
// chart use the existing conversion from a bared-teeth still.
export function incisors(about,shade){
  const upper=shade?.enamel??about.enamel_film??(about.enamel_chart
    ? about.enamel : about.enamel.map((x,k)=>x*[.70,.61,.55][k]))
  return [upper,shade?.enamel??about.enamel_lower_film??upper]
}

export function finer({position:P,normal:N,index:I,tone:C}){
  const n=P.length/3,made=new Map(),p=[...P],m=[...N],c=[...C],out=[]
  const between=(a,b)=>{
    const key=a<b?a*65536+b:b*65536+a;let k=made.get(key)
    if(k!==undefined)return k
    k=n+made.size;made.set(key,k)
    let d=0,e=0,l=0;const s=[]
    for(let i=0;i<3;i++){const v=P[3*b+i]-P[3*a+i];d+=v*N[3*a+i];e+=v*N[3*b+i]}
    for(let i=0;i<3;i++){p.push((P[3*a+i]+P[3*b+i])/2+(e*N[3*b+i]-d*N[3*a+i])/8);s[i]=N[3*a+i]+N[3*b+i]}
    let v=0,q=0;for(let i=0;i<3;i++){const w=P[3*b+i]-P[3*a+i];v+=w*s[i];q+=w*w}
    for(let i=0;i<3;i++){s[i]-=1.5*v/Math.max(q,1e-12)*(P[3*b+i]-P[3*a+i]);l+=s[i]*s[i]} // the normal in the middle of a curved edge
    for(let i=0;i<3;i++)m.push(s[i]/Math.sqrt(l||1))
    for(let i=0;i<4;i++)c.push((C[4*a+i]+C[4*b+i])/2)
    return k
  }
  for(let i=0;i<I.length;i+=3){const [a,b,d]=[I[i],I[i+1],I[i+2]],x=between(a,b),y=between(b,d),z=between(d,a);out.push(a,x,z,x,b,y,z,y,d,x,y,z)}
  return {position:new Float32Array(p),normal:new Float32Array(m),index:new Uint32Array(out),tone:new Uint8Array(c)}
}

// A gum's colour over that of a middle tooth: read in a film of a held smile within a millimetre of the necks (teeth_side.py), where gum and tooth stand in the same light. The share of red is
// what gums have in people; that the gum there gets less light than the tooth is the lip's doing (cave.js). Without such a film these are used.
export const GUM=[.80,.48,.49]

// How a tooth's colour goes from gum to edge, over that of a middle tooth at half its height, each read in the same film: at the gum, at the biting edge, a canine, and where two teeth meet.
export const SHADE={neck:[.96,.82,.80],edge:[.93,.885,.90],canine:[.95,.90,.83],between:[1.,.96,.975]}

export const enamel={
  uniforms:data=>({toothAxis:{value:new T.Vector2(...data.about.axis)},...Object.fromEntries(Object.entries(SHADE).map(([k,v])=>['tooth_'+k,{value:new T.Vector3(...(data.shade?.[k]??v))}]))}),
  // tone: how surely tooth and not gum; 0 at the neck to 1 at the biting edge, and on gum how far from the crown, 1 for five millimetres; how open the place is; how yellow this tooth is
  colour:`{
  float hard=vTone.x,t=vTone.y,w=vTone.w;vec3 q=vRest*1000.;
  float streak=soft(vec3(q.x*1.6,q.y*.22,q.z*1.6)),cloud=soft(q*.55+7.),speck=soft(q*2.6+3.);
  vec3 shade=vEnamel.g>0.?vEnamel:mix(vec3(1.),tooth_canine,smoothstep(.60,.74,w));
  vec3 body=enamel*shade*mix(tooth_between,vec3(1.),vTone.z);
  body*=mix(tooth_neck,vec3(1.),smoothstep(.0,.22,t));                                        // thin enamel over the root, with the gum's pink in it
  body*=mix(vec3(1.),vec3(.99,.965,.92),(1.-cloud)*.7)*(.98+.04*streak);                     // dentine under it, thicker here and thinner there
  float edge=smoothstep(.86,.99,t+.05*(streak-.5));
  body=mix(body,body*vec3(.74,.69,.69),.25*edge)*(1.+.12*smoothstep(.97,1.,t));               // a millimetre at the biting edge is a little clear, with its bright rim
  body*=mix(vec3(1.),tooth_edge,smoothstep(.45,.85,t));                                        // a crown is fullest at mid height; below that it thins out, and the dark behind it comes through
  float vein=soft(vec3(q.x*.8,q.y*.35,q.z*.8)+31.);
  vec3 pink=gum*mix(.92,1.08,.55*speck+.45*vein)*mix(vec3(.98,1.20,1.18),vec3(1.),smoothstep(.0,.14,t))*mix(vec3(1.),vec3(.82,.74,.78),smoothstep(.16,.5,t)); // pale at its thin edge, pink between the teeth, deeper towards the lip, as in the film
  diffuseColor.rgb=mix(pink,body,smoothstep(.12,.88,hard));
}`,
  // Light spreads between the face of a crown and its flanks. On the
  // inside the fitted surface is authoritative. Reversing the radial
  // normal there made every cusp turn black at grazing incidence.
  form:`{
  vec3 o=normalize(vec3(vRest.x-toothAxis.x,0.,vRest.z-toothAxis.y));
  #ifdef LOWER_ARCH
    o=mouthTurn*o;
  #endif
  vec3 v=normalize(o*mouthSide);
  float hard=smoothstep(.35,.65,vTone.x);
  float front=max(0.,2.*smoothstep(-.35,.15,dot(normal,v))-1.);
  mouthSoft=.62*hard*front;
  normal=normalize(mix(normal,v,mouthSoft));
  mouthArch=o;
}`,
  // The film: slightly uneven, and climbing a little where tooth meets gum.
  film:`vec3 clearcoatNormal=nonPerturbedNormal;
{
  vec3 q=vRest*1000.;float hard=vTone.x,px=length(fwidth(q));
  vec3 wave=vec3(soft(q*.8),soft(q*.8+19.),soft(q*.8+43.))-.5,fine=vec3(soft(q*vec3(3.,9.,3.)),soft(q*vec3(3.,9.,3.)+17.),soft(q*vec3(3.,9.,3.)+37.))-.5;
  clearcoatNormal+=(mix(.30,.085,smoothstep(.35,.65,hard))*wave+mix(.10,.05,smoothstep(.35,.65,hard))*(1.-smoothstep(.08,.3,px))*fine)*mouthSide; // gum is stippled, so its wet lights are many small ones
  float h=.07*exp(-pow((hard-.52)/.24,2.));vec3 sx=dFdx(-vViewPosition)*1000.,sy=dFdy(-vViewPosition)*1000.,r1=cross(sy,nonPerturbedNormal),r2=cross(nonPerturbedNormal,sx);float det=dot(sx,r1);
  vec3 g=sign(det)*(dFdx(h)*r1+dFdy(h)*r2)/max(abs(det),1e-9);clearcoatNormal-=g*min(1.,.9/max(length(g),1e-4))*(1.-smoothstep(.12,.4,px));
  clearcoatNormal=normalize(clearcoatNormal);
}`,
  gloss:`{float hard=smoothstep(.35,.65,vTone.x);material.clearcoat*=mix(.9,1.,hard);material.clearcoatRoughness=mix(.2,material.clearcoatRoughness,hard);}`
}

// A tongue is a muscle under a pale, furry coat: thousands of blunt hairs a third of a millimetre apart, with red dots between them that show at the
// tip and along the sides, where the coat is thin. Spit lies on all of it, so every little dome has a glint of its own.
export const tongue={
  uniforms:data=>({tongueAt:{value:new T.Vector3(data.about.axis[0],...data.about.tongue.ends)}}),
  pars:`uniform vec3 tongueAt;vec3 tongueFilm;
const mat3 askew=mat3(.36,.48,-.8,-.8,.6,0.,.48,.64,.6);
vec3 rise(vec3 q){const vec2 e=vec2(.22,0.);return vec3(soft(q+e.xyy)-soft(q-e.xyy),soft(q+e.yxy)-soft(q-e.yxy),soft(q+e.yyx)-soft(q-e.yyx))/(2.*e.x);}
`,
  colour:`{
  vec3 q=vRest*1000.;float t=clamp((vRest.z-tongueAt.y)/(tongueAt.z-tongueAt.y),0.,1.),x=q.x-tongueAt.x*1000.,up=smoothstep(.2,.75,vMouthNormal.y),px=length(fwidth(q));
  float coat=.5*up*(1.-smoothstep(.55,.98,t))*(1.-smoothstep(6.,15.,abs(x)))*(.55+.45*soft(q*.45+5.));
  vec3 c=flesh*mix(vec3(1.05,.92,.90),vec3(1.06,1.,1.),up);
  c=mix(c,vec3(.52,.30,.285),.62*coat);
  vec2 g=q.xz/1.55,i=floor(g),f=fract(g);float dot_=9.;
  for(int k=0;k<4;k++){vec2 o=vec2(k&1,k>>1)-step(f,vec2(.5));vec2 r=vec2(grain(vec3(i+o,3.)),grain(vec3(i+o,8.)))*.7+.15;dot_=min(dot_,length(o+r-f));}
  c=mix(c,flesh*vec3(1.08,.66,.66),.55*up*(1.-coat)*smoothstep(.55,.75,t+.02*abs(x))*(1.-smoothstep(.13,.24,dot_))*(1.-smoothstep(.25,.7,px)));
  c*=1.-.13*up*exp(-x*x/5.)*smoothstep(.06,.25,t)*(1.-smoothstep(.80,.97,t));
  c*=mix(1.,.93+.14*soft(q*3.7),1.-smoothstep(.12,.4,px))*(.93+.14*soft(q*.7+11.));
  diffuseColor.rgb=c;
}`,
  form:`{
  vec3 q=vRest*1000.;float px=length(fwidth(q)),near=1.-smoothstep(.07,.30,px),up=smoothstep(.05,.6,vMouthNormal.y);
  vec3 g=.60*rise(q*2.1)+.45*askew*rise(q*askew*3.7)*(1.-smoothstep(.08,.24,px));
  float lump=smoothstep(.40,.80,soft(q*1.15+11.));vec3 dome=rise(q*1.15+11.)*lump*(1.-lump)*4.; // drops of spit round the larger domes, each with a glint of its own
  tongueFilm=normalize(nonPerturbedNormal-(near*(mix(.25,1.,up)*1.05*g+1.3*dome)+.10*rise(q*.35))*mouthSide);
  vec3 seen_=normalize(vViewPosition);tongueFilm=normalize(tongueFilm+seen_*max(0.,.35-dot(tongueFilm,seen_))); // a film that turned away from the eye would leave a black hole
  normal=normalize(normal-(.07*near*mix(.25,1.,up)*g+.10*rise(q*.35))*mouthSide);
}`,
  film:'vec3 clearcoatNormal=tongueFilm; // spit follows the little domes, so highlights break up'
}
