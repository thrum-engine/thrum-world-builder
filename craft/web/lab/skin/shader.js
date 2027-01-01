// The skin's shader in three versions that share one vertex chain, so whatever bends the body bends all three:
//   show    the picture
//   posed   where every point of the skin is this frame, for the passes in maps.js
//   light   how much light arrives at each point of the skin, drawn into the texture layout, where it can be blurred the way skin blurs it
// Numbers that say how skin behaves come from model.json and shared.json, which thrum_pipeline/sculpt/joint/skin.py works out.

export const SKY=512,CLOSE=.17,ROUGH=.5 // side of the soft light's map; a pixel that shows less than this many millimetres of skin is close up; roughness everybody else sees and may change, which scales the skin's own
// Each light map holds two pictures side by side: the part of the body that is looked at, finely, and to the right of it, past a gap, the whole body.
// Where the first one ends the second carries on, so that no skin in the picture is lit by other rules than the skin beside it.
export const WHOLE={light:512,lightGap:64,sky:256,skyGap:32}
export const SKY_WAY=SKY+8,SKY_HIGH=SKY_WAY+SKY // graphics cards give a shader 16 pictures and everybody wants some, so what can share one does
export const THIN={side:512,gap:4,high:568,mirror:80} // mirror: how far right of the colours three's own table of 16 x 16 lies, that says how much a rough surface mirrors
export const SLOPE=.1,SPREAD=.5 // the face's own relief: the steepest step from texel to texel that its picture holds, in mm; and the most that slopes and roughness together can come to, as the square of a roughness
// How much of the shine comes from the tight film of oil and how much from the broad dry surface under it, of lamps and of all that is bright round about. Together the four would be 1 each if skin
// mirrored as glass does: .38 tight, .62 broad. Five portraits taken apart into skin and shine by colour (workspace/studies/skin/tools/shine_amount.py) show a lamp's reflection nearly that
// strong, in the same small places as ours, and next to nothing of the room's. These are three quarters of it: more than hers lies on a face like a film of milk. Wet skin and lips do mirror
// as a film of water does.
export const SHINE=[.42,.30,.11,.07],WET=[.38,.62,.38,.62]
const CREST=1.2 // how much more a plate shines than the groove beside it
const PLATE=.08,LEAN=.12 // below the pores the surface is made of little plates: their size in mm, and how far they lean out of the plane, as a slope, where pores are large

const f=(x,n=5)=>{const s=Number(x).toFixed(n);return `(${s.includes('.')?s:s+'.'})`} // in brackets, because a measured number may be negative and stand after a minus
const v3=a=>`vec3(${a.map(x=>f(x)).join(',')})`
const v4=a=>`vec4(${a.map(x=>f(x)).join(',')})`
const add=(...r)=>r[0].map((_,i)=>r.reduce((s,q)=>s+q[i],0))

const vertexPars=`
attribute vec4 _flesh_node;attribute vec4 _flesh_weight;
uniform sampler2D fleshShift;uniform float fleshWidth,fleshOn;uniform vec4 skinWindow;
varying vec3 vRest;varying vec2 vSkinUv;varying vec3 vSkinWorld;
vec3 fleshAt(float i){float x=mod(i,fleshWidth);return texelFetch(fleshShift,ivec2(int(x),int((i-x)/fleshWidth+.5)),0).xyz;}`

const flesh=`
vRest=position;vSkinUv=uv;
#ifdef USE_SKINNING
if(fleshOn>.5){vec4 w=_flesh_weight;
  if(w.x+w.y+w.z+w.w>.5)transformed+=fleshAt(_flesh_node.x)*w.x+fleshAt(_flesh_node.y)*w.y+fleshAt(_flesh_node.z)*w.z+fleshAt(_flesh_node.w)*w.w;}
#endif`

// What every version knows about a point: its pigment and the colour that follows from it.
const pigment=`
varying vec3 vRest;varying vec2 vSkinUv;varying vec3 vSkinWorld;
uniform mediump sampler2DArray skinPigment;uniform sampler2D skinThin;uniform vec4 skinWindow; // skinThin: how thick the body is and where it comes out on the other side; below that, in the same picture, the colours of skin
uniform vec3 skinOwn;             // what sets this person's colour apart from what melanin and blood alone would give
uniform vec4 skinMarks;           // freckles and moles: the first layer that holds them, how dense the densest are, into how many squares a side their map is cut; and the melanin of the darkest, for skins baked before freckles had a colour of their own
uniform vec4 skinPane[3];uniform vec3 skinPaneTo[3];uniform float skinHigh; // eyes and mouth have a finer picture below the large one: where they are; where that begins and how many times finer it is; how much of the height is the large one
uniform sampler2D skinClose;      // the relief of the head, finer than all other maps: the same window
uniform vec4 skinFace;            // where the finer map of the face lies in the layout: left, top, side; and whether there is one: above 1.5 with light of its own, from 1.6 to 2 how much of its relief that light sees
uniform vec3 skinHair,skinLip;    // how fast this person's freckles take red, green and blue, or their painted brow hairs if they have no freckles; and what sets their lips apart
uniform vec4 skinDial;   // melanin added, how much skin of this tone is mottled, relief, shine
uniform float skinGrain; // how uneven this person's pigment is where one could just not call it freckles
uniform vec2 skinPalm;   // what palms and soles have less of melanin: this person's, and how much more that is on the other
uniform vec4 skinMouth;  // and how much melanin and blood their lips have beyond that; the blood in this person's skin, and one over how much more their lips have
uniform vec4 skinTone;   // somebody else's skin on this body: this person's own melanin, how much of its pattern to keep, melanin added, blood added
uniform vec4 skinMore;   // reach of light, painted brows, blush, fuzz
uniform vec4 skinPress[2];uniform float skinPale[2]; // where something presses (resting point, reach) and how much blood it drives out
uniform mediump sampler2DArray skinShared;
#define SKIN_CLOTH 0.
vec4 skinThick(vec2 uv){return texture(skinThin,vec2(uv.x,uv.y*${f(THIN.side/THIN.high,6)}));}
vec3 skinCell(vec2 q){return texture(skinThin,(q+vec2(.5,${f(THIN.side+THIN.gap+.5,1)}))/vec2(${f(THIN.side,1)},${f(THIN.high,1)})).rgb;}
vec2 skinMirror(vec2 q){return texture(skinThin,(clamp(q*16.,.5,15.5)+vec2(${f(THIN.mirror,1)},${f(THIN.side+THIN.gap,1)}))/vec2(${f(THIN.side,1)},${f(THIN.high,1)})).rg;}
vec3 skinColour(vec2 q){q=clamp(q,0.,1.);return skinCell(q*vec2(63.,47.));}
uniform float skinFairRange,skinRosyRange;uniform float skinClean; // the last: 1 where the maps were made without lashes and brows, so that lids can be read from them as they are
float skinDeep=128./255.,skinInFace=0.,skinRed=0.,skinHas=0.,skinFair=0.,skinRosy=0.,skinEdge=0.; // how far this is lip by the shared map; relief of one's own; whether this is in the close-up of the face; how surely it is lip; how far this place brings all of its fine relief itself
float skinOf(vec4 m,float k){return k<.5?m.r:k<1.5?m.g:k<2.5?m.b:m.a;}
vec4 skinRead(){
  vec2 ux=dFdx(vSkinUv),uy=dFdy(vSkinUv);
  vec4 p;
  #ifdef SKIN_NEAR
    vec2 q=(vSkinUv-skinFace.xy)/skinFace.z;
    if(skinFace.w>0.&&all(greaterThan(q,vec2(.002)))&&all(lessThan(q,vec2(.998)))){
      skinInFace=1.;p=textureGrad(skinPigment,vec3(q,1.),ux/skinFace.z,uy/skinFace.z);
      if(skinMarks.w>0.)return p; // an older map, which has its freckles in it
      #ifdef SKIN_FINE
        skinHas=p.b;p.b=0.;
      #endif
    }else
  #endif
  {p=textureGrad(skinPigment,vec3(vSkinUv,0.),ux,uy);skinRosy=(p.a*255.-128.)/127.*skinRosyRange;p.a=128./255.;}
  if(skinFairRange>0.){ // how much lighter or darker the skin is than its pigments alone would make it
    vec4 far=skinInFace>.5?textureGrad(skinPigment,vec3(vSkinUv,0.),ux,uy):p;
    skinFair=(far.b-128./255.)*skinFairRange;if(skinInFace>.5)skinRosy=(far.a*255.-128.)/127.*skinRosyRange;
    if(skinInFace<.5)p.b=0.;
  }
  if(skinMarks.x>0.){ // a map finer than the others, one square of the layout in each colour of each layer
    float n=skinMarks.z;vec2 h=vSkinUv*n,c=min(floor(h),n-1.);float i=c.y*n+c.x,l=floor(i/4.),k=i-4.*l;
    float s=skinOf(textureGrad(skinPigment,vec3(h-c,skinMarks.x+l),ux*n,uy*n),k);
    p.b+=skinMarks.y*s;p.r+=skinMarks.w*s;
  }
  return p;
}
//living pars
vec3 skinPigments(vec4 s0,vec4 s1){
  skinEdge=s1.g;
  vec4 p4=skinRead();vec3 p=p4.rgb;skinDeep=p4.a;
  float mid=skinTone.x+skinPalm.x*s0.a; // palms and soles stay pale on everybody
  p.x=mid+(p.x-mid)*skinTone.y+(skinTone.z+skinPalm.y*s0.a+skinDial.x)*(1.-s1.b);
  p.y+=skinTone.w+skinMore.z*s1.a*.2;
  // The shared outline of the lips is coarse. For somebody else's lips, this person's own redness says where they end.
  skinRed=s1.g;if(skinMouth.w>0.)skinRed*=smoothstep(.2,.8,(p4.g-skinMouth.z)*skinMouth.w);
  p.xy+=skinMouth.xy*skinRed*(1.-s1.b);
  #ifndef LIVING
  for(int i=0;i<2;i++)if(skinPress[i].w>0.){
    // Pressed skin pales at once and fills again from the rim; just outside, the blood that was pushed away gathers.
    float d=length(vRest-skinPress[i].xyz)/skinPress[i].w;
    p.y-=skinPale[i]*(.34*smoothstep(1.,.35,d)-.07*exp(-(d-1.25)*(d-1.25)*14.));
  }
  #endif
  //living blood
  return p;
}
vec3 skinPaint(vec3 q,float lip){vec3 c=skinColour(q.xy)*skinOwn*exp(-q.z*1.5*skinMore.y*skinHair+skinLip*lip+skinFair+vec3(0.,0.,skinRosy));
  //living paint
  return c;}`

// Light falling on a surface from all around, by the way it faces: as smooth as it is, nine numbers hold it. Twice: from every direction the finer of the
// two maps counts, and from the half of them that the whole body's does with. Their quotient takes out what the choice of directions does to the light.
const sphere=`
uniform vec4 skinLamp; // lamps: sine of half the angle they fill, 0 where they are as good as points; and how many metres the main one's shadow picture is across and through
// Light on a surface that turns away from a lamp: a wide one goes down behind the horizon little by little.
float skinFall(float c){float s=skinLamp.x;return c>=s?c:c<=-s?0.:(c+s)*(c+s)/(4.*s);}
uniform vec3 skinRound[9],skinHalf[9];
vec3 skinNine(const in vec3 r[9],vec3 n){return max(vec3(0.),r[0]+r[1]*n.y+r[2]*n.z+r[3]*n.x+r[4]*n.x*n.y+r[5]*n.y*n.z+r[6]*(3.*n.z*n.z-1.)+r[7]*n.x*n.z+r[8]*(n.x*n.x-n.y*n.y));}
vec3 skinSphere(const in vec3 facing){return skinNine(skinRound,inverseTransformDirection(facing,viewMatrix));}
vec3 skinEven(const in vec3 facing){vec3 n=inverseTransformDirection(facing,viewMatrix),a=skinNine(skinRound,n),b=skinNine(skinHalf,n);return clamp((a+1e-4)/(b+1e-4),.6,1.6);}
`

const showPars=k=>`${sphere}uniform sampler2D skinGlow,skinSky,skinSeen;uniform highp sampler3D skinMicro;uniform float skinReady,skinSize,skinRough,skinLook; // whether there are light maps yet; how many texels a side of the lamps' one has; how deep this person's lines and pores are, 1 being ordinary; how fine a pixel has to be, in mm, to look at them three times
uniform vec4 restTip;uniform float restDim;uniform float skinShut;           // 1 while the lips touch
uniform float skinBehind;         // how much of the light behind her reaches the backs of her ears: hair that lies there keeps it from them
uniform vec4 skinLobes;           // see SHINE
float skinGleam=1.,skinBend=0.,skinFlat=0.; // how much of the relief the shine follows; what relief does to the light of all lamps, as on a surface that lets none in, and that light without it
vec3 skinLine=vec3(0.),skinLeant=vec3(0.),skinSmooth=vec3(0.);         // light on the skin as it would fall without its fine relief
float skinShade=0.;                   // how much more or less light comes out here than round about, natural log
float skinByLight=0.;                 // whether this person's map says how deep every place counts for light; older ones only have the relief
vec4 skinFilm;                    // the same at this very place, which may be wet
vec3 skinN0,skinN1,skinG,skinP=vec3(0.),skinRest=vec3(0.),skinPlain,skinNear=vec3(0.),skinHere=vec3(0.),skinWrap=vec3(0.),skinShine=vec3(0.),skinHaze=vec3(0.);
vec3 skinAlbedo;float skinTan=0.,skinFlush=0.,skinTight,skinBroad,skinGloss,skinFuzz,skinHole=1.,skinCave=1.,skinCrest=1.,skinCalm=0.,skinGroove=1.; // skinGroove is for others: light that a place loses in the corner it lies in
const vec3 SKIN_NOOK=vec3(.45,1.12,1.5); // light that finds its way out of a pore or a groove has met skin more often than other light, so it is not greyer but redder
// Share of the light that comes out again within a fifth, a third, and about one, one and a half and three millimetres of where it went in.
const vec3 skinA=${v3(k.a)},skinB=${v3(k.b)},skinC=${v3(k.c)},skinD=${v3(k.d)},skinE=${v3(k.e)};

// Smooth enlargement of a light map: four fetches make a cubic spline. at: in texels of the finest level.
vec4 skinSoft(sampler2D map,vec2 at,vec2 size,float lod){
  float s=exp2(lod);vec2 p=at/s-.5,i=floor(p),t=p-i,o=1.-t;
  vec2 w0=o*o*o/6.,w1=(4.-6.*t*t+3.*t*t*t)/6.,w3=t*t*t/6.,g0=w0+w1,g1=1.-g0;
  vec2 a=(i-.5+w1/g0)*s/size,b=(i+1.5+w3/g1)*s/size;
  return g0.y*(g0.x*textureLod(map,a,lod)+g1.x*textureLod(map,vec2(b.x,a.y),lod))+g1.y*(g0.x*textureLod(map,vec2(a.x,b.y),lod)+g1.x*textureLod(map,b,lod));
}
// Light arriving around here, averaged over a disc of this width in millimetres. .a says whether the light map covers the place.
// 1 within the fine part, 0 where only the whole body's map is left. The layout holds head, arms, trunk and legs in its four quarters, side by side. A window that reaches over a little into the next
// quarter says nothing about what lies there: the top of a thigh was lit by the edge of the arm's map, and a line ran across it.
float skinInside(vec2 q){if(skinWindow.z>.999)return 1.;vec2 own=floor(2.*(skinWindow.xy+.5*skinWindow.zw)),here=floor(2.*clamp(skinWindow.xy+q*skinWindow.zw,0.,.9999));return own==here?smoothstep(0.,.05,min(min(q.x,q.y),1.-max(q.x,q.y))):0.;}
vec4 skinAround(vec2 uv,float wide,float mmPerUv){
  vec2 q=(uv-skinWindow.xy)/skinWindow.zw,size=vec2(skinSize+${f(WHOLE.lightGap+WHOLE.light,1)},max(skinSize,${f(WHOLE.light,1)}));float in_=skinInside(q),reach=wide*skinMore.x/.6455/max(mmPerUv,1.);vec4 c=vec4(0.);
  if(in_>0.)c=in_*skinSoft(skinGlow,q*skinSize,size,max(0.,log2(reach*skinSize/skinWindow.z)));
  if(in_<1.)c+=(1.-in_)*skinSoft(skinGlow,vec2(skinSize+${f(WHOLE.lightGap,1)},0.)+uv*${f(WHOLE.light,1)},size,max(0.,log2(reach*${f(WHOLE.light,1)})));
  return vec4(c.rgb/max(c.a,1e-4),c.a);
}
float skinVisible(vec2 uv){ // how much of the main lamp shows from here, past everything that stands before it
  vec2 q=(uv-skinWindow.xy)/skinWindow.zw,size=vec2(skinSize+${f(WHOLE.lightGap+WHOLE.light,1)},max(skinSize,${f(WHOLE.light,1)})),v=vec2(0.);float in_=skinInside(q);
  if(in_>0.)v=in_*skinSoft(skinSeen,q*skinSize,size,0.).rg;
  if(in_<1.)v+=(1.-in_)*skinSoft(skinSeen,vec2(skinSize+${f(WHOLE.lightGap,1)},0.)+uv*${f(WHOLE.light,1)},size,0.).rg;
  return v.g>.02?v.r/v.g:1.;
}
// How much of the light from around a direction gets here past nose, chin and cheek, by where all of it comes from that does.
float skinClear(vec4 whence,vec3 way,const in vec3 all[9]){return (.25*whence.a+.5*dot(whence.xyz,way))/max(dot(all[0]+all[1]*way.y+all[2]*way.z+all[3]*way.x,vec3(.33)),1e-4);}
// How much more or less of the room's light skin gets that faces m instead of n. Light that stands above the horizon falls on a slightly tilted patch by the cosine, so all that is needed is
// where the light that gets here comes from (whence, past nose, chin and cheek); without a map, how it comes from all around.
float skinLean(vec3 whence,vec3 n,vec3 m,float have){
  const vec3 Y=vec3(.33);vec3 u=inverseTransformDirection(n,viewMatrix),v=inverseTransformDirection(m,viewMatrix);
  float c=dot(u,v),near=1.+dot(whence,v-c*u)-.5*(1.-c)*clamp(dot(whence,u),0.,1.),all=dot(skinNine(skinRound,v),Y)/max(dot(skinNine(skinRound,u),Y),1e-4);
  return clamp(mix(all,near,have),0.,2.5)-1.;
}
vec4 skinSkyAt(vec2 uv,vec3 facing,vec3 way,out float clear,out vec3 whence){ // the finer part, and the whole body's wherever that one was not worked out
  const vec2 size=vec2(${f(SKY+WHOLE.skyGap+WHOLE.sky,1)},${f(SKY_HIGH,1)}),from=vec2(0.,${f(SKY_WAY,1)});vec2 q=(uv-skinWindow.xy)/skinWindow.zw; // below the light, in the same picture: where it comes from
  float in_=skinInside(q);vec4 c=vec4(0.);clear=0.;whence=vec3(0.);
  if(in_>0.){vec2 at=q*${f(SKY,1)};c=skinSoft(skinSky,at,size,0.);c*=in_/max(c.a,1.);vec4 come=texture(skinSky,(clamp(at,vec2(.5),vec2(${f(SKY-.5,1)}))+from)/size);whence=in_*come.xyz;clear=in_*skinClear(come,way,skinRound);}
  if(c.a<.99){
    vec2 at=vec2(${f(SKY+WHOLE.skyGap,1)},0.)+uv*${f(WHOLE.sky,1)};vec4 w=skinSoft(skinSky,at,size,0.);w/=max(w.a,1.); // beside a border of the layout some directions are added twice, and a pale thread ran along it
    w.rgb*=skinEven(facing);vec4 come=texture(skinSky,(max(at,vec2(.5))+from)/size);whence+=(1.-c.a)*come.xyz;clear+=(1.-c.a)*skinClear(come,way,skinHalf);c+=(1.-c.a)*w;
  }
  clear=clamp(1.1*clear/max(c.a,1e-3),0.,1.); // a tenth is lost at the horizon, see SKY_LIGHT
  return c;
}
// Height in millimetres. how: plates and lines, pores, the smallest pore that counts, gentle unevenness. y returns how deep in a pore this is,
// z where between groove and plate, 0 to 1.
vec3 skinHeight(vec3 mm,vec4 how,float lip){
  float pit=0.,crest=.66,h=how.w*texture(skinMicro,mm/26.+.21).b;
  if(how.x>1e-4){
    vec4 a=texture(skinMicro,mm/${f(k.period,1)});
    pit=max(0.,a.g-how.z);crest=a.r;
    h+=how.x*(a.r*(1.-skinHas)+.33*(1.-skinHas)*texture(skinMicro,(mm.yzx*2.7+vec3(1.7,4.1,2.9))/${f(k.period,1)}).r)-how.y*pit; // ready-made lines are for skin without a map of its own
    // Lips are soft ridges that run from the mouth outward, with a few finer creases between them.
    if(lip>.02){vec3 q=mm*vec3(2.1,.24,.7);h+=lip*(.15*texture(skinMicro,q/${f(k.period,1)}).b+.05*texture(skinMicro,(q*2.3+3.1)/${f(k.period,1)}).b+.022*texture(skinMicro,q*.42/${f(k.period,1)}).r);}
  }
  return vec3(h,pit,crest);
}
// Plates too small for any map mirror the lamp or they don't, and that is what glitters. Each leans its own way. What a pixel holds of them shows the weaker the
// more they are, and the part that no longer shows widens the shine instead. They lie in the layout, in squares of at least two pixels, twice as large for the
// next level: so they stay where they are when anything moves, do not flicker, and far away there is nothing left that could.
float skinDice(uvec3 v){v=v*1664525u+1013904223u;v.x+=v.y*v.z;v.y+=v.z*v.x;v.z+=v.x*v.y;v^=v>>16u;v.x+=v.y*v.z;return float(v.x>>8u)/16777216.;}
vec2 skinTilt(ivec2 c,int l){uvec3 k=uvec3(uint(c.x+99999),uint(c.y+99999),uint(l+9));float r=sqrt(-2.*log(max(skinDice(k),1e-5))),a=6.2832*skinDice(k+uvec3(7u,11u,131u));return r*vec2(cos(a),sin(a));}
vec2 skinTilts(vec2 p,int l){
  vec2 i=floor(p),t=p-i;ivec2 c=ivec2(i);t=t*t*(3.-2.*t);vec4 w=vec4((1.-t.x)*(1.-t.y),t.x*(1.-t.y),(1.-t.x)*t.y,t.x*t.y);
  return (w.x*skinTilt(c,l)+w.y*skinTilt(c+ivec2(1,0),l)+w.z*skinTilt(c+ivec2(0,1),l)+w.w*skinTilt(c+ivec2(1,1),l))/length(w);
}
vec2 skinPlates(vec2 uv,vec2 dx,vec2 dy,float mm,out float shown){ // slopes along the layout's two directions, for a lean of 1; mm: how wide the layout is here
  const float grid=1000./${f(PLATE)};float px=sqrt(max(length(dx)*length(dy),1e-12)),l=max(0.,log2(2.*px*grid)),i=floor(l),t=l-i,s=min(1.,${f(PLATE)}/(px*mm));
  shown=s*s;return s*mix(skinTilts(uv*grid/exp2(i),int(i)),skinTilts(uv*grid/exp2(i+1.)+.37,int(i)+1),t)/length(vec2(1.-t,t));
}
float skinDisc(float c,float a){c=max(c*c,.01);return exp((c-1.)/(c*a))/(PI*a*c*c);} // a lamp in a mirror: a spot without the long tails that a rough surface gives it
float skinPhase(float c){float g=.45,q=1.+g*g-2.*g*c;return (1.-g*g)/(4.*PI*q*sqrt(q));}

void skinDirect(const in IncidentLight L,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){
  if(SKIN_CLOTH>.5){RE_Direct_Physical(L,P,N,V,C,m,o);return;}
  vec3 l=L.direction,h=normalize(l+V);
  float hv=saturate(dot(h,V)),F=.028+.972*pow(1.-hv,5.),d=dot(skinN0,l);
  // Light that stays near where it went in still sees the fine relief; what wanders further sees only broader forms.
  vec3 na=normalize(skinN1-0.35*skinRest-1.*skinG),nb=normalize(mix(skinN0,skinN1,.7)-0.65*skinRest-.4*skinG);
  float into=1.-.5*pow(1.-saturate(d),5.); // a rough surface lets more in at a glancing angle than a smooth one
  skinNear+=L.color*(skinA*skinFall(dot(na,l))+skinB*skinFall(dot(nb,l)))*into;skinHere+=L.color*skinFall(d)*into;
  skinSmooth+=L.color*(skinA*skinFall(dot(skinPlain,l))+skinB*skinFall(dot(normalize(mix(skinN0,skinPlain,.7)),l)))*into;
  float grey=dot(L.color,vec3(.2126,.7152,.0722))*into;skinFlat+=grey*skinFall(d);skinBend+=grey*(skinFall(dot(normalize(skinN1-skinLine),l))-skinFall(dot(skinN1,l)));
  skinLeant+=L.color*(skinA*skinFall(dot(normalize(skinN1-0.35*skinRest),l))+skinB*skinFall(dot(normalize(mix(skinN0,skinN1,.7)-0.65*skinRest),l)))*into;
  vec3 w=vec3(.30,.09,.03);
  skinWrap+=L.color*clamp((d+w)/((1.+w)*(1.+w)),0.,1.);
  // Shine: a tight film of oil that follows every pore, and a broad one from the dry surface under it.
  vec3 nt=normalize(skinN1-skinG-skinP),ns=normalize(skinN1-.5*skinG-2.*skinP);
  float t1=saturate(dot(nt,l)),t2=saturate(dot(ns,l)),v1=saturate(dot(nt,V))+1e-4,v2=saturate(dot(ns,V))+1e-4,horizon=smoothstep(-.02-skinLamp.x,.06,d),lamp=.25*skinLamp.x*skinLamp.x*(1.-.7*skinCalm),r1=sqrt(skinTight*skinTight+lamp),r2=sqrt(skinBroad*skinBroad+lamp); // a wide lamp has a wide reflection
  // Where a face's own pictures show skin as smooth as a mirror (tip of the nose, moist lips), a lamp shows as what it is, a spot without the long tails of a rough surface.
  float s=skinFilm.x*mix(D_GGX(r1,saturate(dot(nt,h))),skinDisc(saturate(dot(nt,h)),skinTight*skinTight+.5*lamp),skinCalm)*V_GGX_SmithCorrelated(r1,t1,v1)*t1+skinFilm.y*(1.-skinCalm)*D_GGX(r2,saturate(dot(ns,h)))*V_GGX_SmithCorrelated(r2,t2,v2)*t2;
  skinShine+=L.color*s*F*skinGloss*horizon;
  // Down on the skin: a thin layer of fine hairs that lights up where the surface turns away.
  float mi=max(d,.02),mo=max(dot(skinN0,V),.02);
  skinHaze+=L.color*smoothstep(-.12,.1,d)*skinPhase(-dot(l,V))*mi/(mi+mo)*(1.-exp(-skinFuzz*(1./mi+1./mo)));
  #ifdef USE_CLEARCOAT
    float cc=saturate(dot(C,l));
    clearcoatSpecularDirect+=cc*L.color*BRDF_GGX_Clearcoat(l,V,C,m);
  #endif
}
#undef RE_Direct
#define RE_Direct skinDirect
void skinIndirectDiffuse(const in vec3 e,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){
  if(SKIN_CLOTH>.5)RE_IndirectDiffuse_Physical(e,P,N,V,C,m,o);
}
#undef RE_IndirectDiffuse
#define RE_IndirectDiffuse skinIndirectDiffuse
void skinIndirectSpecular(const in vec3 r,const in vec3 e,const in vec3 c,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){
  if(SKIN_CLOTH>.5){RE_IndirectSpecular_Physical(r,e,c,P,N,V,C,m,o);return;}
  #ifdef USE_CLEARCOAT
    clearcoatSpecularIndirect+=c*EnvironmentBRDF(C,V,m.clearcoatF0,m.clearcoatF90,m.clearcoatRoughness);
  #endif
}
#undef RE_IndirectSpecular
#define RE_IndirectSpecular skinIndirectSpecular
`

const showColour=`
vec4 skinS0=texture(skinShared,vec3(vSkinUv,0.)),skinS1=texture(skinShared,vec3(vSkinUv,1.));
vec3 skinMm=vRest*1000.,skinRx=dFdx(skinMm),skinRy=dFdy(skinMm);
vec4 skinT=skinThick(vSkinUv),skinFine=vec4(0.,0.,0.,.5); // thickness; the face's own relief: its slopes in mm from texel to texel, how much it slopes and how rough it is all in all, how strongly it shines
float skinPx=max(length(skinRx),length(skinRy)),skinPit=0.;
{
  // Blood and pigment are never even. Patches of more than a few millimetres are in the map; these are what it is too coarse for. Neck and trunk have half
  // as much as arms and legs, and a face seen close up brings its own. Together with what the relief does to colour, as strong as between the freckles of
  // sharply photographed arms; twice as much is easily a rash.
  vec4 broad=texture(skinMicro,skinMm/19.+.37),fine=texture(skinMicro,skinMm/9.+.61);
  vec3 q=skinPigments(skinS0,skinS1);
  float limb=max(smoothstep(.13,.2,abs(vRest.x)),smoothstep(.95,.85,vRest.y)),made=(.5+.5*limb)*(1.-.8*skinInFace)*skinDial.y;
  q.y+=((broad.a-.5)*.06+(fine.a-.5)*.05)*(1.-.6*skinS1.g)*made;q.x+=(fine.b-.5)*.12*skinGrain*(1.-skinS1.g)*made;
  skinG=vec3(0.);skinTan=q.x;float lean=0.,plates=0.,tall=0.;
  float relief=skinDial.z,mine=relief; // the second for relief with light of its own, on lips and elsewhere
  float near=(1.-smoothstep(.22,.6,skinPx))*(1.-skinS1.b),mild=(1.-smoothstep(.7,1.8,skinPx))*(1.-skinS1.b);
  vec4 how=vec4(mix(.125,.048,skinS0.b)*(1.-.6*skinS1.g)*(1.-.4*skinS0.a)*near,.12*skinS0.b*near*(1.-.6*skinInFace),.75*(1.-skinS0.b),mix(.06,.10,skinS0.b)*mild)*vec4(relief*skinRough,relief*skinRough,1.,relief);
  if(mild>.002||skinFace.w>1.5&&skinInFace*skinHas>.002&&skinPx<.7){ // relief of one's own runs up to the lashes, the ready-made pattern does not
    float kx=max(1.,.05/max(length(skinRx),1e-5)),ky=max(1.,.05/max(length(skinRy),1e-5));
    float lip=skinS1.g*near*skinDial.z;lip*=relief/max(skinDial.z,1e-3);
    how.yw*=1.-skinHas;lip*=1.-skinHas;
    vec3 h0=skinHeight(skinMm,how,lip);
    // Creases and pores this very person has, read from their close-ups.
    float own=skinInFace*SKIN_DEEP*(skinFace.w>1.5?mine:relief)*(1.-smoothstep(.25,.6,skinPx)),all=h0.x,hx,hy;
    #ifndef SKIN_FINE
      all+=own*(skinDeep-128./255.); // from the level that means flat, so that nothing jumps where the face's map ends
    #endif
    hx=dFdx(all);hy=dFdy(all);
    if(skinPx<skinLook){ // where a pixel is much smaller than the lines, neighbours in twos would show, so every pixel looks around for itself
      hx=(skinHeight(skinMm+skinRx*kx,how,lip).x-h0.x)/kx;hy=(skinHeight(skinMm+skinRy*ky,how,lip).x-h0.x)/ky;
    }
    #ifdef SKIN_FINE
      if(skinInFace>0.){
        vec2 dx=dFdx(vSkinUv)/skinFace.z,dy=dFdy(vSkinUv)/skinFace.z;
        vec2 lay=(vSkinUv-skinFace.xy)/skinFace.z,high=vec2(1.,skinHigh);vec3 to=vec3(0.,0.,1.);float finer=0.;
        for(int i=0;i<3;i++){vec4 b=skinPane[i];vec2 q=min(lay-b.xy,b.zw-lay);float w=min(q.x,q.y);if(w>0.){finer=smoothstep(0.,.008,w)*(1.-smoothstep(.2,.3,skinPx));to=skinPaneTo[i];}}
        if(finer<1.)skinFine=textureGrad(skinClose,lay*high,dx*high,dy*high);
        if(finer>0.)skinFine=mix(skinFine,textureGrad(skinClose,(lay*to.z+to.xy)*high,dx*to.z*high,dy*to.z*high),finer);
        if(skinFace.w>1.5){float deep=skinFine.a;
          #ifdef SKIN_SHADE
            {float even=max(1.,SKIN_SHADE_MM/max(skinPx,1e-4));if(even>1.)deep=textureGrad(skinClose,lay*high,dx*even*high,dy*even*high).a;} // light that fell into a pore comes out round about it too: taken as fine as the relief is, the skin looks gritty beside her picture, twice as strong at a third of a millimetre and too weak at one
          #endif
          skinFine.a=skinDeep;skinDeep=deep;skinByLight=1.;} // the fine picture holds how deep a place counts for light, the coarse one how strongly it shines
        skinFine.xy=(skinFine.xy-128./255.)*${f(SLOPE*255/127,6)}*(skinByLight>.5?mine:relief);
        hx+=dot(skinFine.xy,dx)*SKIN_FINE;hy+=dot(skinFine.xy,dy)*SKIN_FINE;
      }
    #else
    if(own>0.&&skinPx<skinLook){
      vec2 at=(vSkinUv-skinFace.xy)/skinFace.z,dx=dFdx(vSkinUv)/skinFace.z,dy=dFdy(vSkinUv)/skinFace.z;
      float jx=max(1.,.17/max(length(skinRx),1e-5)),jy=max(1.,.17/max(length(skinRy),1e-5));
      hx+=own*(textureGrad(skinPigment,vec3(at+dx*jx,1.),dx,dy).a-textureGrad(skinPigment,vec3(at-dx*jx,1.),dx,dy).a)/(2.*jx);
      hy+=own*(textureGrad(skinPigment,vec3(at+dy*jy,1.),dx,dy).a-textureGrad(skinPigment,vec3(at-dy*jy,1.),dx,dy).a)/(2.*jy);
    }
    #endif
    vec3 n=normalize(vNormal),sx=-dFdx(vViewPosition)*1000.,sy=-dFdy(vViewPosition)*1000.,r1=cross(sy,n),r2=cross(n,sx);
    float det=dot(sx,r1);
    skinG=sign(det)*(hx*r1+hy*r2)/max(abs(det),1e-9);
    float g=length(skinG);skinG*=min(1.,1.1/max(g,1e-4))*smoothstep(0.,.25,dot(n,normalize(vViewPosition)));
    float still=0.;
    #ifdef SKIN_FINE
      {float s=max(.02,skinT.w*skinFace.z/SKIN_FINE);still=skinS1.g*skinHas*skinByLight*min(.5*dot(skinFine.xy,skinFine.xy)/(s*s*max(mine*mine,.01)*${f(SPREAD)}),.85*skinFine.b);} // the lines of wet lips make them no less wet
    #endif
    skinCalm=skinHas*(1.-clamp(((skinFine.b-still)*${f(SPREAD/.0711,4)}-.2)/.6,0.,1.))*1.;lean=${f(LEAN)}*skinS0.b*(1.-skinHas*skinByLight)*(1.-skinS1.g)*(1.-skinCalm)*(1.-skinCalm)*(1.-skinS1.b)*skinDial.z; // lips wear a film of moisture instead
    if(lean>0.){vec2 ux=dFdx(vSkinUv),uy=dFdy(vSkinUv),q=skinPlates(vSkinUv,ux,uy,skinT.w,plates)*lean*skinT.w;skinP=sign(det)*(dot(q,ux)*r1+dot(q,uy)*r2)/max(abs(det),1e-9)*smoothstep(0.,.25,dot(n,normalize(vViewPosition)));}
    skinPit=h0.y*near*(1.-skinHas); // and so are its pores
    skinHole=1.-.32*skinPit;
    skinCrest=max(0.,1.+SKIN_CREST*skinRough*skinDial.z*near*(1.-skinHas)*(h0.z-.66)); // the walls of a groove hide each other, plates shine
    tall=clamp(own*(skinDeep-128./255.)*skinHas*100.,-3.-3.*skinByLight,3.+2.*skinByLight); // hundredths of a millimetre; from a step away some of it has run together too
    #ifdef SKIN_SHADE
      skinShade=SKIN_SHADE*skinByLight*tall*(SKIN_SHADE_MM>0.?1.-.8*skinS1.g:1.); // on lips hardly any, whose lines are seen by what shines on them: with all of it they wear dark dots. Read from a picture, all of it: how much darker a pore is than its pigment says. It counts where light comes out, so no colour of it wanders away
    #else
    diffuseColor.rgb*=exp(.06*skinByLight*tall); // light that falls into a pore comes back out of it only in part, a crest gets more than its share. The same for all colours: so it is in her portraits
    #endif
    skinCave=exp(3.*(1.-skinHas*skinByLight)*min(own*(skinDeep-128./255.),0.)); // a fold of one's own is as dark in even light as the picture showed it
    q.y+=skinPit*.02;
  }
  //living relief
  skinAlbedo=skinPaint(q,skinRed);skinFlush=q.y;
  diffuseColor.rgb*=skinAlbedo;
  // Measured roughness holds for skin seen from afar. The part of it that the relief now shows is taken out again.
  float m=skinS0.r*.5;
  float slope=(how.x*how.x*SKIN_LINES*1.8*(1.-skinHas)+how.y*how.y*SKIN_PORES)*(1.-smoothstep(.08,.45,skinPx));
  float whole=m*m,bent=slope;
  #ifdef SKIN_FINE
    // The face's own: its layer holds roughness and slopes together, averaged over whatever a pixel shows. What shows as slopes comes off, so the shine is
    // as wide from afar, where nothing shows, as it is close up, where it lies in the pores.
    float step_=max(.02,skinT.w*skinFace.z/SKIN_FINE),both=skinFine.b*${f(SPREAD)},shown=.5*dot(skinFine.xy,skinFine.xy)/(step_*step_);
    skinGleam=mix(1.,mix(.5,1.,skinS1.g),skinHas*skinByLight);skinLine=skinG;skinG*=skinGleam; // all of it for the light, a share for the shine: here, after everybody has added to it
    whole=mix(whole,both,skinHas);bent+=skinHas*min(shown*mix(skinGleam*skinGleam,1./max(mine*mine,.01),skinS1.g),.8*both); // what the shine does not follow makes it broader, but not on lips: they are wet
  #endif
  // A lamp on a forehead is one soft bloom of two or three centimetres in her portraits. With the film of oil as smooth as its share of the measured roughness makes it, the least dent of the sculpt gave it a hard edge.
  plates*=2.*lean*lean;skinTight=sqrt(max(.36*whole-bent-plates,.01)+.03*(1.-skinCalm));skinBroad=sqrt(max(1.44*whole-.25*bent-4.*plates,.04)); // the dry surface is made of plates that lean twice as far as the film of oil over them
  skinGloss=skinS0.g*2.*skinDial.w*skinHole*skinCrest;skinGloss*=mix(1.,skinFine.a*2.,skinHas)*exp(mix(.12,.1,skinByLight)*min(tall,3.));skinFuzz=.03*skinS1.r*skinMore.w;
  //living shine
}
#undef USE_MAP
#include <map_fragment>`

// The picture's last step: light from the map, light still in place, light through thin parts, and the shine on top.
const showEnd=`
if(SKIN_CLOTH<=.5){
  vec3 V=geometryViewDir,root=sqrt(max(diffuseColor.rgb,vec3(0.))),wide=skinC+skinD+skinE;
  float clear;vec3 mirrored=inverseTransformDirection(reflect(-V,skinN1),viewMatrix);
  vec3 whence;vec4 thin=skinT,sky=skinSkyAt(vSkinUv,skinN0,mirrored,clear,whence);whence/=max(dot(sky.rgb,vec3(.33)),1e-4); // as a share of all the light that is here, which in a fold is mostly what the skin around it throws back

  float have=skinReady*smoothstep(.01,.12,sky.a);
  #ifdef ENVMAP_TYPE_CUBE_UV
    vec3 plain=skinSphere(skinN0),bent=iblIrradiance;
  #else
    vec3 plain=vec3(0.),bent=vec3(0.);
  #endif
  vec3 soft=mix(plain+irradiance,sky.rgb/max(sky.a,1e-3)+irradiance,have);
  vec3 cave=pow(vec3(skinCave),SKIN_NOOK),nook=pow(vec3(skinHole*skinGroove),SKIN_NOOK);
  float open=mix(1.,clamp(dot(sky.rgb/max(sky.a,1e-3),vec3(.33))/max(dot(plain,vec3(.33)),1e-5),0.,1.),have);
  float shut=1.-.93*skinShut*clamp(thin.z-16.,0.,1.);
  float bare=skinHas*skinByLight;skinNear=mix(skinNear,skinLeant,bare); // relief with light of its own comes in at the end, alike for all colours
  soft*=cave*shut;open*=skinCave*shut;skinNear*=shut;skinWrap*=shut;skinHere*=shut;
  vec3 near=skinNear+(skinA+skinB)*soft*clamp(bent/max(plain,vec3(1e-5)),.5,1.6),fine=(skinNear-skinSmooth*shut)*root*nook;
  #ifdef ENVMAP_TYPE_CUBE_UV
    vec3 leant=(skinA+skinB)*soft*(clamp(skinSphere(normalize(skinN1-0.35*skinRest))/max(plain,vec3(1e-5)),.5,1.6)-clamp(skinSphere(skinPlain)/max(plain,vec3(1e-5)),.5,1.6));near+=leant;fine+=leant*root*nook;
  #endif
  #ifdef ENVMAP_TYPE_CUBE_UV
  { // The light of the room sees fine relief as a lamp does (skinDirect). Skin with light of its own takes that in at the end, alike for all colours; other skin with the light that stays near where it went in.
    vec3 nb=normalize(mix(skinN0,skinN1,.7)),more=(1.-bare)*soft*(skinA*skinLean(whence,skinN1,normalize(skinN1-skinLine),have)+skinB*skinLean(whence,nb,normalize(nb-.4*skinLine),have));
    near+=more;fine+=more*root*nook;skinBend+=dot(soft,vec3(.2126,.7152,.0722))*skinLean(whence,skinN1,normalize(skinN1-skinLine),have);
  }
  #endif
  vec3 far=wide*(skinWrap+soft)*root;
  float glabrous=skinS0.a;
  if(have>.001){
    vec4 c=skinAround(vSkinUv,.7,thin.w),d=skinAround(vSkinUv,1.4,thin.w),e=skinAround(vSkinUv,3.,thin.w);
    float sure=have*smoothstep(.02,.2,c.a);
    far=mix(far,(skinC*c.rgb+skinD*d.rgb)*mix(vec3(1.),cave,.6)+skinE*e.rgb,sure);
    // Shadows of hair and clothes move on between the map and the picture. Red light, which wanders, comes from the one, and blue, which stays, from
    // the other, so there skin would turn blue or orange. Where the two disagree over more than the edge of a shadow, all of it is taken from the map.
    const vec3 Y=vec3(.33);float p=dot((skinHere+soft)*root,Y),q=dot(c.rgb,Y),w=dot(e.rgb,Y);
    float odd=sure*shut*shut*smoothstep(.12,.3,abs(q-p)/(q+p+1e-4))*(1.-smoothstep(.04,.14,abs(q-w)/(q+w+1e-4)));
    near=mix(near,(skinA+skinB)*c.rgb/max(root,vec3(.05)),odd);fine*=1.-odd;
  }
  vec3 through=vec3(0.),lost=vec3(1.);
  if(thin.z<15.){
    vec3 t=skinCell(vec2(thin.z/16.*63.,48.))*smoothstep(15.,11.,thin.z);
    lost=1.-t;
    vec4 b=skinAround(thin.xy,2.2,thin.w);
    // The pigment dims what passes once on each side: in the light map on the way in, below on the way out. Both also count the pale tissue
    // between, which the table has already, so that is taken out again.
    through=(skinInFace>0.&&abs(vRest.x)>.04?skinBehind:1.)*b.rgb*t/skinColour(vec2(-9.,skinFlush))*have*smoothstep(.05,.4,b.a);
  }
  float nv=saturate(dot(skinN0,V)),out1=(1.-EnvironmentBRDF(skinN0,V,vec3(.028),1.,sqrt(skinBroad)).r)/.972;
  // Told apart again, by how much of the light here comes from lamps: hair and clothes keep the two away in different ways.
  // Fine lines and pores shade every colour alike in her portraits; left to the light that wanders under the skin, they would come out orange.
  vec3 sum=near*root*nook+far*lost+through;sum+=.9*(sum*(fine.g/max(sum.g,1e-4))-fine);
  sum*=mix(1.,clamp(1.+clamp((skinFace.w-1.6)*2.5,0.,1.)*skinBend/max(skinFlat+dot(soft,vec3(.2126,.7152,.0722)),1e-4),.35,1.9),bare)*exp(skinShade);
  vec3 all=RECIPROCAL_PI*out1*root*sum,part=soft/max(soft+skinWrap,vec3(1e-4));
  reflectedLight.indirectDiffuse=all*part;reflectedLight.directDiffuse=all-reflectedLight.indirectDiffuse;
  vec3 shine=skinShine*smoothstep(0.,.45,open),mirror=vec3(0.),halo=vec3(0.); // lamps without a shadow of their own would glint deep in ears and nostrils
  #ifdef ENVMAP_TYPE_CUBE_UV
    vec3 nt=normalize(skinN1-skinG-skinP),ns=normalize(skinN1-.5*skinG-2.*skinP);
    float r1=sqrt(skinTight),r2=sqrt(skinBroad),usual=max(dot(skinRound[0]+skinRound[1]*mirrored.y+skinRound[2]*mirrored.z+skinRound[3]*mirrored.x,vec3(.33)),1e-4);
    vec3 f0=vec3(.028);
    // Where what a place mirrors is mostly one bright lamp or window, that is hidden from there or it is not: nothing in between.
    // Along an edge light is mirrored that comes from behind, and there the neck stands behind the jaw, the cheek behind the nose.
    float hide=mix(1.,pow(clear,1.+2.*clamp(log2(max(dot(radiance,vec3(.33)),1e-4)/usual),0.,2.)+3.*pow(1.-nv,3.)),have)*skinCave*shut;
    vec3 film=skinFilm.z*EnvironmentBRDF(nt,V,f0,1.,r1),dry=skinFilm.w*EnvironmentBRDF(ns,V,f0,1.,r2);
    // What stands in the way is not black. The side of a nose mirrors the cheek, and in a fold skin mirrors skin: about as bright as it is right here.
    mirror=skinGloss*(hide*(getIBLRadiance(V,nt,r1)*film+radiance*dry)+max(skinCave*shut-hide,0.)*(film+dry)*all);
    halo=plain*open*RECIPROCAL_PI*mix(.5,.2,nv)*(1.-exp(-skinFuzz/max(nv,.03)));
  #endif
  vec3 down=mix(vec3(.85),vec3(.35,.22,.14),smoothstep(.15,.6,skinTan));
  reflectedLight.directSpecular=shine+skinHaze*down;
  reflectedLight.indirectSpecular=mirror+halo*down;
}
#include <aomap_fragment>`

// Light falling on each point, already dimmed once by the pigment it passes on the way in.
const lightPars=`${sphere}uniform sampler2D skinSky;uniform float skinShut;uniform vec4 skinPart;varying vec2 vSkinLay; // which part of the soft light's map belongs to this pass; where in the layout this is, which beside a seam is not where its pigment lies
vec3 skinSum=vec3(0.);
void skinTake(const in IncidentLight L,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){
  float d=skinFall(dot(N,L.direction));skinSum+=L.color*d*(1.-.5*pow(max(1.-d,0.),5.));
}
#undef RE_Direct
#define RE_Direct skinTake
void skinPass(const in vec3 e,const in vec3 P,const in vec3 N,const in vec3 V,const in vec3 C,const in PhysicalMaterial m,inout ReflectedLight o){skinSum+=e;}
#undef RE_IndirectDiffuse
#define RE_IndirectDiffuse skinPass
#undef RE_IndirectSpecular
`

// The edge of a shadow is as wide as the lamp, seen past whatever throws it: hard beside the nose, soft on the far cheek. What stands in the way is sorted
// by how far off it is, and each sort is blurred by its own amount.
const lampShadow=`
layout(location=1) out highp vec4 skinOut;
float skinLit=1.;
#if defined(USE_SHADOWMAP)&&defined(SHADOWMAP_TYPE_PCF)&&NUM_DIR_LIGHT_SHADOWS>0
float skinShadow(sampler2DShadow map,vec2 size,float strength,float bias,float radius,vec4 at){
  vec3 a=dFdx(at.xyz),b=dFdy(at.xyz);
  if(skinLamp.x<=0.)return getShadow(map,size,strength,bias,radius,at);
  if(any(lessThan(at.xyz,vec3(0.)))||any(greaterThan(at.xyz,vec3(1.))))return 1.;
  const float OFF[5]=float[5](.0012,.004,.012,.035,.1); // metres
  float det=a.x*b.y-a.y*b.x,steep=4.*skinLamp.y/skinLamp.z,turn=interleavedGradientNoise(gl_FragCoord.xy)*PI2,hidden=0.;
  vec2 lean=abs(det)>1e-12?vec2(a.z*b.y-b.z*a.y,b.z*a.x-a.z*b.x)/det:vec2(0.);lean*=min(1.,steep/max(length(lean),1e-6)); // the skin's own slope, so that it does not shade itself
  for(int k=0;k<5;k++){
    float wide=max((k<4?sqrt(OFF[k]*OFF[k+1]):.17)*skinLamp.x,.0004)/skinLamp.y;
    for(int i=0;i<10;i++){
      vec2 o=vogelDiskSample(i,10,turn+1.3*float(k))*wide;float z=at.z+bias+dot(lean,o);
      hidden+=(k<4?texture(map,vec3(at.xy+o,z-OFF[k+1]/skinLamp.z)):1.)-texture(map,vec3(at.xy+o,z-OFF[k]/skinLamp.z));
    }
  }
  // The part of the lamp that is below the skin's own horizon has been left out by skinFall already.
  float c=dot(normalize(vNormal),directionalLights[0].direction),above=clamp((c+skinLamp.x)/(2.*skinLamp.x),.2,1.);
  skinLit=clamp((1.-hidden/10.)/above,0.,1.);
  return mix(1.,skinLit,strength);
}
#define getShadow skinShadow
#endif
`

export function dress(s,kind,uniforms,k){
  Object.assign(s.uniforms,uniforms)
  s.defines={...s.defines}
  s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>'+vertexPars).replace('#include <skinning_vertex>','#include <skinning_vertex>'+flesh)
    .replace('#include <fog_vertex>',`#include <fog_vertex>
vSkinWorld=(modelMatrix*vec4(transformed,1.)).xyz;${kind==='light'?'\n//skin lay':''}`)
  if(kind==='posed')return
  // Against speckles every point asks for its shadow from some millimetres above the skin (light.js, normalBias). From up there the lamp reaches into the folds of an ear, under a nostril and into the
  // corners of a mouth. Here the skin's own slope is taken out already, and a seventh of that is enough: held against a path tracer (thrum_pipeline/sculpt/joint/light_truth.py).
  if(kind==='light')s.vertexShader=s.vertexShader.replace('#include <shadowmap_vertex>','#define shadowNormalBias shadowNormalBias*.15\n#include <shadowmap_vertex>\n#undef shadowNormalBias')
  let g=s.fragmentShader
  if(kind==='show'){
    // Whether this pixel is cloth is decided by the suit's own edit, which comes after this one.
    g=g.replace('#include <common>',`#include <common>
#define SKIN_NEAR
#define SKIN_DEEP ${f(k.deep*255/127,4)}
${k.fine?`#define SKIN_FINE ${f(k.fine,1)}\n`:''}${k.shade?`#define SKIN_SHADE ${f(k.shade,5)}\n#define SKIN_SHADE_MM ${f(k.soft,3)}\n`:''}#define SKIN_LINES ${f(k.lines,1)}
#define SKIN_PORES ${f(k.pores,1)}
#define SKIN_ROUGH ${f(ROUGH)}
#define SKIN_CREST ${f(CREST)}
${pigment}`)
      .replace('#include <lights_physical_pars_fragment>',`// Three gives that table a texture of its own, and a fragment shader may only read sixteen: with everything on, that is the seventeenth.
#undef texture2D
#define texture2D(s,q) vec4(skinMirror(q),0.,0.)
#include <lights_physical_pars_fragment>
#undef texture2D
#define texture2D texture
${showPars(k)}`)
      .replace('#include <map_fragment>',showColour)
      .replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
skinN0=nonPerturbedNormal;skinN1=normal;skinPlain=normal;
{vec2 q=vSkinUv*2.,qx=dFdx(q),qy=dFdy(q),s=restTip.xy;float deep=restDim;
if(max(q.x,q.y)<1.){vec3 r=(textureGrad(skinPigment,vec3(q,restTip.w),qx,qy).rgb*255.-128.)/127.*restTip.z;s+=r.xy*0.500;deep+=r.z*0.500;}
skinRest=tbn[0]*s.x+tbn[1]*s.y;skinN1=normalize(normal-skinRest);diffuseColor.rgb*=exp(deep);skinGloss*=exp(deep);}`)
      .replace('#include <lights_physical_fragment>',`#include <lights_physical_fragment>
{float wetness=roughnessFactor/SKIN_ROUGH;wetness*=wetness;skinTight=max(.05,skinTight*wetness);skinBroad=max(.07,skinBroad*wetness);
skinFilm=mix(skinLobes,${v4(WET)},max(skinRed,smoothstep(.115,.075,skinTight)));
if(SKIN_CLOTH<=.5)material.roughness=sqrt(skinBroad);}`)
      // Behind a point a shadow is sharp and is looked up here; behind a wide lamp it is soft, and the light map has worked it out.
      .replace('#include <shadowmap_pars_fragment>',`#include <shadowmap_pars_fragment>
#define SKIN_SOFT (SKIN_CLOTH<=.5&&skinLamp.x>0.&&skinReady>.5)
float skinV=1.;
#define getShadow(a,b,c,d,e,f) (SKIN_SOFT?skinV:getShadow(a,b,c,d,e,f))`)
      .replace('#include <lights_fragment_begin>','if(SKIN_SOFT)skinV=skinVisible(vSkinUv);\n#include <lights_fragment_begin>')
      .replace('#include <lights_fragment_maps>','#define getIBLIrradiance skinSphere\n#include <lights_fragment_maps>\n#undef getIBLIrradiance')
      .replace('#include <aomap_fragment>',showEnd)
  }else{
    g=g.replace('#include <common>',`#include <common>
`+pigment)
      // Mirrored parts of the layout face away; their normal must not turn with them.
      .replace('#include <normal_fragment_begin>','#include <normal_fragment_begin>\nnormal=nonPerturbedNormal=normalize(vNormal);')
      .replace('#include <normal_fragment_maps>','').replace('#include <lights_fragment_maps>','').replace('#include <map_fragment>','')
      .replace('#include <lights_physical_pars_fragment>','#include <lights_physical_pars_fragment>'+lightPars).replace('#include <shadowmap_pars_fragment>','#include <shadowmap_pars_fragment>'+lampShadow)
      .replace('#include <opaque_fragment>',`{
  vec4 s1=texture(skinShared,vec3(vSkinUv,1.));vec3 q=skinPigments(texture(skinShared,vec3(vSkinUv,0.)),s1);
  vec4 sky=texture(skinSky,skinPart.xy+clamp((vSkinLay-skinWindow.xy)/skinWindow.zw,0.,1.)*skinPart.zw);
  if(skinPart.x>0.)sky.rgb*=skinEven(normal);
  else if(sky.a<.99){vec4 w=texture(skinSky,(vec2(${f(SKY+WHOLE.skyGap,1)},0.)+clamp(vSkinLay,0.,1.)*${f(WHOLE.sky,1)})/vec2(${f(SKY+WHOLE.skyGap+WHOLE.sky,1)},${f(SKY_HIGH,1)}));w.rgb*=skinEven(normal);sky+=(1.-sky.a)*w;}
  // What lies under cloth, or between closed lips, is left out rather than dark, so that no shadow bleeds from there into the skin beside it.
  float bare=(1.-SKIN_CLOTH)*(1.-skinShut*clamp(skinThick(vSkinUv).z-16.,0.,1.));
  gl_FragColor=vec4((skinSum+sky.rgb/max(sky.a,1e-3))*sqrt(skinPaint(q,skinRed)),1.)*bare;skinOut=vec4(skinLit,1.,0.,1.)*bare;
}`)
  }
  s.fragmentShader=g
}

// Reads what the pipeline measured.
export function constants(model,shared,person){
  const w=model.blur_weights_rgb
  return {deep:person.shade_range_mm??person.relief_range_mm??0,shade:person.face_shade==null?0:Math.max(person.face_shade,1e-5),soft:person.shade_soft_mm??0,fine:person.face_gloss?person.face_relief_size??person.size:0,a:add(w[0],w[1]),b:w[2],c:w[3],d:w[4],e:add(w[5],w[6]),period:shared.relief.period_mm,lines:shared.relief.slope2_lines_per_mm2,pores:shared.relief.slope2_pores_per_mm2}
}

// The suit's edit runs after this one and says which pixels are cloth. Call it last.
export function cloth(s){if(/float cloth=0\./.test(s.fragmentShader))s.fragmentShader=s.fragmentShader.replace('#define SKIN_CLOTH 0.','#define SKIN_CLOTH cloth')}
