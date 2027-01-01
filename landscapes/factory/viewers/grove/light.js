// Linear-light review shaders. The two biomes use the same atmosphere, mask,
// motion and material functions. Their colours and sun positions are site data.
export const air=`
uniform vec3 sun,lightColor,skyTop,horizon,airColor;
uniform float time,day,airDensity,rain,alien,dry,datum;
float h2(vec2 p){
  vec3 p3=fract(p.xyx*vec3(.1031,.103,.0973));
  p3+=dot(p3,p3.yzx+33.33);
  return fract((p3.x+p3.y)*p3.z);
}
float nv(vec2 p){
  vec2 i=floor(p),f=fract(p);
  f=f*f*(3.-2.*f);
  return mix(mix(h2(i),h2(i+vec2(1,0)),f.x),mix(h2(i+vec2(0,1)),h2(i+1.),f.x),f.y);
}
const mat2 spin=mat2(.868,.496,-.496,.868);
float fb(vec2 p){
  float n=.53*nv(p);
  p=spin*p*2.13+7.61;
  n+=.258*nv(p);
  p=spin*p*2.17+2.7;
  n+=.123*nv(p);
  p=spin*p*2.11-4.1;
  n+=.062*nv(p);
  return n+.027*nv(spin*p*2.19);
}
vec3 fog(vec3 lit,vec3 p){
  vec3 d=p-cameraPosition;
  float dist=length(d),g=max(0.,dot(d/max(dist,.001),sun));
  float broad=pow(g,6.),glow=pow(g,43.);
  float low=exp(-max(0.,p.y*.69+cameraPosition.y*.31)*.101);
  float veil=mix(1.,.51,day)+rain*.65;
  float density=airDensity*veil*(.48+.85*low);
  float drift=nv(p.xz*.035+vec2(p.y*.117+time*.003,0.));
  float ribbon=low*smoothstep(29.,142.,dist)*(.29+.89*drift);
  float optical=dist*density*(.34+.67*smoothstep(35.,181.,dist))+.25*ribbon;
  vec3 tint=mix(vec3(.082,.106,.133),airColor*.31,alien);
  tint=mix(tint,vec3(.392,.578,.706),day);
  tint+=lightColor*(.054*broad+.314*glow)*(.44+.77*ribbon);
  tint+=vec3(.091,.123,.14)*rain;
  return mix(lit,tint,1.-exp(-optical));
}
`

export const skyVS=`
varying vec3 dir;
void main(){
  dir=position;
  gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
  gl_Position.z=gl_Position.w*.9999999;
}`
export const skyFS=air+`
varying vec3 dir;
void main(){
  vec3 v=normalize(dir);
  float y=max(0.,v.y),g=max(0.,dot(v,sun));
  float halo=pow(g,10.),aura=pow(g,84.);
  vec3 high=mix(skyTop,vec3(.109,.324,.674),day),low=mix(horizon,vec3(.76,.863,.96),day);
  vec3 color=mix(mix(airColor,low,.32+.68*halo),high,smoothstep(.03,.68,y));
  vec3 dusk=vec3(1.78,.456,.164)*(.55+.63*halo);
  vec3 peach=mix(vec3(.224,.211,.323),vec3(1.07,.426,.378),halo);
  vec3 night=mix(dusk,peach,smoothstep(.04,.44,y));
  night=mix(night,vec3(.093,.116,.221),smoothstep(.24,.98,y));
  night+=vec3(1.21,.287,.057)*aura;
  color=mix(color,night,(1.-day)*(1.-alien));
  color+=lightColor*(.37*aura+.31*pow(g,460.));
  vec2 p=v.xz/(y+.18);
  p=vec2(p.x*1.08,p.y*2.99)+vec2(time*.004,0.);
  float wave=fb(p*.87-2.61);
  float mass=fb(p*1.39+vec2(.67,1.19)*wave+7.61);
  float wisps=fb(spin*p*3.1+vec2(wave,1.3*mass));
  float cloud=smoothstep(.332,.65,mass*.51+.33*wave+.16*wisps+.035*y);
  float lining=smoothstep(.21,.56,cloud)*(1.-smoothstep(.49,.86,cloud));
  vec3 tint=mix(vec3(.28,.164,.203),vec3(.735,.8,.966),day);
  vec3 cover=mix(tint,tint*.47,cloud)+mix(lightColor*vec3(.27,.26,.23),vec3(.36),day)*halo;
  cover+=lightColor*lining*(.09+.36*aura);
  cover+=lightColor*halo*.25*(1.-y)*wave;
  cover*=.82+.41*wisps;
  float shred=mix(.25,1.,smoothstep(.31,.6,wave));
  color+=lightColor*(.074*wisps+.22*smoothstep(.61,.76,wisps))*shred*halo;
  color=mix(color,cover,cloud*mix(.37,.76,smoothstep(.14,.41,y))*smoothstep(.048,.236,y));
  color+=lightColor*(4.*smoothstep(.999962,.999989,g)+.53*pow(g,2461.))*(1.-cloud*.93);
  color=mix(color,vec3(.29,.393,.45)+high*.43,rain*.62);
  gl_FragColor=vec4(color,1.);
}`

// Outside the local light volume shadows fall away into canopy occlusion.
export const shadows=`
uniform mat4 sunClip;
uniform sampler2D occluders;
uniform float shadowTexel;
float visibility(vec3 p,float bias){
  vec3 q=(sunClip*vec4(p,1.)).xyz*.5+.5;
  float fade=smoothstep(.37,.5,max(abs(q.y-.5),abs(q.x-.5)));
  if(fade>=1.||q.z<0.||q.z>1.)return .81;
  float a=0.;
  float t=shadowTexel;
  for(int j=-1;j<=1;j++){
    for(int i=-1;i<=1;i++){
      a+=step(q.z-bias,texture2D(occluders,q.xy+vec2(float(i),float(j))*t).x);
    }
  }
  return mix(.055+.945*a/9.,.81,fade);
}
`
export const foliageVS=`
attribute vec4 color;
attribute vec4 _wind;
flat varying vec2 plantCover;
varying vec2 tex;
varying vec3 pos,n,tint;
varying float relativeHeight;
uniform float time,wind,bend,height_limit;
uniform vec4 visitor;
void main(){
  vec4 p=instanceMatrix*vec4(position,1.);
  vec3 seed=instanceMatrix[3].xyz;
  float a=seed.x*.82+seed.z*.39;
  float gust=sin(.96*time+a*.31)+.33*sin(time*1.78+a*.89);
  float phase=_wind.w*6.2831853+a;
  float f=_wind.y*(sin(time*2.21+phase)+.47*gust);
  float tremor=_wind.z*sin(time*6.17+phase+p.z*6.3+p.x*4.12);
  float sway=wind*(gust*bend*_wind.x+.043*f+.015*tremor);
  p.xyz+=vec3(sway,.014*wind*(tremor+f),.42*sway);
  if(visitor.w>0.){
    vec3 dp=p.xyz-visitor.xyz;
    dp.y-=clamp(dp.y,-height_limit,0.);
    float d=length(dp),soft=clamp(.65*_wind.x+3.1*_wind.y+3.34*_wind.z,0.,1.);
    float deflect=(1.-smoothstep(.0,visitor.w+.36,d))*soft;
    vec3 radial=dp/max(d,.168);
    p.xyz+=(radial*vec3(.39,.24,.39)-vec3(.0,.13,.0))*deflect;
  }
  n=normalize(mat3(instanceMatrix)*(normal/vec3(
    dot(instanceMatrix[0].xyz,instanceMatrix[0].xyz),
    dot(instanceMatrix[1].xyz,instanceMatrix[1].xyz),
    dot(instanceMatrix[2].xyz,instanceMatrix[2].xyz))));
  tint=color.rgb*instanceColor.r;
  plantCover=instanceColor.gb;
  relativeHeight=p.y-instanceMatrix[3].y;
  pos=p.xyz;
  tex=uv;
  gl_Position=projectionMatrix*viewMatrix*p;
}`
export const plantCoverage=`
flat varying vec2 plantCover;
uniform float leafCutoff;
void keepPlant(vec2 pixel){
  if(plantCover.x==0.&&plantCover.y==1.)return;
  float d=fract(52.9829189*fract(dot(floor(pixel),vec2(.06711056,.00583715))));
  if(d<plantCover.x||d>=plantCover.y)discard;
}`
const depth=plants=>(plants?plantCoverage:'')+`
uniform sampler2D albedo;
uniform float mask;
varying vec2 tex;
void main(){
  if(mask>.5&&texture2D(albedo,tex).a<${plants?'leafCutoff':'.5'})discard;
  ${plants?'keepPlant(gl_FragCoord.xy);':''}
  gl_FragColor=vec4(1.);
}`
export const depthFS=depth(false)
export const foliageDepthFS=depth(true)

export const surface=air+shadows+`
uniform float reflection,fall,snow;
vec3 landscapeLight(vec3 p,vec3 base,vec3 N,float rough,float occ,float leaf,float shore){
  vec3 viewDir=normalize(cameraPosition-p);
  float facing=dot(N,sun);
  float slope=max(0.,facing);
  float cover=visibility(p+N*.032,.00024+.00033*(1.-abs(facing)));
  float wrapped=mix(slope,max(0.,.64*facing+.36),leaf);
  float transmit=leaf*max(0.,-facing)*(.39+.91*pow(max(0.,dot(-viewDir,sun)),4.));
  float damp=max(.82*rain,shore*(1.-smoothstep(.042,.265,p.y+p.z*fall-datum+.079*(nv(p.xz*5.)-.5))));
  float snowpack=snow*smoothstep(.18,.86,N.y+.27*nv(p.xz*3.)-.13)*smoothstep(.13,.41,p.y+p.z*fall-datum);
  base=mix(base,vec3(.69,.78,.89),snowpack);
  base*=1.-.49*damp;
  vec3 fill=mix(vec3(.182,.234,.315),vec3(.53,.647,.78),day);
  fill=mix(fill,vec3(.132,.313,.393),alien*.74);
  vec3 ambient=fill*mix(.36,1.28,.5+.5*N.y);
  ambient+=mix(vec3(.075,.054,.039),vec3(.07,.16,.17),alien)*(.67-.36*N.y);
  vec3 sunLight=lightColor*mix(1.74,2.06,day)*cover*(1.-.78*rain);
  vec3 illumination=ambient*occ+sunLight*(wrapped+transmit)*(.26+.74*occ);
  vec3 h=normalize(sun+viewDir);
  float gloss=mix(rough,.29,damp);
  float power=mix(150.,6.,gloss*gloss);
  float highlight=pow(max(0.,dot(N,h)),power);
  vec3 wetSky=fill*.195*damp*(.31+.69*pow(1.-clamp(dot(N,viewDir),0.,1.),4.));
  return base*illumination+sunLight*highlight*wrapped*mix(.073,.004,gloss)*occ+wetSky*occ;
}
`
export const normalMap=`
varying vec2 tex;
varying vec3 pos,n;
vec3 normalMap(vec3 N,vec3 mapped){
  vec3 q0=dFdx(pos),q1=dFdy(pos);
  vec2 s0=dFdx(tex),s1=dFdy(tex);
  vec3 a=cross(q1,N),b=cross(N,q0);
  vec3 t=a*s0.x+b*s1.x,bt=a*s0.y+b*s1.y;
  float q=inversesqrt(max(1.e-14,max(dot(t,t),dot(bt,bt))));
  return normalize(N*mapped.z+(t*mapped.x+bt*mapped.y)*q);
}
`
export const foliageFS=surface+normalMap+plantCoverage+`
uniform sampler2D albedo,slopeMap,orm;
uniform float mask,hasTexture,detail,leaf,shore,emission,billboard,gill;
varying vec3 tint;
varying float relativeHeight;
void main(){
  if(reflection>.5&&pos.y+pos.z*fall<-.012)discard;
  vec4 base=hasTexture>.5?texture2D(albedo,tex):vec4(1.);
  if(mask>.5&&base.a<leafCutoff)discard;
  vec3 normal=normalize(n);
  if(!gl_FrontFacing&&billboard<.5)normal*=-1.;
  if(billboard>.5)normal=vec3(0.,1.,0.);
  vec3 m=detail>.5?texture2D(orm,tex).rgb:vec3(1.,.88,0.);
  if(detail>.5)normal=normalMap(normal,(texture2D(slopeMap,tex).xyz*2.-1.)*vec3(.73,.73,1.));
  keepPlant(gl_FragCoord.xy);
  float local=smoothstep(-.008,.194,relativeHeight);
  float ao=m.r*mix(.58,1.,local);
  float range=length(pos-cameraPosition);
  float canopyDark=mix(1.,.32,(1.-day*.55)*(1.-alien)*smoothstep(8.,46.,range));
  vec3 al=base.rgb*tint;
  al=mix(al,vec3(dot(al,vec3(.23,.66,.11)))*vec3(.76,.97,.89),leaf*.23*(1.-alien));
  float membrane=gill*(1.-smoothstep(.59,.87,tex.y));
  float thin=leaf*(1.-gill+membrane);
  vec3 lit=landscapeLight(pos,al,normal,m.g,ao,thin,shore)*canopyDark;
  lit+=vec3(2.3,.51,.09)*emission;
  lit+=membrane*al*vec3(.27,.151,.078)*(.83-.64*day)*(.68+.32*ao);
  gl_FragColor=vec4(fog(lit,pos),1.);
}`

