import {air,shadows} from './light.js'
export const quad=`
varying vec2 st;
void main(){
  st=uv;
  gl_Position=vec4(position.xy,0.,1.);
}`

// The study uses an analytic sloping plane. The submerged survey supplies
// thickness. Flow is a visual approximation along the reach, never a solve.
export const river=air+shadows+`
uniform float nearEye,farEye,fall,exposure,snow;
uniform vec3 waterColor,eye;
uniform mat4 inverseVP,mirrorVP;
uniform sampler2D opaque,depthView,mirrorView,fogVolume,courseMap;
uniform vec2 courseRange;
uniform vec2 screen;
varying vec2 st;
vec3 positionAt(vec2 uv,float z){
  vec4 p=inverseVP*vec4(uv*2.-1.,z*2.-1.,1.);
  return p.xyz/p.w;
}
float eyeDepth(float depth){
  return nearEye*farEye/(farEye-depth*(farEye-nearEye));
}
float ambient(vec3 p,float depth){
  float d=eyeDepth(depth);
  if(d>45.||depth>.99999)return 1.;
  vec3 normal=normalize(cross(dFdx(p),dFdy(p)));
  vec2 dir=vec2(1.,0.);
  float occlusion=0.;
  float r=min(36.,.145*screen.y/d);
  for(int j=0;j<10;j++){
    dir=mat2(-.73737,.67549,-.67549,-.73737)*dir;
    vec2 s=st+dir*(1.9+r*(.08+.088*float(j)))/screen;
    vec3 dp=positionAt(s,texture2D(depthView,s).x)-p;
    float dist=length(dp);
    occlusion+=max(0.,dot(normal,dp)/(dist+.001)-.14)*(1.-smoothstep(.078,.55,dist));
  }
  return 1.-min(.46,occlusion*.156)*(1.-smoothstep(15.,45.,d));
}
float wave(vec2 p,float chop){
  vec2 q=p*vec2(1.48,4.27);
  float t=time;
  float roll=nv(q+vec2(.05,-.96)*t);
  float fold=nv(spin*q*1.63+vec2(-.22,-1.24)*t+roll*.71);
  float ripple=nv(q*vec2(4.14,3.54)+vec2(.31,-2.62)*t+vec2(fold,roll));
  float finer=nv(spin*q*vec2(7.46,6.42)+vec2(.47,-3.9)*t+fold);
  return roll*.61+fold*.36+ripple*.137+finer*.059+chop*(ripple*.112+fold*.34);
}
vec3 water(vec3 p,vec3 ground,vec3 color,vec3 ray){
  float dist=length(p-eye);
  float thickness=length(ground-p);
  float wet=max(0.,-ground.y-fall*ground.z);
  float shallows=1.-smoothstep(.04,.67,wet);
  float rush=.07+.46*smoothstep(.52,.81,nv(p.xz*.117))+.19*shallows;
  float choppy=(.17+1.12*rush)*(.65+.41*nv(p.xz*.18))+rain*.43;
  vec2 e=vec2(max(.012,dist*.00079),0.);
  float h=wave(p.xz,rush);
  float sx=wave(p.xz+e.xy,rush)-h;
  float sz=wave(p.xz+e.yx,rush)-h;
  vec3 N=normalize(vec3(-sx,18.*e.x/choppy,-sz+fall*18.*e.x/choppy));
  float angle=max(0.,dot(N,-ray));
  float fresnel=.035+.958*pow(1.-angle,4.1);
  vec4 projected=mirrorVP*vec4(p,1.);
  vec2 pos=.5+.5*projected.xy/projected.w;
  // A distorted sample may otherwise cross the mirrored horizon and read
  // the sky behind submerged geometry as a row of bright shoreline glints.
  float limit=min(.24,(eye.y+eye.z*fall)/max(dist,.1));
  float bend=min(1.,.04+limit*7.4)*smoothstep(0.,.78,thickness);
  vec2 shift=vec2(N.x*-.24-N.z*.032,N.z*.61+N.x*.11)*bend;
  shift.y=clamp(shift.y,-limit*.43,limit*.43);
  // The opposite bank can occlude that ray. Keep a locally valid reflection
  // where the projected offset would otherwise fetch from beyond dry ground.
  vec2 landing=st+vec2(-shift.x,shift.y);
  vec3 bank=positionAt(landing,texture2D(depthView,landing).r);
  float mask=smoothstep(.002,.134,-bank.y-fall*bank.z);
  pos=clamp(pos+shift*mask,vec2(.001),vec2(.999));
  vec3 reflected=texture2D(mirrorView,pos).rgb;
  float trim=1.-smoothstep(.025,.28,wet);
  // Filter the narrow dry edge separately to avoid single-sample highlights.
  vec3 bankTint=mix(waterColor*.75,color*.53,.73);
  reflected=mix(reflected,min(reflected,bankTint+vec3(.055,.058,.06)),trim*(1.-.34*day));
  reflected=mix(bankTint,reflected,smoothstep(.002,.047,wet));
  vec2 back=st+vec2(N.x*.34,-N.z*.21)*min(.85,thickness);
  float z=texture2D(depthView,back).r;
  vec3 refractPos=positionAt(back,z);
  if(refractPos.y+fall*refractPos.z<-.02)color=texture2D(opaque,back).rgb;
  float cover=visibility(p,.00031);
  vec3 bottom=mix(color*vec3(.69,.85,.77),waterColor*(.52+.22*cover*shallows),1.-exp(-thickness*.64));
  vec3 spec=reflect(ray,N);
  float glint=pow(clamp(dot(spec,sun),0.,1.),2317.);
  float glitter=(.138+glint*1.11)*smoothstep(.996,1.,dot(spec,sun));
  vec3 col=mix(bottom,reflected*vec3(.91,.95,.97),fresnel);
  col+=lightColor*(glitter*cover+glint*.017)*(1.-.84*rain)*(.16+.48*day)*(1.-smoothstep(22.,59.,dist));
  float spume=smoothstep(.926,1.09,h)*smoothstep(.07,.18,wet)*shallows*rush;
  col+=vec3(.078,.081,.078)*spume*cover;
  return mix(col,airColor*vec3(.62,.42,.39),(1.-exp(-airDensity*dist*.33))*.71);
}
vec3 film(vec3 c){
  c=max(c,vec3(0.));
  return clamp((c*(2.51*c+.03))/(c*(2.43*c+.59)+.14),0.,1.);
}
void main(){
  float depth=texture2D(depthView,st).x;
  vec3 ground=positionAt(st,depth);
  vec3 ray=normalize(ground-eye);
  vec3 col=texture2D(opaque,st).rgb;
  float distanceToWater=-(eye.y+fall*eye.z)/(ray.y+ray.z*fall);
  col*=ambient(ground,depth);
  if(dry<.5&&depth<.999998&&distanceToWater>0.&&distanceToWater<length(ground-eye)&&distanceToWater<950.){
    vec3 p=eye+ray*distanceToWater;
    vec2 channel=texture2D(courseMap,vec2(.5,(p.z-courseRange.x)/courseRange.y)).rg;
    if(abs(p.x-channel.x)<channel.y+72.)col=mix(water(p,ground,col,ray),col,smoothstep(129.,395.,distanceToWater));
  }
  vec4 mist=texture2D(fogVolume,st);
  col=col*(1.-mist.a)+mist.rgb;
  float bright=pow(clamp(dot(ray,sun),0.,1.),86.);
  col+=lightColor*bright*(1.-day*.82)*.014;
  vec2 edge=st-.5;
  float vignette=1.-.41*dot(edge,edge);
  col*=vignette*exposure*mix(.95,1.,max(day,alien));
  vec3 mapped=film(col)+vec3(.00142,.00169,.0023)*(1.-day);
  float luma=dot(mapped,vec3(.2126,.7152,.0722));
  mapped=mix(vec3(luma),mapped,.96);
  gl_FragColor=vec4(mapped,1.);
  #include <colorspace_fragment>
  gl_FragColor.rgb+=vec3((h2(gl_FragCoord.xy)-.5)*.004);
}
`

