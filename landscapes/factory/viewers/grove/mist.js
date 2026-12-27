import {air,shadows} from './light.js'
// A short, half-resolution march in the light volume. River distance comes
// from the surveyed reach. The longer atmospheric path lives in the surface
// shader, so the reflected stand and the sky have the same distant haze.
export const mist=air+shadows+`
uniform float fall;
uniform vec3 eye;
uniform mat4 inverseVP;
uniform sampler2D depthView,courseMap;
uniform vec2 courseRange;
varying vec2 st;

void main(){
  float z=texture2D(depthView,st).r;
  vec4 hit=inverseVP*vec4(st*2.-1.,z*2.-1.,1.);
  vec3 ray=hit.xyz/hit.w-eye;
  float distanceToSurface=length(ray);
  ray/=distanceToSurface;
  float wet=-(eye.y+eye.z*fall)/(ray.y+ray.z*fall);
  if(dry<.5&&wet>0.)distanceToSurface=min(distanceToSurface,wet);
  float limit=min(82.,distanceToSurface);
  float glow=pow(max(0.,dot(ray,sun)),12.);
  const int count=22;
  float dt=limit/float(count),fog=0.,shaft=0.;
  float offset=.09+.82*h2(gl_FragCoord.xy);
  for(int i=0;i<count;i++){
    float s=(float(i)+offset)*dt;
    vec3 p=eye+ray*s;
    float height=max(0.,p.y+p.z*fall-datum);
    vec2 course=texture2D(courseMap,vec2(.5,(p.z-courseRange.x)/courseRange.y)).rg;
    float channel=dry>.5?0.:1.-smoothstep(course.y*.66,course.y+8.,abs(p.x-course.x));
    float nd=nv(p.xz*.099+vec2(p.y*.11+time*.014,p.y*.31-time*.018));
    float veil=channel*exp(-abs(height-(1.97+nd*4.06))*.52);
    float density=veil*smoothstep(.24,.81,nd)*.0085+.00118*exp(-height*.078);
    vec3 q=(sunClip*vec4(p,1.)).xyz*.5+.5;
    float seen=step(q.z-.0004,texture2D(occluders,q.xy).x);
    float edge=max(abs(q.y-.5),abs(q.x-.5));
    float sunlit=mix(seen,.47,smoothstep(.43,.5,edge));
    float near=1.-exp(-s*.056);
    fog+=density*dt*near;
    shaft+=sunlit*dt*near*(density+.0018*exp(-height*.067));
  }
  float color=(.52+glow*.91)*(1.-.68*day);
  vec3 cool=mix(vec3(.107,.124,.152),vec3(.11,.39,.45),alien);
  vec3 lit=(.043+.348*glow)*lightColor*vec3(1.,.693,.51)*shaft*(1.-.69*rain);
  gl_FragColor=vec4((cool*fog+lit)*color,min(.39,fog*.42));
}`

