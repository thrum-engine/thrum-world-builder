// How hair takes light. Shared by brows, lashes, down and scalp hair.
// The table (hair_optics.py) holds what one hair does to light from every side; this adds what hairs do to each other.

import * as T from 'three'

const A=64,B=32,C=16 // samples around the hair, along it, and in darkness

export async function loadOptics(){
  const raw=await fetch('/lab/hair/optics.bin').then(r=>{if(!r.ok)throw new Error('hair/optics.bin is missing');return r.arrayBuffer()})
  const split=A*B*C*4*2
  const lobes=new T.Data3DTexture(new Uint16Array(raw,0,split/2),A,B,C)
  const shares=new T.DataTexture(new Uint16Array(raw,split),B,C,T.RGBAFormat,T.HalfFloatType)
  lobes.format=T.RGBAFormat
  lobes.type=T.HalfFloatType
  for(const t of [lobes,shares]){t.minFilter=t.magFilter=T.LinearFilter;t.unpackAlignment=1;t.needsUpdate=true}
  return {hairLobes:{value:lobes},hairShares:{value:shares}}
}

export const glsl=`
precision highp sampler3D;
uniform sampler3D hairLobes;uniform sampler2D hairShares;
uniform vec3 roomLight[9];
const float SCALE=.052;            // tilt of the cuticle's scales, radians
const vec3 EU=vec3(.419,.697,1.37),PHEO=vec3(.187,.4,1.05);
float bell(float x,float v){return exp(-.5*x*x/v)/sqrt(6.2831853*v);}
vec3 darkness(vec3 sigma){return sqrt(clamp(sigma/8.,0.,1.))*(15./16.)+.5/16.;}
// Light from everywhere, seen by a surface facing n, already divided by pi.
vec3 roomAt(vec3 n){
  return max(vec3(0.),roomLight[0]+roomLight[1]*n.y+roomLight[2]*n.z+roomLight[3]*n.x+roomLight[4]*n.x*n.y+roomLight[5]*n.y*n.z
    +roomLight[6]*(3.*n.z*n.z-1.)+roomLight[7]*n.x*n.z+roomLight[8]*(n.x*n.x-n.y*n.y));
}
// What a full head of this hair looks like in even light (Chiang et al., equation 9).
vec3 thickColour(vec3 sigma){return exp(-5.888*sqrt(sigma));}
// shine: how much of the white surface reflection is left. Worn, dry scales scatter most of it; a film of water brings it back.
struct Hair{vec3 way;vec3 eye;vec3 sigma;float rough;float slip;float deep;float shine;};
// What a hair passes on ahead, sends back, and sends back after many others: the same for every light.
struct Pass{vec3 ahead;vec3 back;vec3 many;float w;vec3 d;};
Pass passing(Hair h){
  float w=asin(min(.9995,abs(dot(h.eye,h.way))))/1.5550883*(31./32.)+.5/32.;
  vec3 d=darkness(h.sigma);
  vec4 r=textureLod(hairShares,vec2(w,d.r),0.),g=textureLod(hairShares,vec2(w,d.g),0.),k=textureLod(hairShares,vec2(w,d.b),0.);
  return Pass(vec3(r.x,g.x,k.x),vec3(r.y,g.y,k.y),vec3(r.z,g.z,k.z),w,d);
}
// Light of strength one from direction l, after passing about tau other hairs. deep: how much hair lies behind, 0..1.
vec3 hairDirect(Hair h,Pass m,vec3 l,float tau){
  float so=dot(h.eye,h.way),si=dot(l,h.way),sum=so+si+h.slip;
  vec3 a=h.eye-so*h.way,b=l-si*h.way;
  float c=clamp(dot(a,b)/sqrt(max(1e-8,dot(a,a)*dot(b,b))),-1.,1.),u=acos(c)/3.14159265*(63./64.)+.5/64.,v=h.rough;
  vec4 r=textureLod(hairLobes,vec3(u,m.w,m.d.r),0.),g=textureLod(hairLobes,vec3(u,m.w,m.d.g),0.),k=textureLod(hairLobes,vec3(u,m.w,m.d.b),0.);
  vec3 one=vec3(h.shine*r.x*bell(sum+2.*SCALE,v))+vec3(r.y,g.y,k.y)*bell(sum-SCALE,v*.35)+vec3(r.z,g.z,k.z)*bell(sum-4.*SCALE,v*3.)+vec3(r.w,g.w,k.w)*bell(sum,v*4.);
  float straight=exp(-tau);
  // Light that came through other hairs: tinted at each, and from a wider and wider cone.
  vec3 through=exp(-tau*(1.-m.ahead))-straight;
  float wide=bell(sum,v*4.+.12);
  vec3 soft=(m.back*(1.+c)+m.ahead*(1.-c))/6.2831853*wide;
  return straight*one+through*soft+(straight+through)*m.many*h.deep*.7*.6366*wide*sqrt(max(0.,1.-si*si));
}
vec3 hairDirect(Hair h,vec3 l,float tau){return hairDirect(h,passing(h),l,tau);}
`

// The nine numbers of a room that has been turned by so much about the upright, as three.js turns an environment.
export function turnedRoom(room,angle){
  const c=Math.cos(angle),s=Math.sin(angle),mix=(...parts)=>parts.reduce((v,[k,w])=>v.addScaledVector(room[k],w),new T.Vector3())
  const A=[[6,3*s*s],[7,c*s],[8,c*c+1]],C=[[6,3*c*c],[7,-c*s],[8,s*s+1]] // what x² and z² get, with y² written as 1-x²-z²
  return [room[0].clone(),room[1].clone(),mix([2,c],[3,-s]),mix([2,s],[3,c]),mix([4,c],[5,s]),mix([4,-s],[5,c]),
    mix(...C.map(([k,w])=>[k,w/3]),...A.map(([k,w])=>[k,-w/6])),mix([6,6*c*s],[7,c*c-s*s],[8,-2*c*s]),mix(...A.map(([k,w])=>[k,w/2]))]
}

// The room's light as nine numbers a colour, read back once from the blurred environment three.js already keeps.
export function readRoom(renderer,environment,intensity=1){
  const out=Array.from({length:9},()=>new T.Vector3())
  if(!environment)return out
  const W=32,H=16,high=environment.image?.height??256,top=Math.log2(high)-2
  const material=new T.ShaderMaterial({
    defines:{ENVMAP_TYPE_CUBE_UV:'',CUBEUV_TEXEL_WIDTH:1/(3*Math.max(2**top,7*16)),CUBEUV_TEXEL_HEIGHT:1/high,CUBEUV_MAX_MIP:`${top}.0`},
    uniforms:{envMap:{value:environment}},depthTest:false,depthWrite:false,toneMapped:false,
    vertexShader:'varying vec2 at;void main(){at=uv;gl_Position=vec4(position.xy,0.,1.);}',
    fragmentShader:`varying vec2 at;uniform sampler2D envMap;
#include <common>
#include <cube_uv_reflection_fragment>
void main(){float a=at.x*6.2831853,b=at.y*3.14159265;gl_FragColor=vec4(textureCubeUV(envMap,vec3(sin(b)*sin(a),cos(b),sin(b)*cos(a)),1.).rgb,1.);}`
  })
  const target=new T.WebGLRenderTarget(W,H,{type:T.FloatType,depthBuffer:false}),quad=new T.Mesh(new T.PlaneGeometry(2,2),material),scene=new T.Scene()
  scene.add(quad)
  const was=renderer.getRenderTarget()
  renderer.setRenderTarget(target)
  renderer.render(scene,new T.Camera())
  const px=new Float32Array(4*W*H)
  renderer.readRenderTargetPixels(target,0,0,W,H,px)
  renderer.setRenderTarget(was)
  target.dispose();material.dispose();quad.geometry.dispose()
  // Fit the same nine shapes the shader adds up; they are orthogonal over the sphere.
  const shape=(x,y,z)=>[1,y,z,x,x*y,y*z,3*z*z-1,x*z,x*x-y*y],sum=out.map(()=>[0,0,0]),norm=new Array(9).fill(0)
  for(let j=0;j<H;j++)for(let i=0;i<W;i++){
    const a=(i+.5)/W*2*Math.PI,b=(j+.5)/H*Math.PI,w=Math.sin(b),s=shape(Math.sin(b)*Math.sin(a),Math.cos(b),Math.sin(b)*Math.cos(a)),p=4*(j*W+i)
    for(let k=0;k<9;k++){norm[k]+=w*s[k]*s[k];for(let c=0;c<3;c++)sum[k][c]+=w*s[k]*px[p+c]}
  }
  out.forEach((v,k)=>v.fromArray(sum[k]).multiplyScalar(intensity/norm[k]))
  return out
}
