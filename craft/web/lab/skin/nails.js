// The nails are a mesh of their own with an ordinary material, which the whole room lights, while the skin they lie on stands in the shade of the hand, the
// body and the clothes. So they shone like painted ones, half as bright again as in the photographs. Here soft light reaches a nail only as far as it reaches the
// skin under it, which the skin has worked out already. And as its bed is full of blood, it reddens and pales with that skin when a hand hangs or is held up.
// Where a finger bends about its true axes (hands.js), its nail goes with the skin and not with the skeleton's bone.

import {SKY,SKY_HIGH,THIN,WHOLE} from './shader.js'
import {WIDE} from '../living/shader.js'
import {nearest} from '../twins.js'
import {RIDE} from './hands.js'

const f=x=>x.toFixed(1)

export function nails({T,stage,u}){
  const mesh=stage.meshes.Nails,body=stage.body,nothing={dispose(){}}
  if(!mesh)return nothing
  const G=mesh.geometry,p=G.attributes.position,n=p.count,index=G.index.array,B=body.geometry.attributes
  // Each nail is a piece by itself: which one a point belongs to.
  const of=Uint32Array.from({length:n},(_,i)=>i),root=i=>{while(of[i]!==i)i=of[i]=of[of[i]];return i}
  for(let i=0;i<index.length;i+=3)for(const j of [1,2]){const a=root(index[i]),b=root(index[i+j]);if(a!==b)of[Math.max(a,b)]=Math.min(a,b)}
  const list=[...new Set(Array.from({length:n},(_,i)=>root(i)))],middle=new Float32Array(3*list.length),many=new Uint32Array(list.length)
  for(let i=0;i<n;i++){const k=list.indexOf(root(i));many[k]++;middle[3*k]+=p.getX(i);middle[3*k+1]+=p.getY(i);middle[3*k+2]+=p.getZ(i)}
  for(let k=0;k<middle.length;k++)middle[k]/=many[k/3|0]
  const under=nearest(B.position.array,middle),at=new Float32Array(2*n),face=new Float32Array(3*n),on=new Float32Array(n)
  for(let i=0;i<n;i++){const v=under[list.indexOf(root(i))];on[i]=v;at.set([B.uv.getX(v),B.uv.getY(v)],2*i);face.set([B.normal.getX(v),B.normal.getY(v),B.normal.getZ(v)],3*i)}
  G.setAttribute('nailAt',new T.BufferAttribute(at,2));G.setAttribute('nailFace',new T.BufferAttribute(face,3));G.setAttribute('nailOn',new T.BufferAttribute(on,1))
  const none=new T.DataTexture(new Float32Array(4),1,1,T.RGBAFormat,T.FloatType);none.needsUpdate=true
  const lives={livingNow:{value:none},nailLives:{value:0}},before=mesh.onBeforeRender
  mesh.onBeforeRender=function(...a){const now=stage.others?.living?.uniforms?.livingNow?.value;lives.livingNow.value=now??none;lives.nailLives.value=now?1:0;before.apply(this,a)} // that study comes later and may go again
  const hand=u.handG&&['Left','Right'].map(k=>stage.skeleton.bones.findIndex(b=>b.name===k+'Hand'))
  const off=stage.patch(mesh,'skin',s=>{
    if(hand){
      for(const k of ['handOn','handG','handT'])s.uniforms[k]=u[k]
      s.vertexShader=s.vertexShader.replace('#include <skinning_pars_vertex>',`#include <skinning_pars_vertex>
#ifdef USE_SKINNING
uniform float handOn;${RIDE}
mat4 nailBone(float bone,mat4 old){
  for(int s=0;s<2;s++){int b=int(bone+.5)-(s==0?${hand[0]}:${hand[1]})-1;if(b>=0&&b<20&&handOn>.5){int i=15*s+3*(b/4)+min(b%4,2);vec4 g=handG[i];
    return getBoneMatrix(float(s==0?${hand[0]}:${hand[1]}))*mat4(vec4(handBy(g,vec3(1.,0.,0.)),0.),vec4(handBy(g,vec3(0.,1.,0.)),0.),vec4(handBy(g,vec3(0.,0.,1.)),0.),vec4(handT[i].xyz*.001,1.));}}
  return old;
}
#endif`).replace('#include <skinbase_vertex>',`#include <skinbase_vertex>
#ifdef USE_SKINNING
boneMatX=nailBone(skinIndex.x,boneMatX);boneMatY=nailBone(skinIndex.y,boneMatY);boneMatZ=nailBone(skinIndex.z,boneMatZ);boneMatW=nailBone(skinIndex.w,boneMatW);
#endif`)
    }
    for(const k of ['skinSky','skinWindow','skinReady','skinRound','skinHalf','skinPigment','skinThin','skinTone'])s.uniforms[k]=u[k]
    Object.assign(s.uniforms,lives)
    s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>
attribute vec2 nailAt;attribute vec3 nailFace;attribute float nailOn;uniform highp sampler2D livingNow;uniform float nailLives;varying vec2 vNailAt;varying vec3 vNailFace;varying float vNailBlood;`)
      .replace('#include <skinnormal_vertex>',`#include <skinnormal_vertex>
vNailAt=nailAt;vec3 nailWay=nailFace;int nailIs=int(nailOn+.5);vNailBlood=nailLives>.5?texelFetch(livingNow,ivec2(nailIs%${WIDE},nailIs/${WIDE}),0).x:0.;
#ifdef USE_SKINNING
nailWay=vec4(skinMatrix*vec4(nailWay,0.)).xyz;
#endif
vNailFace=mat3(modelMatrix)*nailWay;`)
    s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
uniform sampler2D skinSky,skinThin;uniform highp sampler2DArray skinPigment;uniform vec4 skinWindow,skinTone;varying float vNailBlood;uniform float skinReady;uniform vec3 skinRound[9],skinHalf[9];varying vec2 vNailAt;varying vec3 vNailFace;
vec3 nailNine(const in vec3 r[9],vec3 n){return max(vec3(0.),r[0]+r[1]*n.y+r[2]*n.z+r[3]*n.x+r[4]*n.x*n.y+r[5]*n.y*n.z+r[6]*(3.*n.z*n.z-1.)+r[7]*n.x*n.z+r[8]*(n.x*n.x-n.y*n.y));}
vec3 nailInk(vec2 q){return texture(skinThin,(clamp(q,0.,1.)*vec2(63.,47.)+vec2(.5,${f(THIN.side+THIN.gap+.5)}))/vec2(${f(THIN.side)},${f(THIN.high)})).rgb;} // colour of skin by its melanin and blood
vec3 nailSky(){ // the share of the soft light that gets here past everything that stands in its way
  const vec2 size=vec2(${f(SKY+WHOLE.skyGap+WHOLE.sky)},${f(SKY_HIGH)});vec2 q=(vNailAt-skinWindow.xy)/skinWindow.zw;vec3 n=normalize(vNailFace),all=nailNine(skinRound,n);
  float in_=skinWindow.z>.999?1.:smoothstep(0.,.05,min(min(q.x,q.y),1.-max(q.x,q.y)));vec4 c=in_>0.?in_*texture(skinSky,clamp(q,0.,1.)*${f(SKY)}/size):vec4(0.);
  if(c.a<.99){vec4 w=texture(skinSky,(vec2(${f(SKY+WHOLE.skyGap)},0.)+clamp(vNailAt,0.,1.)*${f(WHOLE.sky)})/size);w.rgb*=clamp((all+1e-4)/(nailNine(skinHalf,n)+1e-4),.6,1.6);c+=(1.-c.a)*w;}
  return mix(vec3(1.),clamp(c.rgb/max(c.a,1e-3)/max(all,vec3(1e-4)),0.,1.),skinReady*smoothstep(.01,.12,c.a));
}`)
      .replace('#include <map_fragment>',`#include <map_fragment>
{vec2 ink=textureLod(skinPigment,vec3(vNailAt,0.),4.).rg+vec2(0.,skinTone.w);diffuseColor.rgb*=nailInk(ink+vec2(0.,vNailBlood))/max(nailInk(ink),vec3(1e-3));}`)
      .replace('#include <lights_fragment_maps>',`#include <lights_fragment_maps>
#ifdef ENVMAP_TYPE_CUBE_UV
{vec3 seen=nailSky();iblIrradiance*=seen;radiance*=dot(seen,vec3(.3333));}
#endif`)
  })
  return {dispose(){off();mesh.onBeforeRender=before;none.dispose();for(const k of ['nailAt','nailFace','nailOn'])G.deleteAttribute(k)}}
}
