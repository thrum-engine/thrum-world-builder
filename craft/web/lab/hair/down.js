// Down: the fine pale hair of bare skin, every hair of it, as thrum_pipeline/sculpt/joint/down.py read it from somebody's pictures.
//
// A hair is a hundredth of a millimetre or two thick, much thinner than a point of the picture, so each is drawn as a soft line of one point's width that covers as much of
// what is behind it as the hair would. Moved by less than a point it covers the same amount in all, so nothing flickers.
// It hardly takes any light away. Most of what falls on it goes through, so one sees the skin behind it, and against brightly lit skin nothing else. Where the lamp only
// grazes the skin the hair still stands in full light, and where it stands before something dark its edge glows.
// How much of the person the picture shows decides how much one sees of them: up to a face every hair is there, from a head and shoulders on they run into a sheen. Then each
// is drawn wider and fainter, and all of them together cover as much as before.

import * as T from 'three'
import {glsl as lightGlsl} from './light.js'
import {probeGlsl} from './probe.js'
import {SKY,SKY_HIGH,WHOLE} from '../skin/shader.js'

const FORM=2 // the same number as in down.py
const ROWS=5
const NEAR=.25,FAR=.33 // metres of the person from top to bottom of the picture: single hairs up to the first, only a sheen from the second on
const MELT=1.3 // millimetres to either side over which a hair is spread there

export async function load(id){
  const base=`/lab/hair/${id}/down`
  for(let tries=1;;tries++){
    const head=await fetch(base+'.json',{cache:'no-cache'}).then(r=>r.ok&&!/html/.test(r.headers.get('content-type')??'')?r.json():null).catch(()=>null)
    if(!head)throw new Error(`No down has been made for ${id} yet. Make it with: python -m thrum_pipeline.sculpt.joint.down`)
    if(head.version!==FORM)throw new Error(`The down of ${id} was made for another version of this page and has to be made again`)
    const file=await fetch(base+'.bin',{cache:'no-cache'}).then(r=>r.arrayBuffer())
    if(file.byteLength===head.bytes)return {...head,hairs:new Uint32Array(file)}
    if(tries>4)throw new Error(`The two files of ${id}'s down do not belong together; it has to be made again`)
    await new Promise(r=>setTimeout(r,800)) // somebody is making it anew at this very moment
  }
}

const vertex=side=>`
#include <common>
attribute uvec4 hair;attribute uint place;
uniform float pixels,share,show,strong,wet,sheen,stack,edge;uniform vec3 parts;uniform vec4 look; // look: how wide the shine is along a hair, how much its slope differs from one to the next, how much white shine there is, how wide a line is drawn
uniform vec3 keyWay,keyLight,rimWay,rimLight,colour;uniform float count;
uniform highp sampler2D skinSeen,skinSky;uniform vec4 skinWindow;uniform float skinSize,skinReady;
centroid varying vec3 vLight;varying vec4 vLine; // across, half the hair, half the line, in points; how much of what is behind it one does not see
${probeGlsl(side)}
${lightGlsl}
float bits(uint v,int at,int n){return float((v>>uint(at))&((1u<<uint(n))-1u))/float((1u<<uint(n))-1u);}
// How much of the lamp, and of the light all round, gets to this place of the skin: what the skin itself has worked out.
vec2 reaching(vec2 uv,vec3 n){
  if(skinReady<.5)return vec2(1.);
  vec2 q=(uv-skinWindow.xy)/skinWindow.zw;bool fine=all(greaterThan(q,vec2(.01)))&&all(lessThan(q,vec2(.99)));
  vec2 size=vec2(skinSize+${(WHOLE.lightGap+WHOLE.light).toFixed(1)},max(skinSize,${WHOLE.light.toFixed(1)}));
  vec2 v=textureLod(skinSeen,(fine?q*skinSize:vec2(skinSize+${WHOLE.lightGap.toFixed(1)},0.)+uv*${WHOLE.light.toFixed(1)})/size,0.).rg;
  const vec2 all_=vec2(${(SKY+WHOLE.skyGap+WHOLE.sky).toFixed(1)},${SKY_HIGH.toFixed(1)});
  vec4 s=textureLod(skinSky,(fine?q*${SKY.toFixed(1)}:vec2(${(SKY+WHOLE.skyGap).toFixed(1)},0.)+uv*${WHOLE.sky.toFixed(1)})/all_,0.);
  float open=s.a>.02?dot(s.rgb/s.a,vec3(.33))/max(3.14159*dot(roomAt(n),vec3(.33)),1e-4):1.;
  return vec2(v.g>.02?clamp(v.r/v.g,0.,1.):1.,clamp(open,0.,1.));
}
void main(){
  float t=position.x,id=float(gl_InstanceID);
  vec3 a=placeOf(float(hair.x&131071u)),b=placeOf(float(hair.y&131071u)),c=placeOf(float(hair.z&131071u));
  vec3 X=normalize(b-a),N=normalize(cross(b-a,c-a)),V=cross(N,X),root=a+(b-a)*bits(hair.x,17,7)+(c-a)*bits(hair.x,24,7);
  vec3 to=normalize(cameraPosition-root);
  float facing=dot(N,to),kept=clamp((share*1.1-id/count)/(share*.1),0.,1.);
  gl_Position=vec4(2.,2.,2.,1.);vLight=vec3(0.);vLine=vec4(0.);
  if(facing<-.35||kept<=0.)return;
  float len=.0004*pow(35.,bits(hair.y,17,8)),lift=bits(hair.y,25,7)*(1.-.75*wet),turn=6.2831853*bits(hair.z,17,10),bend=2.*bits(hair.w,8,8)-1.,r=2.56e-5*bits(hair.w,0,8)*strong*show*kept/share,own=bits(hair.w,16,6);
  vec3 skin=vec3(exp(1.5*bits(hair.w,22,5)),1.,exp(-1.5*bits(hair.w,27,5)));skin/=dot(skin,vec3(.2126,.7152,.0722)); // the colour of the skin it stands on
  vec3 d=cos(turn)*X+sin(turn)*V,s=cross(N,d),e=cos(bend)*d+sin(bend)*s;
  vec3 M=.5*len*(cos(lift)*d+sin(lift)*N),E=M+.5*len*(cos(.4*lift)*e+sin(.4*lift)*N);
  vec3 at=root+N*2e-5+2.*t*(1.-t)*M+t*t*E,way=normalize(mix(M,E-M,t));
  vec4 v=viewMatrix*vec4(at,1.);
  vec3 w=(viewMatrix*vec4(way,0.)).xyz,aside=normalize(cross(w,v.xyz)+1e-9);
  float tall=-2.*v.z/projectionMatrix[1][1],point=tall/pixels,melt=sheen*smoothstep(${NEAR.toFixed(3)},${FAR.toFixed(3)},tall);
  // A sheen has no hairs in it: there each is as strong as all the others, and wide.
  // Toward an outline hairs lie one behind the other. All of them together make the skin there lighter by a few hundredths and no more; one in thirty still stands out by itself.
  // stack: what they cover of the skin seen from above.
  float deep=edge*stack/max(abs(facing),.02);r*=mix((1.-exp(-deep))/deep,1.,.5*step(.965,own));
  // No down is thicker than two hundredths of a millimetre. What asks for more than that is brighter instead.
  float bright=max(1.,r/1.1e-5);r/=bright;
  float thin=1.-.8*t*t,half_=r*thin,wide=max(look.w*point,mix(0.,${(MELT/1e3).toFixed(5)}*(.3+.7*clamp(facing,0.,1.)),melt));
  float reach=half_+wide+.6*point;
  v.xyz+=aside*position.y*reach;
  v.z+=wide*melt; // what is spread out does not go into the skin beside it
  gl_Position=projectionMatrix*v;

  vec3 eye=normalize(cameraPosition-at);
  Hair h=Hair(way,eye,vec3(.03),look.x,look.y*(own-.5),0.,look.z);
  Pass m=passing(h);
  vec2 here=reaching(unpackUnorm2x16(place),N);
  // A hair stands a little above the skin, and still has the lamp where the skin has lost it.
  float lamp=here.x*smoothstep(-.16,.06,dot(N,keyWay)),behind=smoothstep(-.3,.1,dot(N,rimWay));
  float through=clamp(m.ahead.x,0.,.95);
  vLight=bright*smoothstep(-.12,.3,t)*colour*skin*(parts.x*hairDirect(h,m,keyWay,0.)*keyLight*lamp+parts.y*hairDirect(h,m,rimWay,0.)*rimLight*behind+parts.z*(1.-through)*roomAt(N)*here.y);
  vLine=vec4(position.y*reach/point,half_/point,wide/point,min(1.,bright*(1.-through)));
}`

const fragment=`
#include <common>
centroid varying vec3 vLight;varying vec4 vLine; // centroid: at the edge of so thin a strip the light would be read outside it and come out below nothing, a black speck
float upTo(float x){x=clamp(x,-1.,1.);return x<0.?.5*(1.+x)*(1.+x):1.-.5*(1.-x)*(1.-x);} // a line of width 1 to either side that fades evenly, summed up from the left
void main(){
  float cover=upTo((vLine.x+vLine.y)/vLine.z)-upTo((vLine.x-vLine.y)/vLine.z);
  gl_FragColor=vec4(vLight,1.);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  gl_FragColor=vec4(gl_FragColor.rgb*cover,cover*clamp(vLine.w,0.,1.));
}`

export class Down{
  constructor(stage,data,shared,probe){
    Object.assign(this,{stage,data,on:true,meshes:[],ball:new T.Sphere(),frustum:new T.Frustum(),M:new T.Matrix4()})
    const strip=[],index=[]
    for(let i=0;i<ROWS;i++)strip.push(i/(ROWS-1),-1,0,i/(ROWS-1),1,0)
    for(let i=0;i<ROWS-1;i++)index.push(2*i,2*i+1,2*i+2,2*i+2,2*i+1,2*i+3)
    const position=new T.Float32BufferAttribute(strip,3),none=this.none=new T.DataTexture(new Uint8Array([255,255,255,255]),1,1);none.needsUpdate=true
    // The skin's own maps of light, where it has any: the same uniforms, so they are always as the skin has them.
    this.uniforms=Object.assign({share:{value:1},strong:{value:data.strong??1},sheen:{value:1},stack:{value:data.stack??.05},edge:{value:6},parts:{value:new T.Vector3(1,1,1)},look:{value:new T.Vector4(.035,.16,.6,.75)},colour:{value:new T.Vector3(...(data.colour??[1,1,1]))},skinSeen:{value:none},skinSky:{value:none},skinWindow:{value:new T.Vector4(0,0,1,1)},skinSize:{value:1},skinReady:{value:0}},shared,probe.uniforms)
    const W=5
    for(const run of data.runs){
      const g=new T.InstancedBufferGeometry(),part=data.hairs.subarray(W*run.first,W*(run.first+run.count)),hair=new Uint32Array(4*run.count),place=new Uint32Array(run.count)
      for(let i=0;i<run.count;i++){hair[4*i]=part[W*i];hair[4*i+1]=part[W*i+1];hair[4*i+2]=part[W*i+2];hair[4*i+3]=part[W*i+3];place[i]=part[W*i+4]}
      g.setAttribute('position',position);g.setIndex(index)
      g.setAttribute('hair',new T.InstancedBufferAttribute(hair,4));g.setAttribute('place',new T.InstancedBufferAttribute(place,1))
      g.instanceCount=run.count
      const material=new T.ShaderMaterial({uniforms:{...this.uniforms,count:{value:run.count},share:{value:1},show:{value:1}},vertexShader:vertex(probe.side),fragmentShader:fragment,transparent:true,depthWrite:false,side:T.DoubleSide,
        blending:T.CustomBlending,blendSrc:T.OneFactor,blendDst:T.OneMinusSrcAlphaFactor})
      const m=new T.Mesh(g,material)
      Object.assign(m,{name:'Down '+run.name,frustumCulled:false,renderOrder:2,userData:{run}})
      this.meshes.push(m);stage.scene.add(m)
    }
  }

  step(){
    const {stage,uniforms:u,frustum,ball,M}=this,{camera}=stage,skin=stage.others?.skin?.uniforms
    if(skin!==this.skin){ // the skin came, went or was made anew
      this.skin=skin
      for(const m of this.meshes)for(const k of ['skinSeen','skinSky','skinWindow','skinSize','skinReady'])m.material.uniforms[k]=skin?.[k]??u[k]
    }
    // The skin's shader has a layer of down of its own: all the hairs that are too fine to be drawn, which light up where the skin turns away. How much there is of it beside these is read from the
    // picture somebody was cast with (skin_down.py): without any the edge of a cheek was a third too dark and too red, like a drawn outline. Where nobody has read it, these take its place.
    const fuzz=skin?.skinMore?.value,least=fuzz?.down??0
    if(fuzz){if(this.on&&fuzz.w!==least){this.fuzz=fuzz.w;fuzz.w=least}else if(!this.on&&this.fuzz!==undefined){fuzz.w=this.fuzz;this.fuzz=undefined}}
    camera.updateMatrixWorld()
    frustum.setFromProjectionMatrix(M.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse))
    for(const m of this.meshes){
      const {run}=m.userData
      ball.center.copy(stage.follow(run.bone,run.middle));ball.radius=run.reach*1.15+.01
      m.visible=this.on&&frustum.intersectsSphere(ball)
      if(!m.visible)continue
      // From further away fewer hairs do, each for several.
      const near=Math.max(.05,ball.center.distanceTo(camera.position)-ball.radius),tall=2*near/camera.projectionMatrix.elements[5],few=Math.min(1,Math.max(0,(tall-FAR)/.4)),share=(1+(Math.min(1,(run.least??1))-1)*few)*(stage.tier==='phone'?.35:1)
      // In a picture of her from head to knee or more nothing of them is left to see.
      const there=1-Math.min(1,Math.max(0,(tall-1)/.6)),show=there*there*(3-2*there)
      m.material.uniforms.share.value=share;m.material.uniforms.show.value=show;m.geometry.instanceCount=Math.ceil(m.userData.run.count*Math.min(1,share*1.1))
      if(show<=0)m.visible=false
    }
  }
  show(on){this.on=on;this.step()}
  dispose(){
    const fuzz=this.skin?.skinMore?.value;if(fuzz&&this.fuzz!==undefined)fuzz.w=this.fuzz
    for(const m of this.meshes){m.removeFromParent();m.geometry.dispose();m.material.dispose()}
    this.none.dispose()
  }
}

// In place of the down that short.js draws. `short` steps, shows and disposes of this as of its own.
export async function grow(stage,shared,probe,short){
  if(new URLSearchParams(location.search).get('down')==='old')return null // to compare
  const data=await load(stage.id).catch(e=>{console.warn(e.message)})
  if(!data)return null
  if(stage.about?.sha256&&data.glb_sha256!==stage.about.sha256)console.warn(`Down for ${stage.id} was made on an older sculpt; run thrum_pipeline.sculpt.joint.down again`)
  const used=new Set(probe.index.array),H=data.hairs
  for(let i=0;i<H.length;i+=5)used.add(H[i]&131071).add(H[i+1]&131071).add(H[i+2]&131071)
  probe.index=new T.BufferAttribute(Uint32Array.from(used),1)
  const down=new Down(stage,data,shared,probe),old=short.meshes.down,step=short.step.bind(short)
  if(old){old.removeFromParent();old.geometry.dispose();old.material.dispose()}
  short.meshes.down={get visible(){return down.on},set visible(v){down.show(v)},removeFromParent(){down.dispose()},geometry:{dispose(){}},material:{dispose(){}}}
  short.down=down
  short.step=()=>{step();down.step()}
  return down
}
