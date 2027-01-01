// The loose single hairs that fly round the outline of the hair of the head. Numbers from thrum_pipeline.sculpt.joint.hair_stray, one small file a character: how many there are where, how far out
// they run, how dark each looks. They are laid over the locks as those lie when the page opens (stray_lay.js), and hang on them: they swing, turn and bend with their lock, and bend further in moving air.
//
// A hair is thinner than a point, and the page mixes light before the film curve, which presses everything as bright as a white wall into nearly the same white: a tenth of a point covered would
// leave no trace, though a photograph shows it. So these hairs are drawn last, over the finished picture, in the numbers one sees. What a hair leaves there is its `ink`: how dark it is times how wide, in
// millimetres, and that is the same at any size of the picture. What stands in front of them the lens knows, and how much it blurs at their distance.

import * as T from 'three'
import {glsl as lightGlsl} from './light.js'
import {volumeGlsl} from './long.js'
import {locks,surface,work} from './stray_lay.js'

const N=24,ROWS=1024,REACH=4 // points a hair; hairs in one column of the textures; how many points of a lock before and after tell which way it runs
const FORM=1
const quad='precision highp float;void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));gl_Position=vec4(p*2.-1.,0.,1.);}'
const books=K=>`
const int N=${N},K=${K},HAIR_ROWS=2048;
ivec2 spot(int clump,int k){return ivec2(k+K*(clump/HAIR_ROWS),clump%HAIR_ROWS);}
ivec2 at(int id,int k){return ivec2(k+N*(id/${ROWS}),id%${ROWS});}
ivec2 page(int id,int k){return ivec2(k+2*(id/${ROWS}),id%${ROWS});}
float chance(float n){uint h=uint(int(floor(n*16.+.5)));h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;h^=h>>16;return float(h>>8)/16777216.;}`

// First: where each point would be if its hair were a part of its lock, and the air that streams past it. A single hair weighs so little that it follows the air within a twentieth of a second.
const hold=K=>`precision highp float;precision highp int;precision highp sampler2D;
layout(location=0) out vec4 outPlace;layout(location=1) out vec4 outAir;
uniform sampler2D clumpPlace,clumpSide,strayHold,strayBook,strayWas,strayAir;uniform int strayCount;uniform float strayStep,strayTime;
${books(K)}
vec3 lies(int c,int k){return texelFetch(clumpPlace,spot(c,min(k+${REACH+1},K-1)),0).xyz-texelFetch(clumpPlace,spot(c,max(k-${REACH+1},0)),0).xyz;}
WIND
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);int k=px.x%N,id=px.y+${ROWS}*(px.x/N);
  if(id>=strayCount){outPlace=outAir=vec4(0.);return;}
  vec4 B=texelFetch(strayBook,page(id,0),0),H=texelFetch(strayHold,px,0);
  int c=int(B.x);float x=min(B.y+B.z*float(k),float(K-1)-.001);int i=int(x);
  // The axes of the lock turn evenly from one of its points to the next, or a hair would break there.
  float f=x-float(i);
  vec3 a=texelFetch(clumpPlace,spot(c,i),0).xyz,b=texelFetch(clumpPlace,spot(c,i+1),0).xyz,way=normalize(mix(lies(c,i),lies(c,i+1),f)),side=mix(texelFetch(clumpSide,spot(c,i),0).xyz,texelFetch(clumpSide,spot(c,i+1),0).xyz,f);
  side=normalize(side-way*dot(side,way));
  vec3 p=mix(a,b,f)+way*H.x+side*H.y+cross(way,side)*H.z;
  vec4 was=texelFetch(strayWas,px,0);
  vec3 moved=p-was.xyz,past=windHere(p);
  bool fresh=was.w<.5||dot(moved,moved)>.02||strayStep<=0.;
  if(!fresh){vec3 v=moved/strayStep;past-=v*min(1.,6./max(1e-3,length(v)));}
  float n=float(id),gust=length(past);
  past+=.22*gust*vec3(sin(strayTime*(31.+17.*chance(n+3.))+4.*float(k)/float(N)+6.28*chance(n)),sin(strayTime*(27.+19.*chance(n+5.))+6.28*chance(n+1.)),sin(strayTime*(35.+15.*chance(n+7.))+3.*float(k)/float(N)+6.28*chance(n+2.)));
  outPlace=vec4(p,1.);
  outAir=vec4(fresh?windHere(p):mix(texelFetch(strayAir,px,0).xyz,past,1.-exp(-strayStep/.05)),1.);
}`

// Then: from its root on, piece by piece, each as long as ever, in the direction it has there bent by the air. So nothing stretches. And the light that falls on it there.
const bend=K=>`precision highp float;precision highp int;precision highp sampler2D;precision highp sampler3D;
layout(location=0) out vec4 outPlace;layout(location=1) out vec4 outLight;
uniform sampler2D strayPlace,strayAir,strayHold,strayBook;uniform int strayCount;uniform float strayGives;
uniform vec3 keyWay,keyLight,rimWay,rimLight,eyeAt;uniform sampler3D headField;uniform mat4 toHead;uniform vec3 fieldLow,fieldSpan;uniform vec4 skullBall;
${books(K)}
${lightGlsl}
${volumeGlsl}
float toSkull(vec3 p){vec3 q=((toHead*vec4(p,1.)).xyz-fieldLow)/fieldSpan;return any(lessThan(q,vec3(0.)))||any(greaterThan(q,vec3(1.)))?.05:texture(headField,q).r;}
// How much of a lamp in direction l reaches p: past the hair on the way, and past the head.
float reaches(vec3 p,vec3 l){
  float tau=0.,open=1.,t=.006;
  for(int i=0;i<5;i++){float d=.008*pow(1.7,float(i));vec3 q=p+l*(t+.5*d);tau+=hairWide(q)*d;open=min(open,.5+toSkull(q)*6./(t+.5*d));t+=d;}
  return exp(-.5*tau)*smoothstep(0.,1.,open);
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);int k=px.x%N,id=px.y+${ROWS}*(px.x/N);
  if(id>=strayCount){outPlace=outLight=vec4(0.);return;}
  vec4 C=texelFetch(strayBook,page(id,1),0);
  vec3 p=texelFetch(strayPlace,at(id,0),0).xyz,last=p,q=texelFetch(strayPlace,at(id,1),0).xyz,way=vec3(0.,-1.,0.),was=vec3(0.),held=vec3(0.);
  float s=0.;
  for(int i=1;i<=max(1,k);i++){
    // Its way there: with a little of the pieces before and after, for a hair does not turn on the spot.
    vec3 next=i<N-1?texelFetch(strayPlace,at(id,i+1),0).xyz:2.*q-last;float l=texelFetch(strayHold,at(id,i),0).w;
    vec3 d=normalize(q-last+1e-9),air=texelFetch(strayAir,at(id,i),0).xyz;d=normalize(d+.5*normalize(next-q+1e-9)+(i>1?.5*was:vec3(0.)));was=normalize(q-last+1e-9);last=q;q=next;
    if(i>1){float c=dot(d,held);if(c<.89)d=held*.89+normalize(d-held*c+1e-6)*.456;}
    held=d;
    s+=l;
    // A thin beam held at its root, or at both ends (C.y=0): how far it gives grows with the cube of what hangs free.
    float left=max(0.,C.x-s),much=strayGives*mix(.12*C.x*C.x*C.x*sin(3.14159*min(1.,s/C.x)),C.x*C.x*C.x-left*left*left,C.y);
    vec3 push=(air-d*dot(air,d))*much;push*=1./(1.+.6*length(push));
    way=normalize(d+push);
    if(i<=k)p+=way*l;
  }
  outPlace=vec4(p,1.);
  vec3 eye=normalize(eyeAt-p),up=normalize(p-skullBall.xyz);
  // What falls on it from the room comes from outside for the most part; from the head's side comes what hair throws back.
  vec3 light=.5*roomAt(normalize(up+.3*eye))+.25*roomAt(eye)+.25*roomAt(-eye);
  float a=dot(way,keyWay),b=dot(way,rimWay);
  light+=keyLight*(.3183*sqrt(max(0.,1.-a*a))*reaches(p,keyWay));
  if(dot(rimLight,vec3(1.))>0.)light+=rimLight*(.3183*sqrt(max(0.,1.-b*b))*reaches(p,rimWay));
  outLight=vec4(light*C.z,1.);
}`

const drawVertex=K=>`uniform highp sampler2D strayPlace,strayLight,strayBook,strayHow,strayBack;uniform float strayPixels,strayInk,strayWide,strayBlur,strayLens;uniform vec4 strayEye,skullBall;
out vec3 vLight;out vec4 vLine,vWall;out float vStrong;
${books(K)}
vec3 P(int id,int k){return texelFetch(strayPlace,at(id,k),0).xyz;}
void main(){
  int id=gl_InstanceID;float x=position.x*float(N-1);int i=min(int(x),N-2);float t=x-float(i);
  vec3 b=P(id,i),c=P(id,i+1),a=i>0?P(id,i-1):2.*b-c,e=i<N-2?P(id,i+2):2.*c-b,q=.5*(c-a),r=.5*(e-b),m=2.*(b-c)+q+r,n=3.*(c-b)-2.*q-r;
  vec4 v=viewMatrix*vec4(((m*t+n)*t+q)*t+b,1.);vec3 w=mat3(viewMatrix)*((3.*m*t+2.*n)*t+q);
  vec4 B=texelFetch(strayBook,page(id,0),0),C=texelFetch(strayBook,page(id,1),0);
  float far=max(.02,-v.z),pixel=far/(projectionMatrix[1][1]*strayPixels*.5),disc=strayEye.w>.5?min(strayEye.y*abs(far-strayEye.x)/far,strayEye.z):0.;
  // It fades to its tip.
  float ink=B.w*.001*strayInk*(1.-C.y*smoothstep(C.w,1.,position.x))/pixel,wide=max(max(strayWide,strayBlur/pixel),.8*ink+.6);
  wide=sqrt(wide*wide+1.91*disc*disc); // a disc spreads a line as this profile does that is 1.38 times as wide
  v.xyz+=normalize(cross(w,v.xyz))*position.y*(wide+.5)*pixel;
  gl_Position=v.z<-.02?projectionMatrix*v:vec4(2.,2.,2.,1.);
  vLight=mix(texelFetch(strayLight,at(id,i),0).rgb,texelFetch(strayLight,at(id,i+1),0).rgb,t);
  vLine=vec4(position.y*(wide+.5),wide,ink,far);vStrong=clamp(log(B.w/.017)/1.55,0.,1.);
  // The colour of the wall hard by, if there is any a little further out from the head.
  vec3 o=.5*(b+c)-skullBall.xyz;o.y=max(0.,o.y);o=mat3(viewMatrix)*o;vWall=vec4(0.,0.,0.,1.-smoothstep(.25,.6,o.z/max(1e-4,length(o))));
  if(strayLens>.5){
    ivec2 z=textureSize(strayHow,0);vec4 v0=viewMatrix*vec4(.5*(b+c),1.);vWall=vec4(0.);
    for(int j=0;j<2;j++){
      vec4 h=projectionMatrix*vec4(v0.xy+normalize(o.xy+1e-6)*(j==0?.045:.02),v0.zw);vec2 s=(h.xy/h.w*.5+.5)*vec2(z);
      if(any(lessThan(s,vec2(0.)))||any(greaterThanEqual(s,vec2(z))))continue;
      if(texelFetch(strayHow,ivec2(s),0).g+v0.z>.15)vWall=vec4(texelFetch(strayBack,ivec2(s),0).rgb,1.);
    }
  }
}`
const drawFragment=`uniform highp sampler2D strayHow,strayBack;uniform float strayLens,strayOver;uniform vec3 strayColour,strayWarm,strayLit;
in vec3 vLight;in vec4 vLine,vWall;in float vStrong;layout(location=0) out vec4 o;
void main(){
  // The same darkness wherever the line lies between the points.
  float x=abs(vLine.x),a=x<vLine.y?min(.97,vLine.z*(1.+cos(3.14159265*x/vLine.y))/(2.*vLine.y)):0.,wall=1.;
  // Hidden by what stands in front of it. With hair or skin close behind, one sees the light that falls on it; before the wall, how much of the wall's light it keeps back.
  // Round the locks the depth of the picture is theirs even where one sees the wall between and beside them (long.js, mark): there its colour tells.
  if(strayLens>.5){
    ivec2 px=ivec2(gl_FragCoord.xy);float d=texelFetch(strayHow,px,0).g-vLine.w;wall=smoothstep(.05,.15,d);
    if(vWall.w>.5){vec3 w=vWall.rgb/vWall.w;wall=max(wall,1.-smoothstep(.15,.5,distance(texelFetch(strayBack,px,0).rgb,w)/max(1e-4,length(w))));}
    a*=mix(smoothstep(-.004,-.001,d)*strayOver,1.,wall);
  }else{wall=vWall.w;a*=mix(strayOver,1.,wall);}
  if(a<.004)discard;
  vec3 c=vLight*mix(strayLit,strayColour*mix(vec3(1.),strayWarm,vStrong),wall);
  #ifdef TONE_MAPPING
    c=toneMapping(c);
  #endif
  o=vec4(linearToOutputTexel(vec4(c,1.)).rgb,a);
}`

// Beside the page, which goes on meanwhile. A browser that gives no worker does it here.
const aside=J=>new Promise((done,fail)=>{
  const w=new Worker(new URL('./stray_worker.js',import.meta.url),{type:'module'})
  w.onmessage=({data})=>{w.terminate();data.error?fail(new Error(data.error)):done(data)}
  w.onerror=e=>{w.terminate();fail(new Error(e.message||'it did not start'))}
  w.postMessage(J)
}).catch(e=>{console.warn('The loose hairs are laid by the page itself:',e.message);return work(J)})

export class Stray{
  // Null when no such hairs have been made for this character.
  static async load(stage,long){
    const said=await fetch(`/lab/hair/${stage.id}-stray/stray.json`,{cache:'no-cache'}).then(r=>r.ok&&!/html/.test(r.headers.get('content-type')??'')?r.json():null).catch(()=>null)
    if(!said||said.version!==FORM){console.warn(said?`The loose hairs of ${stage.id} were made for another version of this page`:`No loose hairs have been made for ${stage.id}`);return null}
    if(said.tufted)return null // curly hair, which stands off in tufts of its own
    const it=new Stray(stage,long,said)
    await it.lay()
    return it
  }

  constructor(stage,long,said){
    Object.assign(this,{stage,long,said,on:true,count:0,tick:0,size:new T.Vector2(),scene:new T.Scene(),camera:new T.Camera(),spent:{lay:0}})
    this.scene.matrixWorldAutoUpdate=false
    const v=value=>({value}),K=long.size.points
    this.uniforms={...long.uniforms,...(stage.wind?.uniforms??{}),strayHold:v(null),strayBook:v(null),strayWas:v(null),strayAir:v(null),strayPlace:v(null),strayLight:v(null),strayCount:v(0),strayStep:v(0),strayTime:v(0),strayGives:v(3200),
      strayColour:v(new T.Vector3(...said.colour)),strayWarm:v(new T.Vector3(...said.warm)),strayLit:v(new T.Vector3(...said.lit)),strayPixels:v(1000),strayInk:v(1),strayWide:v(1.1),strayBlur:v((said.wide_mm??.1)*.001),strayEye:v(new T.Vector4()),strayBack:v(null),strayHow:v(null),strayLens:v(0),strayOver:v(said.over??.5)}
    const make=(vertexShader,fragmentShader,o={})=>new T.ShaderMaterial({glslVersion:T.GLSL3,uniforms:this.uniforms,vertexShader,fragmentShader,toneMapped:false,...o}),pass=f=>make(quad,f,{depthTest:false,depthWrite:false,blending:T.NoBlending})
    const wind=stage.wind?.glsl?`${stage.wind.glsl}\nvec3 windHere(vec3 p){return windAt(p);}`:'vec3 windHere(vec3 p){return vec3(0.);}'
    this.hold=pass(hold(K).replace('WIND',wind))
    this.bend=pass(bend(K))
    const sheet=new T.BufferGeometry();sheet.setDrawRange(0,3)
    this.sheet=new T.Mesh(sheet,this.hold);this.sheet.frustumCulled=false
    // The hairs, as ribbons.
    const p=[],index=[],rows=2*N
    for(let i=0;i<rows;i++){p.push(i/(rows-1),-1,0,i/(rows-1),1,0);if(i)index.push(2*i-2,2*i-1,2*i,2*i,2*i-1,2*i+1)}
    const g=new T.InstancedBufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setIndex(index);g.instanceCount=0
    this.hairs=new T.Mesh(g,make(drawVertex(K),drawFragment,{side:T.DoubleSide,transparent:true,depthWrite:false,toneMapped:true,blending:T.CustomBlending,blendSrc:T.SrcAlphaFactor,blendDst:T.OneMinusSrcAlphaFactor,blendSrcAlpha:T.ZeroFactor,blendDstAlpha:T.OneFactor}))
    this.hairs.frustumCulled=false
    const {lens}=stage,was=lens.render,now=scene=>{was.call(lens,scene);this.draw()}
    lens.render=now;this.undo=()=>{if(lens.render===now)lens.render=was}
  }

  // Where every point of every lock is now, its side, and all else that laying takes: plain numbers.
  async job(){
    const {said,long,stage:{renderer,tier}}=this,{shape,size:{points:K},uniforms:u}=long,gl=renderer.getContext(),n=u.clumps.value,field=u.headField.value.image
    const read=k=>{const a=new Float32Array(4*shape.width*shape.height),done=renderer.readRenderTargetPixelsAsync(shape,0,0,shape.width,shape.height,a,undefined,k);gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);return done.then(()=>a)}
    // Asked for in the same moment, before anything moves on.
    const both=Promise.all([read(0),read(1)]),head=u.toHead.value.toArray(),middle=u.skullMiddle.value.toArray(),[P,S]=await both,cols=shape.width/K,book=u.clumpBook.value.image.data,whole=new Float32Array(n),own=new Float32Array(n)
    for(let c=0;c<n;c++){const at=28*cols*(c%2048)+28*Math.floor(c/2048);whole[c]=book[at+11]*book[at+15];own[c]=book[at+27]}
    return {P,S,wide:shape.width,whole,own,points:K,count:n,head,middle,field:{data:field.data,low:u.fieldLow.value.toArray(),span:u.fieldSpan.value.toArray(),size:[field.width,field.height,field.depth]},said:JSON.parse(JSON.stringify(said)),share:tier==='phone'?.3:1,make:[N,ROWS,REACH]}
  }

  async lay(){
    const {said,uniforms:u}=this,t0=performance.now()
    u.strayColour.value.fromArray(said.colour);u.strayOver.value=said.over
    // The locks have been worked out once before anybody asks for them.
    const J=await this.job(),t1=performance.now(),laid=await aside(J),{count:n,cols,keep,book}=laid
    if(this.gone)return
    const tex=(a,w)=>Object.assign(new T.DataTexture(a,w,ROWS,T.RGBAFormat,T.FloatType),{needsUpdate:true}),target=count=>new T.WebGLRenderTarget(N*cols,ROWS,{count,type:T.FloatType,format:T.RGBAFormat,minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthBuffer:false,generateMipmaps:false})
    this.free()
    u.strayHold.value=tex(keep,N*cols);u.strayBook.value=tex(book,2*cols);u.strayCount.value=this.count=n
    this.held=[target(2),target(2)];this.bent=target(2)
    Object.assign(this,{laid,surface:null,first:true,spent:{read:Math.round(t1-t0),lay:Math.round(performance.now()-t1)}})
    u.strayPlace.value=null
  }

  render(object,material,target){
    const {renderer}=this.stage
    object.material=material;this.scene.children[0]=object;object.parent=this.scene
    renderer.setRenderTarget(target);renderer.render(this.scene,this.camera)
  }

  step(dt,t){
    const {stage:{renderer},uniforms:u,long}=this
    this.shown=this.on&&long.on&&this.count>0
    if(!this.shown)return
    if(long.loose)long.loose.visible=false
    const turn=this.tick++%2,[now,was]=turn?this.held:[this.held[1],this.held[0]],before=renderer.getRenderTarget(),auto=renderer.autoClear,shadow=renderer.shadowMap.autoUpdate
    renderer.autoClear=false;renderer.shadowMap.autoUpdate=false
    u.strayStep.value=this.first?0:dt;u.strayTime.value=t%1000;this.first=false
    u.strayWas.value=was.textures[0];u.strayAir.value=was.textures[1]
    try{
      this.render(this.sheet,this.hold,now)
      u.strayPlace.value=now.textures[0];u.strayAir.value=now.textures[1]
      this.render(this.sheet,this.bend,this.bent)
    }finally{renderer.setRenderTarget(before);renderer.autoClear=auto;renderer.shadowMap.autoUpdate=shadow}
    u.strayPlace.value=this.bent.textures[0];u.strayLight.value=this.bent.textures[1]
  }

  // Over the finished picture. Pictures that the page draws for itself, into a target, do without them.
  draw(){
    const {uniforms:u,size,stage:{renderer,camera,lens}}=this
    if(!this.shown||renderer.getRenderTarget())return
    renderer.getDrawingBufferSize(size)
    const through=lens.on&&!!lens.how,auto=renderer.autoClear,shadow=renderer.shadowMap.autoUpdate
    u.strayPixels.value=size.y;u.strayLens.value=through?1:0;u.strayHow.value=through?lens.how.texture:null;u.strayBack.value=through?lens.full.texture:null
    if(through)u.strayEye.value.copy(lens.last.uniforms.eye.value);else u.strayEye.value.set(1,0,0,0)
    this.hairs.geometry.instanceCount=Math.ceil(this.count*Math.max(.3,Math.min(1,2*(this.stage.effort??1))))
    renderer.autoClear=false;renderer.shadowMap.autoUpdate=false
    this.scene.children[0]=this.hairs;this.hairs.parent=this.scene
    try{renderer.render(this.scene,camera)}finally{renderer.autoClear=auto;renderer.shadowMap.autoUpdate=shadow}
  }

  // How far outside the surface of the locks these lines of sight pass, millimetres, below zero when through it; at: places in the picture, 0..1. The maker compares that with where the hair ends in it.
  async passes(at){
    const {camera}=this.stage,S=this.surface??=surface(locks(await this.job())),e=this.uniforms.toHead.value.elements,m=this.uniforms.skullMiddle.value,o=new T.Vector3(),q=new T.Vector3(),to=p=>[0,1,2].map(a=>1e3*(e[a]*p.x+e[a+4]*p.y+e[a+8]*p.z+e[a+12]-m.getComponent(a)))
    o.setFromMatrixPosition(camera.matrixWorld);const from=to(o)
    return at.map(([u,v])=>{
      const p=to(q.set(2*u-1,1-2*v,.5).unproject(camera)),d=p.map((x,a)=>x-from[a]),l=Math.hypot(...d),mid=-from.reduce((s,x,a)=>s+x*d[a]/l,0);let least=1e9
      for(let t=mid-160;t<mid+160;t+=3)least=Math.min(least,S.out(...from.map((x,a)=>x+d[a]/l*t)))
      return least
    })
  }

  // How much light falls on them, in the middle.
  async lit(){
    const {bent:t,count:n,stage:{renderer}}=this,w=t.width,a=new Float32Array(4*w*t.height),gl=renderer.getContext(),done=renderer.readRenderTargetPixelsAsync(t,0,0,w,t.height,a,undefined,1),sum=[0,0,0]
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);await done
    for(let h=0;h<n;h++){const i=4*((h%ROWS)*w+N*Math.floor(h/ROWS)+(N>>1));for(let c=0;c<3;c++)sum[c]+=a[i+c]*renderer.toneMappingExposure/n}
    return sum
  }

  show(on){this.on=on}
  free(){for(const k of ['strayHold','strayBook'])this.uniforms[k].value?.dispose();for(const t of [...(this.held??[]),this.bent])t?.dispose()}
  dispose(){
    this.gone=true;this.undo();this.free()
    this.hairs.geometry.dispose();this.hairs.material.dispose();this.sheet.geometry.dispose();this.hold.dispose();this.bend.dispose()
  }
}
