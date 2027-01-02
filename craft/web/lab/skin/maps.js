// Light on the skin, gathered in the texture layout, where it can be blurred the way skin blurs it.
//
// The body is bent once a frame, and only at the points its coarse mesh needs; every pass here looks up where they went. Bending it anew in each pass is
// what made skin expensive: flesh, faces, fingers and wind all have a say in where a point goes, and nine passes asked all of them again.
//   posed   where each point is, which way it faces and whether cloth covers it, one texel a point
//   shadow  the body as four directions of soft light see it, side by side in one depth picture
//   sky     what those four directions add, in one pass
//   light   the lamps with their shadows, plus the soft light, dimmed once by the pigment it enters through

import {ROUGH,SKY,SKY_HIGH,SKY_WAY,WHOLE,dress} from './shader.js'

const ROW=512,TILES=2,BATCH=TILES*TILES // texels in a row of the posed points; directions drawn together

// A direction in 24 bits, so that it fits into one number beside the place. Its sign says whether cloth lies there.
const PACK=`float skinPack(vec3 n){
  n/=abs(n.x)+abs(n.y)+abs(n.z);
  vec2 o=n.z>=0.?n.xy:(1.-abs(n.yx))*vec2(n.x>=0.?1.:-1.,n.y>=0.?1.:-1.);
  o=floor((o*.5+.5)*4095.+.5);
  return o.x*4096.+o.y+1.;
}`
const LOOK=`uniform highp sampler2D skinPosed;
attribute float skinFrom;
vec4 skinAt(){int i=int(skinFrom+.5);return texelFetch(skinPosed,ivec2(i%${ROW},i/${ROW}),0);}
vec3 skinFacing(float w){
  float q=abs(w)-1.;vec2 e=vec2(floor(q/4096.),mod(q,4096.))/4095.*2.-1.;
  vec3 n=vec3(e,1.-abs(e.x)-abs(e.y));float t=max(-n.z,0.);
  n.xy+=vec2(n.x>=0.?-t:t,n.y>=0.?-t:t);
  return normalize(n);
}`
// A good texel past the border. What is drawn a second time beside a seam lies deeper than the body itself.
const LAY=n=>`gl_Position=vec4((skinLay+skinHem*skinOver-skinWindow.xy)/skinWindow.zw*2.-1.,gl_VertexID<${n}?0.:.5,1.);`
const SKIRT=.007 // how far beyond each seam of the layout the skin from across it is drawn as well, as a share of the layout: 12 mm

export class Maps{
  constructor({T,stage,skin,edits,uniforms,k,few,phone}){
    const {renderer,body}=stage,whole=body.geometry,trash=this.trash=[],keep=o=>(trash.push(o),o)
    Object.assign(this,{T,stage,renderer,uniforms,few,side:phone?256:512,whole,skin})
    const smooth={minFilter:T.LinearFilter,magFilter:T.LinearFilter},half={type:T.HalfFloatType,depthBuffer:false}
    const target=(w,h=w,o={})=>keep(new T.WebGLRenderTarget(w,h,{...half,...smooth,...o}))
    // Points past the last one the coarse mesh uses are never asked for.
    let last=0
    for(const i of few)last=Math.max(last,i)
    this.points=last+1
    this.posed=target(ROW,Math.ceil(this.points/ROW),{type:T.FloatType,minFilter:T.NearestFilter,magFilter:T.NearestFilter})
    uniforms.skinPosed={value:this.posed.texture}
    // And where they were a frame ago. The lamp's shadow picture is from then: it is drawn with the picture, after the light maps.
    this.before=target(ROW,this.posed.height,{type:T.FloatType,minFilter:T.NearestFilter,magFilter:T.NearestFilter});this.bends=0

    // ---- the one pass that knows about everybody who moves the skin
    const bend=keep(new T.MeshPhysicalMaterial({depthTest:false,depthWrite:false,toneMapped:false,roughness:ROUGH,blending:T.NoBlending}))
    bend.onBeforeCompile=(s,r)=>{
      dress(s,'posed',uniforms,k)
      for(const e of edits())if(e.topic!=='water')e.edit(s,r)
      const at=s.vertexShader.lastIndexOf('}'),cloth=/uniform float suit\b/.test(s.vertexShader)&&/varying float vSuit/.test(s.vertexShader)?'(suit>0.&&vSuit>0.)||vSuit>.02':'false'
      s.vertexShader=s.vertexShader.slice(0,at)+`
gl_PointSize=1.;
gl_Position=vec4((vec2(gl_VertexID%${ROW},gl_VertexID/${ROW})+.5)/vec2(${ROW}.,${this.posed.height}.)*2.-1.,0.,1.);
skinOut=vec4((modelMatrix*vec4(transformed,1.)).xyz,skinPack(inverseTransformDirection(normalize(vNormal),viewMatrix)));
if(${cloth})skinOut.w=-skinOut.w;
}`
      s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nflat out highp vec4 skinOut;\n'+PACK)
      s.fragmentShader='flat in highp vec4 skinOut;\nvoid main(){gl_FragColor=skinOut;}'
    }
    bend.customProgramCacheKey=()=>`skin-posed|${skin.customProgramCacheKey()}`
    // The body itself, taken for a cloud of points. It shares everything with it, so nothing has to be kept in step.
    const cloud=this.cloud=new T.SkinnedMesh(whole,bend)
    cloud.isMesh=false;cloud.isPoints=true
    Object.assign(cloud,{frustumCulled:false,matrixAutoUpdate:false,matrixWorldAutoUpdate:false,skeleton:body.skeleton,bindMode:'detached',morphTargetInfluences:body.morphTargetInfluences})

    // ---- passes that only look points up
    const plain=(name,o)=>{const m=keep(new T.ShaderMaterial({depthTest:false,depthWrite:false,toneMapped:false,...o}));m.name='skin '+name;return m}
    const mesh=(material,geometry)=>{const m=new T.Mesh(geometry,material);m.frustumCulled=false;m.matrixAutoUpdate=m.matrixWorldAutoUpdate=false;return m}
    const page=(name,...kids)=>{const s=new T.Scene();s.matrixWorldAutoUpdate=false;s.children=kids;s.userData.pass=name;return s} // without taking anything away from another scene
    this.shapes=new Map()
    this.lay()
    uniforms.skinPart={value:new T.Vector4(0,0,1,1)};uniforms.skinOver={value:0}
    const all=this.shape(null)

    this.depth=keep(new T.WebGLRenderTarget(this.side*TILES,this.side*TILES,{format:T.RedFormat,type:T.HalfFloatType,minFilter:T.NearestFilter,magFilter:T.NearestFilter,depthTexture:keep(new T.DepthTexture(this.side*TILES,this.side*TILES,T.FloatType))}))
    // Far sides only, so that skin does not shade itself.
    this.shade=mesh(plain('shadow',{side:T.BackSide,depthTest:true,depthWrite:true,colorWrite:false,uniforms:{skinPosed:uniforms.skinPosed,skinSun:{value:new T.Matrix4()}},
      vertexShader:`${LOOK}\nuniform mat4 skinSun;void main(){gl_Position=skinSun*vec4(skinAt().xyz,1.);}`,fragmentShader:'void main(){gl_FragColor=vec4(1.);}'}),all)
    // Near sides go into the colour of the same picture: how far towards the light each lies. See skinOpen, in touch.
    this.front=mesh(plain('near side',{side:T.FrontSide,blending:T.CustomBlending,blendEquation:T.MaxEquation,blendSrc:T.OneFactor,blendDst:T.OneFactor,uniforms:this.shade.material.uniforms,
      vertexShader:this.shade.material.vertexShader,fragmentShader:'void main(){gl_FragColor=vec4(1.-gl_FragCoord.z);}'}),all)

    // Directions of soft light are added up, so there the body has to claim its place in the layout first: what is drawn beside a seam must not be added to it.
    this.claim=mesh(plain('claim',{side:T.DoubleSide,depthTest:true,depthWrite:true,colorWrite:false,uniforms:{skinWindow:uniforms.skinWindow,skinOver:uniforms.skinOver},
      vertexShader:`uniform vec4 skinWindow;uniform float skinOver;attribute vec2 skinHem,skinLay;void main(){${LAY(this.points)}}`,fragmentShader:'void main(){gl_FragColor=vec4(1.);}'}),all)

    const list=n=>Array.from({length:BATCH},n)
    this.sun=new T.OrthographicCamera(-1,1,1,-1,.01,6)
    const m4=list(()=>new T.Matrix4()),dir=list(()=>new T.Vector4()),cone=list(()=>new T.Vector4()),axes=list(()=>new T.Matrix3())
    this.each={m4,dir,cone,axes}
    this.gather=mesh(plain('sky',{side:T.DoubleSide,depthTest:true,blending:T.CustomBlending,blendEquation:T.AddEquation,blendSrc:T.OneFactor,blendDst:T.OneFactor,blendSrcAlpha:T.OneFactor,blendDstAlpha:T.OneFactor,
      uniforms:{skinPosed:uniforms.skinPosed,skinWindow:uniforms.skinWindow,skinOver:uniforms.skinOver,skinDepth:{value:this.depth.depthTexture},skinFront:{value:this.depth.texture},skinDome:{value:null},skinView:{value:m4},skinDir:{value:dir},skinCone:{value:cone},skinAxes:{value:axes},skinMany:{value:BATCH},
        skinBounce:{value:this.bounce=new T.Vector3(.4,.25,.17)},skinRound:{value:this.round=new T.Vector2(0,0)},skinShare:{value:new T.Vector2(1,1)},skinBall:{value:new T.Vector4()},skinLampWay:{value:[new T.Vector3(),new T.Vector3()]},skinLampGlow:{value:[new T.Vector3(),new T.Vector3()]}},
      vertexShader:`${LOOK}\nuniform vec4 skinWindow;uniform float skinOver;attribute vec2 skinHem,skinLay;varying vec3 at,facing;void main(){vec4 p=skinAt();at=p.xyz;facing=skinFacing(p.w);${LAY(this.points)}}`,
      fragmentShader:SKY_LIGHT,glslVersion:T.GLSL3}),all)

    const lit=keep(new T.MeshPhysicalMaterial({side:T.DoubleSide,depthTest:false,depthWrite:false,toneMapped:false,roughness:ROUGH,blending:T.NoBlending}))
    lit.onBeforeCompile=s=>{
      dress(s,'light',uniforms,k)
      s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nattribute vec2 skinHem,skinLay;uniform float skinOver;varying float vSkinCloth;varying vec2 vSkinLay;\n'+LOOK).replace('//skin lay','vSkinLay=skinLay;'+LAY(this.points))
        .replace('#include <beginnormal_vertex>','vec4 skinIs=skinAt();vSkinCloth=step(skinIs.w,0.);vec3 objectNormal=skinFacing(skinIs.w);')
        .replace('#include <begin_vertex>','vec3 transformed=skinIs.xyz;')
      s.fragmentShader=s.fragmentShader.replace('#include <common>','#include <common>\nvarying float vSkinCloth;').replace('#define SKIN_CLOTH 0.','#define SKIN_CLOTH vSkinCloth')
      stage.others?.living?.light?.(s) // light is dimmed by the same blood on its way in
    }
    lit.customProgramCacheKey=()=>'skin-light|'+(stage.others?.living?.mark??'')
    this.lamp=mesh(lit,all)
    this.renew=[bend,lit]
    this.lamp.receiveShadow=true

    // ---- how much comes from each direction: worked out only when the light itself changes
    const look=keep(new T.MeshPhysicalMaterial({depthTest:false,depthWrite:false,toneMapped:false,roughness:ROUGH,blending:T.NoBlending}))
    this.ways={value:null}
    look.onBeforeCompile=s=>{
      s.uniforms.skinWays=this.ways
      s.vertexShader=s.vertexShader.replace('#include <fog_vertex>','#include <fog_vertex>\ngl_Position=vec4(position.xy,0.,1.);')
      s.fragmentShader=s.fragmentShader.replace('#include <common>','#include <common>\nuniform highp sampler2D skinWays;')
        .replace('#include <lights_fragment_begin>','').replace('#include <lights_fragment_maps>','').replace('#include <lights_fragment_end>','').replace('#include <aomap_fragment>','')
        .replace('#include <opaque_fragment>',`{
  int i=int(gl_FragCoord.x);vec4 way=texelFetch(skinWays,ivec2(i,0),0);vec3 come=texelFetch(skinWays,ivec2(i,1),0).rgb;
  #ifdef ENVMAP_TYPE_CUBE_UV
    if(way.w>0.)come=gl_FragCoord.y<1.?textureCubeUV(envMap,envMapRotation*way.xyz,.45).rgb*envMapIntensity*way.w:textureCubeUV(envMap,envMapRotation*-way.xyz,1.).rgb*envMapIntensity*way.w;
  #endif
  if(way.w<=0.&&gl_FragCoord.y>1.)come=vec3(0.);
  gl_FragColor=vec4(come,1.);
}`)
    }
    look.customProgramCacheKey=()=>'skin-dome'
    this.look=look
    const square=keep(new T.PlaneGeometry(2,2))

    this.wash=mesh(plain('settle',{uniforms:{from:{value:null}},blending:T.CustomBlending,blendEquation:T.AddEquation,blendSrc:T.ConstantAlphaFactor,blendDst:T.OneMinusConstantAlphaFactor,blendSrcAlpha:T.ConstantAlphaFactor,blendDstAlpha:T.OneMinusConstantAlphaFactor,
      vertexShader:'varying vec2 at;void main(){at=uv;gl_Position=vec4(position.xy,0.,1.);}',fragmentShader:'uniform sampler2D from;varying vec2 at;void main(){vec4 c=texture2D(from,at);gl_FragColor=all(lessThan(abs(c),vec4(6e4)))?c:vec4(0.);}'}),square) // what is not a number would stay in the sum for good
    const blank=mesh(plain('blank',{glslVersion:T.GLSL3,blending:T.NoBlending,vertexShader:'void main(){gl_Position=vec4(position.xy,0.,1.);}',
      fragmentShader:'layout(location=0) out highp vec4 a;layout(location=1) out highp vec4 b;void main(){a=b=vec4(mod(floor(gl_FragCoord.x)+floor(gl_FragCoord.y),2.)*6.2e-5);}'}),square)
    this.eye=new T.OrthographicCamera(-1,1,1,-1,0,1);this.eye.layers.enableAll();this.sun.layers.enableAll()
    this.scenes={posed:page('posed',cloud),shadow:page('shadow',this.shade),near:page('near',this.front),claim:page('claim',this.claim),sky:page('sky',this.gather),light:page('light',this.lamp),dome:page('dome',mesh(look,square)),settle:page('settle',this.wash),blank:page('blank',blank)}
    this.target=target
    this.colour=new T.Color()
  }

  // The coarse mesh cuts the corners of the layout's islands. Which way is out, at every point of their border, so that it can be moved a little that way
  // and no place on the fine body is left without light.
  border(){
    const {few,whole:{attributes:{uv}},points}=this,open=new Map(),out=new Float32Array(2*points)
    for(let i=0;i<few.length;i+=3)for(let k=0;k<3;k++){
      const a=few[i+k],b=few[i+(k+1)%3],key=a<b?a*2097152+b:b*2097152+a
      open.has(key)?open.set(key,null):open.set(key,[a,b,few[i+(k+2)%3]])
    }
    for(const e of open.values())if(e){
      const [a,b,c]=e,x=uv.getX(a),y=uv.getY(a)
      let u=uv.getY(b)-y,v=x-uv.getX(b)
      if(u*(uv.getX(c)-x)+v*(uv.getY(c)-y)>0){u=-u;v=-v}
      const l=Math.hypot(u,v)||1
      for(const p of [a,b]){out[2*p]+=u/l;out[2*p+1]+=v/l}
    }
    for(let p=0;p<points;p++){const l=Math.hypot(out[2*p],out[2*p+1]);if(l){const s=Math.min(2/l,2)/l;out[2*p]*=s;out[2*p+1]*=s}}
    return out
  }

  // Where every point is drawn in the layout. The layout cuts the body open, and light that spreads in skin knows nothing of that: beside each cut the
  // skin from across it is drawn a second time, turned to fit, into the empty space between the islands. Those pieces come first in the list of
  // triangles, so an island that is already there stays on top.
  lay(){
    const {T,few,whole:{attributes:{uv,position,normal}},points}=this,hem=this.border()
    const key=new Map(),same=new Int32Array(points) // points that are one on the body and two in the layout
    for(let v=0;v<points;v++){const k=`${Math.round(position.getX(v)*2e5)},${Math.round(position.getY(v)*2e5)},${Math.round(position.getZ(v)*2e5)}`;key.has(k)||key.set(k,v);same[v]=key.get(k)}
    const U=v=>[uv.getX(v),uv.getY(v)],edges=new Map(),turn=t=>{const [a,b,c]=[U(few[t]),U(few[t+1]),U(few[t+2])];return Math.sign((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))}
    for(let t=0;t<few.length;t+=3)for(let k=0;k<3;k++){const a=few[t+k],b=few[t+(k+1)%3],p=same[a],q=same[b],e=p<q?p*2097152+q:q*2097152+p;(edges.get(e)??edges.set(e,[]).get(e)).push(p<q?[a,b,t]:[b,a,t])}
    const around=Array.from({length:points},()=>[]);for(let t=0;t<few.length;t+=3)for(let k=0;k<3;k++)around[few[t+k]].push(t)
    const lay=[],from=[],skirts=[]
    for(const pair of edges.values()){
      if(pair.length!==2||pair[0][0]===pair[1][0]&&pair[0][1]===pair[1][1])continue
      for(const [mine,other] of [pair,[pair[1],pair[0]]]){
        // The turn, stretch and shift that lay the other side of the cut against this one.
        const a=U(mine[0]),b=U(mine[1]),c=U(other[0]),d=U(other[1]),flip=turn(mine[2])===turn(other[2])?1:-1,ex=d[0]-c[0],ey=(d[1]-c[1])*flip,l=ex*ex+ey*ey
        if(l<1e-12)continue
        const fx=b[0]-a[0],fy=b[1]-a[1],cos=(fx*ex+fy*ey)/l,sin=(fy*ex-fx*ey)/l
        const put=v=>{const x=uv.getX(v)-c[0],y=(uv.getY(v)-c[1])*flip;return [a[0]+cos*x-sin*y,a[1]+sin*x+cos*y]},mid=[(c[0]+d[0])/2,(c[1]+d[1])/2],wide=Math.sqrt(l)
        const seen=new Set([other[2]]),queue=[other[2]],made=new Map()
        const point=v=>{if(!made.has(v)){made.set(v,points+from.length);from.push(v);lay.push(...put(v))}return made.get(v)}
        while(queue.length){
          const t=queue.pop(),tri=[few[t],few[t+1],few[t+2]]
          skirts.push(...tri.map(point))
          for(const v of tri){
            // Straight across this piece of the cut, not along it: the next piece brings its own.
            const x=uv.getX(v)-mid[0],y=uv.getY(v)-mid[1],along=Math.abs(x*(d[0]-c[0])+y*(d[1]-c[1]))/wide
            if(Math.hypot(x,y)<SKIRT&&along<wide*.9)for(const n of around[v])if(!seen.has(n)){seen.add(n);queue.push(n)}
          }
        }
      }
    }
    const n=points+from.length,at=new Float32Array(2*n),source=new Float32Array(n),edge=new Float32Array(2*n)
    for(let v=0;v<points;v++){at[2*v]=uv.getX(v);at[2*v+1]=uv.getY(v);source[v]=v}
    at.set(lay,2*points);source.set(from,points);edge.set(hem)
    const copy=(b,k)=>{const o=new Float32Array(k*n);for(let v=0;v<n;v++)for(let i=0;i<k;i++)o[k*v+i]=b.getComponent(source[v],i);return new T.BufferAttribute(o,k)}
    this.parts={position:copy(position,3),normal:copy(normal,3),uv:copy(uv,2),skinLay:new T.BufferAttribute(at,2),skinHem:new T.BufferAttribute(edge,2),skinFrom:new T.BufferAttribute(source,1)}
    this.skirts=new Uint32Array(skirts)
  }

  // The coarse body, or the part of it that shows in one window of the layout, with the skirts beside its seams; or only the body, for shadows.
  shape(window){
    const {T,few,skirts,parts}=this,key=window?.join()??''
    if(this.shapes.has(key))return this.shapes.get(key)
    const g=new T.BufferGeometry(),at=parts.skinLay
    for(const [n,a] of Object.entries(parts))g.setAttribute(n,a)
    let index=few
    if(window){
      const [x,y,w,h]=window,out=[],off=v=>{const a=(at.getX(v)-x)/w,b=(at.getY(v)-y)/h;return (a<0?1:0)|(a>1?2:0)|(b<0?4:0)|(b>1?8:0)}
      for(const from of [skirts,few])for(let i=0;i<from.length;i+=3)if(!(off(from[i])&off(from[i+1])&off(from[i+2])))out.push(from[i],from[i+1],from[i+2])
      index=new Uint32Array(out)
    }
    g.setIndex(new T.BufferAttribute(index,1))
    g.boundingSphere=new T.Sphere()
    this.shapes.set(key,g)
    return g
  }
  frame(window){this.window=window}
  // What a pass over the layout draws: the window that is looked at, or the whole body. size: how many texels its picture has a side.
  over(whole,size){
    const {uniforms:u,window}=this,[w,h]=[SKY+WHOLE.skyGap+WHOLE.sky,SKY_HIGH],is=whole?[0,0,1,1]:window
    u.skinWindow.value.fromArray(is);u.skinOver.value=is[2]*1.25/size
    whole?u.skinPart.value.set((SKY+WHOLE.skyGap)/w,0,WHOLE.sky/w,WHOLE.sky/h):u.skinPart.value.set(0,0,SKY/w,SKY/h)
    this.gather.geometry=this.lamp.geometry=this.shape(is)
  }
  static part(to,x,side,y=0){to.viewport.set(x,y,side,side);to.scissor.copy(to.viewport);to.scissorTest=true}

  // Draw without disturbing anybody.
  guarded(work){
    const {renderer,colour}=this,was={target:renderer.getRenderTarget(),auto:renderer.autoClear,shadows:renderer.shadowMap.autoUpdate,alpha:renderer.getClearAlpha()}
    renderer.getClearColor(colour)
    renderer.setClearColor(0,0);renderer.shadowMap.autoUpdate=false
    try{work()}finally{
      renderer.setRenderTarget(was.target);renderer.autoClear=was.auto;renderer.shadowMap.autoUpdate=was.shadows;renderer.setClearColor(colour,was.alpha)
    }
  }
  draw(scene,eye,to,wipe){if(wipe)this.clear(to);this.renderer.setRenderTarget(to);this.renderer.autoClear=false;this.renderer.render(this.scenes[scene],eye)}
  // Wiped with a chequer of 0 and 0.00006, which is nothing to the eye. A card keeps an area of one single colour in a short form, however it came there, and NVIDIA's driver was seen to hand such
  // areas out in the page's own background colour: read as half floats that is not a number, and the gaps between the islands carried it into the skin (workspace/studies/showcase/wipe.py).
  clear(t){
    const {renderer:r,scenes}=this,{viewport:v,texture}=t,was=v.toArray(),mips=texture.generateMipmaps
    if(!t.scissorTest)v.set(0,0,t.width,t.height) // wiping reaches as far as the scissors, drawing only as far as the viewport
    texture.generateMipmaps=false
    r.setRenderTarget(t);r.autoClear=false;r.clear(true,true,false);r.render(scenes.blank,this.eye)
    texture.generateMipmaps=mips;v.fromArray(was)
  }

  bend(){
    [this.posed,this.before]=[this.before,this.posed];this.uniforms.skinPosed.value=this.posed.texture;this.bends++
    const {cloud,whole,stage:{body}}=this,index=whole.index,range={...whole.drawRange}
    // Others may join in moving the body after the first frame. three.js asks for the key again only when told that something changed.
    this.renew.forEach(m=>{const key=m.customProgramCacheKey();if(key!==m.userData.key){m.userData.key=key;m.needsUpdate=true}})
    cloud.matrixWorld.copy(body.matrixWorld);cloud.bindMatrix.copy(body.bindMatrix);cloud.bindMatrixInverse.copy(body.bindMatrixInverse);cloud.skeleton=body.skeleton;cloud.morphTargetInfluences=body.morphTargetInfluences
    whole.index=null;whole.setDrawRange(0,this.points)
    try{this.draw('posed',this.eye,this.posed,true)}finally{whole.index=index;whole.setDrawRange(range.start,range.count)}
  }

  // Directions of soft light: {dir, colour or null for the surroundings, cone}. solid is the share of the sphere each of the surroundings' ones stands for.
  directions(list,solid,half){ // half: how many of them, from the first, do for the whole body
    const {T}=this,n=list.length,a=new Float32Array(8*n)
    list.forEach((s,i)=>{a.set([s.dir.x,s.dir.y,s.dir.z,s.colour?0:solid],4*i);a.set([...(s.colour??[0,0,0]),0],4*(n+i))})
    this.table?.dispose()
    this.table=this.ways.value=Object.assign(new T.DataTexture(a,n,2,T.RGBAFormat,T.FloatType),{needsUpdate:true})
    if(this.dome?.width!==n){this.dome?.dispose();this.dome=new T.WebGLRenderTarget(n,2,{type:T.HalfFloatType,depthBuffer:false,minFilter:T.NearestFilter,magFilter:T.NearestFilter})}
    this.gather.material.uniforms.skinDome.value=this.dome.texture
    this.list=list;this.half=half;this.seen=null
  }
  surroundings(map,strength,turn=0){ // look around again if the light has changed or turned; says whether it has
    const now=`${map?.uuid}|${strength}|${turn}`
    if(now===this.seen)return false
    this.seen=now
    this.look.envMap=map;this.look.envMapIntensity=strength;this.look.envMapRotation.y=turn
    this.draw('dome',this.eye,this.dome,true)
    // The same light by the way a surface faces, as nine numbers for each colour (spherical harmonics, already spread over the half sphere a surface sees).
    const n=this.list.length,raw=new Uint16Array(4*n),{half}=this,{skinRound:{value:out},skinHalf:{value:fewer}}=this.uniforms
    this.renderer.readRenderTargetPixels(this.dome,0,0,n,1,raw)
    for(const v of [...out,...fewer])v.set(0,0,0)
    this.list.forEach(({dir:{x,y,z}},i)=>{
      const [r,g,b]=[0,1,2].map(c=>this.T.DataUtils.fromHalfFloat(raw[4*i+c]))
      ;[.25,.5*y,.5*z,.5*x,.9375*x*y,.9375*y*z,.078125*(3*z*z-1),.9375*x*z,.234375*(x*x-y*y)].forEach((w,k)=>{
        for(const [v,s] of [[out[k],1],[fewer[k],i<half?n/half:0]]){v.x+=r*w*s;v.y+=g*w*s;v.z+=b*w*s}
      })
    })
    return true
  }

  // Lamps shine on the parts of the body that others see, too. How much of that light a direction then stands for; not all of those places are lit.
  lampsAround(scene){
    const {skinLampWay:{value:way},skinLampGlow:{value:glow}}=this.gather.material.uniforms,each=4/this.list.length*.7
    let n=0
    scene.traverseVisible(o=>{
      if(!o.isDirectionalLight||n>1||!(o.intensity>0))return
      way[n].setFromMatrixPosition(o.matrixWorld);this.aim??=new this.T.Vector3();way[n].sub(this.aim.setFromMatrixPosition(o.target.matrixWorld)).normalize()
      glow[n++].set(o.color.r,o.color.g,o.color.b).multiplyScalar(o.intensity*each)
    })
    while(n<2)glow[n++].set(0,0,0)
  }

  // Hair that hangs beside a face stands in the soft light and glows in its own colour. The hair study keeps a coarse volume of it, which is asked here.
  // It joins when it is there, and leaves with it.
  company(){
    const {gather:{material:m},stage}=this,hair=stage.others?.hair?.long?.uniforms,on=!!(globalThis.location?.search.includes('hairglow')&&hair?.hairVolume&&hair.hairThick&&hair.passed)
    if(on===!!m.defines?.SKIN_HAIR&&(!on||m.uniforms.hairVolume===hair.hairVolume))return
    m.defines={...m.defines};delete m.defines.SKIN_HAIR
    if(on){m.defines.SKIN_HAIR=1;for(const n of ['hairVolume','hairLow','hairCell','hairGrid','hairAcross','hairOn','hairThick'])m.uniforms[n]=hair[n];m.uniforms.hairPassed=hair.passed;m.uniforms.skinHairGlow={value:+(new URLSearchParams(globalThis.location?.search).get('hairglow')||1)}}
    m.needsUpdate=true
  }

  begin(to,whole){this.company();this.clear(to);this.over(whole,to.width);this.draw('claim',this.eye,to,false);this.over(false,to.width)}
  // Four directions at once: from is where in the list they start, round shifts the grain of their soft edges.
  soft(from,count,ways,middle,reach,round,to,whole){
    const {T,sun,depth,side,shade,gather,each,list}=this,U=gather.material.uniforms
    Object.assign(sun,{left:-reach,right:reach,top:reach,bottom:-reach});sun.updateProjectionMatrix()
    for(let i=0;i<count;i++){
      const s=list[from+i],d=s.dir
      sun.position.copy(middle).addScaledVector(d,3)
      sun.up.set(Math.abs(d.y)>.9?1:0,Math.abs(d.y)>.9?0:1,0)
      sun.lookAt(middle);sun.updateMatrixWorld();sun.matrixWorldInverse.copy(sun.matrixWorld).invert()
      each.m4[i].multiplyMatrices(sun.projectionMatrix,sun.matrixWorldInverse)
      shade.material.uniforms.skinSun.value.copy(each.m4[i])
      shade.material.uniformsNeedUpdate=true
      depth.viewport.set(side*(i%TILES),side*Math.floor(i/TILES),side,side)
      depth.scissor.copy(depth.viewport);depth.scissorTest=i>0
      this.draw('shadow',sun,depth,i===0);this.draw('near',sun,depth,false)
      each.dir[i].set(d.x,d.y,d.z,from+i)
      each.axes[i].setFromMatrix4(sun.matrixWorld)
      each.cone[i].set(s.cone??.05,reach,sun.far-sun.near,((from+i)*.618034+round*.381966)%1)
    }
    U.skinMany.value=count;U.skinShare.value.set(count/ways,list.length/ways);U.skinBall.value.set(middle.x,middle.y,middle.z,reach)
    this.over(whole,to.width)
    this.draw('sky',this.eye,to,false)
    this.over(false,to.width)
  }

  // Held against where the skin is by now, a leg that walks would stand in the shadow it threw a frame ago.
  lamps(to,scene){
    const where=this.uniforms.skinPosed
    if(this.bends>1)where.value=this.before.texture
    try{this.shine(to,scene)}finally{where.value=this.posed.texture}
  }
  shine(to,scene){
    const kids=this.scenes.light.children
    kids.length=1
    scene.traverseVisible(o=>{if(o.isLight)kids.push(o)})
    const side=to.userData.side,both=this.window[2]<1
    to.texture.generateMipmaps=!both;Maps.part(to,0,side)
    this.over(false,side);this.draw('light',this.eye,to,true)
    if(!both)return
    to.texture.generateMipmaps=true;Maps.part(to,side+WHOLE.lightGap,WHOLE.light)
    this.over(true,WHOLE.light);this.draw('light',this.eye,to,true);this.over(false,side)
  }
  glow(side,o){ // light on the skin, and how much of the main lamp each place sees
    const {T}=this,t=this.target(side+WHOLE.lightGap+WHOLE.light,Math.max(side,WHOLE.light),{...o,count:2})
    Object.assign(t.textures[1],{format:T.RGFormat,type:T.UnsignedByteType,generateMipmaps:false,minFilter:T.LinearFilter})
    t.userData={side};this.guarded(()=>this.clear(t));return t
  }
  // Both are only ever drawn in parts, so they are wiped once at the start: what a card leaves in fresh memory can be something that is not a number, and that spreads from the gaps between
  // the parts, or stays for good where light is mixed into it.
  sky(){const t=this.target(SKY+WHOLE.skyGap+WHOLE.sky,SKY_HIGH);this.guarded(()=>this.clear(t));return t} // the light, and below it where it comes from
  heap(side){return this.target(side,side,{depthBuffer:true,count:2})} // where directions of soft light are added up

  settle(from,to,share,whole){
    this.wash.material.blendAlpha=share;this.wash.material.blending=share<1?this.T.CustomBlending:this.T.NoBlending
    from.textures.forEach((t,i)=>{
      whole?Maps.part(to,SKY+WHOLE.skyGap,WHOLE.sky,i*SKY_WAY):Maps.part(to,0,SKY,i*SKY_WAY)
      this.wash.material.uniforms.from.value=t;this.wash.material.uniformsNeedUpdate=true
      this.draw('settle',this.eye,to,false)
    })
  }

  dispose(){for(const t of this.trash)t.dispose?.();this.table?.dispose();this.dome?.dispose();for(const g of this.shapes.values()){g.attributes={};g.dispose()}}
}

// Soft light. Each direction stands for a whole cone of them, so its shadow is given the edge that cone would give: sharp where the thing
// that hides the light is near, soft where it is far.
// And in a second picture where the light comes from that does get here, so that nothing is mirrored that something stands in front of.
const SKY_LIGHT=`
layout(location=0) out highp vec4 light;layout(location=1) out highp vec4 whence;
#define MANY ${BATCH}
#define TILE ${(1/TILES).toFixed(4)}
varying vec3 at,facing;
uniform highp sampler2D skinDepth,skinDome,skinFront;uniform mat4 skinView[MANY];uniform mat3 skinAxes[MANY];uniform vec4 skinDir[MANY],skinCone[MANY];uniform vec2 skinRound;uniform vec3 skinBounce,skinLampWay[2],skinLampGlow[2];uniform vec4 skinBall;uniform vec2 skinShare;uniform int skinMany; // where the shadows of this pass reach to; how much of all directions these are, and what each of them stands for
#ifdef SKIN_HAIR
uniform highp sampler2D hairVolume;uniform vec3 hairLow,hairThick,hairPassed;uniform float hairCell,hairOn,skinHairGlow;uniform int hairGrid,hairAcross;
float skinHairs(vec3 p){ // hairs crossed for each metre travelled here: web/lab/hair/long.js, volumeGlsl
  vec3 g=(p-hairLow)/hairCell-.5;float G=float(hairGrid);
  if(any(lessThan(g,vec3(0.)))||any(greaterThan(g,vec3(G-1.001))))return 0.;
  float z=floor(g.z);vec2 size=vec2(G*float(hairAcross),G*float((hairGrid+hairAcross-1)/hairAcross));
  vec2 a=vec2(float(int(z)%hairAcross),float(int(z)/hairAcross))*G,b=vec2(float((int(z)+1)%hairAcross),float((int(z)+1)/hairAcross))*G;
  return mix(textureLod(hairVolume,(a+g.xy+.5)/size,0.).r,textureLod(hairVolume,(b+g.xy+.5)/size,0.).r,g.z-z);
}
// What gets through the hair in this direction. The first two and a half centimetres are left out: how hair darkens the scalp it lies on, it says itself.
vec3 skinThrough(vec3 p,vec3 d){
  float n=0.,t=.025,wide=.012;
  for(int k=0;k<7;k++){n+=skinHairs(p+d*(t+.5*wide))*wide;t+=wide;wide*=1.35;}
  return exp(-.5*hairPassed*n);
}
#endif
float skinNear(vec2 q,vec2 tile){return textureLod(skinFront,(clamp(q,.001,.999)+tile)*TILE,0.).r-1.;}
float skinSeen(vec2 q,vec2 tile){return textureLod(skinDepth,(clamp(q,.001,.999)+tile)*${(1/TILES).toFixed(4)},0.).r;}
float skinOpen(vec3 p,vec3 n,mat4 view,mat3 axes,vec4 cone,vec2 tile){
  const float REACH=.03; // how far to the side to look for something in the way, in metres
  vec3 q=(view*vec4(p,1.)).xyz*.5+.5,a=n*axes;
  if(any(lessThan(q.xy,vec2(0.)))||any(greaterThan(q.xy,vec2(1.))))return 1.;
  float here=q.z*cone.z-.0016,perMetre=.5/cone.y,reach=min(REACH,cone.x*.12);
  vec2 lean=a.xy/max(a.z,.22); // the skin's own slope, so that it does not shade itself
  float turn=6.2832*fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+cone.w),gap=0.,hits=0.;
  mat2 step1=mat2(cos(2.39996),sin(2.39996),-sin(2.39996),cos(2.39996));vec2 o=vec2(cos(turn),sin(turn));
  // In touch with another part of the body, or inside it: nothing of its far side lies before the skin, and light would come through. Its near side does, by the
  // thickness of that part. Three and a half centimetres, and what a texel can be wrong by at this slope, are the skin's own.
  float deep=(q.z+skinNear(q.xy,tile))*cone.z,least=.035+2.*cone.y/(TILE*float(textureSize(skinFront,0).x))*length(a.xy)/max(a.z,.02);
  if(deep>least&&here<=skinSeen(q.xy,tile)*cone.z){
    float wide=clamp(deep*cone.x,.0007,reach),open=0.;
    for(int i=0;i<8;i++){
      vec2 k=o*sqrt((float(i)+.5)/8.)*wide;
      open+=step((q.z+skinNear(q.xy+k*perMetre,tile))*cone.z+dot(lean,k),least);
      o=step1*o;
    }
    return open/8.;
  }
  for(int i=0;i<6;i++){
    vec2 k=o*sqrt((float(i)+.5)/6.)*reach;
    float d=here+dot(lean,k)-skinSeen(q.xy+k*perMetre,tile)*cone.z;
    if(d>0.){gap+=d;hits++;}
    o=step1*o;
  }
  if(hits<.5)return 1.;
  float wide=clamp(gap/hits*cone.x,.0007,reach),open=0.;
  for(int i=0;i<8;i++){
    vec2 k=o*sqrt((float(i)+.5)/8.)*wide;
    open+=step(here+dot(lean,k),skinSeen(q.xy+k*perMetre,tile)*cone.z);
    o=step1*o;
  }
  return open/8.;
}
void main(){
  vec3 n=normalize(facing),sum=vec3(0.);vec4 way=vec4(0.);
  for(int i=0;i<skinMany;i++){
    float c=dot(n,skinDir[i].xyz);
    if(c<=0.)continue;
    int w=int(skinDir[i].w);
    // What the body itself hides is not black: it is skin, lit from the other side by what is there, lamps as well.
    vec3 back=texelFetch(skinDome,ivec2(w,1),0).rgb;
    vec2 past=vec2(-dot(skinDir[i].xyz,skinLampWay[0]),-dot(skinDir[i].xyz,skinLampWay[1])),turned=max(past,0.);
    // What hides a place seldom faces it squarely: beside a nose it is the cheek, which looks past it into the lamp. Followed by real rays round a head, from four kinds of places
    // under three lamps, such skin is lit as the second line says; taken as facing back it came out at a quarter of that, and nose, jaw and neck too dark.
    vec2 lit=mix(turned,smoothstep(-.95,.35,past)*skinRound.y,skinRound.x);
    vec3 hung=back+turned.x*skinLampGlow[0]+turned.y*skinLampGlow[1];back+=lit.x*skinLampGlow[0]+lit.y*skinLampGlow[1];
    vec3 come=texelFetch(skinDome,ivec2(w,0),0).rgb;float open=skinOpen(at,n,skinView[i],skinAxes[i],skinCone[i],vec2(i%${TILES},i/${TILES}));
    #ifdef SKIN_HAIR
      if(hairOn>.5&&open>0.){vec3 through=skinThrough(at,skinDir[i].xyz);come=come*through+hung*hairThick*skinHairGlow*(1.-through);}
    #endif
    sum+=c*mix(back*skinBounce,come,open);way+=open*smoothstep(0.,.3,c)*dot(come,vec3(.33))*vec4(skinDir[i].xyz,1.); // coming up over the horizon little by little, or every direction would leave an edge
  }
  float inside=smoothstep(skinBall.w,skinBall.w*.95,distance(at,skinBall.xyz));
  light=vec4(sum*skinShare.y,skinShare.x)*inside;whence=way*skinShare.y*inside;
}`
