// The stage a character stands on: what web/actor.js does today, for any character, in a form that features can plug into.
// The contract is in workspace/studies/STAGE.md. The page around it is playground.js.

import * as T from 'three'
import {Flesh,readFlesh} from '../flesh.js'
import {growSkin} from '../skin.js'
import {Floor} from './floor.js'
import {Lens} from './lens.js'
import {Light} from './light.js'
import {enlarge,loadCharacter} from './load.js'
import {Motes} from './motes.js'
import {Noises} from './noises.js'
import {Shaders} from './shaders.js'
import {camera as film} from './skin/film.js'
import {Sound} from './sound.js'
import {Surface} from './surface.js'
import {covers,hems,suitEdit,wrap} from './suit.js'
import {Twins} from './twins.js'
import {Touch} from './touch.js'
import {Water} from './water.js'
import {FULL,Wind} from './wind.js'

const V=()=>new T.Vector3()
const mix=(a,b,t)=>a+(b-a)*t,clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),ease=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*(3-2*t)}

export const cast=()=>fetch('/actors/index.json',{cache:'no-cache'}).then(r=>r.ok?r.json():[]).catch(()=>[])

export function guessTier(){
  const asked=new URLSearchParams(location.search).get('tier')
  if(asked==='phone'||asked==='desk')return asked
  return matchMedia('(pointer: coarse)').matches&&Math.min(screen.width,screen.height)<820?'phone':'desk'
}

export function makeRenderer(canvas,tier){
  const renderer=new T.WebGLRenderer({canvas,antialias:true,powerPreference:'high-performance'})
  renderer.toneMapping=film(T) // a camera's contrast, and colours left alone; three.js's own curves take much of the colour out of light skin
  renderer.shadowMap.enabled=true
  renderer.shadowMap.type=T.PCFShadowMap
  // ?fine=2 draws twice as many points each way as the picture has, and the browser brings them down. A photograph is made of thousands of points for each one it
  // is shown with; drawn point for point, hair gets a ragged edge that no photograph has. On a Retina screen that is so anyway; films and pictures for others ask for it.
  const fine=+new URLSearchParams(location.search).get('fine')||0
  renderer.setPixelRatio(fine>0?Math.min(fine,3):Math.min(devicePixelRatio,tier==='phone'?1.5:2))
  // three.js holds the sum of both shader stages against the limit for one, and would warn in every frame. The true limit for the sum is 32.
  const gl=renderer.getContext()
  renderer.capabilities.maxTextures=gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS)
  return renderer
}

export async function openStage({renderer,id,name=id,tier='desk',progress=()=>{}}){
  const path=`/actors/${id}/`
  const {gltf,flesh:raw,about,give,suit,source,note,larger,spent,tables}=await loadCharacter({id,path,tier,progress})
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(28,1,.02,40),undo=[]
  const light=new Light({renderer,scene,tier})
  light.use(new URLSearchParams(location.search).get('light')??'Daylight')

  // ---- the character
  const actor=gltf.scene,meshes={}
  scene.add(actor)
  actor.traverse(o=>{if(o.isMesh){meshes[o.name]=o;o.frustumCulled=false;o.castShadow=!/^(Cornea|Tears)/.test(o.name);o.receiveShadow=true}})
  // The loader had to rename the eyeballs, because their bones have the same name. Loops still see each mesh once.
  for(const s of ['EyeLeft','EyeRight'])if(!meshes[s]&&meshes[s+'_1'])Object.defineProperty(meshes,s,{value:meshes[s+'_1'],enumerable:false})
  const body=meshes.Body,skeleton=body.skeleton,bones=skeleton.bones,bone=n=>bones.find(b=>b.name===n),geo=body.geometry
  const ground=new Floor({scene,light,skeleton,tier}),floor=ground.mesh
  const uniforms={fleshShift:{value:null},fleshWidth:{value:1},fleshOn:{value:1},clay:{value:0},scatter:{value:1},tone:{value:new T.Vector3(1,1,1)},suit:{value:1},suitKept:{value:0},suitTop:{value:10}}

  const skin=new T.MeshPhysicalMaterial({map:body.material.map,normalMap:body.material.normalMap,roughness:.47,metalness:0,ior:1.4,specularIntensity:.9})
  skin.map.anisotropy=skin.normalMap.anisotropy=tier==='phone'?4:8
  for(const [n,m] of Object.entries(meshes)){
    if(n.startsWith('Cornea'))m.material=new T.MeshPhysicalMaterial({color:'#fff',roughness:.02,transparent:true,opacity:.16,ior:1.376,clearcoat:1,clearcoatRoughness:.02,depthWrite:false,envMapIntensity:2.2})
    else if(n.startsWith('Tears'))m.material=new T.MeshPhysicalMaterial({color:'#fff',roughness:.03,transparent:true,opacity:.1,ior:1.336,clearcoat:1,clearcoatRoughness:.02,depthWrite:false,envMapIntensity:2.4})
    else if(n.startsWith('Caruncle')){m.material.roughness=.24;m.material.metalness=0}
    else if(m!==body){m.material.metalness=0;if(n.startsWith('Eye'))m.material.roughness=.18}
  }
  body.material=growSkin(skin,uniforms)
  new Twins(T,body)

  // ---- shaders everybody may add to
  const shaders=new Shaders(),deforms=[],RANK=['touch','softbody','clothing','hair','skin','water']
  const depth=new T.MeshDepthMaterial({depthPacking:T.RGBADepthPacking})
  // Both sides of the body throw shadows, the near one three and a half centimetres further back, so that skin does not shade itself. The far side alone, three.js's
  // way, is not enough: where one leg touches the other or goes into it, nothing of the far side lies before the skin, and the lamp would shine through the leg.
  Object.defineProperty(depth,'side',{get:()=>T.DoubleSide,set(){}})
  depth.onBeforeCompile=s=>{ // the shadow follows the flesh too
    s.vertexShader='varying vec4 vFrom;\n'+s.vertexShader.replace('#include <project_vertex>','#include <project_vertex>\nvFrom=vec4(mvPosition.xyz,-.5*projectionMatrix[2][2]);')
    s.fragmentShader='varying vec4 vFrom;\n'+s.fragmentShader.replace('#include <logdepthbuf_fragment>',`vec3 way_=cross(dFdx(vFrom.xyz),dFdy(vFrom.xyz)); // steep places further back still: beside them the edge of a shadow is looked up
gl_FragDepth=gl_FragCoord.z+(gl_FrontFacing?.035+.02*clamp(length(way_.xy)/max(abs(way_.z),1e-12)-4.,0.,1e3):0.)*vFrom.w;`)
    Object.assign(s.uniforms,uniforms)
    s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>
attribute vec4 _flesh_node;attribute vec4 _flesh_weight;uniform sampler2D fleshShift;uniform float fleshWidth,fleshOn;
vec3 fleshAt(float i){float x=mod(i,fleshWidth);return texelFetch(fleshShift,ivec2(int(x),int((i-x)/fleshWidth+.5)),0).xyz;}`)
      .replace('#include <skinning_vertex>',`#include <skinning_vertex>
if(fleshOn>.5){vec4 w=_flesh_weight;if(w.x+w.y+w.z+w.w>.5)transformed+=fleshAt(_flesh_node.x)*w.x+fleshAt(_flesh_node.y)*w.y+fleshAt(_flesh_node.z)*w.z+fleshAt(_flesh_node.w)*w.w;}`)
  }
  body.customDepthMaterial=depth
  const bender=lit=>s=>{
    const lines=deforms.map(d=>d.pars??'').join('\n')
    for(const d of deforms)Object.assign(s.uniforms,d.uniforms)
    s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>\n${lit?'#define STAGE_LIT\n':''}${lines}`).replace('#include <project_vertex>',`
#ifdef USE_SKINNING
mat3 turn=mat3(boneMatX*skinWeight.x+boneMatY*skinWeight.y+boneMatZ*skinWeight.z+boneMatW*skinWeight.w);
#else
mat3 turn=mat3(1.);
#endif
vec3 facing=normalize(turn*normal),bend=vec3(0.);
${deforms.map(d=>`{\n${d.code}\n}`).join('\n')}
${lit?'vNormal=normalize(vNormal-(viewMatrix*vec4(bend,0.)).xyz);':''}
#include <project_vertex>`)
  }
  let bent=[]
  const rebend=()=>{bent.forEach(f=>f());bent=[shaders.patch(body.material,'deform',bender(true)),shaders.patch(depth,'deform',bender(false))]}
  function deform(topic,spec){
    const d={topic,by:shaders.by(topic),...spec}
    deforms.push(d)
    deforms.sort((a,b)=>RANK.indexOf(a.by)-RANK.indexOf(b.by))
    shaders.claim(d.by,d.pars??'',d.code)
    rebend()
    shaders.latest=d.by
    return ()=>{const i=deforms.indexOf(d);if(i>=0){deforms.splice(i,1);rebend()}}
  }

  const undeform=topic=>{const n=deforms.length;for(let i=n-1;i>=0;i--)if(deforms[i].by===topic)deforms.splice(i,1);if(deforms.length!==n)rebend()}

  // ---- where the skin is, on the CPU
  const G=geo.attributes,surface=new Surface({position:G.position.array,normal:G.normal.array,uv:G.uv.array,index:geo.index.array,skinIndex:G.skinIndex.array,skinWeight:G.skinWeight.array,fleshNode:G._flesh_node?.array,fleshWeight:G._flesh_weight?.array})
  const joints=new Float32Array(16*bones.length),M=new T.Matrix4()
  surface.bones=joints
  surface.shapes=(geo.morphAttributes.position??[]).map(d=>d.array)
  // Prepared in the background. Whoever needs it sooner gets it at once, at the price of a hitch.
  const ahead=tables?tables.then(t=>{if(t)surface.adopt(t)}):null
  if(!ahead)try{
    const w=new Worker(new URL('./surface-worker.js',import.meta.url),{type:'module'}),{position,normal,uv,index,skinIndex,skinWeight,shapes}=surface
    w.onmessage=e=>{surface.adopt(e.data);w.terminate()}
    w.onerror=e=>{console.warn('surface worker',e.message);w.terminate()}
    w.postMessage({position,normal,uv,index,skinIndex,skinWeight,shapes})
    undo.push(()=>w.terminate())
  }catch(e){console.warn('no worker',e)}
  const pivots=skeleton.boneInverses.map(m=>{const p=V().setFromMatrixPosition(M.copy(m).invert());return [p.x,p.y,p.z]}),names=bones.map(b=>b.name)

  const wind=new Wind(T),sound=new Sound(T,camera)
  const stage={T,renderer,scene,camera,actor,meshes,body,skeleton,mixer:new T.AnimationMixer(actor),uniforms,about,path,id,name,tier,source,note,spent,give,
    surface,joints,wind,sound,light,floor,ground,deform,undeform,shaders,bone,time:0,effort:1,others:{},replaced:new Set()}

  // Clothes and flesh are made for one body. A character published again with only another head still has that body: actor.py measures it and says so.
  stage.madeFor=sha=>!sha||!about?.sha256||sha===about.sha256||!!about.same_body_as?.includes(sha)
  // A dress with thin straps leaves the shoulders bare. Then the straps of the underwear end where a bodice begins, 13 cm below the base of the neck; what
  // lies lower stays covered whatever somebody wears (suit.js, covers).
  stage.shoulders=bare=>{uniforms.suitTop.value=bare?stage.bodice:10}
  stage.bodice=pivots[names.indexOf('Neck')][1]-.127
  stage.patch=(target,topic,edit)=>shaders.patch(target.isMesh?target.material:target,topic,edit)
  stage.wear=(mesh,material)=>{shaders.move(mesh.material,material);const old=mesh.material;mesh.material=material;return old}
  shaders.patch(body.material,'suit',suitEdit(uniforms))
  const touch=new Touch(stage)
  Object.assign(stage,{touch,hands:touch.hands,squeeze:touch.squeeze})
  // Underwear that is part of the body cannot come off. Characters published before that wear the painted suit instead.
  const worn=G._basewear?.array
  if(worn)uniforms.suitKept.value=1
  const cut=worn?{inside:worn}:[suit,{inside:hems(surface,names,pivots)}].find(s=>s&&covers(s.inside,surface,names,pivots))
  if(!worn&&suit&&cut!==suit)console.warn(`${id}: the fitted suit leaves skin bare, so a plain one is used`)
  touch.setSuit(cut??{inside:wrap(surface,names)})

  stage.posed=(v,point,normal)=>{const o=surface.pose(v);point.set(surface.p[o],surface.p[o+1],surface.p[o+2]);if(normal)normal.fromArray(surface.facing(v,[0,0,0]));return point}

  // ---- soft flesh, today's solver
  const flesh=raw?new Flesh(readFlesh(raw.head,raw.bin)):null
  let shift=null
  if(flesh){
    const side=Math.ceil(Math.sqrt(flesh.count)),store=new Float32Array(4*side*side)
    flesh.shift=store
    shift=new T.DataTexture(store,side,side,T.RGBAFormat,T.FloatType)
    uniforms.fleshShift.value=shift
    uniforms.fleshWidth.value=side
    if(tier==='phone')flesh.substeps=2
  }else{uniforms.fleshOn.value=0;uniforms.fleshShift.value=new T.DataTexture(new Float32Array(4),1,1,T.RGBAFormat,T.FloatType);uniforms.fleshShift.value.needsUpdate=true}
  stage.flesh=flesh

  // ---- movement
  const {mixer}=stage,actions=Object.fromEntries(gltf.animations.map(a=>[a.name,mixer.clipAction(a)]))
  let playing=null
  stage.clips=Object.keys(actions)
  stage.play=n=>{
    const next=actions[n]
    if(next!==playing){next?.reset().fadeIn(.35).play();playing?.fadeOut(.35);playing=next??null}
    stage.clip=playing?n:'Still'
  }

  // ---- expressions: the visitor's sliders, plus one layer for each feature
  const morphing=Object.values(meshes).filter(m=>m.morphTargetDictionary),dictionary=body.morphTargetDictionary??{},expressions=Object.keys(dictionary),layers=new Map()
  const set=(n,v)=>{set[n]=v}
  stage.set=set
  stage.expressions=expressions.filter(n=>!n.startsWith('BlinkArc'))
  const layerOf=new Map()
  stage.layer=topic=>{if(!layers.has(topic)){layers.set(topic,{});layerOf.set(topic,shaders.by(topic))}return layers.get(topic)}
  stage.unlayer=topic=>{for(const [k,by] of layerOf)if(by===topic){layers.delete(k);layerOf.delete(k)}}
  stage.weights={}
  const react=stage.layer('react'),lids=stage.layer('blink')
  stage.apply=(n,v)=>{for(const m of morphing)if(n in m.morphTargetDictionary)m.morphTargetInfluences[m.morphTargetDictionary[n]]=v}
  // A feature may give a mesh another shape and empty its list of expressions. When it goes and the old shape is back, so is the list.
  const lists=morphing.map(m=>[m,m.geometry,m.morphTargetDictionary,m.morphTargetInfluences])
  stage.relist=()=>{for(const [m,g,names,values] of lists)if(m.geometry===g&&m.morphTargetInfluences!==values){m.morphTargetDictionary=names;m.morphTargetInfluences=values}}
  const deltas=geo.morphAttributes.position??[]

  let nextBlink=1.6,blinkAt=-1,flinch=0,draught=0
  stage.flinch=(amount=1)=>{flinch=Math.max(flinch,amount)}
  stage.blink=()=>{nextBlink=0}
  function blinks(dt,t){
    if(stage.replaced.has('blink')||stage.replaced.has('eyes')){lids.BlinkLeft=lids.BlinkRight=0;return}
    if(t>nextBlink){blinkAt=t;nextBlink=t+1.8+4*Math.random()**1.4}
    // Down in about 70 ms, up again in about 160.
    const s=t-blinkAt,b=blinkAt<0?0:s<.07?ease(0,.07,s):1-ease(.09,.26,s)
    lids.BlinkLeft=lids.BlinkRight=Math.max(b,gaze.droop)
  }

  // Every name anybody uses, summed. Names ending in Side run from -1 to 1.
  stage.gather=()=>{
    const W=stage.weights
    for(const n in W)W[n]=0
    for(const n of stage.expressions)W[n]=0
    for(const l of [set,...layers.values()])for(const n of Object.keys(l))if(Number.isFinite(l[n]))W[n]=(W[n]??0)+l[n]
    for(const n in W)W[n]=clamp(W[n],n.endsWith('Side')?-1:0,1)
    return W
  }
  function faces(){
    const W=stage.gather()
    if(!stage.replaced.has('face')){
      for(const n of stage.expressions)stage.apply(n,W[n])
      // A straight slide would cut through the eyeball, so the lid is lifted over it in the middle of the blink.
      for(const s of ['Left','Right']){const w=W['Blink'+s]??0;if('BlinkArc'+s in dictionary)stage.apply('BlinkArc'+s,4*w*(1-w))}
    }
    const I=body.morphTargetInfluences??[]
    surface.bend=[]
    for(let i=0;i<I.length;i++)if(I[i]&&deltas[i])surface.bend.push([I[i],deltas[i].array])
  }

  // ---- eyes and head turn to what they look at
  const head=bone('Head'),neck=bone('Neck'),eyes=['EyeLeft','EyeRight'].map(bone),look={target:V(),on:false},gaze={yaw:0,pitch:0,aim:[0,0],from:[0,0],jump:-1,next:0,rest:0,droop:0,head:[0,0],glance:V(),wander:[0,0]}
  stage.look=look
  const E=new T.Euler(0,0,0,'YXZ'),Q=new T.Quaternion(),P=V(),D=V()
  function turnEyes(dt,t){
    if(stage.replaced.has('gaze')||stage.replaced.has('eyes'))return
    if(!look.on){ // left alone, a person mostly meets your eye and now and then looks away
      if(t>gaze.rest){
        const away=Math.random()<.3,x=(.08+.2*Math.random())*(Math.random()<.5+.45*Math.sign(gaze.yaw)*Math.min(1,Math.abs(gaze.yaw)*8)?-1:1) // an eye already turned aside glances back past the middle, not further out
        gaze.wander=away?[x,(Math.random()-.6)*.22]:[0,0];gaze.rest=t+(away?.5+Math.random():1.6+2.6*Math.random())}
      look.target.copy(camera.position)
    }
    actor.updateMatrixWorld(true)
    head.getWorldQuaternion(Q).invert()
    P.copy(eyes[0].getWorldPosition(P)).add(eyes[1].getWorldPosition(D)).multiplyScalar(.5)
    D.copy(look.target).sub(P).applyQuaternion(Q).normalize()
    let yaw=Math.atan2(D.x,D.z)+(look.on?0:gaze.wander[0]),pitch=Math.asin(clamp(D.y,-1,1))+(look.on?0:gaze.wander[1])
    if(Math.abs(yaw)>1.25){yaw=clamp(yaw,-1.25,1.25)*.35;pitch*=.4} // what is behind does not turn the head
    const share=look.on?.5:.32,k=1-Math.exp(-dt/.32)
    gaze.head[0]+=(clamp(yaw*share,-.55,.55)-gaze.head[0])*k
    gaze.head[1]+=(clamp(pitch*share*.8,-.3,.26)-gaze.head[1])*k
    const small=stage.others.expressions?.glance // little movements that go with a mood
    yaw=clamp(yaw-gaze.head[0]+(small?.yaw??0),-.5,.5);pitch=clamp(pitch-gaze.head[1]+(small?.pitch??0),-.4,.32)
    // Eyes do not glide: they hold still, then jump in about 40 ms.
    const off=Math.hypot(yaw-gaze.aim[0],pitch-gaze.aim[1])
    if(t>gaze.next&&(off>.02||Math.random()<dt*.9)){
      gaze.from=[gaze.yaw,gaze.pitch];gaze.aim=[yaw+(Math.random()-.5)*.012,pitch+(Math.random()-.5)*.01];gaze.jump=t;gaze.next=t+.14+(off>.02?.05:.35)*Math.random()
      if(off>.35&&Math.random()<.6)stage.blink()
    }
    const s=ease(0,.022+.12*Math.hypot(gaze.aim[0]-gaze.from[0],gaze.aim[1]-gaze.from[1]),t-gaze.jump)
    gaze.yaw=mix(gaze.from[0],gaze.aim[0],s);gaze.pitch=mix(gaze.from[1],gaze.aim[1],s)
    gaze.droop=clamp(-gaze.pitch*.75,0,.3)
    for(const e of eyes)e.quaternion.setFromEuler(E.set(-gaze.pitch,gaze.yaw,0))
    for(const [b,w] of [[neck,.4],[head,.6]])b.quaternion.multiply(Q.setFromEuler(E.set(-gaze.head[1]*w,gaze.head[0]*w,0)))
  }

  // ---- rough shapes to collide with, measured from this body
  stage.balls=measureBalls(surface,names,pivots)
  function moveBalls(){
    for(const b of stage.balls){
      const m=16*b.j
      for(const [k,r] of [['a',b.ra0],['b',b.rb0]])b[k].set(joints[m]*r[0]+joints[m+4]*r[1]+joints[m+8]*r[2]+joints[m+12],joints[m+1]*r[0]+joints[m+5]*r[1]+joints[m+9]*r[2]+joints[m+13],joints[m+2]*r[0]+joints[m+6]*r[1]+joints[m+10]*r[2]+joints[m+14])
    }
    const by=n=>stage.balls.filter(b=>b.part===n),ball=(list,grow)=>{const p=[0,0,0];for(const b of list){p[0]+=(b.a.x+b.b.x)/2;p[1]+=(b.a.y+b.b.y)/2;p[2]+=(b.a.z+b.b.z)/2};return [...p.map(v=>v/list.length),grow*Math.max(...list.map(b=>(b.ra+b.rb)/2))]}
    wind.shelter([ball(by('Head'),1.05),ball(by('Chest'),1.35),ball(by('Hips'),1.25)])
  }

  stage.water=new Water(stage)
  const motes=stage.motes=new Motes(stage),noises=stage.noises=new Noises(sound)
  stage.water.drip=(mm3,speed)=>noises.drip(mm3,speed)
  stage.caption=()=>{}

  // ---- one frame, in the order STAGE.md promises
  // The mixer only writes values that changed, so anything added to a bone would pile up. Its own pose is put back first.
  const own=bones.map(b=>({b,q:b.quaternion.clone(),p:b.position.clone(),s:b.scale.clone()}))
  stage.before=(dt,t)=>{
    stage.time=t
    for(const o of own){o.b.quaternion.copy(o.q);o.b.position.copy(o.p);o.b.scale.copy(o.s)}
    mixer.update(dt)
    for(const o of own){o.q.copy(o.b.quaternion);o.p.copy(o.b.position);o.s.copy(o.b.scale)}
    turnEyes(dt,t)
    flinch*=Math.exp(-dt/.35)
    blinks(dt,t)
    react.BlinkLeft=react.BlinkRight=clamp(flinch*1.6,0,1)
    // Nobody keeps their eyes wide open in a stream of air.
    const gust=wind.calm?0:wind.at(P.set(...stage.eyesAt()),D).length()
    draught+=(clamp((gust-5)/11,0,.8)-draught)*(1-Math.exp(-dt/.25))
    if(draught>.2&&Math.random()<dt*draught*1.6)stage.blink()
    react.Squint=clamp(flinch*.25+draught+(stage.squint??0),0,1)
  }
  // Helper bones take back part of a limb's turn about its own length, so that skin turns gradually from shoulder to elbow. Clips have them
  // already; this keeps them right when somebody turns a limb by hand.
  const helpers=bones.filter(b=>b.userData.twist).map(b=>({b,axis:V().fromArray(b.userData.twist),add:b.userData.twist[3]}))
  const share=()=>{for(const {b,axis,add} of helpers){
    const q=b.parent.quaternion,turn=2*Math.atan2(q.x*axis.x+q.y*axis.y+q.z*axis.z,q.w)
    b.quaternion.setFromAxisAngle(axis,add*(turn-2*Math.PI*Math.round(turn/(2*Math.PI))))
  }}
  stage.pose=()=>{
    faces()
    share()
    actor.updateMatrixWorld(true)
    bones.forEach((b,i)=>M.multiplyMatrices(b.matrixWorld,skeleton.boneInverses[i]).toArray(joints,16*i))
    surface.moved()
    moveBalls()
  }
  stage.cost={flesh:0,touch:0,wind:0,water:0}
  const timed=(k,f)=>{const s=performance.now();f();stage.cost[k]+=(performance.now()-s-stage.cost[k])*.08}
  stage.air=(dt,t)=>{
    touch.uniforms.squeezeOn.value=stage.replaced.has('squeeze')?0:1
    timed('touch',()=>{if(!stage.replaced.has('touch'))touch.step(dt)})
    timed('wind',()=>{wind.step(dt,t);touch.blown(wind,dt);motes.step(dt,t)})
    if(flesh&&!stage.replaced.has('flesh')&&uniforms.fleshOn.value)timed('flesh',()=>{
      flesh.aim(joints)
      const h=stage.hands.find(h=>h.on&&h.topic==='body'&&!h.site&&h.give>.012)
      flesh.poke=h?{point:[h.point.x-h.normal.x*.028,h.point.y-h.normal.y*.028,h.point.z-h.normal.z*.028],radius:.04}:null
      flesh.step(dt)
      shift.needsUpdate=true
    })
    else stage.cost.flesh=0
    surface.shift=uniforms.fleshOn.value?uniforms.fleshShift.value?.image?.data??null:null
    let far=0
    const S=surface.shift
    if(S)for(let i=0;i<S.length;i+=4){const d=S[i]*S[i]+S[i+1]*S[i+1]+S[i+2]*S[i+2];if(d>far)far=d}
    surface.loose=Math.sqrt(far)+(touch.live?.03:0)+(touch.airy?.006:0)+touch.tight
    surface.moved()
  }
  stage.after=(dt,t)=>{
    timed('water',()=>stage.water.step(dt,t))
    sound.step()
    noises.step({breeze:Math.min(1,wind.mean/FULL),dryer:Math.min(1,wind.uniforms.windJet.value.w/24),pour:stage.water.pouring?.on?1:0})
  }
  const middle=V(),sight=V()
  // Sharp is what one looks at: the eyes if they are in the picture and the picture shows more than a mouth or a hand, else what is in its middle.
  let far=2,again=0
  const lens=stage.lens=new Lens({T,renderer,camera,tier,fall:()=>{const [low,high]=light.now?.fall_over??[.1,.88];return [tall*low,tall*high,light.now?.fall??1]},focus(){
    camera.getWorldDirection(sight)
    const e=stage.eyesAt(),d=e.clone().sub(camera.position).dot(sight),q=e.project(camera),wide=2*d*Math.tan(camera.fov*Math.PI/360)
    if(d>0&&wide>.12&&Math.abs(q.x)<1.02&&Math.abs(q.y)<1.02&&!(wide<.45&&Math.hypot(q.x,q.y)>.75))return far=clamp(d-.004,.12,30)
    if(again--<=0){ // looking for the skin there costs a little, and it does not move far in a few frames
      again=5
      const h=stage.pick(0,0)
      far=h?middle.set(h.x,h.y,h.z).sub(camera.position).dot(sight):middle.set(0,clamp(camera.position.y,.1,tall),0).sub(camera.position).dot(sight)-.08
    }
    return clamp(far,.12,30)
  },track(see){ // where the joints are, and four places round the head
    const at=(m,x,y,z)=>see(m[0]*x+m[4]*y+m[8]*z+m[12],m[1]*x+m[5]*y+m[9]*z+m[13],m[2]*x+m[6]*y+m[10]*z+m[14])
    for(const b of skeleton.bones){const m=b.matrixWorld.elements;at(m,0,0,0);if(b.name==='Head')for(const [x,y,z] of [[.1,0,0],[-.1,0,0],[0,.15,0],[0,0,.12]])at(m,x,y,z)}
  }})
  stage.render=()=>{
    // Shadows are drawn finely round what is looked at: where the line of sight passes nearest to the body's middle.
    middle.set(0,tall/2,0)
    sight.set(0,0,.5).unproject(camera).sub(camera.position).normalize() // the middle of the picture, which may be a window of a larger one
    const d=Math.max(.1,-(camera.position.x*sight.x+camera.position.z*sight.z)/Math.max(sight.x*sight.x+sight.z*sight.z,1e-3))
    P.copy(camera.position).addScaledVector(sight,d);P.y=clamp(P.y,0,tall)
    const wide=2*d*Math.tan(camera.fov*Math.PI/360)*(camera.view?.enabled?camera.view.height/camera.view.fullHeight:1),near=ease(1.6,.7,wide)
    light.look(clamp(wide*.8,.26,1.2),P.lerp(middle,1-near))
    ground.step()
    lens.render(scene)
  }
  stage.warm=()=>{stage.water.warm();motes.warm()}
  stage.settle=()=>{stage.pose();if(flesh){flesh.aim(joints);flesh.settle();shift.needsUpdate=true}}

  // What the pointer at (x, y), both -1..1 with y up, is over. Null beside the character.
  const ray=stage.ray=new T.Raycaster(),mouse=new T.Vector2()
  stage.aim=(x,y)=>{ray.setFromCamera(mouse.set(x,y),camera);return ray}
  stage.pick=(x,y)=>{const {origin:o,direction:d}=stage.aim(x,y).ray,h=surface.cast(o.x,o.y,o.z,d.x,d.y,d.z,20);return h?{...h}:null}

  // ---- framings, worked out from this body. Each returns {at, width, height, from}: what to fit, and from which side
  const rest=n=>{const i=names.indexOf(n);return pivots[i]},eye=rest('EyeLeft').map((v,i)=>(v+rest('EyeRight')[i])/2),tall=surface.position.reduce((m,v,i)=>i%3===1&&v>m?v:m,0)
  stage.shots={
    Face:()=>({at:follow('Head',[eye[0],eye[1]-.032,eye[2]]),width:.28,height:.345,from:[.30,.03,1]}),
    Bust:()=>({at:follow('Spine2',[0,eye[1]-.13,.02]),width:.5,height:.62,from:[.26,.05,1]}),
    Full:()=>({at:V().set(0,tall/2,0),width:.95,height:tall*1.04,from:[.28,.1,1]}),
    Hands:()=>({at:follow('LeftHand',rest('LeftHandMiddle1')),width:.24,height:.28,from:[.75,.12,1]})
  }
  function follow(n,p){const m=16*names.indexOf(n);return V().set(joints[m]*p[0]+joints[m+4]*p[1]+joints[m+8]*p[2]+joints[m+12],joints[m+1]*p[0]+joints[m+5]*p[1]+joints[m+9]*p[2]+joints[m+13],joints[m+2]*p[0]+joints[m+6]*p[1]+joints[m+10]*p[2]+joints[m+14])}
  stage.follow=follow
  stage.eyeRest=eye // between the eyes, in the resting body
  stage.face=()=>follow('Head',[eye[0],eye[1]-.03,eye[2]])
  stage.eyesAt=()=>follow('Head',[eye[0],eye[1],eye[2]+.02])

  // Once the visitor has something to look at, the skin's pictures are replaced by larger ones.
  let gone=false
  stage.sharpen=async()=>{
    for(const {name:n,url} of larger){
      const t=n==='skin-base'?skin.map:n==='skin-normal'?skin.normalMap:null
      if(!t||gone)continue
      await new Promise(r=>(window.requestIdleCallback??setTimeout)(r,{timeout:1500}))
      if(!gone)await enlarge(t,url).catch(e=>console.warn('large picture',e))
    }
  }

  stage.dispose=()=>{
    gone=true
    undo.forEach(f=>f())
    stage.water.dispose?.()
    mixer.stopAllAction()
    scene.traverse(o=>{if(o.isMesh||o.isPoints){o.geometry.dispose();for(const m of [o.material].flat()){for(const v of Object.values(m))v?.isTexture&&v.dispose();m.dispose()}}})
    depth.dispose();light.dispose();lens.dispose();shift?.dispose();touch.gripMap.dispose();touch.ownMap.dispose();touch.clothMap.dispose();skeleton.dispose()
  }
  return stage
}

// Tapered capsules: two world points and two radii, from the vertices each group of bones carries.
function measureBalls(surface,names,pivots){
  const {position:R,skinIndex:J,skinWeight:W,count}=surface,lead=new Uint8Array(count)
  for(let v=0;v<count;v++){let b=4*v;for(let k=1;k<4;k++)if(W[4*v+k]>W[b])b=4*v+k;lead[v]=J[b]}
  const at=n=>pivots[names.indexOf(n)],out=[],pct=(a,q)=>{a.sort((x,y)=>x-y);return a.length?a[Math.min(a.length-1,Math.floor(q*a.length))]:0}
  const gather=test=>{const l=[];for(let v=0;v<count;v++)if(test(names[lead[v]]))l.push(v);return l}
  const add=(part,name,a,b,ra,rb)=>out.push({part,bone:null,name,j:names.indexOf(name),ra0:a,rb0:b,a:V().fromArray(a),b:V().fromArray(b),ra,rb})
  const limb=(part,test,from,to)=>{
    const a=at(from),b=typeof to==='string'?at(to):to,d=b.map((v,i)=>v-a[i]),L=Math.hypot(...d),near=[],far=[]
    for(const v of gather(test)){
      const p=[0,1,2].map(i=>R[3*v+i]-a[i]),t=(p[0]*d[0]+p[1]*d[1]+p[2]*d[2])/L/L
      if(t<0||t>1)continue
      const r=Math.hypot(p[0]-t*d[0],p[1]-t*d[1],p[2]-t*d[2]);(t<.4?near:t>.6?far:[]).push(r)
    }
    add(part,from,a,b,pct(near,.6),pct(far,.6))
  }
  // A trunk is wider than it is deep: two capsules side by side.
  const trunk=(part,test,name,lo,hi)=>{
    const l=gather(test),y0=at(lo)[1],y1=at(hi)[1],xs=[],zs=[],mid=[]
    for(const v of l){const y=R[3*v+1];if(y<y0-.02||y>y1+.02)continue;xs.push(Math.abs(R[3*v]));zs.push(R[3*v+2]);mid.push(R[3*v+2])}
    const w=pct(xs,.85),z0=pct(zs,.04),z1=pct(zs,.96),r=(z1-z0)/2,z=(z0+z1)/2,x=Math.max(0,w-r)
    for(const s of [-1,1])add(part,name,[s*x,y0,z],[s*x,y1,z],r,r)
  }
  trunk('Hips',n=>/^(Hips|Spine)$/.test(n),'Hips','Hips','Spine1')
  trunk('Chest',n=>/^(Spine1|Spine2|LeftShoulder|RightShoulder)$/.test(n),'Spine2','Spine1','Neck')
  {
    const l=gather(n=>/^(Head|Jaw)$/.test(n)),eye=at('EyeLeft')[1],up=l.filter(v=>R[3*v+1]>eye-.01),xs=up.map(v=>Math.abs(R[3*v])),zs=up.map(v=>R[3*v+2]),top=Math.max(...up.map(v=>R[3*v+1]))
    const z0=pct([...zs],.03),z1=pct([...zs],.97),r=(pct(xs,.97)+(z1-z0)/2)/2,z=(z0+z1)/2
    add('Head','Head',[0,eye-.03,z],[0,top-r,z],r*.9,r)
    limb('Neck',n=>n==='Neck','Neck','Head')
  }
  for(const s of ['Left','Right']){
    limb('Arm',n=>n===s+'Arm',s+'Arm',s+'ForeArm')
    limb('ForeArm',n=>n===s+'ForeArm',s+'ForeArm',s+'Hand')
    limb('Hand',n=>n.startsWith(s+'Hand'),s+'Hand',s+'HandMiddle2')
    limb('Thigh',n=>n===s+'UpLeg',s+'UpLeg',s+'Leg')
    limb('Shin',n=>n===s+'Leg',s+'Leg',s+'Foot')
    limb('Foot',n=>n===s+'Foot',s+'Foot',s+'ToeBase')
  }
  for(const b of out)b.bone=b.name
  return out
}
