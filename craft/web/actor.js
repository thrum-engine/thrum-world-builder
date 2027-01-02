import {selectAnimation} from './lab/animation.js'
import {selectActor} from './lab/cast.js'
import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {Flesh,readFlesh} from './flesh.js'
import {growSkin} from './skin.js'

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search)
const canvas=document.querySelector('canvas')
const cast=await fetch('/actors/index.json',{cache:'no-cache'}).then(r=>r.ok?r.json():[]).catch(()=>[])
const who=selectActor(cast,params.get('c'))
if(!who){el('name').textContent=cast.length?'Character unavailable':'No character yet';el('note').textContent='Build one with thrum_pipeline.sculpt.joint.actor --publish';throw new Error('no characters published')}
const selected=await selectAnimation(who.id,location.hostname)
const path=`${selected?.root??''}/actors/${who.id}/`

const renderer=new T.WebGLRenderer({canvas,antialias:true})
renderer.setPixelRatio(Math.min(devicePixelRatio,2))
renderer.toneMapping=T.AgXToneMapping
renderer.toneMappingExposure=1.15
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFSoftShadowMap
const scene=new T.Scene()
scene.background=new T.Color('#2b2927')
const pmrem=new T.PMREMGenerator(renderer)
scene.environment=pmrem.fromScene(new RoomEnvironment(),.04).texture
scene.environmentIntensity=.32
const camera=new T.PerspectiveCamera(28,1,.02,40)
const orbit=new OrbitControls(camera,canvas)
orbit.enableDamping=true
const key=new T.DirectionalLight('#fff1e2',3.1),rim=new T.DirectionalLight('#cfe0ff',1.5)
key.castShadow=true
key.shadow.mapSize.set(2048,2048)
key.shadow.bias=-.0004
key.shadow.normalBias=.012
Object.assign(key.shadow.camera,{left:-1.1,right:1.1,top:1.2,bottom:-1.2,near:.5,far:8})
scene.add(key,key.target,rim)
const floor=new T.Mesh(new T.CircleGeometry(6,64),new T.MeshStandardMaterial({color:'#4a4744',roughness:.95}))
floor.rotation.x=-Math.PI/2
floor.receiveShadow=true
scene.add(floor)

const about=await fetch(path+'actor.json').then(r=>r.ok?r.json():{}).catch(()=>({}))
const [gltf,head,raw]=await Promise.all([new GLTFLoader().loadAsync(path+'character.glb'),fetch(path+'flesh.json').then(r=>r.json()),fetch(path+'flesh.bin').then(r=>r.arrayBuffer())])
const actor=gltf.scene
scene.add(actor)
const meshes={}
actor.traverse(o=>{if(o.isMesh){meshes[o.name]=o;o.frustumCulled=false;o.castShadow=!/^(Cornea|Tears)/.test(o.name);o.receiveShadow=true}})
const body=meshes.Body,skeleton=body.skeleton
if(!body.geometry.attributes._basewear){ // nobody is shown without underwear
  scene.remove(actor)
  el('name').textContent='Not ready to show'
  el('note').textContent='This character was published before base underwear was part of the body. Publish it again with thrum_pipeline.sculpt.joint.actor.'
  throw new Error('no base underwear')
}

const flesh=new Flesh(readFlesh(head,raw)),side=Math.ceil(Math.sqrt(flesh.count))
const store=new Float32Array(4*side*side)
flesh.shift=store
const shift=new T.DataTexture(store,side,side,T.RGBAFormat,T.FloatType)
const uniforms={fleshShift:{value:shift},fleshWidth:{value:side},fleshOn:{value:1},clay:{value:0},scatter:{value:1},tone:{value:new T.Vector3(1,1,1)}}
const skin=new T.MeshPhysicalMaterial({map:body.material.map,normalMap:body.material.normalMap,roughness:.47,metalness:0,ior:1.4,specularIntensity:.9})
skin.map.anisotropy=skin.normalMap.anisotropy=8
body.material=growSkin(skin,uniforms)
for(const [name,m] of Object.entries(meshes)){
  if(name.startsWith('Cornea'))m.material=new T.MeshPhysicalMaterial({color:'#fff',roughness:.02,transparent:true,opacity:.16,ior:1.376,clearcoat:1,clearcoatRoughness:.02,depthWrite:false,envMapIntensity:2.2})
  else if(name.startsWith('Tears'))m.material=new T.MeshPhysicalMaterial({color:'#fff',roughness:.03,transparent:true,opacity:.1,ior:1.336,clearcoat:1,clearcoatRoughness:.02,depthWrite:false,envMapIntensity:2.4})
  else if(name.startsWith('Caruncle')){m.material.roughness=.24;m.material.metalness=0}
  else if(m!==body){m.material.metalness=0;if(name.startsWith('Eye'))m.material.roughness=.18}
}

// The skin moves with its flesh in the shadow map as well.
const depth=new T.MeshDepthMaterial({depthPacking:T.RGBADepthPacking})
depth.onBeforeCompile=s=>{
  Object.assign(s.uniforms,uniforms)
  s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>
attribute vec4 _flesh_node;attribute vec4 _flesh_weight;uniform sampler2D fleshShift;uniform float fleshWidth,fleshOn;
vec3 fleshAt(float i){float x=mod(i,fleshWidth);return texelFetch(fleshShift,ivec2(int(x),int((i-x)/fleshWidth+.5)),0).xyz;}`)
    .replace('#include <skinning_vertex>',`#include <skinning_vertex>
if(fleshOn>.5){vec4 w=_flesh_weight;if(w.x+w.y+w.z+w.w>.5)transformed+=fleshAt(_flesh_node.x)*w.x+fleshAt(_flesh_node.y)*w.y+fleshAt(_flesh_node.z)*w.z+fleshAt(_flesh_node.w)*w.w;}`)
}
body.customDepthMaterial=depth

const mixer=new T.AnimationMixer(actor),actions=Object.fromEntries(gltf.animations.map(a=>[a.name,mixer.clipAction(a)]))
let playing=null
function play(name){
  const next=actions[name]
  if(next!==playing){next?.reset().fadeIn(.35).play();playing?.fadeOut(.35);playing=next??null}
  press('clips',name)
}
const press=(group,value)=>el(group).querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.value===value))
function buttons(group,items,act){
  for(const [value,label] of items){
    const b=Object.assign(document.createElement('button'),{type:'button',textContent:label})
    b.dataset.value=value
    b.addEventListener('click',()=>act(value))
    el(group).append(b)
  }
}
buttons('clips',[...Object.keys(actions).map(k=>[k,k]),['Still','Still']],play)
const bone=name=>skeleton.bones.find(b=>b.name===name)
const shots={Full:[.95,4.6,'Hips'],Face:[.02,.95,'Head'],Hands:[0,.9,'LeftHand']}
function shoot(name){
  const [lift,far,at]=shots[name],p=bone(at).getWorldPosition(new T.Vector3())
  if(name==='Full')p.y=.9
  if(name==='Face')p.y+=.06
  orbit.target.copy(p)
  camera.position.copy(p).add(new T.Vector3(far*.28,far*.04+lift*.1,far))
  press('shots',name)
}
buttons('shots',Object.keys(shots).map(k=>[k,k]),shoot)
const looks={skin:()=>{uniforms.clay.value=0;skin.map=map;skin.needsUpdate=true},clay:()=>{uniforms.clay.value=1}},map=skin.map
// Skin or clay is a choice of one; the switches after it are each on or off.
const switches={}
function look(v){looks[v]();press('looks',v);for(const [k,on] of Object.entries(switches))el('looks').querySelector(`[data-value=${k}]`).setAttribute('aria-pressed',on)}
function toggle(name,label,on,act){switches[name]=on;buttons('looks',[[name,label]],()=>{switches[name]=!switches[name];act(switches[name]);look(uniforms.clay.value?'clay':'skin')})}
buttons('looks',[['skin','Skin'],['clay','Clay']],look)
toggle('soft','Soft flesh',true,on=>{uniforms.fleshOn.value=+on})
if(about.natural_tone)toggle('tone','Natural tone',false,on=>uniforms.tone.value.set(...(on?about.natural_tone:[1,1,1])))
look('skin')

const morph=body.morphTargetDictionary??{},morphing=Object.values(meshes).filter(m=>m.morphTargetDictionary),set={}
const apply=(name,value)=>{for(const m of morphing)m.morphTargetInfluences[m.morphTargetDictionary[name]]=value}
for(const name of Object.keys(morph).filter(n=>!n.startsWith('BlinkArc'))){
  const label=document.createElement('label'),input=Object.assign(document.createElement('input'),{type:'range',min:0,max:1,step:.01,value:0})
  label.append(name.replace(/(?!^)([A-Z])/g,' $1'),input)
  input.addEventListener('input',()=>{set[name]=+input.value})
  el('faces').append(label)
}
let nextBlink=2,blink=-1
function face(t){
  if(t>nextBlink){blink=t;nextBlink=t+2.2+3.5*Math.random()}
  const b=blink<0?0:Math.max(0,1-Math.abs((t-blink)/.09-1))
  for(const name of Object.keys(morph))if(!name.startsWith('BlinkArc'))apply(name,Math.min(1,(set[name]??0)+(name.startsWith('Blink')?b:0)))
  // A straight slide would cut through the eyeball, so the lid is lifted over it in the middle of the blink.
  for(const side of ['Left','Right']){const w=Math.min(1,(set['Blink'+side]??0)+b);apply('BlinkArc'+side,4*w*(1-w))}
}

function light(){
  const a=el('light').value*Math.PI/180
  key.target.position.set(0,.95,0)
  key.position.set(3*Math.sin(a),2.6,3*Math.cos(a))
  rim.position.set(-2.4*Math.sin(a),2,-2.6*Math.cos(a))
}
el('light').addEventListener('input',light)
light()

// Pressing: a small ball follows the pointer just under the skin.
const ray=new T.Raycaster(),mouse=new T.Vector2(),plane=new T.Plane()
let pressing=false
const aim=e=>{mouse.set(2*e.offsetX/canvas.clientWidth-1,1-2*e.offsetY/canvas.clientHeight);ray.setFromCamera(mouse,camera)}
canvas.addEventListener('pointerdown',e=>{
  if(!e.shiftKey)return
  aim(e)
  const hit=ray.intersectObject(body)[0]
  if(!hit)return
  pressing=true
  orbit.enabled=false
  canvas.setPointerCapture(e.pointerId)
  plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new T.Vector3()),hit.point)
  flesh.poke={point:hit.point.addScaledVector(ray.ray.direction,-.012).toArray(),radius:.045}
})
canvas.addEventListener('pointermove',e=>{
  if(!pressing)return
  aim(e)
  const p=ray.ray.intersectPlane(plane,new T.Vector3())
  if(p)flesh.poke.point=p.toArray()
})
for(const k of ['pointerup','pointercancel'])canvas.addEventListener(k,()=>{pressing=false;flesh.poke=null;orbit.enabled=true})

function resize(){
  renderer.setSize(innerWidth,innerHeight,false)
  camera.aspect=innerWidth/innerHeight
  camera.updateProjectionMatrix()
}
addEventListener('resize',resize)
resize()
el('name').textContent=who.name
const joints=new Float32Array(16*skeleton.bones.length),M=new T.Matrix4()
function pose(){
  actor.updateMatrixWorld(true)
  skeleton.bones.forEach((b,i)=>M.multiplyMatrices(b.matrixWorld,skeleton.boneInverses[i]).toArray(joints,16*i))
  flesh.aim(joints)
}
play(params.get('clip')??'Idle')
mixer.update(0)
pose()
flesh.settle()
shoot(params.get('shot')??'Full')
const clock=new T.Timer()
let frames=0,since=0,cost=0
function tick(now){
  clock.update(now)
  const dt=Math.min(.1,clock.getDelta())
  mixer.update(dt)
  face(clock.getElapsed())
  pose()
  if(uniforms.fleshOn.value){const t=performance.now();flesh.step(dt);cost+=performance.now()-t;shift.needsUpdate=true}
  orbit.update()
  renderer.render(scene,camera)
  frames++
  since+=dt
  if(since>.5){el('stats').textContent=`${Math.round(frames/since)} fps, flesh ${(cost/frames).toFixed(1)} ms`;frames=since=cost=0}
  requestAnimationFrame(tick)
}
requestAnimationFrame(tick)
window.studio={T,renderer,scene,camera,flesh,uniforms,actions,play,shoot,set,skeleton,body,ready:true}
