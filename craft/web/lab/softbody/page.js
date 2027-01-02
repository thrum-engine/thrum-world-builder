import {animationRoot} from '../animation.js'
// The page that tests the flesh: movements, a switch for each layer, plain and full side by side, and the numbers.
// Address: ?c=henrik &move=Hop &t=1.4 (hold a moment) &move=Elbow90 (or Elbow140, Knee120, ArmUp, Squat: the photographs' poses) &view=Stretch &compare &off=shapes,live &shot=Elbow &skin (photographic skin; the default is clay)
//   &worker (the solver beside the page, as in the playground; here it runs on the page, so that a held moment is exact and can be measured)

import {requireActor} from '../cast.js'
import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {cast,makeRenderer,openStage} from '../stage.js'
import {VIEWS,attach} from '../softbody.js'
import {film} from './film.js'
import {HELD,MOVES,Mover} from './moves.js'
import {measure} from './measure.js'

// Others edit the stage while this page is open. Keep what was loaded until the visitor reloads, so a movement is not cut off.
if(import.meta.hot){
  import.meta.hot.accept(['../stage.js','../softbody.js','./moves.js','./measure.js'],()=>{})
  import.meta.hot.on('vite:beforeFullReload',()=>{throw 'kept open'}) // the only way to refuse one
}

const el=id=>document.getElementById(id),make=(t,p={},...k)=>{const e=Object.assign(document.createElement(t),p);e.append(...k);return e}
const params=new URLSearchParams(location.search),canvas=document.querySelector('canvas'),renderer=makeRenderer(canvas,'desk')
const state={move:params.get('move')??'Stand',view:params.get('view')??'Skin',compare:params.has('compare'),hold:params.has('t')?+params.get('t'):null,speed:1,clay:!params.has('skin'),off:new Set((params.get('off')??'').split(',').filter(Boolean)),shot:params.get('shot')??'Full'}
const LAYERS=[['roll','Twist shared along the limb'],['shapes','Joint and muscle shapes'],['work','Muscles work'],['live','Fat and muscle lag'],['keep','Volume kept'],['skin','Skin holds together'],['meet','Limbs press on the body'],['cords','Tendons show']]
let stage,soft,mover,orbit,people=[],films=new Map(),clock=0,numbers={}

async function meet(id){
  el('say').textContent='Loading'
  if(stage){soft?.dispose();stage.dispose();orbit.dispose()}
  const p=requireActor(people,id)
  stage=await openStage({renderer,id:p.id,name:p.name})
  stage.set.Smile=0
  stage.replaced.add('gaze');stage.replaced.add('blink')
  stage.uniforms.clay.value=+state.clay
  stage.uniforms.suit.value=1 // in every view: nobody is ever shown without it
  soft=await attach(stage,{here:!params.has('worker')})
  soft.replaces.forEach(r=>stage.replaced.add(r))
  const a=soft.about
  mover=new Mover({names:a.names,parent:a.parent,pivot:a.given,hinge:a.hinge,front:a.front})
  films=await filmed(p.id,a)
  orbit=new OrbitControls(stage.camera,canvas)
  orbit.enableDamping=true
  frame(state.shot)
  apply()
  build()
  size()
  el('say').textContent='Drag beside the body to turn. Press or pull the body itself.'
  window.lab={stage,soft,mover,state,frame,apply,measure:()=>soft.solver&&measure(soft),still,shoot,T,meet}
  dispatchEvent(new Event('lab'))
}

/// Movements taken from film for this person, those that go round.
async function filmed(id,about){
  const get=async(f,as)=>{const r=await fetch(`${animationRoot(id)}/lab/motion/${id}/${f}`,{cache:'no-cache'});return r.ok&&!/html/.test(r.headers.get('content-type'))?r[as]():null}
  const rows=(await get('clips.json','json')??[]).filter(r=>r.loop),list=await Promise.all(rows.map(async r=>{const data=await get(r.file,'arrayBuffer');return data&&film(r,data,about)}))
  return new Map(list.filter(Boolean).map(f=>[f.name,f]))
}

const SHOTS={
  Full:()=>({at:[0,.52,0],high:1.12,from:[.35,.06,1]}),Back:()=>({at:[0,.52,0],high:1.12,from:[-.3,.06,-1]}),Side:()=>({at:[0,.52,0],high:1.12,from:[1,.05,.12]}),
  Shoulder:()=>({bone:'LeftArm',high:.36,from:[.5,.1,1]}),Armpit:()=>({bone:'LeftArm',high:.36,from:[.35,-.1,1]}),ShoulderBack:()=>({bone:'LeftArm',high:.36,from:[.4,.15,-1]}),
  Elbow:()=>({bone:'LeftForeArm',high:.27,from:[1,.05,.35]}),ElbowIn:()=>({bone:'LeftForeArm',high:.27,from:[-.25,.15,1]}),ElbowBack:()=>({bone:'LeftForeArm',high:.27,from:[.5,.1,-1]}),
  Hand:()=>({bone:'LeftHandMiddle1',high:.17,from:[.4,.1,1]}),Wrist:()=>({bone:'LeftHand',high:.2,palm:true}),Neck:()=>({bone:'Neck',high:.3,from:[.15,.05,1],up:.02}),Ankle:()=>({bone:'LeftFoot',high:.3,from:[.6,.15,1],up:.04}),Heel:()=>({bone:'LeftFoot',high:.3,from:[.35,.1,-1],up:.05}),Knee:()=>({bone:'LeftLeg',high:.4,from:[1,.1,.35]}),KneeFront:()=>({bone:'LeftLeg',high:.4,from:[.25,.1,1]}),KneeBack:()=>({bone:'LeftLeg',high:.4,from:[.55,.05,-1]}),
  Hip:()=>({bone:'LeftUpLeg',high:.5,from:[.75,.1,1]}),HipSide:()=>({bone:'LeftUpLeg',high:.55,from:[1,.05,.1]}),Trunk:()=>({bone:'Spine1',high:.62,from:[.45,.05,1]}),Foot:()=>({bone:'LeftFoot',high:.22,from:[1,.25,.5]}),
  ArmSide:()=>({bone:'LeftForeArm',high:.62,from:[1,.02,.02],up:.1}),LegSide:()=>({bone:'LeftLeg',high:.8,from:[1,.02,.02],up:.06}),ArmUpFront:()=>({bone:'LeftArm',high:.8,from:[-.05,.02,1],up:.06}),ArmUpBack:()=>({bone:'LeftArm',high:.8,from:[-.05,.02,-1],up:.06})
}
function frame(k){
  state.shot=k
  const s=(SHOTS[k]??SHOTS.Full)(),tall=soft.about.size.tall,S=soft.bones,at=new T.Vector3()
  if(s.bone){const j=4*soft.about.names.indexOf(s.bone);at.set(S.place[j],S.place[j+1],S.place[j+2]);if(!at.lengthSq())at.fromArray(soft.about.pivot[j/4])}
  else at.set(s.at[0],s.at[1]*tall,s.at[2])
  at.y+=(s.up??0)*tall/1.7
  const h=s.high*(s.bone?tall/1.7:tall),d=h/2/Math.tan(stage.camera.fov*Math.PI/360),v=s.palm?new T.Vector3(...soft.about.front.LeftHand).applyQuaternion(new T.Quaternion(...S.turn.slice(4*soft.about.names.indexOf('LeftHand'),4*soft.about.names.indexOf('LeftHand')+4))):new T.Vector3(...s.from).normalize()
  stage.camera.position.copy(at).addScaledVector(v,d)
  orbit.target.copy(at)
  orbit.update()
}
function apply(){
  const on=k=>!state.off.has(k)
  soft.set({knobs:{roll:+on('roll'),shapes:+on('shapes'),live:+on('live'),keep:+on('keep'),skin:on('skin')?220:0,meet:+on('meet')},work:+on('work'),view:Math.max(0,VIEWS.indexOf(state.view)),settle:true})
  soft.tendons(on('cords'))
  stage.uniforms.clay.value=+state.clay
  stage.uniforms.suit.value=1
}

// ---- panel
function build(){
  const group=(title,...k)=>[make('h2',{textContent:title}),...k]
  const choice=(list,value,pick)=>make('div',{className:'row'},...list.map(([k,label])=>{const b=make('button',{textContent:label??k});b.setAttribute('aria-pressed',k===value());b.onclick=()=>{pick(k);b.parentNode.childNodes.forEach((c,i)=>c.setAttribute('aria-pressed',list[i][0]===value()))};return b}))
  const box=(label,value,set)=>{const i=make('input',{type:'checkbox',checked:value});i.onchange=()=>set(i.checked);return make('label',{},i,label)}
  const speed=make('input',{type:'range',min:.1,max:1.5,step:.05,value:state.speed});speed.setAttribute('aria-label','Speed');speed.oninput=()=>{state.speed=+speed.value}
  el('panel').replaceChildren(make('h1',{textContent:'Flesh'}),
    choice(people.map(p=>[p.id,p.name]),()=>stage.id,k=>meet(k)),
    ...group('Movement',choice([...new Set([...Object.keys(MOVES),'Walk',...films.keys()])].map(k=>[k,{Arm:'Bend arm',Leg:'Bend leg'}[k]??(films.has(k)?`${k}, from film`:k)]),()=>state.move,k=>{state.move=k;state.hold=null;clock=0}),speed),
    ...group('What each layer adds',...LAYERS.map(([k,l])=>box(l,!state.off.has(k),on=>{on?state.off.delete(k):state.off.add(k);apply()})),box('Compare with bones alone',state.compare,v=>{state.compare=v;size()})),
    ...group('Look',choice(VIEWS.map(v=>[v,{Skin:state.clay?'Clay':'Skin'}[v]]),()=>state.view,k=>{state.view=k;apply()}),box('Photographic skin',!state.clay,v=>{state.clay=!v;apply();build()})),
    ...group('Camera',choice(Object.keys(SHOTS).map(k=>[k]),()=>state.shot,frame)),
    ...group('Numbers',make('table',{id:'numbers'})))
  tell()
}
function tell(){
  const t=el('numbers')
  if(!t)return
  const c=soft.cost,n=numbers
  t.replaceChildren(...[['On the page',`${c.page.toFixed(2)} ms`],['Solver, beside it',`${c.worker.toFixed(2)} ms`],
    ...n.volume==null?[]:[['Volume against rest',`${n.volume>0?'+':''}${n.volume.toFixed(2)} %`],['Skin stretch, 1st and 99th in 100',`${n.low.toFixed(2)} to ${n.high.toFixed(2)}`],['Pieces of skin folded over',n.inverted],['Most lag',`${n.lag.toFixed(1)} mm`]]
  ].map(([a,b])=>make('tr',{},make('td',{textContent:a}),make('td',{textContent:b}))))
}

// ---- pointer: the body if it is under the pointer, else the camera
const at=e=>{const r=canvas.getBoundingClientRect();return [2*(e.clientX-r.left)/r.width-1,1-2*(e.clientY-r.top)/r.height]}
let plane=null
canvas.addEventListener('pointerdown',e=>{
  if(!stage||e.button)return
  const hit=stage.pick(...at(e))
  if(!hit||state.compare)return
  orbit.enabled=false
  canvas.setPointerCapture(e.pointerId)
  stage.touch.take(0,hit,stage.ray.ray)
  plane=new T.Plane().setFromNormalAndCoplanarPoint(stage.camera.getWorldDirection(new T.Vector3()),new T.Vector3(hit.x,hit.y,hit.z))
},{capture:true})
canvas.addEventListener('pointermove',e=>{if(!plane)return;const p=stage.aim(...at(e)).ray.intersectPlane(plane,new T.Vector3());if(p)stage.touch.drag(0,p)})
for(const k of ['pointerup','pointercancel'])canvas.addEventListener(k,()=>{if(plane){plane=null;stage.touch.drop(0);orbit.enabled=true}})

// ---- movement straight from the generator, so a moment can be held and looked at
const walk=()=>state.move==='Walk'&&!films.has('Walk') // the one that came with the character
function pose(t){
  if(walk())return
  const f=films.get(state.move),m=MOVES[state.move]??HELD[state.move]??MOVES.Stand,round=(x,n)=>((x%n)+n)%n
  const {hips,turns,plant}=f?f.at(round(t*f.fps,f.frames)):mover.solve(m.pose(mover,round(t,m.seconds))),{bones}=stage.skeleton,{parent}=soft.about
  stage.motion={plant} // as web/lab/motion.js tells it
  bones.forEach((b,j)=>{
    const p=parent[j],a=turns[j]
    if(!a)return // a helper bone, which the stage turns itself
    if(p<0){b.quaternion.set(...a);b.position.set(...hips)}
    else b.quaternion.set(...turns[p]).invert().multiply(new T.Quaternion(...a))
  })
}
let playing=''
function advance(dt,t){
  if(walk()!==(playing==='Walk')){playing=walk()?'Walk':'';stage.play(playing)}
  stage.before(dt,t)
  pose(t)
  stage.pose()
  stage.air(dt,t)
  soft.step(dt,t)
  stage.after(dt,t)
}
/// Hold one moment. `lead` seconds are played first, so that lag is what it would be.
function still(t,lead=1.2){for(let i=Math.round(lead*60);i>=0;i--)advance(1/60,t-i/60);orbit.update();draw()}

function size(){
  const w=innerWidth-(innerWidth>760?230:0),h=innerHeight
  renderer.setSize(innerWidth,innerHeight,false)
  stage.camera.aspect=(state.compare?w/2:w)/h
  stage.camera.updateProjectionMatrix()
  el('left').textContent=state.compare?'Bones alone':'';el('right').textContent=state.compare?'With flesh':'';el('right').style.left=w/2+18+'px'
}
addEventListener('resize',()=>stage&&size())
function draw(){
  const w=innerWidth-(innerWidth>760?230:0),h=innerHeight,on=soft.uniforms.softOn
  renderer.setScissorTest(true)
  const part=(x,wide,flesh)=>{on.value=flesh;renderer.setViewport(x,0,wide,h);renderer.setScissor(x,0,wide,h);renderer.shadowMap.needsUpdate=true;stage.render()}
  if(state.compare){part(0,w/2,0);part(w/2,w/2,1)}else part(0,w,1)
  on.value=1
}
/// The canvas as a small picture, for looking at from outside.
function shoot(wide=900){draw();const c=document.createElement('canvas'),k=wide/canvas.width;c.width=wide;c.height=canvas.height*k;c.getContext('2d').drawImage(canvas,0,0,c.width,c.height);return c.toDataURL('image/jpeg',.85)}

let last=0,ticks=0
function loop(now){
  requestAnimationFrame(loop)
  if(!stage||!soft||window.labPaused)return
  const dt=Math.min(.05,(now-last)/1000||0);last=now
  if(state.hold!=null){advance(dt*state.speed,state.hold)}
  else{clock+=dt*state.speed;advance(dt*state.speed,clock)}
  orbit.update()
  draw()
  if(++ticks%30===0){if(soft.solver)numbers=measure(soft);tell()}
}
people=await cast()
await meet(params.get('c'))
requestAnimationFrame(loop)
