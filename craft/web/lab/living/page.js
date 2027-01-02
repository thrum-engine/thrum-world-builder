// Living skin beside photographs: press a forearm, make a fist, smile, purse the lips, blush, and the rest of what skin reacts to.
// Address: ?c=henrik-v5 picks the character, &scene=Fist starts with a scene, &light=Window picks the light (Photograph is the one this person's own
// pictures were taken in), &with=skin,softbody loads only these
// other studies, ?bare hides everything but the character, ?keep ignores files that change while the page is open.

import {requireActor} from '../cast.js'
import * as T from 'three'
import {Rig} from '../camera.js'
import {Features} from '../features.js'
import {build} from '../panel.js'
import {cast,guessTier,makeRenderer,openStage} from '../stage.js'
import {Mover,quat} from '../softbody/moves.js'
import {covers,hems,wrap} from '../suit.js'

const el=id=>document.getElementById(id),params=new URLSearchParams(location.search),canvas=document.querySelector('canvas'),figure=document.querySelector('figure')
const make=(tag,props={},...kids)=>{const e=Object.assign(document.createElement(tag),props);e.append(...kids);return e}
const {back,times}=quat

// The left arm held up in front of the camera, and what it does there. Angles as in softbody/moves.js.
const arm=(o={})=>({dir:[.3,-.7,.6],front:[-.2,.6,.7],bend:85,palm:[0,0,1],curl:.25,wrist:0,...o}),behind={dir:[.35,-.8,.5],front:[-.2,.3,1],bend:95,palm:[0,0,-1],wrist:-10}
const at=(bone,height,from,share=0,to=null)=>s=>{
  const p=n=>new T.Vector3().fromArray(rest(s,n)),a=s.follow(bone,p(bone).toArray()),b=to?s.follow(to,p(to).toArray()):a
  return {at:a.lerp(b,share),width:height*.9,height,from}
}
const rest=(s,n)=>new T.Vector3().setFromMatrixPosition(new T.Matrix4().copy(s.skeleton.boneInverses[s.skeleton.bones.findIndex(b=>b.name===n)]).invert()).toArray()
const face=s=>({...s.shots.Face(),from:[.12,.02,1]})
export const SCENES={
  Rest:{group:'Face',shot:face,picture:'neutral',note:'Colour drifts by itself, slowly and in patches.'},
  Smile:{group:'Face',shot:face,face:'SmileTeeth',picture:'smile_teeth',note:'Cheeks bunch and redden, pulled skin beside them pales, lines beside the eyes.'},
  'Purse the lips':{group:'Face',shot:face,face:'Kiss',picture:'pucker',note:'Upright lines in and above the lips.'},
  'Press the lips':{group:'Face',shot:face,set:{LipPress:1,LipsIn:.75},picture:'pressed',note:'Pressed lips lose their red, and get it back redder.'},
  Surprise:{group:'Face',shot:face,face:'Surprise',picture:'surprise',note:'Level lines on the forehead, where the brows push it up.'},
  Anger:{group:'Face',shot:face,face:'Anger',picture:'anger',note:'Two upright folds between the brows. The face flushes after some seconds.'},
  Disgust:{group:'Face',shot:face,face:'Disgust',picture:'disgust',note:'Lines across the root of the nose.'},
  'Open hand':{group:'Body',shot:at('LeftHandMiddle1',.23,[0,.02,1]),arm:{...behind,curl:-.04},picture:'hand_back',note:'Skin over a straight joint lies slack: in folds, and redder.'},
  Fist:{group:'Body',shot:at('LeftHandMiddle1',.2,[0,.05,1]),arm:{...behind,curl:1},picture:'fist_tight',instead:'fist_forearm',note:'The same skin now has to reach round the joint: smooth, tight and pale.'},
  'Fist, palm side':{group:'Body',shot:at('LeftHand',.26,[0,.02,1]),arm:arm({curl:1,wrist:10}),picture:'fist_forearm',note:'Palm and fingers fold where they close.'},
  'Press a forearm':{group:'Body',shot:at('LeftForeArm',.15,[.05,.02,1],.55,'LeftHand'),arm:arm(),press:[[.6,4.6]],every:16,picture:'press_after',instead:'finger_press',note:'Pale under the finger, filled again from the rim in about a second, redder than before for half a minute.'},
  Elbow:{group:'Body',shot:at('LeftForeArm',.24,[1,.05,.35]),arm:{dir:[.07,-1,.28],front:[-.1,.28,1],bend:125,roll:20,curl:.25},picture:'elbow_140',note:'Folds in the crook, tight skin over the point.'},
  'Hand held up':{group:'State',shot:at('LeftHandMiddle1',.24,[0,.02,1]),arm:{dir:[.32,.95,.12],front:[-.3,.1,1],bend:12,palm:[0,0,-1],curl:.12,wrist:0},note:'Blood runs out of a raised hand within seconds. Then let it hang: it fills in half a minute, and its veins with it.'},
  'Hand hanging':{group:'State',shot:at('LeftHandMiddle1',.24,[.25,.02,1]),note:'About a metre lower, under 11 kPa more: fuller, and a little bluer, because the blood stands.'},
  Blush:{group:'State',shot:face,feel:'Blushing',picture:'blush',note:'Cheeks and ears first, in patches, over five to fifteen seconds.'},
  'Out of breath':{group:'State',shot:face,feel:'Out of breath',picture:'effort',note:'The whole face but not the lips, and sweat.'},
  Cold:{group:'State',shot:face,feel:'Cold',note:'Nose, ears and cheeks red, the rest paler, lips bluish.'},
  Afraid:{group:'State',shot:face,feel:'Afraid',picture:'fright',note:'The blood leaves the face within a second or two.'},
  'In tears':{group:'State',shot:face,feel:'In tears',note:'Edges of the lids and the tip of the nose.'}
}

// Nobody is shown unclothed here, whatever becomes of the clothes' files. Under the clothes everybody wears the stage's plain suit, and where clothes are
// missing, broken or still loading, that is what one sees.
function dress(s){
  const names=s.skeleton.bones.map(b=>b.name),pivots=names.map(n=>rest(s,n)),inside=hems(s.surface,names,pivots)
  s.touch.setSuit({inside:covers(inside,s.surface,names,pivots)?inside:wrap(s.surface,names)})
  s.uniforms.suitKept.value=0;s.uniforms.suit.value=1
}

const people=await cast(),renderer=makeRenderer(canvas,guessTier()),features=new Features(()=>draw())
renderer.debug.onShaderError=(gl,p,vs,fs)=>{const log=[vs,fs].map(s=>gl.getShaderInfoLog(s)??'').join(' ').trim().split('\n').find(l=>/ERROR/.test(l))??((gl.getProgramInfoLog(p)??'').trim()||'unknown fault');features.shaderFault=log;console.error('shader fault',log)}
const WITH=(params.get('with')??'softbody,skin,expressions,mouth,eyes,clothing,hair,living').split(',').filter(Boolean)
let stage=null,rig=null,mover=null,clock=0,scene=SCENES[params.get('scene')]?params.get('scene'):'Rest',since=0,strength=1,pictures={}
const part=()=>stage?.others.living,turned=new Map()

// The light of this person's own photographs, worked out from the shading of their face. All their expressions were taken in it.
let lamp=null
const lit=name=>name==='Photograph'&&lamp?stage.light.borrow(lamp):stage.light.places[name]&&stage.light.use(name)
async function lamps(s){
  const book=await fetch(`/actors/${s.id}/targets.json`,{cache:'no-cache'}).then(r=>r.ok?r.json():{}).catch(()=>({}))
  lamp=(book[`${s.id.split('-')[0]}_neutral`]??book.head)?.lamp??null
}

function show(name){
  const old=SCENES[scene],now=SCENES[name],e=stage.others.expressions
  if(old.press)stage.touch.drop(0)
  scene=name;since=clock
  if(e)(e.hold??e.feel)(now.face?{[now.face]:strength}:null) // held still, as in the photograph
  for(const n of Object.keys(old.set??{}))stage.set[n]=0
  for(const [n,v] of Object.entries(now.set??{}))stage.set[n]=v*strength
  part()?.feel(now.feel??'Calm',strength)
  const u=new URL(location);u.searchParams.set('scene',name);history.replaceState(null,'',u)
  rig.fit(now.shot(stage));following=true
  picture();draw()
}
let following=true
async function picture(){
  const {picture:p,instead,note}=SCENES[scene],own=pictures[stage.id]??=await fetch(`/lab/living/${stage.id}/pictures/list.json`,{cache:'no-cache'}).then(r=>r.ok&&/json/.test(r.headers.get('content-type')??'')?r.json():[]).catch(()=>[])
  const got=own.includes(p)?p:own.includes(instead)?instead:null
  figure.hidden=!got
  if(!got)return
  Object.assign(figure.querySelector('img'),{src:`/lab/living/${stage.id}/pictures/${got}.jpg`,alt:`${stage.name}: ${got.replaceAll('_',' ')}`})
  figure.querySelector('figcaption').textContent='Generated picture of the same person, to compare'
}

// ---- the body stands, breathes a little, and holds the arm where the scene wants it
const Q=new T.Quaternion()
function hold(dt){
  if(!mover)return
  const p=mover.stand(),b=Math.sin(2*Math.PI*clock/4.3)
  p.chest=[.5-b*.6,0,0];p.head=[-.4+b*.3,0,0]
  const a=SCENES[scene].arm
  if(a)Object.assign(p.arm.Left,{roll:null,...a})
  const {hips,turns}=mover.solve(p),bones=stage.skeleton.bones,k=dt?1-Math.exp(-dt*7):1
  bones.forEach(bone=>{
    const j=mover.at[bone.name] // jaw and helpers of the page are not in that list and follow by themselves
    if(j===undefined)return
    const l=mover.parent[j]<0?turns[j]:times(back(turns[mover.parent[j]]),turns[j])
    if(!turned.has(bone))turned.set(bone,new T.Quaternion(...l))
    bone.quaternion.copy(turned.get(bone).slerp(Q.set(...l),k))
  })
  bones.find(b=>b.name==='Hips').position.set(...hips)
}
// The stage's search boxes do not know how far the soft body has moved the skin (stage.js, surface.loose), so a finger would go through a bent forearm.
const pick=(x,y)=>{const f=stage.surface;f.loose=(f.loose??0)+.03;f.moved();return stage.pick(x,y)}
// A finger presses where the camera looks, at the times the scene says.
function finger(){
  const {press,every}=SCENES[scene]
  if(!press||pointer.role==='touch')return
  const t=(clock-since-2.2)%every,on=t>0&&press.some(([a,b])=>t>a&&t<b),h=stage.hands[0]
  if(on&&!h.on){const hit=pick(...middle());if(hit)stage.touch.take(0,hit,stage.ray.ray)}
  if(!on&&h.on)stage.touch.drop(0)
  if(h.on)stage.touch.drag(0,stage.touch.base(h,h.from)) // a finger rides along with the arm it presses
}
const middle=()=>{const p=stage.camera.position.clone().setScalar(0).add(rig.now.at).project(stage.camera);return [p.x,p.y]}

// ---- panel
let drawn=0
function draw(){if(!drawn)drawn=requestAnimationFrame(()=>{drawn=0;paint()})}
function paint(){
  if(!stage)return
  if(document.activeElement?.matches('#panel input[type=range]:active')){setTimeout(draw,250);return}
  const root=el('panel'),y=root.scrollTop,id=document.activeElement?.dataset?.key,s=stage
  const button=(label,on,press)=>{const b=make('button',{type:'button',textContent:label});b.dataset.key=label;b.setAttribute('aria-pressed',on);b.addEventListener('click',press);return b}
  const section=(title,...kids)=>make('section',{},make('h2',{textContent:title}),...kids.filter(Boolean)),group=g=>make('div',{className:'row'},...Object.keys(SCENES).filter(n=>SCENES[n].group===g).map(n=>button(n,n===scene,()=>show(n))))
  const f=features.list.get('living')
  root.replaceChildren(
    ...['Face','Body','State'].map(g=>section(g,group(g),SCENES[scene].group===g&&make('p',{className:'note',textContent:SCENES[scene].note}))),
    section('Living skin',f?.state==='broken'&&make('p',{className:'note',textContent:`Not working: ${f.note}`}),...(part()?.controls??[]).filter(c=>c.name!=='Feeling').map(build),make('div',{className:'row'},button('Half a minute later',false,()=>part()?.skip(30)))),
    section('View',build({name:'How strongly',kind:'range',min:0,max:1,step:.01,value:strength,set:v=>{strength=v;show(scene)}}),build({name:'Light',kind:'choice',options:[...lamp?['Photograph']:[],...Object.keys(s.light.places)],value:s.light.name,set:lit}),build({name:'Light from',kind:'range',min:-180,max:180,step:1,value:s.light.angle,set:v=>{s.light.angle=v;s.light.place()}}))
  )
  for(const e of root.querySelectorAll('input,select'))e.dataset.key=e.closest('label').querySelector('span').textContent
  root.scrollTop=y
  if(id)root.querySelector(`[data-key="${CSS.escape(id)}"]`)?.focus({preventScroll:true})
}

// ---- who
async function meet(id){
  const person=requireActor(people,id)
  if(!person){el('say').textContent='There is no character here yet.';return}
  if(stage?.id===person.id)return
  el('say').hidden=false;el('say').textContent=`Loading ${person.name}`
  if(stage){features.close();const old=stage;stage=null;mover=null;turned.clear();old.dispose()}
  let next
  try{next=await openStage({renderer,id:person.id,name:person.name,tier:guessTier()})}
  catch(e){console.error(e);el('say').textContent=`${person.name} could not be loaded. ${e.message}`;return}
  dress(next)
  stage=next
  await lamps(stage);lit(params.get('light')??'')
  rig=new Rig(T,stage.camera)
  stage.play('Still')
  stage.before(0,clock);stage.settle();size()
  el('who').replaceChildren(...people.map(p=>{const b=make('button',{type:'button',textContent:p.name});b.setAttribute('aria-pressed',p.id===stage.id);b.addEventListener('click',()=>meet(p.id));return b}))
  document.title=`${person.name}, living skin`
  const url=new URL(location);url.searchParams.set('c',person.id);history.replaceState(null,'',url)
  rig.fit(face(stage),false)
  await features.open(stage,WITH.includes('living')?WITH:[...WITH,'living'])
  const a=stage.others.softbody?.about
  if(a?.front)mover=new Mover({names:a.names,parent:a.parent,pivot:a.given,hinge:a.hinge,front:a.front})
  const f=features.list.get('living')
  el('say').hidden=f.state==='on'
  if(f.state!=='on')el('say').textContent=f.note
  show(scene)
}

// ---- pointer and size
const narrow=matchMedia('(max-width: 760px)')
function size(){
  const tier=guessTier(),bare=document.body.classList.contains('bare')
  renderer.setPixelRatio(Math.min(devicePixelRatio,tier==='phone'?1.5:2));renderer.setSize(innerWidth,innerHeight,false)
  rig?.size(innerWidth,innerHeight,{left:0,right:bare||narrow.matches?0:340,top:20,bottom:!bare&&narrow.matches?innerHeight*.46:20})
}
document.body.classList.toggle('bare',params.has('bare'))
addEventListener('resize',size);narrow.addEventListener('change',size)
const fingers=new Map(),pointer={role:null,x:0,y:0,plane:new T.Plane(),spot:new T.Vector3()},V=new T.Vector3()
const ndc=e=>[2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight]
canvas.addEventListener('pointerdown',e=>{
  canvas.setPointerCapture(e.pointerId);fingers.set(e.pointerId,[e.clientX,e.clientY]);rig?.still()
  if(!stage||fingers.size>1||e.button)return
  const [x,y]=ndc(e),hit=pick(x,y),{topic}=features.touched(stage.aim(x,y),hit?.t)
  if(topic!=='body')return
  Object.assign(pointer,{role:'touch',x,y})
  stage.touch.take(0,hit,stage.ray.ray)
  pointer.plane.setFromNormalAndCoplanarPoint(stage.camera.getWorldDirection(V),pointer.spot.copy(stage.hands[0].from))
})
canvas.addEventListener('pointermove',e=>{
  const f=fingers.get(e.pointerId)
  if(!f||!rig)return
  if(pointer.role==='touch')[pointer.x,pointer.y]=ndc(e)
  else if(fingers.size===1){rig.turn(e.clientX-f[0],e.clientY-f[1]);following=false}
  else{const q=[...fingers].find(([k])=>k!==e.pointerId)[1],d=(x,y)=>Math.hypot(x-q[0],y-q[1]);rig.zoom(d(...f)/Math.max(1,d(e.clientX,e.clientY)))}
  f[0]=e.clientX;f[1]=e.clientY
})
for(const k of ['pointerup','pointercancel'])canvas.addEventListener(k,e=>{fingers.delete(e.pointerId);if(pointer.role==='touch'){pointer.role=null;stage?.touch.drop(0)}})
canvas.addEventListener('wheel',e=>{e.preventDefault();rig?.zoom(Math.exp(Math.min(.5,Math.max(-.5,e.deltaY*(e.ctrlKey?.011:.0018)))),...ndc(e));following=false},{passive:false})
addEventListener('keydown',e=>{
  if(e.ctrlKey||e.metaKey||e.altKey||e.target.closest?.('input,select'))return
  if(e.key==='h'){document.body.classList.toggle('bare');size()}
  else if(e.target===canvas||e.target===document.body){const d={ArrowLeft:[-30,0],ArrowRight:[30,0],ArrowUp:[0,-30],ArrowDown:[0,30]}[e.key];if(d&&rig){rig.turn(...d);following=false;e.preventDefault()}}
})

// ---- the loop
let last=0,paused=false
function tick(dt,paintIt=true){
  clock+=dt
  const s=stage
  s.before(dt,clock);hold(dt);features.early(dt,clock);s.pose()
  if(following)rig.goal.at.copy(SCENES[scene].shot(s).at)
  finger()
  if(pointer.role==='touch'){s.aim(pointer.x,pointer.y).ray.intersectPlane(pointer.plane,pointer.spot);s.touch.drag(0,pointer.spot)}
  s.air(dt,clock);features.late(dt,clock)
  rig.step(dt);s.after(dt,clock)
  if(paintIt){features.draw(()=>s.render());features.check()}
}
function frame(now){requestAnimationFrame(frame);const dt=Math.min(.05,Math.max(0,(now-last)/1000));last=now;if(stage&&rig&&!paused)tick(dt)}
requestAnimationFrame(frame)
if(params.has('keep'))import.meta.hot?.on('vite:beforeFullReload',()=>new Promise(()=>{})) // other studies save files all the time
// For tests: hold the clock and step by hand.
window.live={get stage(){return stage},get part(){return part()},get rig(){return rig},features,T,SCENES,meet,show,lit,ready:false,hold:on=>{paused=on},advance:(s,rate=30)=>{for(let i=0,n=Math.max(1,Math.round(s*rate));i<n;i++)tick(1/rate,i===n-1)}}
await meet(params.get('c'))
window.live.ready=true
